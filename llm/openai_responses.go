package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// Real OpenAI (default base URL) is called on the Responses API. DeepSeek, Moonshot
// and a custom OpenAIBaseURL stay on Chat Completions (openai.go).

// respRequest is the body of POST /responses.
type respRequest struct {
	Model           string     `json:"model"`
	Instructions    string     `json:"instructions,omitempty"`
	Input           []any      `json:"input"`
	Tools           []respTool `json:"tools,omitempty"`
	Text            *respText  `json:"text,omitempty"`
	MaxOutputTokens int        `json:"max_output_tokens"`
	Store           bool       `json:"store"` // always false: we keep the history ourselves
}

type respText struct {
	Format respFormat `json:"format"`
}

type respFormat struct {
	Type   string         `json:"type"`
	Name   string         `json:"name"`
	Schema map[string]any `json:"schema"`
	Strict bool           `json:"strict"`
}

type respTool struct {
	Type        string         `json:"type"` // always "function"
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
	// Strict is sent as false: on this API an omitted strict means true, which
	// would reject loose tool schemas that Chat Completions accepts.
	Strict bool `json:"strict"`
}

type respMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"` // string, or []respPart
}

type respPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	Detail   string `json:"detail,omitempty"`
	Filename string `json:"filename,omitempty"`
	FileData string `json:"file_data,omitempty"`
	FileURL  string `json:"file_url,omitempty"`
}

type respFunctionCall struct {
	Type      string `json:"type"` // "function_call"
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type respFunctionOutput struct {
	Type   string `json:"type"` // "function_call_output"
	CallID string `json:"call_id"`
	Output string `json:"output"`
}

// respRequest builds the request body. No item gets an id: with store:false
// OpenAI cannot look one up.
func (o *openaiProvider) respRequest(model string, maxTokens int, req Request) (respRequest, error) {
	out := respRequest{Model: model, Instructions: req.SystemCacheable, Input: []any{}, MaxOutputTokens: maxTokens}
	for _, m := range req.Messages {
		var parts []respPart
		if m.Content != "" {
			parts = append(parts, respPart{Type: "input_text", Text: m.Content})
		}
		for _, img := range m.Images {
			u := img.URL
			if u == "" {
				u = fmt.Sprintf("data:%s;base64,%s", img.MediaType, img.Base64)
			}
			parts = append(parts, respPart{Type: "input_image", ImageURL: u, Detail: "auto"})
		}
		for i, d := range m.Documents {
			if d.MediaType != "application/pdf" {
				return respRequest{}, unsupportedFile(o.provider(), "document type "+d.MediaType)
			}
			if d.URL != "" {
				parts = append(parts, respPart{Type: "input_file", FileURL: d.URL})
			} else {
				parts = append(parts, respPart{Type: "input_file", Filename: fmt.Sprintf("document-%d.pdf", i),
					FileData: "data:application/pdf;base64," + d.Base64})
			}
		}
		// Same rule as oaiMessages: no empty turn between a tool call and its result.
		if m.Content != "" || len(parts) > 0 || len(m.ToolCalls) > 0 || len(m.ToolResults) == 0 {
			if len(m.Images) == 0 && len(m.Documents) == 0 {
				// Plain turn. An assistant turn that only calls tools has no text item.
				if m.Content != "" || len(m.ToolCalls) == 0 {
					out.Input = append(out.Input, respMessage{Role: m.Role, Content: m.Content})
				}
			} else {
				out.Input = append(out.Input, respMessage{Role: m.Role, Content: parts})
			}
		}
		for _, tc := range m.ToolCalls {
			out.Input = append(out.Input, respFunctionCall{
				Type: "function_call", CallID: tc.ID, Name: tc.Name, Arguments: string(normalizeToolInput(tc.Input)),
			})
		}
		for _, tr := range m.ToolResults {
			out.Input = append(out.Input, respFunctionOutput{Type: "function_call_output", CallID: tr.ToolCallID, Output: oaiToolResultContent(tr)})
		}
	}
	for _, t := range req.Tools {
		out.Tools = append(out.Tools, respTool{Type: "function", Name: t.Name, Description: t.Description, Parameters: t.Schema})
	}
	if f := o.oaiSchemaFormat(req); f != nil {
		out.Text = &respText{Format: respFormat{Type: "json_schema", Name: f.JSONSchema.Name, Schema: f.JSONSchema.Schema, Strict: true}}
	}
	return out, nil
}

type respResponse struct {
	Status            string `json:"status"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
	Output []struct {
		Type      string `json:"type"`
		CallID    string `json:"call_id"`
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
		Content   []struct {
			Type    string `json:"type"`
			Text    string `json:"text"`
			Refusal string `json:"refusal"`
		} `json:"content"`
	} `json:"output"`
	Usage struct {
		InputTokens        int `json:"input_tokens"`
		OutputTokens       int `json:"output_tokens"`
		InputTokensDetails struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
	} `json:"usage"`
}

// respDecodeResponse turns a 2xx reply body into a Response. It maps the reply
// onto the Chat Completions values and reuses oaiBuildResponse for stop reason,
// refusal and usage.
func respDecodeResponse(p Provider, model string, raw []byte, status int) (Response, error) {
	var out respResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return Response{}, fmt.Errorf("openai: decode response: %w", err)
	}
	if out.Error != nil {
		return Response{}, statusError(p, 0, fmt.Errorf("openai: %s (status %d)", out.Error.Message, status))
	}
	var text, refusal strings.Builder
	var calls []oaiToolCall
	for _, it := range out.Output {
		switch it.Type {
		case "message":
			for _, c := range it.Content {
				switch c.Type {
				case "output_text":
					text.WriteString(c.Text)
				case "refusal":
					refusal.WriteString(c.Refusal)
				}
			}
		case "function_call":
			calls = append(calls, oaiToolCall{ID: it.CallID, Type: "function", Function: oaiToolCallFunc{Name: it.Name, Arguments: it.Arguments}})
		}
	}
	finish := "stop"
	switch {
	case out.Status == "incomplete" && out.IncompleteDetails != nil && out.IncompleteDetails.Reason == "max_output_tokens":
		finish = "length"
	case out.Status == "incomplete" && out.IncompleteDetails != nil && out.IncompleteDetails.Reason == "content_filter":
		finish = "content_filter"
	case len(calls) > 0:
		finish = "tool_calls"
	}
	var u oaiUsage
	u.PromptTokens = out.Usage.InputTokens
	u.CompletionTokens = out.Usage.OutputTokens
	u.PromptTokensDetails.CachedTokens = out.Usage.InputTokensDetails.CachedTokens
	return oaiBuildResponse(model, true, text.String(), refusal.String(), finish, calls, u)
}

// completeResponses is complete for the Responses API.
func (o *openaiProvider) completeResponses(ctx context.Context, model string, maxTokens int, req Request) (Response, error) {
	body, err := o.respRequest(model, maxTokens, req)
	if err != nil {
		return Response{}, err
	}
	if req.OnEvent != nil {
		return Response{}, errors.New("openai: responses stream not built yet")
	}
	res, err := o.postResponses(ctx, body)
	if err != nil {
		return Response{}, err
	}
	defer res.Body.Close()
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		return Response{}, transportError(ctx, o.provider(), readError(ctx, "openai", err))
	}
	return respDecodeResponse(o.provider(), model, raw, res.StatusCode)
}

// postResponses sends body to /responses. Same contract as post: non-2xx is a
// *ProviderError, and a 2xx comes back open for the caller to close.
func (o *openaiProvider) postResponses(ctx context.Context, body respRequest) (*http.Response, error) {
	buf, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, o.baseURL+"/responses", bytes.NewReader(buf))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+o.apiKey)
	res, err := o.http.Do(httpReq)
	if err != nil {
		return nil, transportError(ctx, o.provider(), err)
	}
	if res.StatusCode >= 300 {
		defer res.Body.Close()
		raw, err := io.ReadAll(res.Body)
		if err != nil {
			return nil, transportError(ctx, o.provider(), readError(ctx, "openai", err))
		}
		msg := strings.TrimSpace(string(raw))
		var out respResponse
		if json.Unmarshal(raw, &out) == nil && out.Error != nil {
			msg = out.Error.Message
		}
		return nil, statusError(o.provider(), res.StatusCode, fmt.Errorf("openai: %s (status %d)", msg, res.StatusCode))
	}
	return res, nil
}
