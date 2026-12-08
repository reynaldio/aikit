package llm

import (
	"bytes"
	"context"
	"encoding/json"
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
	Stream          bool       `json:"stream,omitempty"`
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
	maxTokens = max(maxTokens, 16) // the Responses API rejects max_output_tokens below 16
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
	// A failed reply carries its error too; respBadStatus words it and marks it not retryable.
	if err := respBadStatus(p, out); err != nil {
		return Response{}, err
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
	return respBuild(model, text.String(), refusal.String(), calls, out)
}

// respBadStatus errors on a finished reply whose status is not completed,
// incomplete or empty (failed, cancelled, queued, ...).
func respBadStatus(p Provider, out respResponse) error {
	switch out.Status {
	case "", "completed", "incomplete":
		return nil
	}
	msg := "response " + out.Status
	if out.Error != nil && out.Error.Message != "" {
		msg = out.Error.Message
	}
	// The reply finished; sending it again on the same model is not expected to help.
	return &ProviderError{Provider: p, Status: 0, Retryable: false, Err: fmt.Errorf("openai: %s (status %s)", msg, out.Status)}
}

// respBuild maps status and usage of a finished reply onto the Chat Completions
// values and reuses oaiBuildResponse. The stream path calls it too, with the text
// and calls it collected from deltas.
func respBuild(model, text, refusal string, calls []oaiToolCall, out respResponse) (Response, error) {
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
	return oaiBuildResponse(model, true, text, refusal, finish, calls, u)
}

// completeResponses is complete for the Responses API.
func (o *openaiProvider) completeResponses(ctx context.Context, model string, maxTokens int, req Request) (Response, error) {
	body, err := o.respRequest(model, maxTokens, req)
	if err != nil {
		return Response{}, err
	}
	if req.OnEvent != nil {
		body.Stream = true
		return o.completeResponsesStream(ctx, model, body, req.OnEvent, func() int { return estimateRequestTokens(req) })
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

// respEvent is one stream event. Only the fields we read are listed.
type respEvent struct {
	Type        string `json:"type"`
	Delta       string `json:"delta"`
	OutputIndex int    `json:"output_index"`
	Message     string `json:"message"` // "error" event, older shape
	Error       *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"` // "error" event, as OpenAI sends it
	Item struct {
		Type      string `json:"type"`
		CallID    string `json:"call_id"`
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"item"`
	Response respResponse `json:"response"`
}

// completeResponsesStream is complete for a request with OnEvent, read as server-sent
// events. Same rules as completeStream: text goes to onEvent as it arrives, tool calls
// are assembled and returned whole in output_index order, and an early end returns the
// text and a guessed token count (inputGuess is called only then) with io.ErrUnexpectedEOF.
func (o *openaiProvider) completeResponsesStream(ctx context.Context, model string, body respRequest, onEvent func(StreamEvent), inputGuess func() int) (Response, error) {
	res, err := o.postResponses(ctx, body)
	if err != nil {
		return Response{}, err
	}
	defer res.Body.Close()

	var (
		text, refusal strings.Builder
		calls         = map[int]*oaiToolCall{}
		started       = map[int]bool{}
		ready         = map[int]bool{}
		seen          bool
	)
	partial := func() Response {
		if !seen {
			return Response{}
		}
		var args strings.Builder
		for _, i := range sortedKeys(calls) {
			args.WriteString(calls[i].Function.Arguments)
		}
		return Response{
			Text:           text.String(),
			InputTokens:    inputGuess(),
			OutputTokens:   estimateTokens(text.String() + refusal.String() + args.String()),
			UsageEstimated: true,
		}
	}
	// emit sends an event and reports whether the callback cancelled ctx.
	emit := func(e StreamEvent) error {
		onEvent(e)
		if ctxErr := ctx.Err(); ctxErr != nil {
			return readError(ctx, "openai", ctxErr)
		}
		return nil
	}
	sse := newSSEReader(res.Body)
	for {
		payload, err := sse.next()
		if err == io.EOF {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return partial(), readError(ctx, "openai", ctxErr)
			}
			return partial(), transportError(ctx, o.provider(), fmt.Errorf("openai: stream ended before response.completed: %w", io.ErrUnexpectedEOF))
		}
		if err != nil {
			return partial(), transportError(ctx, o.provider(), readError(ctx, "openai", err))
		}
		if len(bytes.TrimSpace(payload)) == 0 {
			continue
		}
		var ev respEvent
		if err := json.Unmarshal(payload, &ev); err != nil {
			return partial(), fmt.Errorf("openai: decode stream event: %w", err)
		}
		seen = true
		i := ev.OutputIndex
		switch ev.Type {
		case "response.output_text.delta":
			text.WriteString(ev.Delta)
			if ev.Delta != "" {
				if err := emit(StreamEvent{Kind: StreamText, Text: ev.Delta}); err != nil {
					return partial(), err
				}
			}
		case "response.refusal.delta":
			refusal.WriteString(ev.Delta)
		case "response.output_item.added":
			if ev.Item.Type != "function_call" {
				continue
			}
			c := &oaiToolCall{ID: ev.Item.CallID, Type: "function", Function: oaiToolCallFunc{Name: ev.Item.Name, Arguments: ev.Item.Arguments}}
			calls[i] = c
			if c.ID != "" && c.Function.Name != "" {
				started[i] = true
				if err := emit(StreamEvent{Kind: StreamToolStart, ToolCallID: c.ID, ToolName: c.Function.Name}); err != nil {
					return partial(), err
				}
			}
		case "response.function_call_arguments.delta":
			if c := calls[i]; c != nil {
				c.Function.Arguments += ev.Delta
			}
		case "response.output_item.done":
			c := calls[i]
			if ev.Item.Type != "function_call" || c == nil {
				continue
			}
			if ev.Item.Arguments != "" {
				c.Function.Arguments = ev.Item.Arguments
			}
			if started[i] && !ready[i] {
				ready[i] = true
				if err := emit(StreamEvent{Kind: StreamToolReady, ToolCallID: c.ID, ToolName: c.Function.Name}); err != nil {
					return partial(), err
				}
			}
		case "response.failed":
			msg := "response failed"
			if ev.Response.Error != nil {
				msg = ev.Response.Error.Message
			}
			// The reply finished; sending it again on the same model is not expected to help.
			return partial(), &ProviderError{Provider: o.provider(), Status: 0, Retryable: false, Err: fmt.Errorf("openai: %s (stream)", msg)}
		case "error":
			// A bad request (e.g. a dead file link) can come as HTTP 200 plus this event.
			msg, status := ev.Message, 0
			if ev.Error != nil {
				msg = ev.Error.Message
				if ev.Error.Type == "invalid_request_error" {
					status = 400
				}
			}
			return partial(), statusError(o.provider(), status, fmt.Errorf("openai: %s (stream)", msg))
		case "response.completed", "response.incomplete":
			// A call that started but got no done event still gets its ready.
			for _, k := range sortedKeys(started) {
				if !ready[k] {
					ready[k] = true
					if err := emit(StreamEvent{Kind: StreamToolReady, ToolCallID: calls[k].ID, ToolName: calls[k].Function.Name}); err != nil {
						return partial(), err
					}
				}
			}
			if u := ev.Response.Usage; u.InputTokens == 0 && u.OutputTokens == 0 && o.log != nil {
				o.log.Warn("llm: stream reply had no usage; tokens reported as 0", "model", model)
			}
			ordered := make([]oaiToolCall, 0, len(calls))
			for _, k := range sortedKeys(calls) {
				ordered = append(ordered, *calls[k])
			}
			if err := respBadStatus(o.provider(), ev.Response); err != nil {
				return partial(), err
			}
			return respBuild(model, text.String(), refusal.String(), ordered, ev.Response)
		}
	}
}
