package llm

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// respServer replies with status and body, recording each request path and body.
func respServer(t *testing.T, status int, reply string) (*openaiProvider, *[]string, *[]map[string]any) {
	t.Helper()
	var paths []string
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var b map[string]any
		_ = json.Unmarshal(raw, &b)
		paths = append(paths, r.URL.Path)
		bodies = append(bodies, b)
		w.WriteHeader(status)
		_, _ = w.Write([]byte(reply))
	}))
	t.Cleanup(srv.Close)
	return &openaiProvider{apiKey: "k", baseURL: srv.URL, http: http.DefaultClient, strictSchema: true, responses: true}, &paths, &bodies
}

const respText1 = `{"status":"completed","output":[{"type":"reasoning"},{"type":"message","content":[{"type":"output_text","text":"hi "},{"type":"output_text","text":"there"}]}],"usage":{"input_tokens":50,"output_tokens":7,"input_tokens_details":{"cached_tokens":20}}}`

func respInput(b map[string]any) []any { in, _ := b["input"].([]any); return in }

func TestResponsesPlain(t *testing.T) {
	p, paths, bodies := respServer(t, 200, respText1)
	r, err := p.complete(context.Background(), "gpt-5.6-luna", 99, Request{SystemCacheable: "be brief", Messages: userMsg("x")})
	if err != nil {
		t.Fatal(err)
	}
	b := (*bodies)[0]
	if (*paths)[0] != "/responses" || b["model"] != "gpt-5.6-luna" || b["max_output_tokens"] != float64(99) || b["store"] != false {
		t.Errorf("path %v body %v", *paths, b)
	}
	for _, k := range []string{"messages", "max_tokens", "max_completion_tokens"} {
		if _, ok := b[k]; ok {
			t.Errorf("body has %s", k)
		}
	}
	if b["instructions"] != "be brief" || len(respInput(b)) != 1 {
		t.Errorf("system must be instructions only: %v", b)
	}
	if r.Text != "hi there" || r.InputTokens != 30 || r.CachedTokens != 20 || r.OutputTokens != 7 || r.StopReason != StopEndTurn {
		t.Errorf("resp = %+v", r)
	}
}

func TestResponsesFiles(t *testing.T) {
	p, _, bodies := respServer(t, 200, respText1)
	m := Message{Role: "user", Content: "look",
		Images:    []Image{{Base64: "QUJD", MediaType: "image/png"}, {URL: testLink, MediaType: "image/png"}},
		Documents: []Document{{Base64: "UERG", MediaType: "application/pdf"}, {URL: testLink + "2", MediaType: "application/pdf"}}}
	if _, err := p.complete(context.Background(), "m", 10, Request{Messages: []Message{m}}); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(respInput((*bodies)[0])[0])
	want := `{"content":[{"text":"look","type":"input_text"},` +
		`{"detail":"auto","image_url":"data:image/png;base64,QUJD","type":"input_image"},` +
		`{"detail":"auto","image_url":"` + testLink + `","type":"input_image"},` +
		`{"file_data":"data:application/pdf;base64,UERG","filename":"document-0.pdf","type":"input_file"},` +
		`{"file_url":"` + testLink + `2","type":"input_file"}],"role":"user"}`
	if string(raw) != want {
		t.Errorf("got  %s\nwant %s", raw, want)
	}
}

func TestResponsesRefusesNonPDF(t *testing.T) {
	p, paths, _ := respServer(t, 200, respText1)
	_, err := p.complete(context.Background(), "m", 10, linkReq(Message{Documents: []Document{{Base64: "QUJD", MediaType: "text/plain"}}}))
	noLeak(t, err)
	if len(*paths) != 0 {
		t.Error("request sent")
	}
}

func TestResponsesToolRoundTrip(t *testing.T) {
	p, _, bodies := respServer(t, 200, `{"status":"completed","output":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"q\":1}"}],"usage":{}}`)
	tools := []ToolDef{{Name: "lookup", Description: "d", Schema: map[string]any{"type": "object"}}}
	r, err := p.complete(context.Background(), "m", 10, Request{Messages: userMsg("x"), Tools: tools})
	if err != nil || r.StopReason != StopToolUse || len(r.ToolCalls) != 1 || r.ToolCalls[0].ID != "call_1" || string(r.ToolCalls[0].Input) != `{"q":1}` {
		t.Fatalf("resp %+v err %v", r, err)
	}
	ts, _ := json.Marshal((*bodies)[0]["tools"])
	if string(ts) != `[{"description":"d","name":"lookup","parameters":{"type":"object"},"strict":false,"type":"function"}]` {
		t.Errorf("tools = %s", ts)
	}
	msgs := []Message{
		{Role: "user", Content: "x"},
		{Role: "assistant", ToolCalls: r.ToolCalls},
		{Role: "user", ToolResults: []ToolResult{{ToolCallID: "call_1", Content: "boom", IsError: true}}},
	}
	if _, err := p.complete(context.Background(), "m", 10, Request{Messages: msgs, Tools: tools}); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(respInput((*bodies)[1]))
	want := `[{"content":"x","role":"user"},{"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{\"q\":1}"},{"type":"function_call_output","call_id":"call_1","output":"Error: boom"}]`
	var a, b any
	_ = json.Unmarshal(raw, &a)
	_ = json.Unmarshal([]byte(want), &b)
	ra, _ := json.Marshal(a)
	rb, _ := json.Marshal(b)
	if string(ra) != string(rb) || strings.Contains(string(raw), `"id"`) {
		t.Errorf("input = %s", raw)
	}
}

func TestResponsesTruncatedSchemaAndRefusal(t *testing.T) {
	trunc := `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","content":[{"type":"output_text","text":"{\"a\":"}]}],"usage":{"input_tokens":5,"output_tokens":9}}`
	p, _, _ := respServer(t, 200, trunc)
	r, err := p.complete(context.Background(), "m", 10, Request{Messages: userMsg("x")})
	if err != nil || r.StopReason != StopTruncated {
		t.Errorf("resp %+v err %v", r, err)
	}
	rt := &router{
		providers: map[Provider]provider{ProviderOpenAI: p},
		profiles:  map[Profile]ModelRef{ProfileFast: {Provider: ProviderOpenAI, Model: "gpt-5.6-luna"}},
		maxTokens: 10,
	}
	if _, err := rt.Complete(context.Background(), Request{Task: TaskExtract, Messages: userMsg("x"), JSONSchema: docSchema()}); !errors.Is(err, ErrSchemaViolation) {
		t.Errorf("err = %v, want ErrSchemaViolation", err)
	}

	ref := `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"part"},{"type":"refusal","refusal":"no"}]}],"usage":{"input_tokens":5,"output_tokens":2}}`
	p, _, _ = respServer(t, 200, ref)
	r, err = p.complete(context.Background(), "m", 10, Request{Messages: userMsg("x")})
	var re *RefusalError
	if !errors.Is(err, ErrRefused) || !errors.As(err, &re) || re.Category != "refusal" || re.Explanation != "no" || r.Text != "part" || r.OutputTokens != 2 {
		t.Errorf("resp %+v err %v", r, err)
	}

	cf := `{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[],"usage":{}}`
	p, _, _ = respServer(t, 200, cf)
	_, err = p.complete(context.Background(), "m", 10, Request{Messages: userMsg("x")})
	if !errors.As(err, &re) || re.Category != "content_filter" {
		t.Errorf("err = %v", err)
	}
}

func TestResponsesErrors(t *testing.T) {
	p, _, _ := respServer(t, 429, `{"error":{"message":"slow down","type":"rate_limit"}}`)
	_, err := p.complete(context.Background(), "m", 10, Request{Messages: userMsg("x")})
	var pe *ProviderError
	if !errors.As(err, &pe) || pe.Status != 429 || !strings.Contains(err.Error(), "slow down") {
		t.Errorf("err = %v", err)
	}
	p, _, _ = respServer(t, 200, `{"error":{"message":"odd"}}`)
	_, err = p.complete(context.Background(), "m", 10, Request{Messages: userMsg("x")})
	if !errors.As(err, &pe) || pe.Status != 0 {
		t.Errorf("err = %v", err)
	}
}

func TestCustomBaseURLStaysOnChatCompletions(t *testing.T) {
	var path string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path = r.URL.Path
		_, _ = w.Write([]byte(openaiJSONReply))
	}))
	defer srv.Close()
	p := newOpenAI("k", srv.URL, 0, nil)
	if _, err := p.complete(context.Background(), "gpt-5.6-luna", 10, Request{Messages: userMsg("x")}); err != nil || path != "/chat/completions" {
		t.Errorf("path %q err %v", path, err)
	}
}
