package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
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

// respStream serves events as SSE (each flushed) and returns a Responses provider.
func respStream(t *testing.T, logs io.Writer, events ...string) (*openaiProvider, *[]map[string]any) {
	t.Helper()
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var b map[string]any
		_ = json.Unmarshal(raw, &b)
		bodies = append(bodies, b)
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range events {
			_, _ = w.Write([]byte("data: " + e + "\n\n"))
			w.(http.Flusher).Flush()
		}
	}))
	t.Cleanup(srv.Close)
	p := &openaiProvider{apiKey: "k", baseURL: srv.URL, http: http.DefaultClient, strictSchema: true, responses: true}
	if logs != nil {
		p.log = slog.New(slog.NewTextHandler(logs, nil))
	}
	return p, &bodies
}

func rtext(s string) string {
	b, _ := json.Marshal(s)
	return `{"type":"response.output_text.delta","delta":` + string(b) + `}`
}

const rDone = `{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":100,"output_tokens":20,"input_tokens_details":{"cached_tokens":30}}}}`

func rToolAdded(idx int, id, name string) string {
	return fmt.Sprintf(`{"type":"response.output_item.added","output_index":%d,"item":{"type":"function_call","call_id":%q,"name":%q,"arguments":""}}`, idx, id, name)
}
func rArgs(idx int, d string) string {
	b, _ := json.Marshal(d)
	return fmt.Sprintf(`{"type":"response.function_call_arguments.delta","output_index":%d,"delta":%s}`, idx, b)
}
func rToolDone(idx int, id, name, args string) string {
	b, _ := json.Marshal(args)
	return fmt.Sprintf(`{"type":"response.output_item.done","output_index":%d,"item":{"type":"function_call","call_id":%q,"name":%q,"arguments":%s}}`, idx, id, name, b)
}

func TestResponsesStreamText(t *testing.T) {
	p, bodies := respStream(t, nil, `{"type":"response.created"}`, rtext("a"), rtext("b"), rDone)
	var got []string
	r, err := p.complete(context.Background(), "m", 10, streamReq(collectText(&got)))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, []string{"a", "b"}) || r.Text != "ab" || r.InputTokens != 70 || r.CachedTokens != 30 || r.OutputTokens != 20 || r.StopReason != StopEndTurn {
		t.Errorf("got %v resp %+v", got, r)
	}
	if (*bodies)[0]["stream"] != true || (*bodies)[0]["store"] != false {
		t.Errorf("body = %v", (*bodies)[0])
	}
}

func TestResponsesStreamToolsInterleaved(t *testing.T) {
	p, _ := respStream(t, nil,
		rToolAdded(0, "c0", "a"), rToolAdded(1, "c1", "b"),
		rArgs(0, `{"x"`), rArgs(1, `{"y":2}`), rArgs(0, `:1}`),
		rToolDone(1, "c1", "b", `{"y":2}`), rToolDone(0, "c0", "a", `{"x":1}`), rDone)
	var evs []string
	r, err := p.complete(context.Background(), "m", 10, streamReq(func(e StreamEvent) { evs = append(evs, string(e.Kind)+":"+e.ToolCallID) }))
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"tool_start:c0", "tool_start:c1", "tool_ready:c1", "tool_ready:c0"}; !reflect.DeepEqual(evs, want) {
		t.Errorf("events %v, want %v", evs, want)
	}
	if len(r.ToolCalls) != 2 || r.ToolCalls[0].ID != "c0" || string(r.ToolCalls[0].Input) != `{"x":1}` || r.ToolCalls[1].ID != "c1" || r.StopReason != StopToolUse {
		t.Errorf("resp %+v", r)
	}
}

func TestResponsesStreamIncompleteRefusalAndErrors(t *testing.T) {
	p, _ := respStream(t, nil, rtext("a"), `{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":5,"output_tokens":9}}}`)
	r, err := p.complete(context.Background(), "m", 10, streamReq(func(StreamEvent) {}))
	if err != nil || r.StopReason != StopTruncated || r.OutputTokens != 9 {
		t.Errorf("resp %+v err %v", r, err)
	}

	p, _ = respStream(t, nil, rtext("part"), `{"type":"response.refusal.delta","delta":"no"}`, rDone)
	r, err = p.complete(context.Background(), "m", 10, streamReq(func(StreamEvent) {}))
	var re *RefusalError
	if !errors.As(err, &re) || re.Explanation != "no" || r.Text != "part" || r.OutputTokens != 20 {
		t.Errorf("resp %+v err %v", r, err)
	}

	for _, ev := range []string{
		`{"type":"response.failed","response":{"status":"failed","error":{"message":"boom"}}}`,
		`{"type":"error","message":"boom"}`,
	} {
		p, _ = respStream(t, nil, rtext("a"), ev)
		r, err = p.complete(context.Background(), "m", 10, streamReq(func(StreamEvent) {}))
		var pe *ProviderError
		if !errors.As(err, &pe) || pe.Status != 0 || !strings.Contains(err.Error(), "boom") || r.Text != "a" {
			t.Errorf("resp %+v err %v", r, err)
		}
	}
}

func TestResponsesStreamEarlyEndAndNoUsage(t *testing.T) {
	p, _ := respStream(t, nil, rtext("abcd"))
	r, err := p.complete(context.Background(), "m", 10, streamReq(func(StreamEvent) {}))
	if !errors.Is(err, io.ErrUnexpectedEOF) || r.Text != "abcd" || !r.UsageEstimated || r.OutputTokens == 0 || r.InputTokens == 0 {
		t.Errorf("resp %+v err %v", r, err)
	}

	var logs bytes.Buffer
	p, _ = respStream(t, &logs, rtext("a"), `{"type":"response.completed","response":{"status":"completed"}}`)
	r, err = p.complete(context.Background(), "m", 10, streamReq(func(StreamEvent) {}))
	if err != nil || r.OutputTokens != 0 || !strings.Contains(logs.String(), "stream reply had no usage") {
		t.Errorf("resp %+v err %v log %q", r, err, logs.String())
	}
}

func TestResponsesMaxTokensFloor(t *testing.T) {
	p, _, bodies := respServer(t, 200, respText1)
	if _, err := p.complete(context.Background(), "m", 5, Request{Messages: userMsg("x")}); err != nil {
		t.Fatal(err)
	}
	if got := (*bodies)[0]["max_output_tokens"]; got != float64(16) {
		t.Errorf("max_output_tokens = %v, want 16", got)
	}
}

func TestResponsesFailedAndCancelledAreErrors(t *testing.T) {
	for _, body := range []string{
		`{"status":"failed"}`,
		`{"status":"failed","error":{"message":"boom"}}`,
		`{"status":"cancelled"}`,
		`{"status":"queued"}`,
	} {
		// complete and the batch line both go through respDecodeResponse.
		p, _, _ := respServer(t, 200, body)
		_, err := p.complete(context.Background(), "m", 10, Request{Messages: userMsg("x")})
		var pe *ProviderError
		if !errors.As(err, &pe) || pe.Status != 0 {
			t.Errorf("%s: err = %v", body, err)
		}
		if _, err := respDecodeResponse(ProviderOpenAI, "m", []byte(body), 200); err == nil {
			t.Errorf("%s: batch decode gave no error", body)
		}
	}
	p, _, _ := respServer(t, 200, `{"status":"cancelled"}`)
	_, err := p.complete(context.Background(), "m", 10, Request{Messages: userMsg("x")})
	if !strings.Contains(err.Error(), "cancelled") {
		t.Errorf("err = %v", err)
	}
}

func TestResponsesStreamBadStatusIsError(t *testing.T) {
	p, _ := respStream(t, nil, rtext("a"), `{"type":"response.completed","response":{"status":"cancelled"}}`)
	_, err := p.complete(context.Background(), "m", 10, streamReq(func(StreamEvent) {}))
	var pe *ProviderError
	if !errors.As(err, &pe) || !strings.Contains(err.Error(), "cancelled") {
		t.Errorf("err = %v", err)
	}
	p, _ = respStream(t, nil, `{"type":"response.failed","response":{"status":"failed"}}`)
	if _, err = p.complete(context.Background(), "m", 10, streamReq(func(StreamEvent) {})); !errors.As(err, &pe) {
		t.Errorf("err = %v", err)
	}
}

func TestResponsesFailedNotRetried(t *testing.T) {
	for body, want := range map[string]string{
		`{"status":"failed","error":{"message":"boom"}}`: "boom",
		`{"status":"cancelled"}`:                         "cancelled",
	} {
		p, paths, _ := respServer(t, 200, body)
		_, err := p.complete(context.Background(), "m", 10, Request{Messages: userMsg("hi")})
		var pe *ProviderError
		if !errors.As(err, &pe) || pe.Status != 0 || pe.Retryable || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: err = %v", body, err)
		}
		if len(*paths) != 1 {
			t.Errorf("%s: hits = %d, want 1", body, len(*paths))
		}
	}
}

func TestResponsesStreamFailedNotRetryable(t *testing.T) {
	p, _ := respStream(t, nil, rtext("a"), `{"type":"response.failed","response":{"error":{"message":"boom"}}}`)
	_, err := p.complete(context.Background(), "m", 10, streamReq(func(StreamEvent) {}))
	var pe *ProviderError
	if !errors.As(err, &pe) || pe.Status != 0 || pe.Retryable || !strings.Contains(err.Error(), "boom") {
		t.Errorf("err = %v", err)
	}
}

func TestResponsesStreamCancelledFromOnEvent(t *testing.T) {
	p, _ := respStream(t, nil, rtext("first"), rtext("second"), rDone)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var got []string
	record := collectText(&got)
	r, err := p.complete(ctx, "m", 10, streamReq(func(ev StreamEvent) { record(ev); cancel() }))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if len(got) != 1 || r.Text != "first" {
		t.Errorf("events = %q, text = %q", got, r.Text)
	}
}

func TestResponsesStreamBodyCut(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		ev := "data: " + rtext("good") + "\n\n"
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Content-Length", strconv.Itoa(len(ev)+4096))
		_, _ = w.Write([]byte(ev))
		w.(http.Flusher).Flush()
		if conn, _, err := w.(http.Hijacker).Hijack(); err == nil {
			_ = conn.Close()
		}
	}))
	t.Cleanup(srv.Close)
	p := &openaiProvider{apiKey: "k", baseURL: srv.URL, http: http.DefaultClient, responses: true}
	r, err := p.complete(context.Background(), "m", 10, streamReq(func(StreamEvent) {}))
	var pe *ProviderError
	if !errors.As(err, &pe) || pe.Status != 0 || !pe.Retryable {
		t.Fatalf("err = %v", err)
	}
	if r.Text != "good" {
		t.Errorf("Text = %q", r.Text)
	}
}

func TestOAIDecodeResponseNamesProvider(t *testing.T) {
	for _, raw := range []string{`{`, `{"error":{"message":"bad"}}`} {
		_, err := oaiDecodeResponse(ProviderMoonshot, "m", []byte(raw), 200)
		if err == nil || !strings.HasPrefix(err.Error(), "moonshot:") {
			t.Errorf("%s: err = %v", raw, err)
		}
	}
}
