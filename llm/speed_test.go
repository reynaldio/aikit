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

	"github.com/anthropics/anthropic-sdk-go/option"
)

// speedServer is a fake /v1/messages that records every raw body and answers each
// one with h(attempt, body).
func speedServer(t *testing.T, h func(w http.ResponseWriter, i int, body map[string]any)) (*anthropicProvider, *[]map[string]any, *[][]byte) {
	t.Helper()
	var bodies []map[string]any
	var raws [][]byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		bodies = append(bodies, body)
		raws = append(raws, raw)
		h(w, len(bodies)-1, body)
	}))
	t.Cleanup(srv.Close)
	return newAnthropic("k", nil, option.WithBaseURL(srv.URL)).(*anthropicProvider), &bodies, &raws
}

const fastPlainReply = `{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":1,"speed":"fast"}}`

func reply(w http.ResponseWriter, body map[string]any, plain, sse string) {
	if body["stream"] == true {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(sse))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(plain))
}

func rateLimited(w http.ResponseWriter) {
	w.Header().Set("retry-after-ms", "1")
	w.WriteHeader(http.StatusTooManyRequests)
	_, _ = w.Write([]byte(`{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`))
}

func TestAnthropicSpeedParams(t *testing.T) {
	p, bodies, raws := speedServer(t, func(w http.ResponseWriter, _ int, b map[string]any) {
		reply(w, b, claudePlainReply, "")
	})
	for _, sp := range []Speed{SpeedFast, SpeedStandard, ""} {
		if _, err := p.complete(context.Background(), "claude-opus-5-5", 100, Request{Messages: userMsg("hi"), Speed: sp}); err != nil {
			t.Fatal(err)
		}
	}
	if (*bodies)[0]["speed"] != "fast" {
		t.Errorf("fast body speed = %v", (*bodies)[0]["speed"])
	}
	for i := 1; i < 3; i++ {
		if _, ok := (*bodies)[i]["speed"]; ok {
			t.Errorf("body %d must have no speed key: %s", i, (*raws)[i])
		}
	}
	if string((*raws)[1]) != string((*raws)[2]) {
		t.Errorf("standard and empty bodies differ:\n%s\n%s", (*raws)[1], (*raws)[2])
	}
}

func TestAnthropicResponseSpeed(t *testing.T) {
	cases := []struct {
		name  string
		plain string
		sse   string
		want  Speed
	}{
		{"plain fast", fastPlainReply, "", SpeedFast},
		{"plain missing", claudePlainReply, "", SpeedStandard},
		{"stream start", "", msgStart(`{"input_tokens":5,"output_tokens":1,"speed":"fast"}`) + msgEnd("end_turn", `{"output_tokens":2}`), SpeedFast},
		{"stream delta", "", msgStart(`{"input_tokens":5,"output_tokens":1}`) + msgEnd("end_turn", `{"output_tokens":2,"speed":"fast"}`), SpeedFast},
		{"stream missing", "", claudeSSE("end_turn", "", "hi"), SpeedStandard},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p, _, _ := speedServer(t, func(w http.ResponseWriter, _ int, b map[string]any) { reply(w, b, c.plain, c.sse) })
			req := Request{Messages: userMsg("hi"), Speed: SpeedFast}
			if c.sse != "" {
				req.OnEvent = func(StreamEvent) {}
			}
			resp, err := p.complete(context.Background(), "claude-opus-5-5", 100, req)
			if err != nil {
				t.Fatal(err)
			}
			if resp.Speed != c.want {
				t.Errorf("Speed = %q, want %q", resp.Speed, c.want)
			}
		})
	}
}

func TestAnthropicFast429RetriesStandard(t *testing.T) {
	for _, stream := range []bool{false, true} {
		p, bodies, _ := speedServer(t, func(w http.ResponseWriter, i int, b map[string]any) {
			if i == 0 {
				rateLimited(w)
				return
			}
			reply(w, b, claudePlainReply, claudeSSE("end_turn", "", "hello"))
		})
		req := Request{Messages: userMsg("hi"), Speed: SpeedFast, NoFallback: true}
		var got []string
		if stream {
			req.OnEvent = collectText(&got)
		}
		resp, err := p.complete(context.Background(), "claude-opus-5-5", 100, req)
		if err != nil {
			t.Fatalf("stream=%v: %v", stream, err)
		}
		if len(*bodies) != 2 {
			t.Fatalf("stream=%v: calls = %d, want 2 (no transport retry of the fast 429)", stream, len(*bodies))
		}
		if (*bodies)[0]["speed"] != "fast" {
			t.Errorf("stream=%v: first body speed = %v", stream, (*bodies)[0]["speed"])
		}
		if _, ok := (*bodies)[1]["speed"]; ok {
			t.Errorf("stream=%v: retry body must have no speed", stream)
		}
		if resp.Speed != SpeedStandard {
			t.Errorf("stream=%v: Speed = %q", stream, resp.Speed)
		}
		if stream && strings.Join(got, "") != "hello" {
			t.Errorf("streamed text = %q", got)
		}
	}
}

func TestAnthropicStandard429NoSpeedRetry(t *testing.T) {
	p, bodies, _ := speedServer(t, func(w http.ResponseWriter, _ int, _ map[string]any) { rateLimited(w) })
	_, err := p.complete(context.Background(), "claude-opus-5-5", 100, Request{Messages: userMsg("hi")})
	var pe *ProviderError
	if !errors.As(err, &pe) || pe.Status != 429 {
		t.Fatalf("err = %v, want a 429", err)
	}
	// The transport's usual 429 retries (3 attempts) are unchanged.
	if len(*bodies) != 3 {
		t.Errorf("calls = %d, want 3", len(*bodies))
	}
}

func TestAnthropicFast429ThenStandard429ReturnsError(t *testing.T) {
	p, bodies, _ := speedServer(t, func(w http.ResponseWriter, _ int, _ map[string]any) { rateLimited(w) })
	_, err := p.complete(context.Background(), "claude-opus-5-5", 100, Request{Messages: userMsg("hi"), Speed: SpeedFast})
	var pe *ProviderError
	if !errors.As(err, &pe) || pe.Status != 429 {
		t.Fatalf("err = %v, want a 429", err)
	}
	if len(*bodies) != 4 { // 1 fast, then the standard call with its 3 attempts
		t.Errorf("calls = %d, want 4", len(*bodies))
	}
}

func TestAnthropicFast500NoSpeedRetry(t *testing.T) {
	p, bodies, _ := speedServer(t, func(w http.ResponseWriter, _ int, _ map[string]any) {
		w.Header().Set("retry-after-ms", "1")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"api_error","message":"boom"}}`))
	})
	if _, err := p.complete(context.Background(), "claude-opus-5-5", 100, Request{Messages: userMsg("hi"), Speed: SpeedFast}); err == nil {
		t.Fatal("want an error")
	}
	for i, b := range *bodies {
		if b["speed"] != "fast" {
			t.Errorf("call %d lost speed: the 500 path must not drop to standard", i)
		}
	}
}

func TestBatchRefusesFast(t *testing.T) {
	f := &fakeBatch{}
	b := newFakeBatcher(testCfg(), ProviderAnthropic, f)
	items := chatItems(1)
	items[0].Request.Speed = SpeedFast
	if _, err := b.SubmitChat(context.Background(), ChatBatch{Items: items}); !errors.Is(err, ErrBatchUnsupported) {
		t.Fatalf("err = %v, want ErrBatchUnsupported", err)
	}
	if len(f.submits) != 0 {
		t.Errorf("a refused batch was submitted")
	}
}

func TestAnthropicBatchParamsCarryNoSpeed(t *testing.T) {
	a := &anthropicBatch{}
	raw, err := a.buildChat("claude-opus-5-5", 100, Request{Messages: userMsg("hi"), Speed: SpeedFast})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), `"speed"`) {
		t.Errorf("batch params carry speed: %s", raw)
	}
}

func TestOpenAIIgnoresSpeed(t *testing.T) {
	var body string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		body = string(raw)
		_, _ = w.Write([]byte(oaiPlainReply))
	}))
	t.Cleanup(srv.Close)
	p := newOpenAI("k", srv.URL, 0, nil)
	resp, err := p.complete(context.Background(), "gpt-4o", 100, Request{Messages: userMsg("hi"), Speed: SpeedFast})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Speed != "" || strings.Contains(body, `"speed"`) {
		t.Errorf("Speed = %q, body = %s", resp.Speed, body)
	}
}

func TestFailoverDropsSpeed(t *testing.T) {
	p, bodies, _ := speedServer(t, func(w http.ResponseWriter, _ int, b map[string]any) {
		if b["model"] == "primary-m" {
			w.Header().Set("retry-after-ms", "1")
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"type":"error","error":{"type":"overloaded_error","message":"x"}}`))
			return
		}
		reply(w, b, claudePlainReply, "")
	})
	r := &router{
		providers: map[Provider]provider{ProviderAnthropic: p},
		profiles:  map[Profile]ModelRef{ProfileChat: {Provider: ProviderAnthropic, Model: "primary-m"}},
		fallbacks: map[Profile]ModelRef{ProfileChat: {Provider: ProviderAnthropic, Model: "fallback-m"}},
		maxTokens: 100,
	}
	if _, err := r.Complete(context.Background(), Request{Messages: userMsg("hi"), Speed: SpeedFast}); err != nil {
		t.Fatal(err)
	}
	last := (*bodies)[len(*bodies)-1]
	if last["model"] != "fallback-m" {
		t.Fatalf("last call model = %v", last["model"])
	}
	if _, ok := last["speed"]; ok {
		t.Errorf("fallback call kept speed")
	}
}
