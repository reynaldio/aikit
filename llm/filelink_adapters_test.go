package llm

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
)

func mustParams(model string, maxTokens int, req Request) anthropic.MessageNewParams {
	p, err := anthropicParams(model, maxTokens, req)
	if err != nil {
		panic(err)
	}
	return p
}

func linkReq(m Message) Request { m.Role = "user"; return Request{Messages: []Message{m}} }

func noLeak(t *testing.T, err error) {
	t.Helper()
	if !errors.Is(err, ErrUnsupportedFile) {
		t.Fatalf("err = %v, want ErrUnsupportedFile", err)
	}
	if s := err.Error(); strings.Contains(s, "SECRET") || strings.Contains(s, "QUJD") {
		t.Errorf("error leaks file data: %q", s)
	}
}

func TestAnthropicLinks(t *testing.T) {
	req := linkReq(Message{
		Content:   "look",
		Images:    []Image{{URL: testLink, MediaType: "image/png"}},
		Documents: []Document{{URL: testLink, MediaType: "application/pdf"}, {Base64: "QUJD", MediaType: "application/pdf"}},
	})
	raw, err := json.Marshal(mustParams("claude-x", 10, req))
	if err != nil {
		t.Fatal(err)
	}
	s := string(raw)
	for _, want := range []string{
		`{"source":{"url":"` + testLink + `","type":"url"},"type":"image"}`,
		`{"source":{"url":"` + testLink + `","type":"url"},"type":"document"}`,
		`"data":"QUJD"`,
	} {
		if !strings.Contains(s, want) {
			t.Errorf("body lacks %s\n%s", want, s)
		}
	}
}

func TestAnthropicRefusesOtherDocuments(t *testing.T) {
	srv, n := attemptServer(t, func(w http.ResponseWriter, _ int) { w.WriteHeader(500) })
	p := newAnthropic("k", nil, option.WithBaseURL(srv.URL))
	for _, d := range []Document{{Base64: "QUJD", MediaType: "text/plain"}, {URL: testLink, MediaType: "text/plain"}} {
		_, err := p.complete(context.Background(), "claude-x", 10, linkReq(Message{Documents: []Document{d}}))
		noLeak(t, err)
	}
	if n.Load() != 0 {
		t.Errorf("%d requests sent, want 0", n.Load())
	}
}

func TestAnthropicBatchLinks(t *testing.T) {
	be := newAnthropicBatch("k", nil).(*anthropicBatch)
	line, err := be.buildChat("claude-x", 10, linkReq(Message{Images: []Image{{URL: testLink, MediaType: "image/png"}}}))
	if err != nil || !strings.Contains(string(line), `"url":"`+testLink+`"`) {
		t.Errorf("line = %s, err = %v", line, err)
	}
	_, err = be.buildChat("claude-x", 10, linkReq(Message{Documents: []Document{{Base64: "QUJD", MediaType: "text/plain"}}}))
	noLeak(t, err)
}

func TestGeminiLinks(t *testing.T) {
	req := linkReq(Message{
		Images:    []Image{{URL: testLink, MediaType: "image/png"}, {Base64: "QUJD", MediaType: "image/png"}},
		Documents: []Document{{URL: testLink, MediaType: "application/pdf"}},
	})
	body, err := geminiBody("gemini-x", 10, req)
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(body)
	s := string(raw)
	for _, want := range []string{
		`"fileData":{"mimeType":"image/png","fileUri":"` + testLink + `"}`,
		`"fileData":{"mimeType":"application/pdf","fileUri":"` + testLink + `"}`,
		`"inline_data":{"mime_type":"image/png","data":"QUJD"}`,
	} {
		if !strings.Contains(s, want) {
			t.Errorf("body lacks %s\n%s", want, s)
		}
	}
	line, err := (&googleBatch{}).buildChat("gemini-x", 10, req)
	if err != nil || !strings.Contains(string(line), `"fileData"`) {
		t.Errorf("batch line = %s, err = %v", line, err)
	}
}
