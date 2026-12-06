package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func mustOai(req Request) []oaiMessage {
	m, err := oaiMessages(ProviderOpenAI, req)
	if err != nil {
		panic(err)
	}
	return m
}

func chatProvider(url string, name Provider) *openaiProvider {
	o := newOpenAI("k", url, 0, nil).(*openaiProvider)
	o.name = name
	return o
}

func TestChatCompletionsImageLink(t *testing.T) {
	msgs, err := oaiMessages(ProviderDeepSeek, linkReq(Message{Content: "x", Images: []Image{{URL: testLink, MediaType: "image/png"}}}))
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(msgs)
	if !strings.Contains(string(raw), `"image_url":{"url":"`+testLink+`"}`) || strings.Contains(string(raw), "data:") {
		t.Errorf("body = %s", raw)
	}
}

func TestChatCompletionsRefusesDocuments(t *testing.T) {
	srv, n := attemptServer(t, func(w http.ResponseWriter, _ int) { w.WriteHeader(500) })
	cases := []struct {
		name Provider
		doc  Document
		what string
	}{
		{ProviderDeepSeek, Document{Base64: "QUJD", MediaType: "application/pdf"}, "(PDF)"},
		{ProviderMoonshot, Document{URL: testLink, MediaType: "application/pdf"}, "(PDF URL)"},
		{ProviderMoonshot, Document{Base64: "QUJD", MediaType: "text/plain"}, "(document type text/plain)"},
	}
	for _, c := range cases {
		_, err := chatProvider(srv.URL, c.name).complete(context.Background(), "m", 10, linkReq(Message{Documents: []Document{c.doc}}))
		noLeak(t, err)
		if !strings.Contains(err.Error(), c.what) {
			t.Errorf("err = %v, want %s", err, c.what)
		}
	}
	if n.Load() != 0 {
		t.Errorf("%d requests sent, want 0", n.Load())
	}
	b := &openaiBatch{name: ProviderMoonshot, p: chatProvider(srv.URL, ProviderMoonshot)}
	_, err := b.buildChat("m", 10, linkReq(Message{Documents: []Document{{URL: testLink, MediaType: "application/pdf"}}}))
	noLeak(t, err)
}
