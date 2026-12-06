package llm

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

const testLink = "https://files.test/signed?sig=SECRET"

func fileReq(im Image, d Document) Request {
	return Request{Messages: []Message{{Role: "user", Content: "x"}, {Role: "user", Content: "y", Images: []Image{im}, Documents: []Document{d}}}}
}

func TestCheckFiles(t *testing.T) {
	ok := fileReq(Image{Base64: "AAAA"}, Document{URL: testLink})
	if err := checkFiles(ok); err != nil {
		t.Fatalf("valid request: %v", err)
	}
	cases := map[string]Request{
		"image both":    fileReq(Image{Base64: "AAAA", URL: testLink}, Document{URL: testLink}),
		"image neither": fileReq(Image{}, Document{URL: testLink}),
		"doc both":      fileReq(Image{URL: testLink}, Document{Base64: "AAAA", URL: testLink}),
		"doc neither":   fileReq(Image{URL: testLink}, Document{}),
	}
	for name, req := range cases {
		err := checkFiles(req)
		if err == nil {
			t.Fatalf("%s: want error", name)
		}
		if !errors.Is(err, errBadFile) {
			t.Errorf("%s: not errBadFile", name)
		}
		if strings.Contains(err.Error(), "SECRET") || strings.Contains(err.Error(), "AAAA") {
			t.Errorf("%s: error leaks data: %v", name, err)
		}
		if !strings.Contains(err.Error(), "message 1") {
			t.Errorf("%s: no message index: %v", name, err)
		}
	}
	if got := checkFiles(cases["doc neither"]).Error(); !strings.Contains(got, "document 0") {
		t.Errorf("doc error = %q", got)
	}
}

func TestRequestLinks(t *testing.T) {
	if got := requestLinks(userReq("hi")); got != nil {
		t.Errorf("no links: got %v", got)
	}
	req := Request{Messages: []Message{
		{Images: []Image{{URL: "https://a.test/x"}, {Base64: "AAAA"}}},
		{Documents: []Document{{URL: "https://a.test/x?longer=1"}}},
	}}
	got := requestLinks(req)
	if len(got) != 2 || got[0] != "https://a.test/x?longer=1" || got[1] != "https://a.test/x" {
		t.Errorf("links = %v", got)
	}
}

func TestScrubLinks(t *testing.T) {
	links := []string{testLink}
	if scrubLinks(nil, links) != nil {
		t.Error("nil")
	}
	plain := errors.New("boom")
	if scrubLinks(plain, links) != plain {
		t.Error("unchanged error must be returned as is")
	}
	pe := &ProviderError{Provider: ProviderAnthropic, Status: 400, Retryable: false, Err: errors.New("bad " + testLink + " here")}
	got := scrubLinks(pe, links)
	var gpe *ProviderError
	if !errors.As(got, &gpe) || gpe == pe || gpe.Provider != ProviderAnthropic || gpe.Status != 400 || gpe.Retryable {
		t.Fatalf("got %#v", got)
	}
	if strings.Contains(got.Error(), "SECRET") || !strings.Contains(got.Error(), "[link]") {
		t.Errorf("text = %q", got)
	}
	ref := fmt.Errorf("wrap %s: %w", testLink, &RefusalError{Provider: ProviderOpenAI, Model: "m"})
	got = scrubLinks(ref, links)
	if !errors.Is(got, ErrRefused) {
		t.Error("ErrRefused lost")
	}
	var re *RefusalError
	if errors.As(got, &re) {
		t.Error("errors.As must not reach the original")
	}
	if strings.Contains(got.Error(), "SECRET") {
		t.Errorf("text = %q", got)
	}
}

func TestScrubAnyLinks(t *testing.T) {
	if scrubAnyLinks(nil) != nil {
		t.Error("nil")
	}
	e := errors.New(`fetch "` + testLink + `" failed; also ` + testLink)
	got := scrubAnyLinks(e).Error()
	if strings.Contains(got, "SECRET") || strings.Count(got, "[link]") != 2 || !strings.Contains(got, `"[link]"`) {
		t.Errorf("text = %q", got)
	}
}

func TestFileFetchError(t *testing.T) {
	var err error = &fileFetchError{Provider: ProviderAnthropic, Status: 400}
	if !errors.Is(err, ErrFileFetch) {
		t.Error("Is(ErrFileFetch)")
	}
	var pe *ProviderError
	if errors.As(err, &pe) {
		t.Error("must not be a ProviderError")
	}
	if want := "llm: anthropic could not fetch a file link (status 400)"; err.Error() != want {
		t.Errorf("text = %q", err)
	}
}

func TestUnsupportedFile(t *testing.T) {
	err := unsupportedFile(ProviderDeepSeek, "PDF")
	if !errors.Is(err, ErrUnsupportedFile) || err.Error() != "llm: deepseek cannot take this file (PDF): llm: provider cannot take this file" {
		t.Errorf("err = %q", err)
	}
}

func TestShouldFailoverFiles(t *testing.T) {
	if shouldFailover(&fileFetchError{Provider: ProviderGoogle, Status: 503}) {
		t.Error("ErrFileFetch must not fail over")
	}
	if !shouldFailover(unsupportedFile(ProviderOpenAI, "PDF URL")) {
		t.Error("ErrUnsupportedFile must fail over")
	}
	if shouldFailover(checkFiles(fileReq(Image{}, Document{URL: testLink}))) {
		t.Error("a bad attachment must not fail over")
	}
}

func linkRouter(url string) *router {
	return &router{
		providers: map[Provider]provider{ProviderAnthropic: providerAt(ProviderAnthropic, url)},
		profiles:  map[Profile]ModelRef{ProfileChat: {ProviderAnthropic, testModel[ProviderAnthropic]}},
		maxTokens: 100,
	}
}

func TestRouterFileLinks(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(400)
		fmt.Fprintf(w, `{"type":"error","error":{"type":"invalid_request_error","message":"cannot use %s"}}`, testLink)
	}))
	t.Cleanup(srv.Close)
	r := linkRouter(srv.URL)
	ctx := context.Background()

	_, err := r.Complete(ctx, fileReq(Image{Base64: "AAAA", URL: testLink}, Document{URL: testLink}))
	if !errors.Is(err, errBadFile) || hits.Load() != 0 {
		t.Fatalf("err = %v, hits = %d", err, hits.Load())
	}

	_, err = r.Complete(ctx, Request{Messages: []Message{{Role: "user", Content: "x", Images: []Image{{URL: testLink}}}}})
	if err == nil || strings.Contains(err.Error(), "SECRET") || !strings.Contains(err.Error(), "[link]") {
		t.Fatalf("err = %v", err)
	}
	var pe *ProviderError
	if !errors.As(err, &pe) || pe.Status != 400 {
		t.Errorf("want a 400 ProviderError, got %v", err)
	}

	// Same body, no links: the text is not touched.
	_, err = r.Complete(ctx, userReq("hi"))
	if err == nil || !strings.Contains(err.Error(), "SECRET") || strings.Contains(err.Error(), "[link]") {
		t.Fatalf("err = %v", err)
	}
}

func TestBatchSubmitBadFile(t *testing.T) {
	f := &fakeBatch{}
	b := newFakeBatcher(testCfg(), ProviderAnthropic, f)
	items := chatItems(1)
	items = append(items, ChatItem{CustomID: "bad", Request: fileReq(Image{Base64: "AAAA", URL: testLink}, Document{URL: testLink})})
	_, err := b.SubmitChat(context.Background(), ChatBatch{Items: items})
	if !errors.Is(err, errBadFile) || !strings.Contains(err.Error(), `"bad"`) || strings.Contains(err.Error(), "SECRET") {
		t.Fatalf("err = %v", err)
	}
	if len(f.submits) != 0 || len(f.buildCalls) != 0 {
		t.Errorf("submits %d, builds %d: nothing may be built or sent", len(f.submits), len(f.buildCalls))
	}
}

func TestBatchResultsScrubLinks(t *testing.T) {
	f := &fakeBatch{raws: []rawBatchResult{{customID: "a", err: errors.New("bad " + testLink)}}}
	b := newFakeBatcher(testCfg(), ProviderAnthropic, f)
	id, err := b.SubmitChat(context.Background(), ChatBatch{Items: chatItems(1)})
	if err != nil {
		t.Fatal(err)
	}
	res, err := CollectResults(b.Results(context.Background(), id))
	if err != nil || len(res) != 1 || res[0].Err == nil || strings.Contains(res[0].Err.Error(), "SECRET") {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
}
