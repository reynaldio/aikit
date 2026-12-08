package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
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

// fetchCase is one recorded answer: fixture file, provider and HTTP status.
type fetchCase struct {
	file   string
	p      Provider
	status int
	grpc   int // Gemini batch code for the same answer
}

var fetchCases = []fetchCase{
	{"anthropic-image-404.json", ProviderAnthropic, 400, 0},
	{"anthropic-pdf-404.json", ProviderAnthropic, 400, 0},
	{"anthropic-image-nohost.json", ProviderAnthropic, 400, 0},
	{"gemini-image-404.json", ProviderGoogle, 404, 5},
	{"gemini-pdf-404.json", ProviderGoogle, 404, 5},
	{"gemini-image-nohost.json", ProviderGoogle, 400, 3},
	{"openai-image-404.json", ProviderOpenAI, 400, 0},
	{"openai-pdf-404.json", ProviderOpenAI, 400, 0},
	{"openai-image-nohost.json", ProviderOpenAI, 400, 0},
}

func fetchServer(t *testing.T, c fetchCase) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	body, err := os.ReadFile("testdata/filefetch/" + c.file)
	if err != nil {
		t.Fatal(err)
	}
	var n atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		// OpenAI must be called on the Responses API, not Chat Completions.
		if c.p == ProviderOpenAI && r.URL.Path != "/responses" {
			t.Errorf("%s: OpenAI path = %q, want /responses", c.file, r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(c.status)
		_, _ = w.Write(body)
	}))
	t.Cleanup(srv.Close)
	return srv, &n
}

func fetchRouter(p Provider, url string) *router {
	pr := providerAt(p, url)
	if o, ok := pr.(*openaiProvider); ok {
		// providerAt gives a custom base URL, which turns the Responses API off.
		o.strictSchema, o.responses = true, true
	}
	return &router{
		providers: map[Provider]provider{p: pr},
		profiles:  map[Profile]ModelRef{ProfileChat: {p, testModel[p]}},
		maxTokens: 100,
	}
}

func linkOnly() Request {
	return Request{Messages: []Message{{Role: "user", Content: "x", Images: []Image{{URL: testLink, MediaType: "image/png"}}}}}
}

func TestFileFetchFixtures(t *testing.T) {
	for _, c := range fetchCases {
		t.Run(c.file, func(t *testing.T) {
			srv, _ := fetchServer(t, c)
			r := fetchRouter(c.p, srv.URL)
			ctx := context.Background()

			// With a link: ErrFileFetch, no text from the provider.
			_, err := r.Complete(ctx, linkOnly())
			want := fmt.Sprintf("llm: %s could not fetch a file link (status %d)", c.p, c.status)
			var pe *ProviderError
			if !errors.Is(err, ErrFileFetch) || errors.As(err, &pe) || err.Error() != want {
				t.Fatalf("err = %v, want %q", err, want)
			}

			// Streaming: the non-2xx comes before the stream starts.
			req := linkOnly()
			req.OnEvent = func(StreamEvent) {}
			_, err = r.Complete(ctx, req)
			if !errors.Is(err, ErrFileFetch) || strings.Contains(err.Error(), "SECRET") {
				t.Errorf("stream err = %v", err)
			}

			// No links: the rule does not run.
			_, err = r.Complete(ctx, userReq("hi"))
			if errors.Is(err, ErrFileFetch) || !errors.As(err, &pe) || pe.Status != c.status {
				t.Errorf("no-link err = %v", err)
			}
		})
	}
}

func TestFileFetchNoFailover(t *testing.T) {
	// "404" is a failover keyword, so the Gemini 404 must be checked too.
	for _, file := range []string{"gemini-image-404.json", "gemini-image-nohost.json", "openai-image-404.json"} {
		var c fetchCase
		found := false
		for _, x := range fetchCases {
			if x.file == file {
				c, found = x, true
			}
		}
		if !found {
			t.Fatalf("no fetchCases entry for %s", file)
		}
		srv, hits := fetchServer(t, c)
		fb, fbHits := attemptServer(t, func(w http.ResponseWriter, _ int) { w.WriteHeader(500) })
		r := fetchRouter(c.p, srv.URL)
		r.providers[ProviderAnthropic] = providerAt(ProviderAnthropic, fb.URL)
		r.profiles[ProfileChat] = ModelRef{c.p, testModel[c.p]}
		r.fallbacks = map[Profile]ModelRef{ProfileChat: {ProviderAnthropic, testModel[ProviderAnthropic]}}
		_, err := r.Complete(context.Background(), linkOnly())
		if !errors.Is(err, ErrFileFetch) || hits.Load() != 1 || fbHits.Load() != 0 {
			t.Errorf("%s: err = %v, primary hits %d, fallback hits %d", file, err, hits.Load(), fbHits.Load())
		}
	}
}

func TestFileFetchGenericBadRequest(t *testing.T) {
	for _, p := range errorProviders {
		srv, _ := attemptServer(t, func(w http.ResponseWriter, _ int) {
			w.WriteHeader(400)
			_, _ = io.WriteString(w, `{"type":"error","error":{"type":"invalid_request_error","message":"invalid model"}}`)
		})
		_, err := fetchRouter(p, srv.URL).Complete(context.Background(), linkOnly())
		if err == nil || errors.Is(err, ErrFileFetch) {
			t.Errorf("%s: err = %v", p, err)
		}
	}
	// No rule for DeepSeek or Moonshot.
	for _, p := range []Provider{ProviderDeepSeek, ProviderMoonshot} {
		if fileFetchFailed(p, 400, "error while downloading file. unable to download the file") {
			t.Errorf("%s must have no rule", p)
		}
	}
}

// fetchBatchErr builds the item error each batch adapter makes from the fixture.
func fetchBatchErr(t *testing.T, c fetchCase) error {
	t.Helper()
	body, err := os.ReadFile("testdata/filefetch/" + c.file)
	if err != nil {
		t.Fatal(err)
	}
	var env struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &env); err != nil {
		t.Fatal(err)
	}
	switch c.p {
	case ProviderAnthropic:
		var item anthropic.MessageBatchIndividualResponse
		line := `{"custom_id":"a","result":{"type":"errored","error":{"type":"error","error":` + string(env.Error) + `}}}`
		if err := json.Unmarshal([]byte(line), &item); err != nil {
			t.Fatal(err)
		}
		e := item.Result.Error.Error
		return statusError(ProviderAnthropic, anthropicTypeStatus(string(e.Type)), fmt.Errorf("anthropic: %s: %s", e.Type, e.Message))
	case ProviderGoogle:
		var g gbLine
		line := fmt.Sprintf(`{"key":"a","error":{"code":%d,"message":%s}}`, c.grpc, mustField(t, env.Error, "message"))
		if err := json.Unmarshal([]byte(line), &g); err != nil {
			t.Fatal(err)
		}
		return newGoogleBatch("k", nil).(*googleBatch).parseLine(batchChat, "gemini-3.1-pro", g).err
	}
	var item oaiBatchLine
	line := fmt.Sprintf(`{"custom_id":"a","response":{"status_code":%d,"body":{"error":%s}}}`, c.status, env.Error)
	if err := json.Unmarshal([]byte(line), &item); err != nil {
		t.Fatal(err)
	}
	return newOpenAIBatch(ProviderOpenAI, "k", "", nil).(*openaiBatch).parseLine(batchChat, "gpt-5.6-luna", item).err
}

func mustField(t *testing.T, raw json.RawMessage, key string) string {
	t.Helper()
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	return string(m[key])
}

func TestFileFetchBatch(t *testing.T) {
	for _, c := range fetchCases {
		t.Run(c.file, func(t *testing.T) {
			f := &fakeBatch{raws: []rawBatchResult{
				{customID: "a", err: fetchBatchErr(t, c)},
				{customID: "b", err: statusError(c.p, 400, errors.New("bad input "+testLink))},
			}}
			cfg := Config{Profiles: map[Profile]ModelRef{ProfileChat: {c.p, "m"}, ProfileFast: {c.p, "m"}}}
			b := newFakeBatcher(cfg, c.p, f)
			id, err := b.SubmitChat(context.Background(), ChatBatch{Items: chatItems(2)})
			if err != nil {
				t.Fatal(err)
			}
			res, err := CollectResults(b.Results(context.Background(), id))
			if err != nil || len(res) != 2 {
				t.Fatalf("res = %+v, err = %v", res, err)
			}
			if !errors.Is(res[0].Err, ErrFileFetch) || strings.Contains(res[0].Err.Error(), "SECRET") {
				t.Errorf("fixture item err = %v", res[0].Err)
			}
			if errors.Is(res[1].Err, ErrFileFetch) || !strings.Contains(res[1].Err.Error(), "[link]") || strings.Contains(res[1].Err.Error(), "SECRET") {
				t.Errorf("other item err = %v", res[1].Err)
			}
		})
	}
}

// OpenAI answers a dead link on a stream with HTTP 200 and an "error" event
// (seen live on 2026-12-06). It must still be ErrFileFetch.
func TestFileFetchOpenAIStreamErrorEvent(t *testing.T) {
	ev := `{"type":"error","error":{"message":"Error while downloading file. Upstream status code: 404.","type":"invalid_request_error","param":"url","code":"invalid_value"}}`
	p, _ := respStream(t, nil, ev)
	r := &router{
		providers: map[Provider]provider{ProviderOpenAI: p},
		profiles:  map[Profile]ModelRef{ProfileChat: {ProviderOpenAI, testModel[ProviderOpenAI]}},
		maxTokens: 100,
	}
	req := linkOnly()
	req.OnEvent = func(StreamEvent) {}
	_, err := r.Complete(context.Background(), req)
	want := "llm: openai could not fetch a file link (status 400)"
	if !errors.Is(err, ErrFileFetch) || err == nil || err.Error() != want {
		t.Fatalf("err = %v, want %q", err, want)
	}

	// Without a link it stays a ProviderError: status 400, not retryable, message kept.
	req = userReq("hi")
	req.OnEvent = func(StreamEvent) {}
	_, err = r.Complete(context.Background(), req)
	var pe *ProviderError
	if !errors.As(err, &pe) || pe.Status != 400 || pe.Retryable || !strings.Contains(err.Error(), "Error while downloading file") {
		t.Errorf("no-link err = %v", err)
	}
}

func TestScrubLinksEscapedForms(t *testing.T) {
	l := "https://files.test/a/b?sig=SECRET&x=1"
	forms := []string{
		l,
		strings.ReplaceAll(l, "&", "&amp;"),
		strings.ReplaceAll(l, "/", `\/`),
		strings.ReplaceAll(l, "&", `\u0026`),
		strings.ReplaceAll(strings.ReplaceAll(l, "/", `\/`), "&", `\u0026`),
	}
	for _, f := range forms {
		got := scrubLinks(errors.New("fetch "+f+" failed"), []string{l}).Error()
		if got != "fetch [link] failed" {
			t.Errorf("form not scrubbed: %q", got)
		}
	}
	// A link with no & has equal forms; it must still work.
	got := scrubLinks(errors.New("x https://f.test/a?sig=SECRET y"), []string{"https://f.test/a?sig=SECRET"}).Error()
	if got != "x [link] y" {
		t.Errorf("got %q", got)
	}
}

func TestScrubAnyLinksCaseAndEscapedSlash(t *testing.T) {
	for _, s := range []string{`HTTPS://FILES.TEST/x?sig=SECRET`, `https:\/\/files.test\/x?sig=SECRET`} {
		got := scrubAnyLinks(errors.New("bad " + s + " end")).Error()
		if got != "bad [link] end" {
			t.Errorf("got %q", got)
		}
	}
}

func TestScrubAnyLinksKeepsKind(t *testing.T) {
	err := scrubAnyLinks(fmt.Errorf("get https://files.test/x?sig=SECRET: %w", ErrFileFetch))
	if !errors.Is(err, ErrFileFetch) || strings.Contains(err.Error(), "SECRET") {
		t.Errorf("sentinel or scrub lost: %v", err)
	}
	pe := &ProviderError{Provider: ProviderOpenAI, Status: 502, Retryable: true, Err: errors.New("https://files.test/x?sig=SECRET")}
	var got *ProviderError
	err = scrubAnyLinks(pe)
	if !errors.As(err, &got) || got.Status != 502 || !got.Retryable || strings.Contains(err.Error(), "SECRET") {
		t.Errorf("provider error not kept: %v", err)
	}
}
