# Files by Link, ErrFileFetch and OpenAI Responses API — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Images and PDFs can be sent by HTTPS link on every provider that allows it; a dead link comes
back as `llm.ErrFileFetch`; a file a provider cannot take is `llm.ErrUnsupportedFile`; real OpenAI calls
use the Responses API.

**Architecture:** Shared checks (validation, link scrubbing, fetch-error mapping) live in one new file,
`llm/filelink.go`, and run in the router (`completeOn`) and the batcher (`SubmitChat`, `Results`). Each
adapter only learns to put a link on the wire and to refuse what it cannot send. OpenAI's Responses API
gets its own file, `llm/openai_responses.go`; `llm/openai.go` stays for Chat Completions (DeepSeek,
Moonshot, custom `OpenAIBaseURL`).

**Tech Stack:** Go 1.25, standard library, `github.com/anthropics/anthropic-sdk-go` v1.56.0. No new
dependencies.

**Spec:** [docs/superpowers/specs/2026-12-06-llm-file-links-design.md](../specs/2026-12-06-llm-file-links-design.md).
Read it before your task. Its decisions are final.

## Global Constraints

- Branch: `feat/llm-file-links` (spec is its first commit). One commit per task. End every commit message
  with a blank line, then `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- No new module dependencies. No new `Config` fields.
- New exported names are exactly: `Image.URL`, `Document.URL`, `ErrFileFetch`, `ErrUnsupportedFile`.
  Everything else is package-private.
- A request with only `Base64` files produces the SAME bytes on the wire as today for Anthropic, Gemini
  and Chat Completions. Existing golden/body tests for those must pass unchanged.
- A link is a secret. It never appears in an error string, a log line, or a test failure message
  (use a placeholder link like `https://files.test/signed?sig=SECRET` in tests and assert `SECRET` is
  absent from `err.Error()`).
- `ErrFileFetch`: not a `*ProviderError`, not retried by aikit, no failover.
  `ErrUnsupportedFile`: failover yes, same-model retry no.
- Write comments and docs in plain, short English (owner preference).
- Tests never sleep. Use `httptest` servers and channels, like the existing tests.
- Gate commands (repo root):
  - During a task: `go test -race ./llm/... -run '<pattern>'`
  - Before each commit: `go vet ./... && go test ./llm/...`
  - Once at the end (Task 8): `go vet ./... && go test -race ./...` and the live check.

## Risk and review per task

| Task | What | Risk | Review |
| --- | --- | --- | --- |
| 0 | Record real provider answers for dead links (controller) | normal | controller reads fixtures |
| 1 | Types, sentinels, validation, scrubbing, fetch mapping core | **high** | Opus |
| 2 | Anthropic + Gemini link support | normal | Sonnet (one review for 2+3) |
| 3 | Chat Completions: image links, refuse documents | normal | (with 2) |
| 4 | OpenAI Responses API, non-stream | normal | Sonnet (one review for 4+5) |
| 5 | OpenAI Responses API, stream | normal | (with 4) |
| 6 | OpenAI batch on `/v1/responses` | normal | Sonnet |
| 7 | Fetch-error matchers from fixtures, real-time and batch | **high** | Opus |
| 8 | README, guard comment, memory, final gates, live check | low | final whole-branch Opus review |

Tasks 2–6 can run after Task 1 in order. Task 7 needs Task 0's fixtures and Tasks 1–6.

## File map

| File | Responsibility | Tasks |
| --- | --- | --- |
| `llm/llm.go` | `Image.URL`, `Document.URL` + doc comments; `completeOn` calls `checkFiles` and `scrubLinks`/`mapFileFetch`; `shouldFailover` knows the two sentinels | 1, 7 |
| `llm/errors.go` | `ErrFileFetch`, `ErrUnsupportedFile`, `fileFetchError` type | 1 |
| `llm/filelink.go` (new) | `checkFiles`, `requestLinks`, `scrubLinks`, `scrubAnyLinks`, `unsupportedFile`, `fileFetchFailed` matcher table | 1, 7 |
| `llm/filelink_test.go` (new) | unit tests for the above | 1, 7 |
| `llm/anthropic.go` | URL sources; `userBlocks` and `anthropicParams` return an error | 2 |
| `llm/batch_anthropic.go` | `buildChat` passes the new error through | 2 |
| `llm/google.go` | `fileData` part for links | 2 |
| `llm/openai.go` | Chat Completions: link images; documents → `ErrUnsupportedFile`; `oaiMessages`/`oaiChatRequest` return an error; `complete` dispatches to the Responses path when `o.responses` | 3, 4 |
| `llm/openai_responses.go` (new) | Responses API request types, builder, decoder, stream reader | 4, 5 |
| `llm/openai_responses_test.go` (new) | Responses tests (ported OpenAI cases + new file cases) | 4, 5 |
| `llm/openai_stream_test.go`, `llm/llm_test.go`, other tests that hit real-OpenAI config | move OpenAI-provider cases to the Responses wire format, keep DeepSeek/Moonshot/custom-URL cases on Chat Completions | 4, 5 |
| `llm/batch_openai.go` | `endpointFor` per provider; `buildChat` and `parseLine` per wire format | 6 |
| `llm/batch.go` | `SubmitChat` runs `checkFiles`; `Results` runs `mapFileFetch` + `scrubAnyLinks` on item errors | 1, 7 |
| `llm/testdata/filefetch/*.json` (new) | recorded provider error bodies (links replaced) | 0 |
| `guard/guard.go` | `shortcut:` comment: URL items count 0 bytes | 8 |
| `README.md` | links, the two sentinels, OpenAI on Responses, what each provider takes | 8 |

## Shared interfaces (exact names)

Exported (`llm`):

```go
type Image struct {
    Base64    string
    URL       string
    MediaType string
}
type Document struct {
    Base64    string
    URL       string
    MediaType string
}
var ErrFileFetch       = errors.New("llm: provider could not fetch a file link")
var ErrUnsupportedFile = errors.New("llm: provider cannot take this file")
```

Package-private (`llm/filelink.go`, `llm/errors.go`):

```go
// checkFiles: exactly one of Base64/URL per Image and Document in every message.
// Error text: "llm: message M image N: set exactly one of Base64 or URL" (M, N zero-based;
// "document" for documents). Never includes the URL or base64 data. Not a ProviderError.
func checkFiles(req Request) error

// requestLinks returns every non-empty Image.URL and Document.URL in req, longest first
// (so a link that is a prefix of another is replaced after it). nil when there are none.
func requestLinks(req Request) []string

// scrubLinks hides links in err's text. Exact rules in Task 1.
func scrubLinks(err error, links []string) error

// scrubAnyLinks is the batch version: no request at hand, so it hides every
// "http://" or "https://" run up to the next space, quote, or end of text.
func scrubAnyLinks(err error) error

// unsupportedFile builds the adapter error for a file the provider cannot take.
// what is one of: "image URL", "PDF", "PDF URL", "document type <MediaType>".
// Text: "llm: <provider> cannot take this file (<what>)"; errors.Is(err, ErrUnsupportedFile).
func unsupportedFile(p Provider, what string) error

// fileFetchFailed reports whether a provider error means "could not download a file link".
// status is the HTTP status (or gRPC-mapped status for Gemini batch), text is the
// provider's error text as aikit formats it today. Rules come from Task 0 fixtures (Task 7).
func fileFetchFailed(p Provider, status int, text string) bool

// fileFetchError is what ErrFileFetch errors are. Error():
// "llm: <provider> could not fetch a file link (status <n>)". Is(ErrFileFetch) true.
// No Unwrap: the provider's error (with its text) must not be reachable.
type fileFetchError struct {
    Provider Provider
    Status   int
}
```

Adapter signatures that change (Tasks 2–4):

```go
func userBlocks(m Message) ([]anthropic.ContentBlockParamUnion, error)
func anthropicParams(model string, maxTokens int, req Request) (anthropic.MessageNewParams, error)
func oaiMessages(p Provider, req Request) ([]oaiMessage, error)
func (o *openaiProvider) oaiChatRequest(model string, maxTokens int, req Request) (oaiRequest, error)
func (o *openaiProvider) respRequest(model string, maxTokens int, req Request) (respRequest, error)   // Task 4
func respDecodeResponse(p Provider, model string, raw []byte, status int) (Response, error)           // Task 4
```

`openaiProvider` gains `responses bool`, set in `newOpenAI` with the same condition as `strictSchema`
(`baseURL == openaiBaseURL`). DeepSeek and Moonshot are built with their own base URLs, so they stay
`false`.

---

### Task 0: Record real provider answers for dead links (controller, no subagent)

**Risk:** normal. Needs `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY` in the shell. If any key is
missing, ask the owner before going on; do not guess the error shape.

**Files:**
- Create: `llm/testdata/filefetch/<provider>-<case>.json` (one raw response body each), and
  `llm/testdata/filefetch/README.md` (how they were made, date, model, status code per file).
- Probe script lives in the scratchpad, not the repo.

Cases, per provider (Anthropic `claude-haiku-5-5`, Gemini the cheapest current flash model, OpenAI the
cheapest current model with vision):
1. Image link that returns 404 (`https://httpbin.org/status/404`).
2. PDF link that returns 404 (same URL; MediaType `application/pdf`).
3. Image link to a host that does not resolve (`https://nonexistent.invalid/x.png`).
4. Control: a working public image link and a working public PDF link → must succeed (proves the wire
   shape from the spec is accepted; note any surprise for Tasks 2/4).

Steps:
- [ ] Write a small `curl` script per provider with the wire shapes from the spec's adapter table.
- [ ] Run it; save each error body verbatim, then replace the link inside it with
      `https://files.test/signed?sig=SECRET` (keep everything else byte-for-byte). Note the HTTP status.
- [ ] Write `README.md` in the folder: one line per file — provider, case, model, status, date.
- [ ] If any dead-link case answers with a 5xx or 429, stop and tell the owner: the retry transport
      would retry it before aikit can map it (spec says not retried).
- [ ] Commit: `test(llm): record provider answers for dead file links`.

---

### Task 1: Types, sentinels, validation, scrubbing, fetch-error core

**Risk:** high (secrets in errors, failover rules). Opus review.

**Files:** Modify `llm/llm.go`, `llm/errors.go`, `llm/batch.go`. Create `llm/filelink.go`,
`llm/filelink_test.go`.

**Interfaces:** Produces everything in "Shared interfaces" except the adapter signatures.
`fileFetchFailed` returns `false` for every input in this task (Task 7 fills the rules).

Exact logic (security — follow the order):

`scrubLinks(err, links)`:
1. If `err == nil` or `len(links) == 0`, return `err`.
2. `s := err.Error()`; for each link (longest first) `s = strings.ReplaceAll(s, link, "[link]")`.
3. If `s == err.Error()`, return `err` unchanged (keeps every wrapped type and `Unwrap` chain).
4. If `errors.As(err, &pe)` for `*ProviderError`: return
   `&ProviderError{Provider: pe.Provider, Status: pe.Status, Retryable: pe.Retryable, Err: errors.New(s)}`.
   (The original inner error is dropped on purpose: its text has the link.)
5. Otherwise return `&scrubbedError{msg: s, orig: err}` where `Error()` returns `msg`,
   `Is(target error) bool` returns `errors.Is(orig, target)`, and there is NO `Unwrap` (so `errors.As`
   cannot reach the original text). Sentinel matching (`ErrRefused`, `ErrSchemaViolation`, `context.*`)
   keeps working through `Is`.

`scrubAnyLinks(err)`: same steps 3–5, with step 2 replaced by a regexp
`https?://[^\s"'<>]+` → `[link]`. Compile the regexp once at package level.

`completeOn` (router, `llm/llm.go`), new order:
1. `if err := checkFiles(req); err != nil { return Response{}, err }` — before `p.complete`.
2. Call the provider as today.
3. On error: `links := requestLinks(req)`; if `len(links) > 0` then
   a. `err = mapFileFetch(err)` (see below; Task 7 makes it fire),
   b. `err = scrubLinks(err, links)`.
   Then the existing stamping and return.
   Do the same on the success path's `checkJSONReply` error (step 3b only).

`mapFileFetch(err) error` (in `filelink.go`): if `errors.As(err, &pe)` and
`fileFetchFailed(pe.Provider, pe.Status, pe.Error())` → return `&fileFetchError{pe.Provider, pe.Status}`;
else return `err`.

`shouldFailover`: add, before the keyword scan and after the `ErrRefused` check:
- `errors.Is(err, ErrFileFetch)` → `false`.
- `errors.Is(err, ErrUnsupportedFile)` → `true`.
- A `checkFiles` error → `false`. Give `checkFiles` errors a private sentinel `errBadFile` wrapped with
  `%w` and check `errors.Is(err, errBadFile)`. Its text contains no keyword today, but do not rely on that.

Retry: the transport retries only by HTTP status (408/429/5xx). The adapters return `ErrFileFetch` /
`ErrUnsupportedFile` after the transport, so nothing re-sends them. Confirm the router's failover loop
does not call `completeOn` again on the same model for these (read `router.complete`).

Batch (`llm/batch.go`):
- `SubmitChat`: run `checkFiles(it.Request)` for each item before `buildChat`; on error return
  `fmt.Errorf("llm: batch item %q: %w", it.CustomID, err)`. Nothing is uploaded.
- `SubmitChat`: if `buildChat` returns an error for an item whose request has links, pass it through
  `scrubLinks(err, requestLinks(it.Request))`.
- `Results`: for each item error, `err = scrubAnyLinks(mapFileFetch(err))` before it is put on
  `BatchResult`.

Doc comments on `Image` / `Document` (plain English): exactly one of `Base64` / `URL`; `URL` is an HTTPS
link the provider downloads, aikit never opens it; treat it as a secret; which providers take what is in
the README.

Logs: read every `log.Warn` / `log.Info` in `llm/`. None may log a request body, a message, or an unscrubbed
error from a request with links. Today the router's fallback log logs `err` from `completeOn`, which is
scrubbed after this task. Write the result of the check in the commit message body.

Test cases (`llm/filelink_test.go`, and router/batch tests where named):
- [ ] `checkFiles`: Base64 only → nil; URL only → nil; both → error; neither → error; error text names
      message and index, contains neither the URL nor the base64; `errors.Is(err, errBadFile)`.
- [ ] `requestLinks`: no links → nil; collects images and documents across messages; longest first.
- [ ] `scrubLinks`: no link in text → same error value returned (`==`); link in a `*ProviderError` →
      new `*ProviderError` with same Provider/Status/Retryable, text has `[link]`, not `SECRET`;
      link in a wrapped `ErrRefused` → `errors.Is(err, ErrRefused)` still true, `errors.As` to
      `*RefusalError` false is acceptable, text has no `SECRET`; nil → nil.
- [ ] `scrubAnyLinks`: replaces `https://files.test/signed?sig=SECRET` inside quotes and at end of text.
- [ ] `fileFetchError`: `errors.Is(e, ErrFileFetch)`; `errors.As(e, &*ProviderError)` false; text
      `llm: anthropic could not fetch a file link (status 400)`.
- [ ] `shouldFailover`: `ErrFileFetch` false; `ErrUnsupportedFile` (via `unsupportedFile`) true;
      `checkFiles` error false.
- [ ] Router (`httptest`, Anthropic or Gemini fake): request with both fields set → error, server got
      zero requests; provider 400 whose message echoes the link → returned error text has `[link]`,
      not `SECRET`; same 400 on a request without links → error text unchanged.
- [ ] Batch: `SubmitChat` with a bad item → error, nothing uploaded (fake backend saw no submit).

- [ ] Gates, commit: `feat(llm): file links in types, ErrFileFetch, ErrUnsupportedFile, link scrubbing`.

---

### Task 2: Anthropic and Gemini send links

**Risk:** normal. One Sonnet review covers Tasks 2 and 3.

**Files:** Modify `llm/anthropic.go`, `llm/batch_anthropic.go`, `llm/google.go`. Tests next to the
existing adapter tests (add to `llm/llm_test.go` or a new `llm/filelink_adapters_test.go`).

**Interfaces:**
- Consumes: `unsupportedFile` (Task 1).
- Produces: `userBlocks(m) ([]…, error)`, `anthropicParams(...) (anthropic.MessageNewParams, error)`.
  Update every caller (`complete`, stream path, `batch_anthropic.go buildChat`, tests).

Anthropic (`userBlocks`), per item in today's order (images, then documents, then text):
- Image with `URL` → image block with the SDK's URL image source (`anthropic.URLImageSourceParam`);
  with `Base64` → as today.
- Document `application/pdf` with `URL` → document block with `anthropic.URLPDFSourceParam`; with
  `Base64` → as today.
- Document of any other MediaType → `unsupportedFile(ProviderAnthropic, "document type "+mt)`.
  (Today it is dropped. This is the spec's behaviour change.)
- Check the SDK v1.56.0 for the exact constructor names before writing; do not hand-roll JSON.

Gemini (`geminiContents`):
- Image or Document with `URL` → `geminiPart{FileData: &geminiFileData{MimeType: mt, FileURI: url}}`
  (JSON `fileData{mimeType, fileUri}`). Add the type if it does not exist; check `google.go` first —
  the search/tool code may already define a file part.
- `Base64` → as today (`inlineData`).

Test cases:
- [ ] Anthropic: image URL → body has `"source":{"type":"url","url":…}` on an image block.
- [ ] Anthropic: PDF URL → document block with url source.
- [ ] Anthropic: `text/plain` document → `errors.Is(err, ErrUnsupportedFile)`, no HTTP request sent.
- [ ] Anthropic: Base64-only request body is byte-identical to before (existing tests pass unchanged).
- [ ] Anthropic batch: `buildChat` with a URL image → line has the url source; with `text/plain`
      document → error.
- [ ] Gemini: image URL and PDF URL → `fileData` with `mimeType` and `fileUri`; Base64 unchanged.
- [ ] Gemini batch: `buildChat` line carries `fileData`.

- [ ] Gates, commit: `feat(llm): Anthropic and Gemini take image and PDF links`.

---

### Task 3: Chat Completions — image links, refuse documents

**Risk:** normal (reviewed with Task 2).

**Files:** Modify `llm/openai.go`, `llm/batch_openai.go` (caller update only). Tests in
`llm/llm_test.go` or `llm/filelink_adapters_test.go`.

**Interfaces:**
- Produces: `oaiMessages(p Provider, req Request) ([]oaiMessage, error)`,
  `oaiChatRequest(...) (oaiRequest, error)`. Update callers (`complete`, `batch_openai.go buildChat`).

Rules (`oaiMessages`):
- Image with `URL` → `image_url.url` = the link itself (no data URL). `Base64` → as today.
- Any Document (inline or URL, any type) → `unsupportedFile(p, what)` with `what` = `"PDF"`,
  `"PDF URL"` or `"document type <mt>"`. Today documents are dropped silently on this path.
- A message whose only content was documents used to be emitted as an empty message; now it errors
  first, so no special case is needed.

Note: after Task 4 this code path serves only DeepSeek, Moonshot and custom `OpenAIBaseURL`. Until Task 4
lands it still serves real OpenAI too; that is fine (OpenAI PDFs error for one commit instead of being
dropped).

Test cases:
- [ ] DeepSeek config: image URL → `"image_url":{"url":"https://files.test/…"}`, no `data:` prefix.
- [ ] DeepSeek: inline PDF → `ErrUnsupportedFile`, no request sent; error text has no base64.
- [ ] Moonshot: PDF URL → `ErrUnsupportedFile`; error text has no link.
- [ ] Base64 image body unchanged (existing tests pass).
- [ ] Moonshot batch `buildChat` with a PDF → error.

- [ ] Gates, commit: `feat(llm): Chat Completions takes image links and refuses documents`.

---

### Task 4: OpenAI on the Responses API (non-stream)

**Risk:** normal. One Sonnet review covers Tasks 4 and 5.

**Files:** Create `llm/openai_responses.go`, `llm/openai_responses_test.go`. Modify `llm/openai.go`
(`responses` field, dispatch in `complete`, `enforcesJSONSchema` unchanged). Port existing OpenAI-provider
tests in `llm/llm_test.go` (and any other test that configures `OpenAIAPIKey` without a base URL and
asserts the Chat Completions body) to the Responses wire format. Tests that set `OpenAIBaseURL` to an
`httptest` server keep Chat Completions — so a test that needs the Responses path must point the provider
at its server another way: add a package-private test hook (e.g. build `openaiProvider` directly with
`responses: true` and the test server URL). Do not add a `Config` field.

**Interfaces:**
- Consumes: `oaiStrictSchema` (strict conversion), `oaiToolResultContent`, `unsupportedFile`, `statusError`,
  `transportError`, `readError`, `withDefaultDeadline`, the existing refusal and usage semantics in
  `oaiBuildResponse`.
- Produces: `respRequest` type, `(o *openaiProvider) respRequest(model, maxTokens, req) (respRequest, error)`,
  `respDecodeResponse(p, model, raw, status) (Response, error)`, `(o *openaiProvider) postResponses(ctx, body)`
  (same contract as `post`: non-2xx → `statusError`, error message from `error.message`).

Request body (`POST {baseURL}/responses`):

```json
{
  "model": "...",
  "instructions": "<system text, joined exactly as oaiMessages joins system turns today>",
  "input": [
    {"role": "user", "content": "plain text when the turn has no files"},
    {"role": "user", "content": [
      {"type": "input_text", "text": "..."},
      {"type": "input_image", "image_url": "data:image/png;base64,... | https://...", "detail": "auto"},
      {"type": "input_file", "filename": "document-0.pdf", "file_data": "data:application/pdf;base64,..."},
      {"type": "input_file", "file_url": "https://..."}
    ]},
    {"role": "assistant", "content": "assistant text"},
    {"type": "function_call", "call_id": "<ToolCall.ID>", "name": "...", "arguments": "<ToolCall.Input as string>"},
    {"type": "function_call_output", "call_id": "<ToolResult.ToolCallID>", "output": "<oaiToolResultContent(tr)>"}
  ],
  "tools": [{"type": "function", "name": "...", "description": "...", "parameters": {...}}],
  "text": {"format": {"type": "json_schema", "name": "response", "schema": {...}, "strict": true}},
  "max_output_tokens": 1024,
  "store": false
}
```

Rules:
- Part order inside a user turn: text first, then images, then documents — same order Chat Completions
  uses today for text + images.
- `filename` is `document-N.pdf`, N = index of the document within that message.
- Non-PDF document → `unsupportedFile(ProviderOpenAI, "document type <mt>")`.
- An assistant turn with `ToolCalls` emits its text message (if any) then one `function_call` item per
  call. Do not send item `id`s (with `store:false` OpenAI cannot look them up).
- Tool results: one `function_call_output` item per result, in order. `IsError` is rendered as today.
- Schema: only when `o.strictSchema` and `oaiStrictSchema` accepts it; the `name` value and fallback
  behaviour copy `oaiSchemaFormat` exactly. When not enforced, omit `text`.
- Tools: copy today's tool fields (`oaiTools`); if today sends `strict`, keep the same value.
- `max_output_tokens` for every model (no `usesMaxCompletionTokens` switch on this path).

Response body → `Response`:
- `output[]` items of `type:"message"`: concatenate `content[]` parts of `type:"output_text"` → `Text`;
  parts of `type:"refusal"` → refusal text.
- `output[]` items of `type:"function_call"` → `ToolCall{ID: call_id, Name: name, Input: arguments}`
  (arguments go straight into `Input`, as `oaiToolCalls` does).
- Ignore `type:"reasoning"` and other item types.
- `status:"completed"` → stop reason from content (tool calls → `StopToolUse`, else `StopEnd`; match what
  `oaiStopReason` returns for `"tool_calls"` / `"stop"`).
- `status:"incomplete"`, `incomplete_details.reason:"max_output_tokens"` → `StopTruncated`.
- `status:"incomplete"`, reason `"content_filter"` → same result as today's `finish_reason
  "content_filter"` (refusal with category `"content_filter"`).
- A refusal part → same `ErrRefused` / `*RefusalError` result as today's `refusal` field.
- Top-level `error` object on a 2xx → `statusError(p, 0, …)` as `oaiDecodeResponse` does.
- Usage: `input_tokens` ↔ `prompt_tokens`, `output_tokens` ↔ `completion_tokens`,
  `input_tokens_details.cached_tokens` ↔ `prompt_tokens_details.cached_tokens`; map into `Response` with
  the same arithmetic as `oaiBuildResponse` (input excludes cache). If `Response` has a reasoning-token
  field today, map `output_tokens_details.reasoning_tokens` into it; if not, do not add one.
- The simplest route: decode into the Responses types, then call `oaiBuildResponse` with the mapped values.
  Prefer that over a second copy of the stop/refusal logic.

Dispatch: in `(o *openaiProvider) complete`, `if o.responses { return o.completeResponses(ctx, model, maxTokens, req) }`
before building the Chat Completions request. Stream requests on the Responses path return a clear
`errors.New("openai: responses stream not built yet")` until Task 5 — and Task 5 removes it. (Keep the
existing OpenAI stream tests skipped with `t.Skip("Task 5")` only for this one commit.)

Test cases (`llm/openai_responses_test.go`; `httptest` server that records the body):
- [ ] Plain completion: URL path is `/responses`; body has `model`, `input`, `max_output_tokens`,
      `store:false`, no `messages`, no `max_tokens`; text and usage decoded (cached tokens split out).
- [ ] System turns → `instructions`; not in `input`.
- [ ] Image Base64 → data URL in `input_image`; image link → link itself.
- [ ] Inline PDF → `input_file` with `filename:"document-0.pdf"` and `file_data` data URL.
- [ ] PDF link → `input_file.file_url`.
- [ ] `text/plain` document → `ErrUnsupportedFile`, no request sent.
- [ ] Tool round trip: reply with a `function_call` item → `ToolCalls`; next request echoes it as
      `function_call` (no `id`) and sends `function_call_output`; `IsError` result text is marked.
- [ ] Strict schema → `text.format` json_schema strict; non-strict schema → no `text`; truncated reply
      with schema → `ErrSchemaViolation` (router path).
- [ ] `incomplete` + `max_output_tokens` → `StopTruncated`.
- [ ] Refusal part → `ErrRefused` with partial text and usage; `content_filter` → refusal category.
- [ ] Non-2xx with `{"error":{"message":…}}` → `*ProviderError` with status and message.
- [ ] Custom `OpenAIBaseURL` → still `/chat/completions` (Chat Completions body).
- [ ] All existing OpenAI-provider tests pass on the new wire format (ported, not deleted). List the
      ported tests in the commit body.

- [ ] Gates, commit: `feat(llm): OpenAI calls use the Responses API`.

---

### Task 5: OpenAI Responses API — stream

**Risk:** normal (reviewed with Task 4).

**Files:** Modify `llm/openai_responses.go`, `llm/openai_responses_test.go`, `llm/openai_stream_test.go`
(port OpenAI-provider cases; keep compatible-provider cases on Chat Completions; remove the Task 4 skips).

**Interfaces:**
- Consumes: `sse.go` reader, `StreamEvent` kinds, the partial-reply rules (`Response` with text and tokens
  so far on an early end; `estimateRequestTokens` guess when no usage arrived), `respDecodeResponse` /
  the shared mapping from Task 4.
- Produces: `(o *openaiProvider) completeResponsesStream(ctx, model, body respRequest, onEvent, inputGuess) (Response, error)`.

Request: same body plus `"stream": true`.

Events (SSE `event:` name, JSON `data:`):
| Event | Action |
| --- | --- |
| `response.output_text.delta` (`delta`) | append to text; `onEvent(StreamText)` |
| `response.refusal.delta` (`delta`) | append to refusal text (no event) |
| `response.output_item.added` with `item.type:"function_call"` | start a tool call at `output_index` (`call_id`, `name`); emit `StreamToolStart` exactly as the Chat Completions stream does |
| `response.function_call_arguments.delta` (`output_index`, `delta`) | append arguments |
| `response.output_item.done` with `item.type:"function_call"` | mark ready; emit `StreamToolReady` as Chat Completions does; take final `arguments` from `item` |
| `response.completed` / `response.incomplete` (`response`) | final: map status, usage, stop reason with the Task 4 mapping |
| `response.failed` (`response.error`) or `error` (`message`) | provider error, same shape as non-stream |
| anything else | ignore |

Match the Chat Completions stream for: tool events order, tool calls returned in `output_index` order,
early end (no `response.completed`) → partial reply + `io.ErrUnexpectedEOF` as today, missing usage →
estimate + `UsageEstimated` + the existing warn log.

Test cases:
- [ ] Text deltas arrive as `StreamText` in order; final text and usage from `response.completed`.
- [ ] Two tool calls interleaved by `output_index` → `ToolStart`/`ToolReady` events and `ToolCalls` in order.
- [ ] `response.incomplete` with `max_output_tokens` → `StopTruncated`.
- [ ] Refusal deltas → `ErrRefused` with partial text.
- [ ] `response.failed` → provider error; `error` event → provider error.
- [ ] Stream ends without `response.completed` → partial text, tokens estimated, error as today.
- [ ] Ported OpenAI stream tests pass; DeepSeek/Moonshot stream tests unchanged.

- [ ] Gates, commit: `feat(llm): OpenAI streams on the Responses API`.

---

### Task 6: OpenAI batch on `/v1/responses`

**Risk:** normal. Sonnet review.

**Files:** Modify `llm/batch_openai.go`, `llm/batch_openai_test.go`.

**Interfaces:**
- Consumes: `o.p.responses`, `o.p.respRequest`, `respDecodeResponse` (Task 4).

Rules:
- `endpointFor` becomes a method or takes the backend: chat on OpenAI (`o.p.responses`) →
  `/v1/responses`; chat on Moonshot → `/v1/chat/completions`; embed → `/v1/embeddings` (unchanged).
  It is used for the JSONL line `url` and the batch create `endpoint`.
- `buildChat`: `responses` → `json.Marshal(respRequest)`; else Chat Completions as today.
- `parseLine` chat: `responses` → `respDecodeResponse`; else `oaiDecodeResponse`.
- Error lines, expiry, cancel: unchanged.

Test cases:
- [ ] OpenAI chat batch: create request has `endpoint:"/v1/responses"`; each JSONL line has
      `url:"/v1/responses"` and a Responses body with `store:false`.
- [ ] OpenAI result line with a Responses body → text, usage, tool calls decoded.
- [ ] Moonshot chat batch: still `/v1/chat/completions` both places.
- [ ] Embed batch: unchanged.
- [ ] Existing batch tests pass (OpenAI chat cases ported to the Responses body).

- [ ] Gates, commit: `feat(llm): OpenAI batch uses /v1/responses`.

---

### Task 7: Fetch-error matchers from the recorded answers

**Risk:** high (decides what callers see; must never leak text). Opus review.

**Files:** Modify `llm/filelink.go` (`fileFetchFailed` rules), `llm/filelink_test.go`; tests that replay
fixtures through each adapter.

**Interfaces:**
- Consumes: `llm/testdata/filefetch/*.json` and its README (Task 0), `mapFileFetch`, `scrubLinks`,
  `scrubAnyLinks` (Task 1).

Rules:
- One small rule per provider in a table: `{provider, status, substring}`. Substring is matched against
  `strings.ToLower(text)`. Take the narrowest stable part of each recorded message (an error code or
  type if the provider has one, e.g. OpenAI `invalid_image_url`; else a fixed phrase). Each rule has a
  comment naming the fixture file it came from.
- No rule for DeepSeek / Moonshot (no recorded answer). Their errors stay `*ProviderError`, scrubbed.
- Gemini batch item errors carry a gRPC code mapped by `grpcStatus`; make sure the rule's status matches
  the mapped value (400 for `INVALID_ARGUMENT`).
- Real-time path stays gated on "request had links" (Task 1, `completeOn`). Batch path has no request, so
  it runs on every item error (Task 1, `Results`) — the rules must be narrow enough for that.

Test cases:
- [ ] Each fixture, served by an `httptest` server with its recorded status through the real adapter
      (Anthropic, Gemini, OpenAI Responses), on a request with a link → `errors.Is(err, ErrFileFetch)`,
      `errors.As(err, &*ProviderError)` false, text is exactly
      `llm: <provider> could not fetch a file link (status <n>)`, no `SECRET`.
- [ ] Same fixture on a request with no links → `*ProviderError`, not `ErrFileFetch`.
- [ ] Router with a fallback configured: `ErrFileFetch` on the primary → fallback NOT called, server hit once.
- [ ] A generic 400 (`"invalid model"`) on a request with links → not `ErrFileFetch`.
- [ ] Batch: each provider's batch result line carrying the fixture error → item error is `ErrFileFetch`;
      an unrelated item error whose text has a link → text has `[link]`.
- [ ] Streaming request with a link that gets the fixture as a non-2xx before the stream starts →
      `ErrFileFetch`.

- [ ] Gates, commit: `feat(llm): map provider "could not fetch the link" answers to ErrFileFetch`.

---

### Task 8: Docs, guard comment, final gates, live check

**Risk:** low. Covered by the final whole-branch review.

**Files:** Modify `README.md`, `guard/guard.go`. Update memory `next-subprojects-order.md` (and
`streaming-deferred-followups.md` with the parked items below).

Steps:
- [ ] `guard/guard.go` near `tooLarge`'s byte count:
      `// shortcut: a URL item counts 0 bytes (the provider downloads it); count it if links get size hints.`
- [ ] README `aikit/llm`: a "Files: inline or by link" section with the spec's adapter table (who takes
      what), the exactly-one rule, `ErrFileFetch` and `ErrUnsupportedFile` (failover yes/no, not
      retried), "links are secrets: never logged, scrubbed from errors"; OpenAI now uses the Responses
      API with `store:false`; custom `OpenAIBaseURL`, DeepSeek and Moonshot stay on Chat Completions.
      Update any README line that says OpenAI uses Chat Completions or that documents are dropped.
- [ ] `go vet ./... && go test -race ./...` — all green.
- [ ] Live check with real keys (scratchpad script using the public API, not committed): OpenAI plain,
      stream, tool loop (two rounds), strict schema, inline PDF, PDF link, image link; Anthropic PDF link
      and image link; Gemini PDF link and image link; one dead link per provider →
      `errors.Is(err, llm.ErrFileFetch)`; OpenAI chat batch of 2 items submitted and cancelled (results
      only if it finishes quickly). Record results in the SDD ledger.
- [ ] Memory: v0.17.0 = file links, `ErrFileFetch`, `ErrUnsupportedFile`, OpenAI on Responses API.
      Parked: OpenAI web search via Responses; reasoning items in OpenAI tool loops
      (`include: ["reasoning.encrypted_content"]`); size hint for URL items in guard.
- [ ] Commit: `docs(llm): file links, ErrFileFetch, OpenAI Responses API`.
- [ ] Final whole-branch Opus review, fix wave, then finish the branch (merge + tag `v0.17.0` only with
      the owner's go-ahead) and tell the owner: switchboard can pin v0.17.0.
