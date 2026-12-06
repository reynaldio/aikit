# llm: files by link, ErrFileFetch, and OpenAI on the Responses API

Date: 2026-12-06
Status: approved design (owner, 2026-12-06)
Asked for by: switchboard handoff "send images and PDFs by link (URL), and report could not fetch the link"
Target release: v0.17.0 (one release, everything below)

## Why

A large inline file costs callers several times its size in memory. dossio will send large
files as short-lived HTTPS links; the provider downloads the file. aikit passes the link on and
never opens it. Today the OpenAI adapter also drops documents without an error.

## Decisions (owner, 2026-12-06)

1. `Image` and `Document` get a `URL` field. Exactly one of `Base64` / `URL` is set.
2. Every provider takes images and PDFs, inline and by link, where its API allows it.
   A file the provider cannot take is an error, never silently dropped.
3. **All real OpenAI calls move to the Responses API** in this release (not only calls with a PDF).
4. "Real OpenAI" means `ProviderOpenAI` with an empty `OpenAIBaseURL`. DeepSeek, Moonshot and
   OpenAI with a custom `OpenAIBaseURL` stay on Chat Completions. This follows the existing rule:
   batch and schema enforcement already treat a custom base URL as "OpenAI-compatible".
5. New sentinel `ErrFileFetch`. It is not a `ProviderError`, not retried, and does not trigger failover.
6. A link is content, like base64: never logged, never in an error string.

## Public API changes (`llm/llm.go`, `llm/errors.go`)

```go
type Image struct {
    Base64    string // raw bytes, base64, no "data:" prefix
    URL       string // HTTPS link the provider downloads; aikit never opens it
    MediaType string // e.g. "image/jpeg"; required for both forms
}

type Document struct {
    Base64    string
    URL       string
    MediaType string // "application/pdf" is the only type every PDF-capable adapter sends
}

var ErrFileFetch = errors.New("llm: provider could not fetch a file link")
```

- Doc comments say: exactly one of `Base64` / `URL`; a URL is content (treat as a secret);
  callers using only `Base64` behave exactly as before.
- Validation before any provider call (real-time and batch submit), in shared code:
  - both `Base64` and `URL` set, or neither → error `llm: image N: set exactly one of Base64 or URL`
    (same for documents). Not retried, no failover. The error does not include the URL.
- `ErrFileFetch` error text: `llm: <provider> could not fetch a file link (status <n>)`.
  Wrapped with `%w` so `errors.Is(err, ErrFileFetch)` works. `errors.As(err, *ProviderError)`
  is false. No link, no provider text.
- `shouldFailover` returns false for `ErrFileFetch`; the retry layer does not retry it.
- A content error ("this provider cannot take this file") is a new sentinel
  `ErrUnsupportedFile` (`llm: provider cannot take this file`), wrapped with provider, model and
  the kind (`image URL`, `PDF`, `PDF URL`, `document type <MediaType>`). It does trigger failover:
  another model in the profile may take the file. Not retried on the same model.

## Adapter behaviour

| Adapter | Image, Base64 | Image, URL | PDF, Base64 | PDF, URL | Other document type |
| --- | --- | --- | --- | --- | --- |
| Anthropic | as today | image block, URL source | as today | document block, URL PDF source | `ErrUnsupportedFile` (today: dropped) |
| Gemini | as today | `fileData{mimeType, fileUri}` | as today (`inlineData`) | `fileData{mimeType, fileUri}` | as today (inline) for Base64; `fileData` for URL |
| OpenAI (Responses API) | `input_image`, data URL | `input_image`, `image_url` = link | `input_file`, `file_data` (data URL) + `filename` | `input_file`, `file_url` | `ErrUnsupportedFile` |
| Chat Completions (DeepSeek, Moonshot, custom base URL) | as today | `image_url.url` = link | `ErrUnsupportedFile` | `ErrUnsupportedFile` | `ErrUnsupportedFile` |

- Chat Completions passes image URLs through; a model without vision answers with its own error,
  as it does today for inline images.
- OpenAI `filename` for inline PDFs: `document-N.pdf` (OpenAI requires a name; the caller has none).
- Batch submits use the same builders, so the table holds for `batch_anthropic.go`,
  `batch_google.go` and `batch_openai.go`. The content error is returned from `buildChat`, before
  the batch is uploaded.

## OpenAI on the Responses API

New file `llm/openai_responses.go`. `llm/openai.go` keeps Chat Completions for the compatible
providers. `newOpenAI` picks the wire format once: Responses when `name == ProviderOpenAI` and the
base URL is the default.

Request (`POST /v1/responses`):
- System messages → `instructions` (joined as today).
- User / assistant turns → `input` message items with `input_text`, `input_image`, `input_file`
  parts (assistant text as `output_text`).
- Assistant `ToolCalls` → `function_call` items (`call_id`, `name`, `arguments`).
- `ToolResults` → `function_call_output` items (`call_id`, `output`). `IsError` is rendered into
  the output text, as today.
- Tools → flat `{type: "function", name, description, parameters, strict}`.
- JSON schema → `text.format = {type: "json_schema", name, schema, strict}`; the existing strict
  conversion (`oaiStrictSchema`) is reused; non-strict schemas fall back as today.
- `max_output_tokens` replaces `max_tokens` / `max_completion_tokens` (one name for every model).
- `store: false` on every request.

Response:
- Text = concatenated `output_text` parts of `message` output items.
- `function_call` output items → `ToolCalls`.
- `refusal` content part → `ErrRefused` / `*RefusalError` as today.
- `status: "incomplete"` with `incomplete_details.reason = "max_output_tokens"` → `StopTruncated`;
  `"content_filter"` → refusal path as today's `content_filter`.
- Usage: `input_tokens`, `output_tokens`, `input_tokens_details.cached_tokens`,
  `output_tokens_details.reasoning_tokens` map to the same `Usage` fields as today.

Stream (`stream: true`, SSE via `sse.go`):
- `response.output_text.delta` → text events.
- `response.output_item.added` (function_call) + `response.function_call_arguments.delta` /
  `.done` → tool-call events, same event shapes as today.
- `response.refusal.delta` → refusal text.
- `response.completed` / `response.incomplete` → final response and usage.
- `response.failed` / `error` → provider error (same classification as non-stream).

Batch:
- OpenAI batch lines use `url: "/v1/responses"`; result bodies are parsed as Responses objects.
- Embeddings batch is unchanged.

Not in this release (parked): OpenAI web search through Responses; passing reasoning items back in
tool loops (`include: ["reasoning.encrypted_content"]`).

## Detecting "could not fetch the link"

- Checked only when the request had at least one `URL` item. A request with no links never
  returns `ErrFileFetch`.
- Each adapter has one small matcher: (HTTP status, provider error type/code, message substring)
  → fetch failure. The rules come from real answers recorded once with a live probe against
  Anthropic, Gemini and OpenAI (dead link: 404 URL, and an unreachable host). The recorded bodies
  are kept as test fixtures with the link replaced by a placeholder.
- The same matcher runs on batch item errors when results are read (Anthropic `errored` items,
  Gemini line errors, OpenAI error lines / non-200 bodies).
- DeepSeek / Moonshot: no recorded answer; their errors stay `ProviderError` (with links scrubbed).

## Keeping links secret

- When a request carries URL items, every error returned for it passes through one scrub step
  that replaces each of the request's URLs with `[link]` (plain string replace). This covers
  provider text that echoes the link.
- `ErrFileFetch` never carries provider text at all.
- Check: no logger call in `llm` logs a request body or a message part. If one does, it is fixed.
- `guard.tooLarge`: comment that a URL item counts 0 bytes (`shortcut:` form).

## Tests (per area)

Types and validation:
- Base64 only → request identical to today (golden bodies unchanged for Anthropic, Gemini, Chat Completions).
- Both set / neither set → error before any HTTP call; error text has no URL.

Adapters (request body assertions with `httptest`):
- Anthropic: image URL source; PDF URL source; non-PDF document → `ErrUnsupportedFile`.
- Gemini: image and PDF URL → `fileData` with mime type and link.
- OpenAI Responses: image data URL, image link, inline PDF with filename, PDF link, non-PDF → error.
- Chat Completions (DeepSeek): image link passed through; any document → `ErrUnsupportedFile`.
- Batch: each backend's built line carries the same parts; unsupported file fails `buildChat`.

OpenAI Responses move (existing OpenAI tests ported to the new wire format):
- Plain completion, system → instructions, usage incl. cached and reasoning tokens.
- JSON schema strict and non-strict; `ErrSchemaViolation` on truncation.
- Tool round trip: call → result → final answer; `IsError` rendered.
- Refusal and content filter; `incomplete` → `StopTruncated`.
- Stream: text deltas, tool-call deltas, final usage, error event.
- `store: false` present on every request.
- Batch: line URL `/v1/responses`, result parsing, error lines.
- OpenAI with custom `OpenAIBaseURL` still sends Chat Completions.

Fetch errors and secrecy:
- Each recorded fixture → `errors.Is(err, ErrFileFetch)`, not a `ProviderError`, no failover, no retry.
- Same body on a request without URLs → normal `ProviderError`.
- Batch item with fixture error → item error is `ErrFileFetch`.
- An error whose provider text contains the link → returned string has `[link]`, not the URL.

## Gates

- `go vet ./... && go test ./...` (whole module).
- One live check before release with real keys: OpenAI plain, stream, tool loop, schema, inline
  PDF, PDF link, image link; Anthropic and Gemini PDF link; one dead link per provider → `ErrFileFetch`.

## Release notes for switchboard

v0.17.0 has all of it: `URL` on `Image` / `Document`, every adapter above, batch, `ErrFileFetch`,
`ErrUnsupportedFile`, OpenAI on the Responses API (OpenAI PDF links included).
