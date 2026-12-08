# llm Cleanup (v0.17.3) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the small parked llm/guard items: three link-scrub gaps, four small behaviour fixes, and
the listed test gaps. Release as v0.17.3.

**Architecture:** No new files and no new exported names. Each fix goes into the shared code that already
owns the behaviour (`filelink.go` for scrubbing, `errors.go`/`openai_responses.go` for errors, etc.).

**Tech Stack:** Go 1.25, standard library. No new dependencies.

**Source:** owner request 2026-12-08 and memory note `streaming-deferred-followups.md`. Every item was
checked against `main` @ `eedcc75` on 2026-12-08 and still applies, except one: the Responses tool
round-trip test (`TestResponsesToolRoundTrip`) already compares through JSON and does not use
`reflect.DeepEqual`, so it is dropped.

## Owner decisions

- In scope: the items in Tasks 1–3 below.
- Out of scope: OpenAI web search on Responses, reasoning items in tool loops, guard size hint for links,
  batch upload from a temp file, `stream_options` switch, guard+router tracker, `X-Stainless-Retry-Count`,
  `gemini-flash-latest` thinking config.
- Responses `failed`/`cancelled` replies must not be retried on the same model. Failover is not changed
  (it stays keyword-based on the error text, like today).
- Release v0.17.3 at the end. Ask the owner before tagging.

## Global constraints

- Branch: `fix/llm-cleanup` (exists, from `main` @ `eedcc75`). One commit per task. End every commit
  message with a blank line, then `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- No new dependencies, no new exported names, no new `Config` fields.
- A link is a secret: in tests use a placeholder like `https://files.test/signed?sig=SECRET&x=1` and assert
  `SECRET` is absent from `err.Error()`.
- Comments and docs in plain, short English.
- Tests never sleep. Use `httptest` servers and the existing helpers.
- Gates (repo root):
  - During a task: `go test -race ./llm/... ./guard/... -run '<pattern>'`
  - Before each commit: `go vet ./... && go test ./...`
  - Once at the end: `go vet ./... && go test -race ./...`

## File map

| File | Change |
| --- | --- |
| `llm/filelink.go` | `scrubLinks` also hides escaped forms; `anyLinkRE` case-insensitive and catches `\/` |
| `llm/batch.go` | `Results` and `Status` scrub errors; `Results` parses the ID once; shared CustomID check |
| `llm/openai_responses.go` | failed/cancelled → not retryable (non-stream and stream) |
| `llm/openai.go` | `oaiDecodeResponse` error text uses `p`, not `"openai:"` |
| `llm/embed.go` | `chunkContext`: `d <= 0` → default |
| `llm/google.go` | stream: no empty leading text part when there is no text |
| tests | see each task |

---

### Task 1: Link scrub gaps — risk **high** (security)

**Files:** `llm/filelink.go`, `llm/batch.go` (scrub only), `llm/filelink_test.go`, `llm/batch_test.go`

**Exact logic (security, spelled out):**

1. `scrubLinks(err, links)`: for each link `l` (links are already sorted longest first; keep that), replace
   every one of these forms with `[link]`, longest form first so a shorter form never half-replaces a
   longer one:
   - `l`
   - HTML-escaped: `&` → `&amp;`
   - JSON-escaped slashes: `/` → `\/`
   - JSON-escaped ampersand: `&` → `&` (Go's encoder writes this)
   - both JSON escapes together: `/` → `\/` and `&` → `&`
   Build the forms with `strings.ReplaceAll`; drop duplicates (a link with no `&` gives the same string
   twice). Keep `rebuildScrubbed` unchanged.
2. `anyLinkRE` becomes `(?i)https?:(?:\\?/){2}[^\s"'<>]+` — case-insensitive scheme, and matches
   `https:\/\/...`. The character class already stops at quotes and spaces; keep that.
3. `batcher.Results`: every error it yields goes through `scrubAnyLinks`:
   - the iterator-level error from `be.results(...)` (today `yield(BatchResult{}, err)` at batch.go ~643),
   - the `fmt.Errorf("llm: batch failed: %w", st.Err)` path.
   `scrubAnyLinks` keeps `errors.Is` working (it already does via `scrubbedError` / rebuilt `ProviderError`).
4. `batcher.Status`: `st.Err` (when not nil) goes through `scrubAnyLinks` before return.
   The `lookup` error and `ErrBatchNotDone` are aikit's own text: leave them.

**Test cases:**
- `scrubLinks` with link `https://files.test/a/b?sig=SECRET&x=1`, error texts containing each form:
  plain, `&amp;`, `\/`, `&`, `\/`+`&` → no `SECRET` left; text outside the link unchanged.
- `scrubLinks` on a link with no `&` still works (no duplicate-form issue).
- `scrubAnyLinks`: `HTTPS://FILES.TEST/x?sig=SECRET`, `https:\/\/files.test\/x?sig=SECRET` → `[link]`.
- `scrubAnyLinks` keeps `errors.Is(err, ErrFileFetch)` and a `*ProviderError`'s Status/Retryable.
- `Results`: a backend whose results iterator yields an error containing a link → yielded error has no
  `SECRET`. Use the fake backend already in `batch_test.go`.
- `Status`/`Results`: batch failed with `st.Err` containing a link → no `SECRET`, in both.

- [ ] Write the tests, see them fail.
- [ ] Implement 1–4.
- [ ] `go test -race ./llm/... -run 'Scrub|Batch|FileFetch|Link'` passes; existing filelink tests unchanged.
- [ ] Gate, commit `fix(llm): link scrub catches escaped and upper-case links and batch-level errors`.

Review: Opus, after this task.

---

### Task 2: Small behaviour fixes + Responses stream tests — risk **normal**

**Files:** `llm/openai_responses.go`, `llm/openai.go`, `llm/embed.go`, `llm/google.go`, and tests in
`llm/openai_responses_test.go`, `llm/provider_error_test.go` or `llm/openai_stream_test.go` (where
`oaiDecodeResponse` text is asserted), `llm/embed_test.go`, `llm/google_stream_test.go`.

**Changes:**

1. **Responses failed/cancelled not retried.** `respBadStatus` and the stream `case "response.failed"`
   return `&ProviderError{Provider: p, Status: 0, Retryable: false, Err: ...}` instead of
   `statusError(p, 0, ...)`. Error text unchanged. Add a one-line comment: the reply finished; sending it
   again on the same model is not expected to help. Do not touch the stream `"error"` event case.
2. **`oaiDecodeResponse` names the real provider.** Its two error texts use `p` (`"%s: decode response: %w"`,
   `"%s: %s (status %d)"`). Callers already pass the right provider (`o.provider()`, and `o.name` in
   batch_openai.go — check `o.name` is never empty there; if it can be, pass the same fallback as
   `o.provider()`). Other `"openai:"` texts in openai.go stay (out of scope). Update any test that
   asserted the old text.
3. **Embed timeout.** `embedder.chunkContext`: `if d <= 0 { d = defaultEmbedTimeout }`. Same as
   `batcher.withDeadline`.
4. **Gemini stream, calls only.** In the stream build (google.go ~964), add the text part only when
   `text.Len() > 0`. Check `geminiBuildResponse` still gives `Text == ""` and the calls in order, and that
   the ID re-mapping below still lines up (it counts tool calls, not parts).

**Test cases:**
- Responses non-stream `{"status":"failed","error":{"message":"boom"}}` and `{"status":"cancelled"}` →
  `*ProviderError`, `Status 0`, `Retryable false`, text contains `boom` / `cancelled`; server hit once
  (no retry) — use `respServer` and count hits.
- Responses stream `response.failed` event → same `Retryable false`.
- Responses stream, ctx cancelled from `OnEvent` after the first text delta → returns `context.Canceled`
  (or the err the other stream tests expect — mirror `TestOpenAIStreamCancelledFromOnEvent`), partial
  text kept the same way the Chat Completions stream does.
- Responses stream, body cut mid-stream (server writes one delta then closes the connection, e.g. hijack
  or a handler that returns without the completed event and a broken length) → transport error,
  `*ProviderError` Status 0, Retryable true, partial text as the other providers' cut-stream tests expect.
- `oaiDecodeResponse(ProviderMoonshot, ...)` with bad JSON and with an error body → text starts
  `moonshot:`.
- `chunkContext` with timeout `-1` → deadline about `defaultEmbedTimeout` away (mirror
  `batch_test.go:558`).
- Gemini stream with only a function call → the built request/response has no empty text part; `Text`
  is `""`; tool call ID matches the one sent in the event. Check what `google_stream_test.go` noticed and
  turn that note into an assertion.

- [ ] Tests first, see the new ones fail (the ctx-cancel / transport tests may pass already: that is fine,
      they are coverage).
- [ ] Implement 1–4.
- [ ] `go test -race ./llm/... -run 'Responses|OpenAI|Embed|Gemini|Google'` passes.
- [ ] Gate, commit `fix(llm): small error and stream fixes from parked review items`.

---

### Task 3: Batch tidy-ups and test gaps — risk **normal**

**Files:** `llm/batch.go`, `llm/batch_anthropic_test.go`, `llm/batch_test.go`, `llm/batch_usage_test.go`,
`llm/filelink_test.go`, `guard/batch_test.go`.

**Code changes (refactors, no behaviour change):**

1. **Shared CustomID check.** The validCustomID + duplicate check is written twice (SubmitChat ~467,
   SubmitEmbed ~545). Move it into one private helper `checkCustomIDs(ids iter.Seq2[int, string]) error`
   or simpler `checkCustomID(i int, id string, seen map[string]bool) error` — pick the smaller one. Error
   texts stay exactly the same.
2. **Results parses the ID once.** `Results` calls `b.lookup(id)` and then `b.Status(ctx, id)`, which
   looks up again. Split `Status` into the exported method plus a private `status(ctx, be, pid)` (with
   the deadline and the Task 1 scrub inside), and have `Results` call the private one. Task 1 must be in
   first.
3. Remove `_ = seen` and the unused `seen` in `TestAnthropicBatchThroughCore`
   (batch_anthropic_test.go ~429) — if `seen` is used elsewhere in the test, only drop the dead line.

**New tests:**
- Anthropic `Status`: server answers 503 then 200 → `Status` succeeds (SDK retry), 2 hits.
- `WithBatchUsage`: inner Results yields one item then an iterator error → the item is recorded once, the
  error is passed on, nothing recorded for the error.
- `guard.WrapBatcher`:
  - item with no system message → DataRule is added (becomes the system text).
  - item with only `SystemCacheable` set → DataRule is added and `SystemCacheable` is kept (check how
    `withPolicies` places it; assert the real outcome).
  - ctx carrying a Turn (`guard.BeginTurn`) → batch submit ignores it: no turn counting / limit applied,
    audit still per item.
- `parseBatchID` with a bad `%`-escape in the model part (e.g. `openai:chat:gpt%zz:batch_1`) → error,
  not a panic; `Status` with that ID returns the error and makes no HTTP call.
- `filelink_test.go` `TestFileFetchNoFailover`: the fixture lookup loop calls `t.Fatalf` when no case
  matches the file name.

- [ ] Tests first, refactors after; all existing batch tests pass unchanged.
- [ ] `go test -race ./llm/... ./guard/... -run 'Batch|FileFetch|WrapBatcher'` passes.
- [ ] Gate, commit `test(llm,guard): batch test gaps and small batch tidy-ups`.

Review: one Sonnet review covering Tasks 2 and 3.

---

### Task 4: Final review and release

- [ ] `go vet ./... && go test -race ./...` on the branch.
- [ ] Opus whole-branch review against this plan. Fix wave if needed (controller checks small fix diffs).
- [ ] Merge to `main` (fast-forward), push.
- [ ] **Ask the owner**, then tag `v0.17.3` and push the tag.
- [ ] Update memory: remove the done items from `streaming-deferred-followups.md`; update
      `next-subprojects-order.md` with v0.17.3.

## Ledger

(filled in by the controller as tasks finish)
