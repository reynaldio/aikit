# Provider answers for dead file links

Real response bodies, recorded 2026-12-06 with curl against the live APIs. Each file is the raw body,
byte for byte. No body echoed the link, so nothing was replaced.

Request shapes: Anthropic `/v1/messages` with a `url` image or document source; Gemini
`generateContent` with a `fileData{mimeType, fileUri}` part; OpenAI `/v1/responses` with
`input_image.image_url` or `input_file.file_url`.

Links used: 404 = `https://httpbin.org/status/404`; no host = `https://nonexistent.invalid/x.png`.

| File | Provider | Case | Model | Status |
| --- | --- | --- | --- | --- |
| anthropic-image-404.json | Anthropic | image link, 404 | claude-haiku-5-5 | 400 |
| anthropic-pdf-404.json | Anthropic | PDF link, 404 | claude-haiku-5-5 | 400 |
| anthropic-image-nohost.json | Anthropic | image link, host does not resolve | claude-haiku-5-5 | 400 |
| gemini-image-404.json | Gemini | image link, 404 | gemini-3.5-flash-lite | 404 |
| gemini-pdf-404.json | Gemini | PDF link, 404 | gemini-3.5-flash-lite | 404 |
| gemini-image-nohost.json | Gemini | image link, host does not resolve | gemini-3.5-flash-lite | 400 |
| openai-image-404.json | OpenAI | image link, 404 | gpt-5.6-luna | 400 |
| openai-pdf-404.json | OpenAI | PDF link, 404 | gpt-5.6-luna | 400 |
| openai-image-nohost.json | OpenAI | image link, host does not resolve | gpt-5.6-luna | 400 |

Controls (not saved): a working PNG link and a working PDF link returned 200 with a sensible answer on
all three providers, so the request shapes above are accepted.

Notes for the matchers:
- Gemini answers a 404 link with HTTP 404 (`NOT_FOUND`), and an unresolvable host with 400.
- OpenAI's no-host message has no status part: "Error while downloading file."
- No case answered 5xx or 429, so the retry transport never re-sends these.
