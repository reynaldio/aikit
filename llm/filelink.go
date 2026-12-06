package llm

import (
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// errBadFile marks an error from checkFiles. It is the caller's mistake, so
// the router never fails over on it.
var errBadFile = errors.New("llm: bad file attachment")

// ErrFileFetch reports that the provider could not download a file link
// (expired, private or blocked). It is not a *ProviderError, and aikit neither
// retries it nor fails over: another provider would fetch the same dead link.
// The provider's own error text is dropped, because it can hold the link.
var ErrFileFetch = errors.New("llm: provider could not fetch a file link")

// ErrUnsupportedFile reports that this provider cannot take this file (for
// example an image link on a provider that only takes base64). The router
// fails over to another provider; it does not retry the same model.
var ErrUnsupportedFile = errors.New("llm: provider cannot take this file")

// checkFiles needs exactly one of Base64 or URL on every image and document.
// The error text never holds the link or the data.
func checkFiles(req Request) error {
	for m, msg := range req.Messages {
		for n, im := range msg.Images {
			if (im.Base64 != "") == (im.URL != "") {
				return fmt.Errorf("llm: message %d image %d: set exactly one of Base64 or URL: %w", m, n, errBadFile)
			}
		}
		for n, d := range msg.Documents {
			if (d.Base64 != "") == (d.URL != "") {
				return fmt.Errorf("llm: message %d document %d: set exactly one of Base64 or URL: %w", m, n, errBadFile)
			}
		}
	}
	return nil
}

// requestLinks returns every file link in req, longest first, so a link that
// is the start of another one is replaced after it. nil when there are none.
func requestLinks(req Request) []string {
	var out []string
	for _, msg := range req.Messages {
		for _, im := range msg.Images {
			if im.URL != "" {
				out = append(out, im.URL)
			}
		}
		for _, d := range msg.Documents {
			if d.URL != "" {
				out = append(out, d.URL)
			}
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return len(out[i]) > len(out[j]) })
	return out
}

// scrubbedError is err's text with the links hidden. Is still reaches the
// original, so sentinels match; there is no Unwrap, so errors.As cannot reach
// the original text.
type scrubbedError struct {
	msg  string
	orig error
}

func (e *scrubbedError) Error() string        { return e.msg }
func (e *scrubbedError) Is(target error) bool { return errors.Is(e.orig, target) }

// scrubLinks hides the given links in err's text.
func scrubLinks(err error, links []string) error {
	if err == nil || len(links) == 0 {
		return err
	}
	s := err.Error()
	for _, l := range links {
		s = strings.ReplaceAll(s, l, "[link]")
	}
	return rebuildScrubbed(err, s)
}

var anyLinkRE = regexp.MustCompile(`https?://[^\s"'<>]+`)

// scrubAnyLinks hides every http(s) link in err's text. Batch results have no
// request at hand, so it cannot look for exact links.
func scrubAnyLinks(err error) error {
	if err == nil {
		return err
	}
	return rebuildScrubbed(err, anyLinkRE.ReplaceAllString(err.Error(), "[link]"))
}

// rebuildScrubbed returns err when s is unchanged, else an error with text s.
func rebuildScrubbed(err error, s string) error {
	if s == err.Error() {
		return err
	}
	var pe *ProviderError
	if errors.As(err, &pe) {
		// The inner error is dropped on purpose: its text has the link.
		return &ProviderError{Provider: pe.Provider, Status: pe.Status, Retryable: pe.Retryable, Err: errors.New(s)}
	}
	return &scrubbedError{msg: s, orig: err}
}

// unsupportedFile builds the error for a file the provider cannot take.
func unsupportedFile(p Provider, what string) error {
	return fmt.Errorf("llm: %s cannot take this file (%s): %w", p, what, ErrUnsupportedFile)
}

// fileFetchError is what an ErrFileFetch error is. It has no Unwrap: the
// provider's error text must not be reachable.
type fileFetchError struct {
	Provider Provider
	Status   int
}

func (e *fileFetchError) Error() string {
	return fmt.Sprintf("llm: %s could not fetch a file link (status %d)", e.Provider, e.Status)
}
func (e *fileFetchError) Is(target error) bool { return target == ErrFileFetch }

// fileFetchFailed reports whether a provider error means "could not download
// a file link". The rules come later; for now nothing matches.
func fileFetchFailed(p Provider, status int, text string) bool { return false }

// mapFileFetch turns a provider "could not fetch" error into a fileFetchError.
func mapFileFetch(err error) error {
	var pe *ProviderError
	if errors.As(err, &pe) && fileFetchFailed(pe.Provider, pe.Status, pe.Error()) {
		return &fileFetchError{Provider: pe.Provider, Status: pe.Status}
	}
	return err
}
