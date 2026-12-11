package agent

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"unicode/utf8"
)

const (
	// grepToolName is the tool name registered by GrepTool.
	grepToolName = "grep"
	// maxGrepMatches caps the number of matches returned across all searched
	// files so untrusted input cannot produce unbounded output.
	maxGrepMatches = 100
	// maxGrepPreviewRunes caps the preview shown for a matching line. Truncation
	// is on rune boundaries so a UTF-8 sequence is never split.
	maxGrepPreviewRunes = 2000
)

// GrepTool returns the confined grep tool. It does not capture a root: each
// invocation searches through the *os.Root snapshotted into the active
// RunContext. Register it explicitly on an agent that sets Agent.Root; setting
// a root grants no tool automatically, and registering the tool grants no root.
//
// It matches the Go regular expression in "pattern" against eligible text
// files under the root-relative "path" (default "."), optionally filtered by
// the "include" glob matched against each file's base name. Output is one line
// per match in the form "<path>:<line>: <preview>", ordered deterministically
// by path then line. Results are capped at maxGrepMatches matches and each
// preview at maxGrepPreviewRunes without splitting UTF-8.
//
// Searches are native Go: they walk root.FS() and stream each logical line in
// full through the regular expression with bounded per-line memory, honoring
// context cancellation throughout. No ignore files are loaded: hidden, .env,
// and .git paths are eligible. Files must be regular UTF-8 text without binary
// control bytes; non-regular targets and symlinks that escape the root fail,
// symlinked directories (including a directly requested one) are not followed,
// and errors never leak host filesystem paths.
func GrepTool() Tool {
	return Tool{
		Name: grepToolName,
		Description: "Searches UTF-8 text files under the agent's root for a Go regular expression. " +
			"pattern is required; path (default \".\") is a root-relative file or directory; include is an optional glob matched against file base names. " +
			"Output is \"path:line: preview\", capped at 100 matches.",
		Parameters: json.RawMessage(`{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"include":{"type":"string"}},"required":["pattern"],"additionalProperties":false}`),
		rooted:     true,
		OnInvoke:   invokeGrepTool,
	}
}

type grepToolArgs struct {
	Pattern string        `json:"pattern"`
	Path    grepArgString `json:"path"`
	Include grepArgString `json:"include"`
}

// grepArgString parses an optional string argument. It records presence via Set
// and rejects an explicit null so a null field is not silently treated as
// absent.
type grepArgString struct {
	Value string
	Set   bool
}

func (s *grepArgString) UnmarshalJSON(b []byte) error {
	if bytes.Equal(bytes.TrimSpace(b), []byte("null")) {
		return errors.New("must be a string, not null")
	}
	var v string
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	s.Value = v
	s.Set = true
	return nil
}

func invokeGrepTool(ctx context.Context, rc *RunContext, arguments string) (string, error) {
	if rc == nil || rc.Root == nil {
		return "", errors.New("grep tool requires an active Root")
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("grep tool: %w", err)
	}

	var raw json.RawMessage
	if err := json.Unmarshal([]byte(arguments), &raw); err != nil {
		return "", fmt.Errorf("parse grep tool arguments: %w", err)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return "", errors.New("parse grep tool arguments: arguments must be a JSON object")
	}
	var args grepToolArgs
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&args); err != nil {
		return "", fmt.Errorf("parse grep tool arguments: %w", err)
	}
	if args.Pattern == "" {
		return "", errors.New("grep tool pattern is required")
	}

	re, err := regexp.Compile(args.Pattern)
	if err != nil {
		return "", fmt.Errorf("grep tool invalid regexp: %w", err)
	}
	incGlob := ""
	if args.Include.Set && args.Include.Value != "" {
		if _, err := path.Match(args.Include.Value, ""); err != nil {
			return "", fmt.Errorf("grep tool invalid include glob: %w", err)
		}
		incGlob = args.Include.Value
	}

	target := "."
	if args.Path.Set {
		target = args.Path.Value
		if target == "" {
			target = "."
		}
	}

	matches, err := walkGrep(ctx, rc.Root, target, re, incGlob)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return "", fmt.Errorf("grep tool: %w", err)
		}
		return "", err
	}
	out := make([]string, len(matches))
	for i, m := range matches {
		out[i] = fmt.Sprintf("%s:%d: %s", m.path, m.line, m.preview)
	}
	return strings.Join(out, "\n"), nil
}

// grepMatch is a single search result, rendered after deterministic sorting.
type grepMatch struct {
	path    string
	line    int
	preview string
}

// walkGrep searches from target. It Lstats the requested target first so a
// directly requested symlink is resolved here (never traversed by fs.WalkDir),
// then walks root.FS() for real directories and regular files. It does not
// follow symlinked directories but does follow in-root file symlinks, applies
// the include filter before opening any file or symlink, and stops early once
// maxGrepMatches have been collected.
func walkGrep(ctx context.Context, root *os.Root, target string, re *regexp.Regexp, incGlob string) ([]grepMatch, error) {
	li, err := root.Lstat(target)
	if err != nil {
		return nil, fmt.Errorf("grep %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
	}
	if li.Mode()&os.ModeSymlink != 0 {
		return grepDirectSymlink(ctx, root, target, re, incGlob)
	}

	matches := make([]grepMatch, 0, min(maxGrepMatches, 16))
	err = fs.WalkDir(root.FS(), target, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return fmt.Errorf("grep %q: %w", sanitizeReadPath(path), sanitizeReadErr(err))
		}
		if len(matches) >= maxGrepMatches {
			return fs.SkipAll
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if d.Type()&fs.ModeSymlink != 0 {
			allowed, err := includeAllowed(incGlob, path)
			if err != nil {
				return fmt.Errorf("grep %q: invalid include glob: %w", sanitizeReadPath(path), err)
			}
			if !allowed {
				return nil
			}
			return grepSymlink(ctx, root, path, re, &matches)
		}
		if d.IsDir() {
			return nil // descend into real directories
		}
		if !d.Type().IsRegular() {
			if path == target {
				return fmt.Errorf("grep %q: not a regular file", sanitizeReadPath(path))
			}
			return nil
		}
		allowed, err := includeAllowed(incGlob, path)
		if err != nil {
			return fmt.Errorf("grep %q: invalid include glob: %w", sanitizeReadPath(path), err)
		}
		if !allowed {
			return nil
		}
		return grepPathFile(ctx, root, path, re, &matches)
	})
	if err != nil {
		return nil, err
	}
	slices.SortFunc(matches, func(a, b grepMatch) int {
		if c := strings.Compare(a.path, b.path); c != 0 {
			return c
		}
		return cmp.Compare(a.line, b.line)
	})
	return matches, nil
}

// grepDirectSymlink resolves a directly requested symlink target. It is
// followed only when it resolves to a regular file; a directly requested
// symlinked directory is not traversed, and escaping or non-regular targets
// fail with a host-path-safe error.
func grepDirectSymlink(ctx context.Context, root *os.Root, target string, re *regexp.Regexp, incGlob string) (result []grepMatch, err error) {
	allowed, err := includeAllowed(incGlob, target)
	if err != nil {
		return nil, fmt.Errorf("grep %q: invalid include glob: %w", sanitizeReadPath(target), err)
	}
	if !allowed {
		return nil, nil
	}
	f, err := openReadOnlyNonBlocking(root, target)
	if err != nil {
		return nil, fmt.Errorf("grep %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
	}
	defer func() {
		if cerr := closeGrepFile(f, target); cerr != nil {
			if err != nil {
				err = errors.Join(err, cerr)
			} else {
				result, err = nil, cerr
			}
		}
	}()
	fi, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("grep %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
	}
	switch {
	case fi.IsDir():
		return nil, nil // do not traverse a directly requested symlinked directory
	case !fi.Mode().IsRegular():
		return nil, fmt.Errorf("grep %q: not a regular file", sanitizeReadPath(target))
	}
	var matches []grepMatch
	if gerr := grepFile(ctx, f, target, re, &matches); gerr != nil {
		return nil, gerr
	}
	return matches, nil
}

// grepPathFile opens and searches a regular file found during the walk.
func grepPathFile(ctx context.Context, root *os.Root, path string, re *regexp.Regexp, matches *[]grepMatch) (err error) {
	f, err := openReadOnlyNonBlocking(root, path)
	if err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeReadPath(path), sanitizeReadErr(err))
	}
	defer func() {
		if cerr := closeGrepFile(f, path); cerr != nil {
			if err != nil {
				err = errors.Join(err, cerr)
			} else {
				err = cerr
			}
		}
	}()
	return grepFile(ctx, f, path, re, matches)
}

// grepSymlink resolves a symlink found during the walk. In-root file symlinks
// are searched; symlinked directories and other non-regular targets are not
// followed. A symlink that escapes the root fails.
func grepSymlink(ctx context.Context, root *os.Root, path string, re *regexp.Regexp, matches *[]grepMatch) (err error) {
	f, err := openReadOnlyNonBlocking(root, path)
	if err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeReadPath(path), sanitizeReadErr(err))
	}
	defer func() {
		if cerr := closeGrepFile(f, path); cerr != nil {
			if err != nil {
				err = errors.Join(err, cerr)
			} else {
				err = cerr
			}
		}
	}()
	fi, err := f.Stat()
	if err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeReadPath(path), sanitizeReadErr(err))
	}
	switch {
	case fi.IsDir(), !fi.Mode().IsRegular():
		return nil // do not follow symlinked dirs or non-regular targets
	}
	return grepFile(ctx, f, path, re, matches)
}

// closeGrepFile closes f and returns a host-path-safe error if close fails.
func closeGrepFile(f *os.File, path string) error {
	if err := f.Close(); err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeReadPath(path), sanitizeReadErr(err))
	}
	return nil
}

// includeAllowed reports whether path passes the include glob, matched against
// the file's base name. An empty glob allows every path.
func includeAllowed(incGlob, p string) (bool, error) {
	if incGlob == "" {
		return true, nil
	}
	return path.Match(incGlob, filepath.Base(p))
}

// grepFile streams an open file one logical line at a time, matching each full
// line via the regular expression with bounded memory while validating UTF-8
// and binary content across the entire line and capturing a bounded preview.
func grepFile(ctx context.Context, f *os.File, p string, re *regexp.Regexp, matches *[]grepMatch) error {
	br := bufio.NewReaderSize(f, 32<<10)
	line := 0
	for {
		if len(*matches) >= maxGrepMatches {
			return nil
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if _, err := br.Peek(1); err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return fmt.Errorf("grep %q: %w", sanitizeReadPath(p), sanitizeReadErr(err))
		}
		lm := &lineMatcher{br: br, ctx: ctx, path: p}
		matched := re.MatchReader(lm)
		if err := lm.err; err != nil {
			return err
		}
		// Drain the remainder of the line so UTF-8/binary validation covers the
		// whole line even if the matcher decided early.
		for {
			if _, _, err := lm.ReadRune(); err != nil {
				if errors.Is(err, io.EOF) {
					break
				}
				return err
			}
		}
		line++
		if matched {
			*matches = append(*matches, grepMatch{path: p, line: line, preview: truncateRunes(lm.preview, maxGrepPreviewRunes)})
		}
	}
}

// lineMatcher feeds the runes of one logical line to a regexp engine, validating
// UTF-8 and binary content and capturing the first maxGrepPreviewRunes as the
// preview. It returns io.EOF at the line's end — a CRLF sequence is treated as
// a single terminator, while a standalone CR is line content — so a pattern
// never matches across line boundaries, while storing any validation error in
// err for the caller to check even though the regexp engine swallows read
// errors.
type lineMatcher struct {
	br           *bufio.Reader
	ctx          context.Context
	path         string
	preview      []byte
	previewRunes int
	err          error
	done         bool
}

func (m *lineMatcher) ReadRune() (rune, int, error) {
	if m.err != nil {
		return 0, 0, m.err
	}
	if m.done {
		return 0, 0, io.EOF
	}
	if err := m.ctx.Err(); err != nil {
		m.err = err
		return 0, 0, err
	}
	rn, size, err := m.br.ReadRune()
	if err != nil {
		if errors.Is(err, io.EOF) {
			m.done = true
			return 0, 0, io.EOF
		}
		m.err = fmt.Errorf("grep %q: %w", sanitizeReadPath(m.path), sanitizeReadErr(err))
		return 0, 0, m.err
	}
	if rn == utf8.RuneError && size == 1 {
		m.err = fmt.Errorf("grep %q: not valid UTF-8 text", sanitizeReadPath(m.path))
		return 0, 0, m.err
	}
	if isBinaryRune(rn) {
		m.err = fmt.Errorf("grep %q: binary content", sanitizeReadPath(m.path))
		return 0, 0, m.err
	}
	switch rn {
	case '\r':
		// Recognize CRLF as a single logical terminator: consume the LF and end
		// the line without exposing the CR to the matcher or the preview. A
		// standalone CR (not followed by LF) is preserved as line content.
		if next, perr := m.br.Peek(1); perr == nil && next[0] == '\n' {
			if _, _, cerr := m.br.ReadRune(); cerr != nil {
				m.err = fmt.Errorf("grep %q: %w", sanitizeReadPath(m.path), sanitizeReadErr(cerr))
				return 0, 0, m.err
			}
			m.done = true
			return 0, 0, io.EOF
		}
		// Expose a standalone CR as content.
	case '\n':
		m.done = true
		return 0, 0, io.EOF
	}
	if m.previewRunes < maxGrepPreviewRunes {
		m.preview = utf8.AppendRune(m.preview, rn)
		m.previewRunes++
	}
	return rn, size, nil
}

// truncateRunes returns the first max runes of b without splitting a UTF-8
// sequence. b must be valid UTF-8.
func truncateRunes(b []byte, max int) string {
	if max <= 0 {
		return ""
	}
	i := 0
	for n := 0; n < max && i < len(b); n++ {
		_, size := utf8.DecodeRune(b[i:])
		i += size
	}
	return string(b[:i])
}

// isBinaryRune reports whether r is a binary control rune: NUL, DEL, or a C0
// control character other than the ordinary text controls tab, LF, and CR.
func isBinaryRune(r rune) bool {
	return r == 0 || r == 0x7f || (r < 0x20 && r != '\t' && r != '\n' && r != '\r')
}
