package agent

import (
	"bufio"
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
	"regexp/syntax"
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
	// maxGrepArgsBytes bounds raw encoded arguments before JSON decoding.
	maxGrepArgsBytes = 64 << 10 // 64 KiB
	// maxGrepPatternBytes caps the raw regular expression string length.
	maxGrepPatternBytes = 4 << 10 // 4 KiB
	// path.Match reparses the include glob for each candidate file.
	maxGrepIncludeBytes = 1 << 10 // 1 KiB
	// maxGrepRegexpInsts caps the compiled regexp/syntax instruction count so
	// nested repetition patterns cannot allocate excessive memory.
	maxGrepRegexpInsts = 4096
	// maxGrepFileBytes caps the bytes streamed from a single file.
	maxGrepFileBytes = 8 << 20 // 8 MiB
	// maxGrepTotalBytes caps the aggregate bytes streamed across one search.
	maxGrepTotalBytes = 64 << 20 // 64 MiB
	// maxGrepDirEntries caps entries collected from a single directory so huge
	// directories cannot cause unbounded allocation.
	maxGrepDirEntries = 10000
	// Empty files and excluded paths consume traversal work even when no
	// file bytes are read. Limit both the total work and active recursion.
	maxGrepTotalEntries = 100000
	maxGrepDepth        = 128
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
// Searches are native Go: they walk *os.Root incrementally with bounded
// directory batches, pattern complexity limits, and per-file/total byte caps,
// honoring context cancellation throughout. No ignore files are loaded: hidden,
// .env, and .git paths are eligible. Files must be regular UTF-8 text without
// binary control bytes; non-regular targets and symlinks that escape the root
// fail, symlinked directories (including a directly requested one) are not
// followed, and errors never leak host filesystem paths.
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
	Path    toolArgString `json:"path"`
	Include toolArgString `json:"include"`
}

func invokeGrepTool(ctx context.Context, rc *RunContext, arguments string) (string, error) {
	if rc == nil || rc.Root == nil {
		return "", errors.New("grep tool requires an active Root")
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("grep tool: %w", err)
	}

	var args grepToolArgs
	if err := decodeToolArgs(grepToolName, maxGrepArgsBytes, arguments, &args); err != nil {
		return "", err
	}
	if args.Pattern == "" {
		return "", errors.New("grep tool pattern is required")
	}

	re, err := compileGrepRegexp(args.Pattern)
	if err != nil {
		return "", err
	}
	incGlob := ""
	if args.Include.Set && args.Include.Value != "" {
		if len(args.Include.Value) > maxGrepIncludeBytes {
			return "", fmt.Errorf("grep tool include exceeds %d bytes", maxGrepIncludeBytes)
		}
		if _, err := path.Match(args.Include.Value, ""); err != nil {
			return "", fmt.Errorf("grep tool invalid include glob: %w", err)
		}
		incGlob = args.Include.Value
	}

	rawTarget := cmp.Or(args.Path.Value, ".")
	target, err := normalizeGrepTarget(rawTarget)
	if err != nil {
		return "", err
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
		out[i] = fmt.Sprintf("%s:%d: %s", formatToolPath(m.path), m.line, m.preview)
	}
	return strings.Join(out, "\n"), nil
}

func compileGrepRegexp(pattern string) (*regexp.Regexp, error) {
	if len(pattern) > maxGrepPatternBytes {
		return nil, fmt.Errorf("grep tool pattern exceeds %d bytes", maxGrepPatternBytes)
	}
	reAST, err := syntax.Parse(pattern, syntax.Perl)
	if err != nil {
		return nil, fmt.Errorf("grep tool invalid regexp: %w", err)
	}
	if _, ok := estimateSyntaxCost(reAST, maxGrepRegexpInsts); !ok {
		return nil, fmt.Errorf("grep tool pattern exceeds complexity limit (%d instructions)", maxGrepRegexpInsts)
	}
	simplified := reAST.Simplify()
	prog, err := syntax.Compile(simplified)
	if err != nil {
		return nil, fmt.Errorf("grep tool invalid regexp: %w", err)
	}
	if len(prog.Inst) > maxGrepRegexpInsts {
		return nil, fmt.Errorf("grep tool pattern exceeds complexity limit (%d instructions)", maxGrepRegexpInsts)
	}
	re, err := regexp.Compile(pattern)
	if err != nil {
		return nil, fmt.Errorf("grep tool invalid regexp: %w", err)
	}
	return re, nil
}

// estimateSyntaxCost bounds the expanded AST size of re before Simplify runs
// so deeply nested bounded repetitions cannot trigger huge allocations.
func estimateSyntaxCost(re *syntax.Regexp, limit int) (int, bool) {
	if re == nil {
		return 0, true
	}
	switch re.Op {
	case syntax.OpLiteral:
		cost := max(len(re.Rune), 1)
		return cost, cost <= limit
	case syntax.OpCharClass:
		cost := max(len(re.Rune)/2, 1)
		return cost, cost <= limit
	case syntax.OpRepeat:
		if len(re.Sub) == 0 {
			return 1, 1 <= limit
		}
		sub, ok := estimateSyntaxCost(re.Sub[0], limit)
		if !ok {
			return 0, false
		}
		factor := max(re.Max, re.Min+1, 1)
		if re.Max >= 0 {
			factor = max(re.Max, 1)
		}
		if sub > limit/factor {
			return 0, false
		}
		cost := sub * factor
		return cost, cost <= limit
	default:
		cost := 1
		for _, sub := range re.Sub {
			sc, ok := estimateSyntaxCost(sub, limit-cost)
			if !ok {
				return 0, false
			}
			cost += sc
			if cost > limit {
				return 0, false
			}
		}
		return cost, true
	}
}

func normalizeGrepTarget(raw string) (string, error) {
	if strings.IndexByte(raw, 0) >= 0 {
		return "", errors.New("grep tool path contains a NUL byte")
	}
	raw = filepath.ToSlash(raw)
	if strings.HasPrefix(raw, "/") || filepath.IsAbs(raw) {
		return "", fmt.Errorf("grep %q: absolute paths are not allowed", sanitizeToolPath(raw))
	}
	// Cleaning a parent component can silently discard a symlink or a
	// nonexistent directory and search a different subtree.
	for part := range strings.SplitSeq(raw, "/") {
		if part == ".." {
			return "", fmt.Errorf("grep %q: parent path components are not allowed", sanitizeToolPath(raw))
		}
	}
	return path.Clean(raw), nil
}

// grepMatch is a single search result, rendered after deterministic sorting.
type grepMatch struct {
	path    string
	line    int
	preview string
}

// walkGrep searches from target using bounded *os.Root operations directly.
func walkGrep(ctx context.Context, root *os.Root, target string, re *regexp.Regexp, incGlob string) ([]grepMatch, error) {
	li, err := root.Lstat(target)
	if err != nil {
		return nil, fmt.Errorf("grep %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
	}
	if li.Mode()&os.ModeSymlink != 0 {
		return grepDirectSymlink(ctx, root, target, re, incGlob)
	}
	if !li.IsDir() {
		if !li.Mode().IsRegular() {
			return nil, fmt.Errorf("grep %q: not a regular file", sanitizeToolPath(target))
		}
		if !includeAllowed(incGlob, target) {
			return nil, nil
		}
		var matches []grepMatch
		var totalBytes int64
		if err := grepDirectRegularFile(ctx, root, target, li, re, &matches, &totalBytes); err != nil {
			return nil, err
		}
		return matches, nil
	}

	matches := make([]grepMatch, 0, min(maxGrepMatches, 16))
	if err := walkGrepDir(ctx, root, target, li, re, incGlob, &matches, &grepWalkBudget{}, 0); err != nil {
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

type grepWalkBudget struct {
	entries int
	bytes   int64
}

func walkGrepDir(ctx context.Context, root *os.Root, dirPath string, expected os.FileInfo, re *regexp.Regexp, incGlob string, matches *[]grepMatch, budget *grepWalkBudget, depth int) error {
	if len(*matches) >= maxGrepMatches {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if depth > maxGrepDepth {
		return fmt.Errorf("grep tool exceeds maximum search depth of %d", maxGrepDepth)
	}
	entries, err := readGrepDirEntries(ctx, root, dirPath, expected, budget)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		if len(*matches) >= maxGrepMatches {
			return nil
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		childPath := path.Join(dirPath, entry.Name())
		typ := entry.Type()
		switch {
		case typ&fs.ModeSymlink != 0:
			if !includeAllowed(incGlob, childPath) {
				continue
			}
			if err := grepSymlink(ctx, root, childPath, re, matches, &budget.bytes); err != nil {
				return err
			}
		case entry.IsDir():
			subLI, err := root.Lstat(childPath)
			if err != nil {
				return fmt.Errorf("grep %q: %w", sanitizeToolPath(childPath), sanitizeToolErr(root, childPath, err))
			}
			if subLI.Mode()&os.ModeSymlink != 0 || !subLI.IsDir() {
				continue
			}
			if err := walkGrepDir(ctx, root, childPath, subLI, re, incGlob, matches, budget, depth+1); err != nil {
				return err
			}
		case typ.IsRegular():
			if !includeAllowed(incGlob, childPath) {
				continue
			}
			if err := grepPathFile(ctx, root, childPath, re, matches, &budget.bytes); err != nil {
				return err
			}
		}
	}
	return nil
}

func readGrepDirEntries(ctx context.Context, root *os.Root, dirPath string, expected os.FileInfo, budget *grepWalkBudget) (entries []fs.DirEntry, err error) {
	f, err := openReadOnlyNonBlocking(root, dirPath)
	if err != nil {
		return nil, fmt.Errorf("grep %q: %w", sanitizeToolPath(dirPath), sanitizeToolErr(root, dirPath, err))
	}
	defer func() {
		if cerr := closeGrepFile(root, f, dirPath); cerr != nil {
			if err != nil {
				err = errors.Join(err, cerr)
				return
			}
			entries, err = nil, cerr
		}
	}()
	fi, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("grep %q: %w", sanitizeToolPath(dirPath), sanitizeToolErr(root, dirPath, err))
	}
	if !fi.IsDir() || !os.SameFile(expected, fi) {
		return nil, nil // directory changed into a symlink or non-directory; skip safely
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		batch, readErr := f.ReadDir(256)
		budget.entries += len(batch)
		if budget.entries > maxGrepTotalEntries {
			return nil, fmt.Errorf("grep tool search exceeds %d directory entries", maxGrepTotalEntries)
		}
		entries = append(entries, batch...)
		if len(entries) > maxGrepDirEntries {
			return nil, fmt.Errorf("grep %q: directory exceeds %d entries", sanitizeToolPath(dirPath), maxGrepDirEntries)
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				break
			}
			return nil, fmt.Errorf("grep %q: %w", sanitizeToolPath(dirPath), sanitizeToolErr(root, dirPath, readErr))
		}
		if len(batch) == 0 {
			break
		}
	}
	// Sort directories with a trailing "/" so "a.txt" precedes "a/z.txt",
	// matching full-path lexicographical order.
	slices.SortFunc(entries, func(a, b fs.DirEntry) int {
		return strings.Compare(grepEntrySortKey(a), grepEntrySortKey(b))
	})
	return entries, nil
}

func grepEntrySortKey(e fs.DirEntry) string {
	if e.IsDir() {
		return e.Name() + "/"
	}
	return e.Name()
}

// grepDirectSymlink resolves a directly requested symlink target. It is
// followed only when it resolves to a regular file; a directly requested
// symlinked directory is not traversed, and escaping or non-regular targets
// fail with a host-path-safe error.
func grepDirectSymlink(ctx context.Context, root *os.Root, target string, re *regexp.Regexp, incGlob string) (result []grepMatch, err error) {
	if !includeAllowed(incGlob, target) {
		return nil, nil
	}
	f, err := openReadOnlyNonBlocking(root, target)
	if err != nil {
		return nil, fmt.Errorf("grep %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
	}
	defer func() {
		if cerr := closeGrepFile(root, f, target); cerr != nil {
			if err != nil {
				err = errors.Join(err, cerr)
				return
			}
			result, err = nil, cerr
		}
	}()
	fi, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("grep %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
	}
	switch {
	case fi.IsDir():
		return nil, nil // do not traverse a directly requested symlinked directory
	case !fi.Mode().IsRegular():
		return nil, fmt.Errorf("grep %q: not a regular file", sanitizeToolPath(target))
	}
	var matches []grepMatch
	var totalBytes int64
	if gerr := grepFile(ctx, root, f, target, re, &matches, &totalBytes); gerr != nil {
		return nil, gerr
	}
	return matches, nil
}

func grepDirectRegularFile(ctx context.Context, root *os.Root, target string, expected os.FileInfo, re *regexp.Regexp, matches *[]grepMatch, totalBytes *int64) (err error) {
	f, err := openReadOnlyNonBlocking(root, target)
	if err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
	}
	defer func() {
		if cerr := closeGrepFile(root, f, target); cerr != nil {
			if err != nil {
				err = errors.Join(err, cerr)
				return
			}
			err = cerr
		}
	}()
	fi, err := f.Stat()
	if err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
	}
	if !fi.Mode().IsRegular() || !os.SameFile(expected, fi) {
		return fmt.Errorf("grep %q: not a regular file", sanitizeToolPath(target))
	}
	return grepFile(ctx, root, f, target, re, matches, totalBytes)
}

// grepPathFile opens and searches a regular file found during the walk.
func grepPathFile(ctx context.Context, root *os.Root, filePath string, re *regexp.Regexp, matches *[]grepMatch, totalBytes *int64) (err error) {
	f, err := openReadOnlyNonBlocking(root, filePath)
	if err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeToolPath(filePath), sanitizeToolErr(root, filePath, err))
	}
	defer func() {
		if cerr := closeGrepFile(root, f, filePath); cerr != nil {
			if err != nil {
				err = errors.Join(err, cerr)
				return
			}
			err = cerr
		}
	}()
	fi, err := f.Stat()
	if err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeToolPath(filePath), sanitizeToolErr(root, filePath, err))
	}
	if fi.IsDir() || !fi.Mode().IsRegular() {
		return nil // skip targets swapped to non-regular files or directories after enumeration
	}
	return grepFile(ctx, root, f, filePath, re, matches, totalBytes)
}

// grepSymlink resolves a symlink found during the walk. In-root file symlinks
// are searched; symlinked directories and other non-regular targets are not
// followed. A symlink that escapes the root fails.
func grepSymlink(ctx context.Context, root *os.Root, filePath string, re *regexp.Regexp, matches *[]grepMatch, totalBytes *int64) (err error) {
	f, err := openReadOnlyNonBlocking(root, filePath)
	if err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeToolPath(filePath), sanitizeToolErr(root, filePath, err))
	}
	defer func() {
		if cerr := closeGrepFile(root, f, filePath); cerr != nil {
			if err != nil {
				err = errors.Join(err, cerr)
				return
			}
			err = cerr
		}
	}()
	fi, err := f.Stat()
	if err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeToolPath(filePath), sanitizeToolErr(root, filePath, err))
	}
	switch {
	case fi.IsDir(), !fi.Mode().IsRegular():
		return nil // do not follow symlinked dirs or non-regular targets
	}
	return grepFile(ctx, root, f, filePath, re, matches, totalBytes)
}

// closeGrepFile closes f and returns a host-path-safe error if close fails.
func closeGrepFile(root *os.Root, f *os.File, filePath string) error {
	if err := f.Close(); err != nil {
		return fmt.Errorf("grep %q: %w", sanitizeToolPath(filePath), sanitizeToolErr(root, filePath, err))
	}
	return nil
}

// includeAllowed reports whether p passes the pre-validated include glob,
// matched against the file's base name. An empty glob allows every path.
func includeAllowed(incGlob, p string) bool {
	if incGlob == "" {
		return true
	}
	matched, err := path.Match(incGlob, path.Base(p))
	return err == nil && matched
}

// grepFile streams an open file one logical line at a time, matching each full
// line via the regular expression with bounded memory while validating UTF-8
// and binary content across the entire line and capturing a bounded preview.
func grepFile(ctx context.Context, root *os.Root, f *os.File, p string, re *regexp.Regexp, matches *[]grepMatch, totalBytes *int64) error {
	br := bufio.NewReaderSize(f, 32<<10)
	line := 0
	var fileBytes int64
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
			return fmt.Errorf("grep %q: %w", sanitizeToolPath(p), sanitizeToolErr(root, p, err))
		}
		lm := &lineMatcher{
			br:         br,
			ctx:        ctx,
			root:       root,
			path:       p,
			fileBytes:  &fileBytes,
			totalBytes: totalBytes,
		}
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
// UTF-8 and binary content, enforcing per-file and total-walk byte budgets, and
// capturing the first maxGrepPreviewRunes as the preview. It returns io.EOF at
// the line's end — a CRLF sequence is treated as a single terminator, while a
// standalone CR is line content — so a pattern never matches across line
// boundaries, while storing any validation error in err for the caller to check
// even though the regexp engine swallows read errors.
type lineMatcher struct {
	br           *bufio.Reader
	ctx          context.Context
	root         *os.Root
	path         string
	fileBytes    *int64
	totalBytes   *int64
	preview      []byte
	previewRunes int
	err          error
	done         bool
}

func (m *lineMatcher) chargeBytes(n int64) error {
	*m.fileBytes += n
	if *m.fileBytes > maxGrepFileBytes {
		m.err = fmt.Errorf("grep %q: file exceeds %d bytes", sanitizeToolPath(m.path), maxGrepFileBytes)
		return m.err
	}
	*m.totalBytes += n
	if *m.totalBytes > maxGrepTotalBytes {
		m.err = fmt.Errorf("grep %q: total search exceeds %d bytes", sanitizeToolPath(m.path), maxGrepTotalBytes)
		return m.err
	}
	return nil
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
		m.err = fmt.Errorf("grep %q: %w", sanitizeToolPath(m.path), sanitizeToolErr(m.root, m.path, err))
		return 0, 0, m.err
	}
	if err := m.chargeBytes(int64(size)); err != nil {
		return 0, 0, err
	}
	if rn == utf8.RuneError && size == 1 {
		m.err = fmt.Errorf("grep %q: not valid UTF-8 text", sanitizeToolPath(m.path))
		return 0, 0, m.err
	}
	if isBinaryRune(rn) {
		m.err = fmt.Errorf("grep %q: binary content", sanitizeToolPath(m.path))
		return 0, 0, m.err
	}
	switch rn {
	case '\r':
		// Recognize CRLF as a single logical terminator: consume the LF and end
		// the line without exposing the CR to the matcher or the preview. A
		// standalone CR (not followed by LF) is preserved as line content.
		next, perr := m.br.Peek(1)
		switch {
		case perr == nil && next[0] == '\n':
			if _, cerr := m.br.ReadByte(); cerr != nil {
				m.err = fmt.Errorf("grep %q: %w", sanitizeToolPath(m.path), sanitizeToolErr(m.root, m.path, cerr))
				return 0, 0, m.err
			}
			if err := m.chargeBytes(1); err != nil {
				return 0, 0, err
			}
			m.done = true
			return 0, 0, io.EOF
		case perr != nil && !errors.Is(perr, io.EOF):
			m.err = fmt.Errorf("grep %q: %w", sanitizeToolPath(m.path), sanitizeToolErr(m.root, m.path, perr))
			return 0, 0, m.err
		}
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
