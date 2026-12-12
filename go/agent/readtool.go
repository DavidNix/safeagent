package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"unicode/utf8"
)

const (
	// readToolName is the tool name registered by ReadTool.
	readToolName = "read"
	// defaultReadLimit is the maximum number of lines or directory entries the
	// read tool returns when no limit argument is supplied.
	defaultReadLimit = 2000
	// maxReadLimit is the hard upper bound on the limit argument. Bounds
	// output and prevents allocating slices sized by untrusted model input.
	maxReadLimit = 10000
	// maxReadEntries caps how many directory entries are collected so an
	// oversized directory cannot exhaust memory.
	maxReadEntries = maxReadLimit
	// maxReadBytes caps file content and total directory-name bytes read into
	// memory. Reads are incremental and stop at this bound.
	maxReadBytes = 1 << 20 // 1 MiB
	// maxReadArgsBytes bounds raw encoded arguments before JSON decoding.
	maxReadArgsBytes = 64 << 10 // 64 KiB
)

// ReadTool returns the confined read tool. It does not capture a root: each
// invocation reads through the *os.Root snapshotted into the active
// RunContext. Register it explicitly on an agent that sets Agent.Root; setting
// a root grants no tool automatically, and registering the tool grants no root.
//
// Reads are bounded: file content and directory listings are capped at
// maxReadBytes and read incrementally, and at most maxReadLimit lines or
// entries are returned (default 2000). Content must be valid UTF-8 with no
// binary control bytes, and non-regular targets such as FIFOs are rejected
// before any blocking open.
func ReadTool() Tool {
	return Tool{
		Name: readToolName,
		Description: "Reads a UTF-8 text file or lists a directory confined to the agent's root. " +
			"filePath is a root-relative path; offset (1-based) and limit (default 2000, max 10000) page long files and listings.",
		Parameters: json.RawMessage(`{"type":"object","properties":{"filePath":{"type":"string"},"offset":{"type":"integer","minimum":1},"limit":{"type":"integer","minimum":1,"maximum":10000}},"required":["filePath"],"additionalProperties":false}`),
		rooted:     true,
		OnInvoke:   invokeReadTool,
	}
}

type readToolArgs struct {
	FilePath string     `json:"filePath"`
	Offset   readArgInt `json:"offset"`
	Limit    readArgInt `json:"limit"`
}

// readArgInt parses an integer argument, tracking whether the field was
// present. It rejects an explicit null so a null field is not silently treated
// as absent: encoding/json calls UnmarshalJSON on an addressable value field
// even for null, unlike a pointer field which it simply sets to nil.
type readArgInt struct {
	Set   bool
	Value int
}

func (i *readArgInt) UnmarshalJSON(b []byte) error {
	if bytes.Equal(bytes.TrimSpace(b), []byte("null")) {
		return errors.New("must be an integer, not null")
	}
	var v int
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	i.Set = true
	i.Value = v
	return nil
}

func invokeReadTool(ctx context.Context, rc *RunContext, arguments string) (out string, err error) {
	if rc == nil || rc.Root == nil {
		return "", errors.New("read tool requires an active Root")
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("read tool: %w", err)
	}

	var args readToolArgs
	if err := decodeToolArgs(readToolName, maxReadArgsBytes, arguments, &args); err != nil {
		return "", err
	}
	if args.FilePath == "" {
		return "", errors.New("read tool filePath is required")
	}

	offset := 1
	if args.Offset.Set {
		if args.Offset.Value < 1 {
			return "", errors.New("read tool offset must be at least 1")
		}
		offset = args.Offset.Value
	}
	limit := defaultReadLimit
	if args.Limit.Set {
		if args.Limit.Value < 1 {
			return "", errors.New("read tool limit must be at least 1")
		}
		if args.Limit.Value > maxReadLimit {
			return "", fmt.Errorf("read tool limit must be at most %d", maxReadLimit)
		}
		limit = args.Limit.Value
	}

	li, err := rc.Root.Lstat(args.FilePath)
	if err != nil {
		return "", fmt.Errorf("read %q: %w", sanitizeToolPath(args.FilePath), sanitizeToolErr(rc.Root, args.FilePath, err))
	}
	lm := li.Mode()
	var f *os.File
	switch {
	case lm.IsRegular(), lm.IsDir(), lm&os.ModeSymlink != 0:
		// Resolve within the root without blocking on a possible FIFO target.
		f, err = openReadOnlyNonBlocking(rc.Root, args.FilePath)
	default:
		// Known non-regular target (FIFO, socket, device): reject before any
		// blocking content open.
		return "", fmt.Errorf("read %q: not a regular file", sanitizeToolPath(args.FilePath))
	}
	if err != nil {
		return "", fmt.Errorf("read %q: %w", sanitizeToolPath(args.FilePath), sanitizeToolErr(rc.Root, args.FilePath, err))
	}
	defer func() {
		closeErr := sanitizeToolErr(rc.Root, args.FilePath, f.Close())
		if closeErr != nil {
			closeErr = fmt.Errorf("read %q: %w", sanitizeToolPath(args.FilePath), closeErr)
			if err != nil {
				err = errors.Join(err, closeErr)
				return
			}
			// Close failure is the only failure: drop any successful result.
			out = ""
			err = closeErr
		}
	}()
	fi, err := f.Stat()
	if err != nil {
		return "", fmt.Errorf("read %q: %w", sanitizeToolPath(args.FilePath), sanitizeToolErr(rc.Root, args.FilePath, err))
	}
	// Re-check the resolved type after opening (e.g. a symlink to a FIFO).
	if !fi.IsDir() && !fi.Mode().IsRegular() {
		return "", fmt.Errorf("read %q: not a regular file", sanitizeToolPath(args.FilePath))
	}
	if fi.IsDir() {
		entries, err := readDirBounded(ctx, f)
		if err != nil {
			return "", readError(rc.Root, args.FilePath, err)
		}
		if err := ctx.Err(); err != nil {
			return "", fmt.Errorf("read tool: %w", err)
		}
		return joinWindow(entries, offset, limit), nil
	}

	content, err := readBounded(ctx, f)
	if err != nil {
		return "", readError(rc.Root, args.FilePath, err)
	}
	// trimToRuneBoundary drops a partial multibyte rune read across the byte cap
	// so a valid file is not misreported as invalid UTF-8, while preserving any
	// genuinely invalid bytes for the validation below.
	content = trimToRuneBoundary(content, maxReadBytes)
	if !utf8.Valid(content) {
		return "", fmt.Errorf("read %q: not valid UTF-8 text", sanitizeToolPath(args.FilePath))
	}
	if isBinary(content) {
		return "", fmt.Errorf("read %q: binary content", sanitizeToolPath(args.FilePath))
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("read tool: %w", err)
	}
	return renderFileLines(content, offset, limit), nil
}

// readError wraps an error from a bounded read, keeping cancellation errors
// distinct from path errors and never leaking host paths.
func readError(root *os.Root, target string, err error) error {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return fmt.Errorf("read tool: %w", err)
	}
	return fmt.Errorf("read %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
}

// readBounded reads up to maxReadBytes+utf8.UTFMax from f in bounded chunks,
// checking ctx between chunks so a long read observes cancellation. The extra
// bytes leave room for trimToRuneBoundary to drop a partial rune at the cap.
func readBounded(ctx context.Context, f *os.File) ([]byte, error) {
	buf := make([]byte, 32<<10)
	var out []byte
	for len(out) < maxReadBytes+utf8.UTFMax {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		n, err := f.Read(buf)
		if n > 0 {
			if remaining := maxReadBytes + utf8.UTFMax - len(out); n > remaining {
				out = append(out, buf[:remaining]...)
				return out, nil // hit the byte cap
			}
			out = append(out, buf[:n]...)
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return out, nil
			}
			return nil, err
		}
	}
	return out, nil
}

// trimToRuneBoundary returns the largest prefix of buf ending at or before
// limit that ends on a complete UTF-8 rune. If buf is within limit or its
// prefix up to limit is valid UTF-8, it returns that slice directly; otherwise
// the scan preserves genuine invalid bytes so callers still reject them with
// utf8.Valid while dropping a valid multibyte rune that straddles limit.
func trimToRuneBoundary(buf []byte, limit int) []byte {
	if len(buf) <= limit {
		return buf
	}
	if utf8.Valid(buf[:limit]) {
		return buf[:limit]
	}
	end := 0
	for end < limit {
		r, size := utf8.DecodeRune(buf[end:])
		if r == utf8.RuneError && size == 1 {
			// Genuinely invalid byte: keep it; validation decides later.
			end++
			continue
		}
		if end+size > limit {
			break
		}
		end += size
	}
	return buf[:end]
}

// readDirBounded collects directory entries in batches, bounded by
// maxReadEntries and maxReadBytes of name bytes, checking ctx between batches.
func readDirBounded(ctx context.Context, f *os.File) ([]string, error) {
	entries := make([]string, 0, min(maxReadEntries, 256))
	nameBytes := 0
	for len(entries) < maxReadEntries && nameBytes < maxReadBytes {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		batch, err := f.ReadDir(min(256, maxReadEntries-len(entries)))
		if err != nil && !errors.Is(err, io.EOF) {
			return nil, err
		}
		if len(batch) == 0 {
			break
		}
		for _, e := range batch {
			name := e.Name()
			if e.IsDir() {
				name += "/"
			}
			if len(name) > maxReadBytes-nameBytes {
				slices.Sort(entries)
				return entries, nil
			}
			nameBytes += len(name)
			entries = append(entries, name)
		}
		if errors.Is(err, io.EOF) {
			break
		}
	}
	slices.Sort(entries)
	return entries, nil
}

// joinWindow returns at most limit items starting at the 1-based offset,
// clamping offset so oversized values cannot overflow or index out of range.
func joinWindow(items []string, offset, limit int) string {
	start := min(max(offset-1, 0), len(items))
	end := min(start+limit, len(items))
	window := items[start:end]
	for i, name := range window {
		window[i] = formatToolPath(name)
	}
	return strings.Join(window, "\n")
}

// renderFileLines renders content as line-numbered text, windowed to the given
// 1-based offset and limit with overflow-safe bounds. A single trailing newline
// does not produce a phantom final line, and empty content renders as nothing.
func renderFileLines(content []byte, offset, limit int) string {
	if len(content) == 0 {
		return ""
	}
	var rendered []string
	lineNumber := 0
	for line := range strings.SplitSeq(strings.TrimSuffix(string(content), "\n"), "\n") {
		lineNumber++
		if lineNumber < offset {
			continue
		}
		rendered = append(rendered, fmt.Sprintf("%d: %s", lineNumber, line))
		if len(rendered) == limit {
			break
		}
	}
	return strings.Join(rendered, "\n")
}
