package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math/rand/v2"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	// editToolName is the tool name registered by EditTool.
	editToolName = "edit"
	// maxEditBytes caps existing file reads, created files, and updated files
	// so model input or target files cannot drive unbounded allocation.
	maxEditBytes = 1 << 20 // 1 MiB
	// maxEditArgsBytes bounds the raw encoded arguments string before any copy
	// or JSON decoding.
	maxEditArgsBytes = 8 << 20 // 8 MiB
	// Bound path parsing and the directories a single create can request.
	maxEditPathBytes = 4096
	maxEditPathDepth = 128
)

// EditTool returns the confined guarded edit tool. It does not capture a root:
// each invocation reads and writes through the *os.Root snapshotted into the
// active RunContext. Register it explicitly on an agent that sets Agent.Root;
// setting a root grants no tool automatically, and registering the tool grants
// no root.
//
// When "old" is provided, EditTool replaces its exact single occurrence in an
// existing regular, non-symlink UTF-8 text file. The replacement is literal.
// Bytes outside the match, including line endings, stay unchanged. An atomic
// rename preserves ordinary permissions and strips special mode bits.
// Omitting "old" creates a new file and any missing parent directories,
// failing if the file already exists.
func EditTool() Tool {
	return Tool{
		Name: editToolName,
		Description: "Edits or creates a UTF-8 text file confined to the agent's root. " +
			"filePath is a canonical root-relative path. When old is provided, replaces its exact single occurrence in an existing file with new. " +
			"When old is omitted, creates a new file with new and fails if the file already exists.",
		Parameters: json.RawMessage(`{"type":"object","properties":{"filePath":{"type":"string"},"old":{"type":"string"},"new":{"type":"string"}},"required":["filePath","new"],"additionalProperties":false}`),
		rooted:     true,
		OnInvoke:   invokeEditTool,
	}
}

type editToolArgs struct {
	FilePath toolArgString `json:"filePath"`
	Old      toolArgString `json:"old"`
	New      toolArgString `json:"new"`
}

func invokeEditTool(ctx context.Context, rc *RunContext, arguments string) (string, error) {
	if rc == nil || rc.Root == nil {
		return "", errors.New("edit tool requires an active Root")
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("edit tool: %w", err)
	}

	args, err := parseEditArgs(arguments)
	if err != nil {
		return "", err
	}
	if err := checkEditPath(args.FilePath.Value); err != nil {
		return "", fmt.Errorf("edit %q: %w", sanitizeToolPath(args.FilePath.Value), err)
	}

	op := "create"
	if args.Old.Set {
		op = "update"
	}
	if err := validateEditContent(args.FilePath.Value, op, []byte(args.New.Value)); err != nil {
		return "", err
	}

	unlock, err := editLocks.acquire(ctx, rc.Root)
	if err != nil {
		return "", err
	}
	defer unlock()

	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("edit tool: %w", err)
	}

	if !args.Old.Set {
		return createEditFile(ctx, rc.Root, args.FilePath.Value, []byte(args.New.Value))
	}
	return updateEditFile(ctx, rc.Root, args.FilePath.Value, args.Old.Value, args.New.Value)
}

func parseEditArgs(arguments string) (editToolArgs, error) {
	var args editToolArgs
	if err := decodeToolArgs(editToolName, maxEditArgsBytes, arguments, &args); err != nil {
		return editToolArgs{}, err
	}
	if !args.FilePath.Set || args.FilePath.Value == "" {
		return editToolArgs{}, errors.New("edit tool filePath is required")
	}
	switch {
	case len(args.FilePath.Value) > maxEditPathBytes:
		return editToolArgs{}, fmt.Errorf("edit tool filePath exceeds %d bytes", maxEditPathBytes)
	case strings.Count(args.FilePath.Value, "/") >= maxEditPathDepth:
		return editToolArgs{}, fmt.Errorf("edit tool filePath exceeds %d components", maxEditPathDepth)
	case strings.ContainsRune(args.FilePath.Value, 0):
		return editToolArgs{}, errors.New("edit tool filePath contains NUL")
	}
	if !args.New.Set {
		return editToolArgs{}, errors.New("edit tool new is required")
	}
	if args.Old.Set && args.Old.Value == "" {
		return editToolArgs{}, errors.New("edit tool old must not be empty")
	}
	return args, nil
}

func checkEditPath(p string) error {
	if p == "" || p == "." || p == ".." {
		return errors.New("empty edit path")
	}
	if strings.HasPrefix(p, "/") || filepath.IsAbs(p) {
		return errors.New("absolute edit paths are not allowed")
	}
	if strings.ContainsRune(p, '\\') {
		return errors.New("edit path is not canonical")
	}
	if slices.Contains(strings.Split(p, "/"), "..") {
		return errors.New("edit path escapes root")
	}
	if !fs.ValidPath(p) || path.Clean(p) != p {
		return errors.New("edit path is not canonical")
	}
	return nil
}

func validateEditContent(target, op string, content []byte) error {
	if len(content) > maxEditBytes {
		return fmt.Errorf("edit %s %q: content exceeds %d bytes", op, sanitizeToolPath(target), maxEditBytes)
	}
	if !utf8.Valid(content) {
		return fmt.Errorf("edit %s %q: not valid UTF-8 text", op, sanitizeToolPath(target))
	}
	if isBinary(content) {
		return fmt.Errorf("edit %s %q: binary content", op, sanitizeToolPath(target))
	}
	return nil
}

func createEditFile(ctx context.Context, root *os.Root, target string, content []byte) (string, error) {
	_, err := root.Lstat(target)
	switch {
	case err == nil:
		return "", fmt.Errorf("edit %q: target already exists", sanitizeToolPath(target))
	case !errors.Is(err, fs.ErrNotExist):
		return "", fmt.Errorf("edit create %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
	}
	if dir := path.Dir(target); dir != "." {
		if err := ctx.Err(); err != nil {
			return "", fmt.Errorf("edit tool: %w", err)
		}
		if err := root.MkdirAll(dir, 0o755); err != nil {
			return "", fmt.Errorf("edit create %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
		}
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("edit tool: %w", err)
	}
	f, err := root.OpenFile(target, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return "", fmt.Errorf("edit create %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
	}
	outputID, err := f.Stat()
	if err != nil {
		return "", editCleanupError(root, target, "create", err, sanitizeToolErr(root, target, f.Close()))
	}
	if err := writeEditBounded(ctx, f, content); err != nil {
		return "", editCleanupError(root, target, "create", err, cleanEditTemp(root, target, f, outputID))
	}
	if err := f.Sync(); err != nil {
		return "", editCleanupError(root, target, "create", err, cleanEditTemp(root, target, f, outputID))
	}
	if err := f.Close(); err != nil {
		return "", editCleanupError(root, target, "create", err, cleanEditTemp(root, target, nil, outputID))
	}
	if err := ctx.Err(); err != nil {
		return "", editCleanupError(root, target, "create", err, cleanEditTemp(root, target, nil, outputID))
	}
	if err := checkEditOutput(root, target, outputID); err != nil {
		return "", fmt.Errorf("edit create %q: %w", sanitizeToolPath(target), err)
	}
	return "created " + formatToolPath(target), nil
}

func updateEditFile(ctx context.Context, root *os.Root, target, oldText, newText string) (string, error) {
	existing, fileID, err := readEditTarget(ctx, root, target)
	if err != nil {
		return "", err
	}
	text := string(existing)
	count := strings.Count(text, oldText)
	switch {
	case count == 0:
		return "", fmt.Errorf("edit %q: old text not found", sanitizeToolPath(target))
	case count > 1:
		return "", fmt.Errorf("edit %q: old text occurs %d times; must occur exactly once", sanitizeToolPath(target), count)
	}
	// Count only finds disjoint matches. Check again one byte past the first start.
	start := strings.Index(text, oldText)
	if strings.Contains(text[start+1:], oldText) {
		return "", fmt.Errorf("edit %q: old text has overlapping matches; must occur exactly once", sanitizeToolPath(target))
	}
	if len(text)-len(oldText)+len(newText) > maxEditBytes {
		return "", fmt.Errorf("edit update %q: content exceeds %d bytes", sanitizeToolPath(target), maxEditBytes)
	}
	updated := []byte(text[:start] + newText + text[start+len(oldText):])
	if err := validateEditContent(target, "update", updated); err != nil {
		return "", err
	}
	if err := commitEditUpdate(ctx, root, target, existing, updated, fileID); err != nil {
		return "", err
	}
	return "updated " + formatToolPath(target), nil
}

func readEditTarget(ctx context.Context, root *os.Root, target string) ([]byte, os.FileInfo, error) {
	fi, err := root.Lstat(target)
	if err != nil {
		return nil, nil, fmt.Errorf("edit %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
	}
	if fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular() {
		return nil, nil, fmt.Errorf("edit %q: not a regular file", sanitizeToolPath(target))
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, fmt.Errorf("edit tool: %w", err)
	}
	content, err := readEditFile(ctx, root, target, fi)
	if err != nil {
		return nil, nil, err
	}
	return content, fi, nil
}

func readEditFile(ctx context.Context, root *os.Root, target string, expected os.FileInfo) ([]byte, error) {
	f, err := openReadOnlyNonBlocking(root, target)
	if err != nil {
		return nil, fmt.Errorf("edit %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
	}
	openFI, statErr := f.Stat()
	if statErr != nil {
		_ = f.Close()
		return nil, fmt.Errorf("edit %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, statErr))
	}
	if !openFI.Mode().IsRegular() {
		_ = f.Close()
		return nil, fmt.Errorf("edit %q: not a regular file", sanitizeToolPath(target))
	}
	if !os.SameFile(expected, openFI) {
		_ = f.Close()
		return nil, fmt.Errorf("edit %q: target changed since preflight", sanitizeToolPath(target))
	}
	content, readErr := readEditBounded(ctx, f)
	closeErr := f.Close()
	if readErr != nil || closeErr != nil {
		return nil, editFileCloseError(root, target, readErr, closeErr)
	}
	if len(content) > maxEditBytes {
		return nil, fmt.Errorf("edit %q: file exceeds %d bytes", sanitizeToolPath(target), maxEditBytes)
	}
	if !utf8.Valid(content) {
		return nil, fmt.Errorf("edit %q: not valid UTF-8 text", sanitizeToolPath(target))
	}
	if isBinary(content) {
		return nil, fmt.Errorf("edit %q: binary content", sanitizeToolPath(target))
	}
	return content, nil
}

func readEditBounded(ctx context.Context, f *os.File) ([]byte, error) {
	buf := make([]byte, 32<<10)
	var out []byte
	for len(out) < maxEditBytes+1 {
		if err := ctx.Err(); err != nil {
			return out, err
		}
		n, err := f.Read(buf)
		if n > 0 {
			out = append(out, buf[:n]...)
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return out, nil
			}
			return out, err
		}
	}
	return out, nil
}

func writeEditBounded(ctx context.Context, f *os.File, content []byte) error {
	const chunk = 32 << 10
	for len(content) > 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		n := min(len(content), chunk)
		if _, err := f.Write(content[:n]); err != nil {
			return err
		}
		content = content[n:]
	}
	return nil
}

func commitEditUpdate(ctx context.Context, root *os.Root, target string, existing, content []byte, fileID os.FileInfo) error {
	if err := revalidateEditTarget(ctx, root, target, fileID); err != nil {
		return fmt.Errorf("edit update %q: %w", sanitizeToolPath(target), err)
	}
	dir := path.Dir(target)
	for range 8 {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("edit tool: %w", err)
		}
		name := path.Join(dir, fmt.Sprintf(".edit.tmp.%x", rand.Uint64()))
		f, err := root.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		if err != nil {
			if errors.Is(err, fs.ErrExist) {
				continue
			}
			return fmt.Errorf("edit update %q: %w", sanitizeToolPath(target), sanitizeToolErr(root, target, err))
		}
		outputID, err := f.Stat()
		if err != nil {
			return editCleanupError(root, target, "update", err, sanitizeToolErr(root, name, f.Close()))
		}
		if err := writeEditBounded(ctx, f, content); err != nil {
			return editCleanupError(root, target, "update", err, cleanEditTemp(root, name, f, outputID))
		}
		// Strip setuid, setgid, and sticky bits.
		if err := f.Chmod(fileID.Mode().Perm()); err != nil {
			return editCleanupError(root, target, "update", err, cleanEditTemp(root, name, f, outputID))
		}
		if err := f.Sync(); err != nil {
			return editCleanupError(root, target, "update", err, cleanEditTemp(root, name, f, outputID))
		}
		if err := f.Close(); err != nil {
			return editCleanupError(root, target, "update", err, cleanEditTemp(root, name, nil, outputID))
		}
		// An in-place writer can change the contents without changing file identity.
		current, currentID, err := readEditTarget(ctx, root, target)
		if err != nil {
			return editCleanupError(root, target, "update", err, cleanEditTemp(root, name, nil, outputID))
		}
		if !os.SameFile(fileID, currentID) || !bytes.Equal(existing, current) {
			return editCleanupError(root, target, "update", errors.New("target changed since preflight"), cleanEditTemp(root, name, nil, outputID))
		}
		if err := revalidateEditTarget(ctx, root, target, fileID); err != nil {
			return editCleanupError(root, target, "update", err, cleanEditTemp(root, name, nil, outputID))
		}
		if err := checkEditOutput(root, name, outputID); err != nil {
			return fmt.Errorf("edit update %q: %w", sanitizeToolPath(target), err)
		}
		if err := root.Rename(name, target); err != nil {
			return editCleanupError(root, target, "update", err, cleanEditTemp(root, name, nil, outputID))
		}
		return nil
	}
	return fmt.Errorf("edit update %q: could not create temporary file", sanitizeToolPath(target))
}

func revalidateEditTarget(ctx context.Context, root *os.Root, target string, expected os.FileInfo) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("edit tool: %w", err)
	}
	fi, err := root.Lstat(target)
	if err != nil {
		return sanitizeToolErr(root, target, err)
	}
	if fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular() {
		return errors.New("not a regular file")
	}
	if !os.SameFile(expected, fi) || expected.Mode() != fi.Mode() {
		return errors.New("target changed since preflight")
	}
	return nil
}

func editFileCloseError(root *os.Root, target string, readErr, closeErr error) error {
	var errs []error
	if readErr != nil {
		errs = append(errs, fmt.Errorf("read: %w", sanitizeToolErr(root, target, readErr)))
	}
	if closeErr != nil {
		errs = append(errs, fmt.Errorf("close: %w", sanitizeToolErr(root, target, closeErr)))
	}
	return fmt.Errorf("edit %q: %w", sanitizeToolPath(target), errors.Join(errs...))
}

func checkEditOutput(root *os.Root, name string, expected os.FileInfo) error {
	fi, err := root.Lstat(name)
	if err != nil {
		return sanitizeToolErr(root, name, err)
	}
	if !fi.Mode().IsRegular() || !os.SameFile(fi, expected) {
		return errors.New("output file replaced")
	}
	return nil
}

func cleanEditTemp(root *os.Root, name string, f *os.File, expected os.FileInfo) error {
	var errs []error
	if f != nil {
		if err := f.Close(); err != nil {
			errs = append(errs, fmt.Errorf("close: %w", sanitizeToolErr(root, name, err)))
		}
	}
	if err := checkEditOutput(root, name, expected); err != nil {
		return errors.Join(append(errs, err)...)
	}
	if err := root.Remove(name); err != nil {
		errs = append(errs, fmt.Errorf("remove: %w", sanitizeToolErr(root, name, err)))
	}
	return errors.Join(errs...)
}

func editCleanupError(root *os.Root, target, op string, primary, cleanup error) error {
	base := fmt.Errorf("edit %s %q: %w", op, sanitizeToolPath(target), sanitizeToolErr(root, target, primary))
	if cleanup == nil {
		return base
	}
	return errors.Join(base, fmt.Errorf("cleanup: %w", cleanup))
}

// rootLockRegistry coordinates mutation gates by underlying root directory
// identity so distinct *os.Root handles over the same directory share one gate.
type rootLockRegistry struct {
	mu    sync.Mutex
	gates []*rootGate
}

type rootGate struct {
	id   os.FileInfo
	sema chan struct{}
	ref  int
}

func (r *rootLockRegistry) acquire(ctx context.Context, root *os.Root) (func(), error) {
	id, err := root.Stat(".")
	if err != nil {
		return nil, fmt.Errorf("edit: %w", sanitizeToolErr(root, ".", err))
	}
	r.mu.Lock()
	var g *rootGate
	for _, e := range r.gates {
		if os.SameFile(e.id, id) {
			g = e
			break
		}
	}
	if g == nil {
		g = &rootGate{id: id, sema: make(chan struct{}, 1)}
		r.gates = append(r.gates, g)
	}
	g.ref++
	r.mu.Unlock()

	select {
	case g.sema <- struct{}{}:
	case <-ctx.Done():
		r.mu.Lock()
		g.ref--
		if g.ref == 0 {
			r.removeGate(g)
		}
		r.mu.Unlock()
		return nil, fmt.Errorf("edit tool: %w", ctx.Err())
	}
	return func() {
		<-g.sema
		r.mu.Lock()
		g.ref--
		if g.ref == 0 {
			r.removeGate(g)
		}
		r.mu.Unlock()
	}, nil
}

func (r *rootLockRegistry) removeGate(g *rootGate) {
	for i, e := range r.gates {
		if e == g {
			r.gates = append(r.gates[:i], r.gates[i+1:]...)
			return
		}
	}
}

var editLocks = &rootLockRegistry{}
