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
)

// EditTool returns the confined guarded edit tool. It does not capture a root:
// each invocation reads and writes through the *os.Root snapshotted into the
// active RunContext. Register it explicitly on an agent that sets Agent.Root;
// setting a root grants no tool automatically, and registering the tool grants
// no root.
//
// When "old" is provided, EditTool replaces its exact single occurrence in an
// existing regular, non-symlink UTF-8 text file with "new", preserving BOM,
// line endings, trailing-newline state, and mode bits via an atomic temp file
// rename. When "old" is omitted, EditTool is create-only: it creates missing
// parent directories and writes "new" exclusively, failing if the target
// already exists.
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
	FilePath editArgString `json:"filePath"`
	Old      editArgString `json:"old"`
	New      editArgString `json:"new"`
}

// editArgString parses a string argument while tracking presence via Set and
// rejecting explicit JSON null values.
type editArgString struct {
	Value string
	Set   bool
}

func (s *editArgString) UnmarshalJSON(b []byte) error {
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
		return "", fmt.Errorf("edit %q: %w", sanitizeReadPath(args.FilePath.Value), err)
	}

	if !args.Old.Set {
		if err := validateEditContent(args.FilePath.Value, "create", []byte(args.New.Value)); err != nil {
			return "", err
		}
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
	if len(arguments) > maxEditArgsBytes {
		return editToolArgs{}, fmt.Errorf("edit tool arguments exceed %d bytes", maxEditArgsBytes)
	}
	var raw json.RawMessage
	if err := json.Unmarshal([]byte(arguments), &raw); err != nil {
		return editToolArgs{}, fmt.Errorf("parse edit tool arguments: %w", err)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return editToolArgs{}, errors.New("parse edit tool arguments: arguments must be a JSON object")
	}
	var args editToolArgs
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&args); err != nil {
		return editToolArgs{}, fmt.Errorf("parse edit tool arguments: %w", err)
	}
	if !args.FilePath.Set || args.FilePath.Value == "" {
		return editToolArgs{}, errors.New("edit tool filePath is required")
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
	if path.Clean(p) != p {
		return errors.New("edit path is not canonical")
	}
	return nil
}

func validateEditContent(target, op string, content []byte) error {
	if len(content) > maxEditBytes {
		return fmt.Errorf("edit %s %q: content exceeds %d bytes", op, sanitizeReadPath(target), maxEditBytes)
	}
	if !utf8.Valid(content) {
		return fmt.Errorf("edit %s %q: not valid UTF-8 text", op, sanitizeReadPath(target))
	}
	if isBinary(content) {
		return fmt.Errorf("edit %s %q: binary content", op, sanitizeReadPath(target))
	}
	return nil
}

func createEditFile(ctx context.Context, root *os.Root, target string, content []byte) (string, error) {
	if _, err := root.Lstat(target); err == nil {
		return "", fmt.Errorf("edit %q: target already exists", sanitizeReadPath(target))
	} else if !errors.Is(err, fs.ErrNotExist) {
		return "", fmt.Errorf("edit create %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
	}
	if dir := path.Dir(target); dir != "." {
		if err := ctx.Err(); err != nil {
			return "", fmt.Errorf("edit tool: %w", err)
		}
		if err := root.MkdirAll(dir, 0o755); err != nil {
			return "", fmt.Errorf("edit create %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
		}
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("edit tool: %w", err)
	}
	f, err := root.OpenFile(target, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return "", fmt.Errorf("edit create %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
	}
	if err := writeEditBounded(ctx, f, content); err != nil {
		return "", editCleanupError(target, "create", err, cleanEditTemp(root, target, f, false))
	}
	if err := f.Sync(); err != nil {
		return "", editCleanupError(target, "create", err, cleanEditTemp(root, target, f, false))
	}
	if err := f.Close(); err != nil {
		return "", editCleanupError(target, "create", err, cleanEditTemp(root, target, f, true))
	}
	if err := ctx.Err(); err != nil {
		return "", editCleanupError(target, "create", err, cleanEditTemp(root, target, nil, true))
	}
	return "created " + target, nil
}

func updateEditFile(ctx context.Context, root *os.Root, target, oldText, newText string) (string, error) {
	existing, mode, fileID, err := readEditTarget(ctx, root, target)
	if err != nil {
		return "", err
	}
	text := string(existing)
	count := strings.Count(text, oldText)
	switch {
	case count == 0:
		return "", fmt.Errorf("edit %q: old text not found", sanitizeReadPath(target))
	case count > 1:
		return "", fmt.Errorf("edit %q: old text occurs %d times; must occur exactly once", sanitizeReadPath(target), count)
	}
	updated := []byte(strings.Replace(text, oldText, newText, 1))
	if err := validateEditContent(target, "update", updated); err != nil {
		return "", err
	}
	if err := commitEditUpdate(ctx, root, target, updated, mode, fileID); err != nil {
		return "", err
	}
	return "updated " + target, nil
}

func readEditTarget(ctx context.Context, root *os.Root, target string) ([]byte, os.FileMode, os.FileInfo, error) {
	fi, err := root.Lstat(target)
	if err != nil {
		return nil, 0, nil, fmt.Errorf("edit %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
	}
	if fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular() {
		return nil, 0, nil, fmt.Errorf("edit %q: not a regular file", sanitizeReadPath(target))
	}
	content, err := readEditFile(ctx, root, target)
	if err != nil {
		return nil, 0, nil, err
	}
	mode := fi.Mode() & (os.ModeSetuid | os.ModeSetgid | os.ModeSticky | os.ModePerm)
	return content, mode, fi, nil
}

func readEditFile(ctx context.Context, root *os.Root, target string) ([]byte, error) {
	f, err := openReadOnlyNonBlocking(root, target)
	if err != nil {
		return nil, fmt.Errorf("edit %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
	}
	content, readErr := readEditBounded(ctx, f)
	closeErr := f.Close()
	if readErr != nil || closeErr != nil {
		return nil, editFileCloseError(target, readErr, closeErr)
	}
	if len(content) > maxEditBytes {
		return nil, fmt.Errorf("edit %q: file exceeds %d bytes", sanitizeReadPath(target), maxEditBytes)
	}
	if !utf8.Valid(content) {
		return nil, fmt.Errorf("edit %q: not valid UTF-8 text", sanitizeReadPath(target))
	}
	if isBinary(content) {
		return nil, fmt.Errorf("edit %q: binary content", sanitizeReadPath(target))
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

func commitEditUpdate(ctx context.Context, root *os.Root, target string, content []byte, mode os.FileMode, fileID os.FileInfo) error {
	if err := revalidateEditTarget(ctx, root, target, fileID); err != nil {
		return err
	}
	dir := path.Dir(target)
	base := path.Base(target)
	for range 8 {
		if err := ctx.Err(); err != nil {
			return err
		}
		name := path.Join(dir, fmt.Sprintf(".%s.tmp%x", base, rand.Uint64()))
		f, err := root.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		if err != nil {
			if errors.Is(err, fs.ErrExist) {
				continue
			}
			return fmt.Errorf("edit update %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
		}
		if err := writeEditBounded(ctx, f, content); err != nil {
			return editCleanupError(target, "update", err, cleanEditTemp(root, name, f, false))
		}
		if err := f.Chmod(mode); err != nil {
			return editCleanupError(target, "update", err, cleanEditTemp(root, name, f, false))
		}
		if err := f.Sync(); err != nil {
			return editCleanupError(target, "update", err, cleanEditTemp(root, name, f, false))
		}
		if err := f.Close(); err != nil {
			return editCleanupError(target, "update", err, cleanEditTemp(root, name, f, true))
		}
		if err := ctx.Err(); err != nil {
			return editCleanupError(target, "update", err, cleanEditTemp(root, name, nil, true))
		}
		if err := revalidateEditTarget(ctx, root, target, fileID); err != nil {
			return editCleanupError(target, "update", err, cleanEditTemp(root, name, nil, true))
		}
		if err := root.Rename(name, target); err != nil {
			return editCleanupError(target, "update", err, cleanEditTemp(root, name, nil, true))
		}
		return nil
	}
	return fmt.Errorf("edit update %q: could not create temporary file", sanitizeReadPath(target))
}

func revalidateEditTarget(ctx context.Context, root *os.Root, target string, expected os.FileInfo) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	fi, err := root.Lstat(target)
	if err != nil {
		return fmt.Errorf("edit %q: %w", sanitizeReadPath(target), sanitizeReadErr(err))
	}
	if fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular() {
		return fmt.Errorf("edit %q: not a regular file", sanitizeReadPath(target))
	}
	if !os.SameFile(expected, fi) {
		return fmt.Errorf("edit %q: target changed since preflight", sanitizeReadPath(target))
	}
	return nil
}

func editFileCloseError(target string, readErr, closeErr error) error {
	var errs []error
	if readErr != nil {
		errs = append(errs, fmt.Errorf("read: %w", sanitizeReadErr(readErr)))
	}
	if closeErr != nil {
		errs = append(errs, fmt.Errorf("close: %w", sanitizeReadErr(closeErr)))
	}
	return fmt.Errorf("edit %q: %w", sanitizeReadPath(target), errors.Join(errs...))
}

func cleanEditTemp(root *os.Root, name string, f *os.File, closed bool) error {
	var errs []error
	if f != nil && !closed {
		if err := f.Close(); err != nil {
			errs = append(errs, fmt.Errorf("close: %w", sanitizeReadErr(err)))
		}
	}
	if err := root.Remove(name); err != nil {
		errs = append(errs, fmt.Errorf("remove: %w", sanitizeReadErr(err)))
	}
	return errors.Join(errs...)
}

func editCleanupError(target, op string, primary, cleanup error) error {
	base := fmt.Errorf("edit %s %q: %w", op, sanitizeReadPath(target), sanitizeReadErr(primary))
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
		return nil, fmt.Errorf("edit: %w", sanitizeReadErr(err))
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
		return nil, ctx.Err()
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
