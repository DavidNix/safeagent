package agent_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/DavidNix/safeagent/go/agent"
	"github.com/stretchr/testify/require"
	"golang.org/x/sync/errgroup"
)

func TestEditTool(t *testing.T) {
	t.Parallel()

	invoke := func(t *testing.T, root *os.Root, arguments string) (string, error) {
		t.Helper()
		return agent.EditTool().OnInvoke(t.Context(), &agent.RunContext{Root: root}, arguments)
	}

	marshalEditArgs := func(t *testing.T, fields map[string]any) string {
		t.Helper()
		data, err := json.Marshal(fields)
		require.NoError(t, err)
		return string(data)
	}

	t.Run("appends a separate line without adding a final newline", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "a.txt")
		writeTestFile(t, p, "a\nb")
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"filePath":"a.txt","old":"b","new":"b\nc"}`)
		require.NoError(t, err)
		got, err := os.ReadFile(p)
		require.NoError(t, err)
		require.Equal(t, "a\nb\nc", string(got))
	})

	t.Run("inserts a line without shifting mixed line endings", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "a.txt")
		writeTestFile(t, p, "a\r\nb\nc")
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"filePath":"a.txt","old":"a","new":"a\r\nextra"}`)
		require.NoError(t, err)
		got, err := os.ReadFile(p)
		require.NoError(t, err)
		require.Equal(t, "a\r\nextra\r\nb\nc", string(got))
	})

	t.Run("updates a single occurrence in an existing file", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "hello world\ngoodbye world\n")
		root := openTestRoot(t, dir)

		tool := agent.EditTool()
		require.Equal(t, "edit", tool.Name)
		require.NotNil(t, tool.OnInvoke)

		out, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "a.txt",
			"old":      "hello world",
			"new":      "hi world",
		}))
		require.NoError(t, err)
		require.Equal(t, "updated a.txt", out)

		got, err := os.ReadFile(filepath.Join(dir, "a.txt"))
		require.NoError(t, err)
		require.Equal(t, "hi world\ngoodbye world\n", string(got))
	})

	t.Run("deletes matched text when new is empty", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "keep\nremove\nkeep2\n")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "a.txt",
			"old":      "remove\n",
			"new":      "",
		}))
		require.NoError(t, err)
		require.Equal(t, "updated a.txt", out)

		got, err := os.ReadFile(filepath.Join(dir, "a.txt"))
		require.NoError(t, err)
		require.Equal(t, "keep\nkeep2\n", string(got))
	})

	t.Run("preserves UTF-8 BOM, mixed line endings, trailing newline state, and permissions while stripping sticky bit", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "script.sh")
		initial := "\xef\xbb\xbfone\r\ntwo\nthree"
		require.NoError(t, os.WriteFile(p, []byte(initial), 0o750))
		require.NoError(t, os.Chmod(p, 0o750|os.ModeSticky))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "script.sh",
			"old":      "two",
			"new":      "TWO",
		}))
		require.NoError(t, err)
		require.Equal(t, "updated script.sh", out)

		got, err := os.ReadFile(p)
		require.NoError(t, err)
		require.Equal(t, "\xef\xbb\xbfone\r\nTWO\nthree", string(got))

		info, err := os.Stat(p)
		require.NoError(t, err)
		require.Equal(t, os.FileMode(0o750), info.Mode().Perm())
		require.Zero(t, info.Mode()&(os.ModeSetuid|os.ModeSetgid|os.ModeSticky))
	})

	t.Run("preserves trailing newline when present", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "trail.txt")
		writeTestFile(t, p, "alpha\nbeta\n")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "trail.txt",
			"old":      "beta",
			"new":      "gamma",
		}))
		require.NoError(t, err)
		require.Equal(t, "updated trail.txt", out)

		got, err := os.ReadFile(p)
		require.NoError(t, err)
		require.Equal(t, "alpha\ngamma\n", string(got))
	})

	t.Run("creates a new file with nested directories when old is omitted", func(t *testing.T) {
		dir := t.TempDir()
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "sub/nested/new.txt",
			"new":      "fresh content\n",
		}))
		require.NoError(t, err)
		require.Equal(t, "created sub/nested/new.txt", out)

		got, err := os.ReadFile(filepath.Join(dir, "sub", "nested", "new.txt"))
		require.NoError(t, err)
		require.Equal(t, "fresh content\n", string(got))
	})

	t.Run("creates an empty file when old is omitted and new is empty", func(t *testing.T) {
		dir := t.TempDir()
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "empty.txt",
			"new":      "",
		}))
		require.NoError(t, err)
		require.Equal(t, "created empty.txt", out)

		got, err := os.ReadFile(filepath.Join(dir, "empty.txt"))
		require.NoError(t, err)
		require.Empty(t, got)
	})

	t.Run("creates and updates through an in-root symlinked parent directory", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "real"), 0o700))
		require.NoError(t, os.Symlink("real", filepath.Join(dir, "linkdir")))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "linkdir/doc.txt",
			"new":      "hello",
		}))
		require.NoError(t, err)
		require.Equal(t, "created linkdir/doc.txt", out)

		out, err = invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "linkdir/doc.txt",
			"old":      "hello",
			"new":      "world",
		}))
		require.NoError(t, err)
		require.Equal(t, "updated linkdir/doc.txt", out)

		got, err := os.ReadFile(filepath.Join(dir, "real", "doc.txt"))
		require.NoError(t, err)
		require.Equal(t, "world", string(got))
	})

	t.Run("quotes paths that would forge additional edit results", func(t *testing.T) {
		if os.PathSeparator == '\\' {
			t.Skip("Windows forbids control characters in file names")
		}
		root := openTestRoot(t, t.TempDir())
		out, err := invoke(t, root, `{"filePath":"a\nupdated b","new":"hello"}`)
		require.NoError(t, err)
		require.Equal(t, `created "a\nupdated b"`, out)

		out, err = invoke(t, root, `{"filePath":"a\nupdated b","old":"hello","new":"done"}`)
		require.NoError(t, err)
		require.Equal(t, `updated "a\nupdated b"`, out)
	})

	t.Run("updates a file with a 250-byte basename without ENAMETOOLONG", func(t *testing.T) {
		dir := t.TempDir()
		longName := strings.Repeat("n", 250)
		writeTestFile(t, filepath.Join(dir, longName), "before")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": longName,
			"old":      "before",
			"new":      "after",
		}))
		require.NoError(t, err)
		require.Equal(t, "updated "+longName, out)

		got, err := os.ReadFile(filepath.Join(dir, longName))
		require.NoError(t, err)
		require.Equal(t, "after", string(got))
	})

	t.Run("fails create-only when old is omitted and target already exists", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "existing.txt"), "do not clobber")
		require.NoError(t, os.Mkdir(filepath.Join(dir, "existing_dir"), 0o700))
		require.NoError(t, os.Symlink("existing.txt", filepath.Join(dir, "existing_link.txt")))
		root := openTestRoot(t, dir)

		for _, target := range []string{"existing.txt", "existing_dir", "existing_link.txt"} {
			_, err := invoke(t, root, marshalEditArgs(t, map[string]any{
				"filePath": target,
				"new":      "overwritten",
			}))
			require.Error(t, err)
			require.Contains(t, err.Error(), "already exists")
		}

		got, err := os.ReadFile(filepath.Join(dir, "existing.txt"))
		require.NoError(t, err)
		require.Equal(t, "do not clobber", string(got))
	})

	t.Run("rejects missing or ambiguous old text", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "dup\ndup\nonly\n")
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "a.txt",
			"old":      "missing",
			"new":      "x",
		}))
		require.EqualError(t, err, `edit "a.txt": old text not found`)

		_, err = invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "a.txt",
			"old":      "dup",
			"new":      "x",
		}))
		require.EqualError(t, err, `edit "a.txt": old text occurs 2 times; must occur exactly once`)
	})

	t.Run("rejects overlapping matches without changing the file", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "a.txt")
		writeTestFile(t, p, "ababa")
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"filePath":"a.txt","old":"aba","new":"x"}`)
		require.EqualError(t, err, `edit "a.txt": old text has overlapping matches; must occur exactly once`)
		got, err := os.ReadFile(p)
		require.NoError(t, err)
		require.Equal(t, "ababa", string(got))
	})

	t.Run("rejects invalid arguments", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "hello")
		root := openTestRoot(t, dir)

		tests := []struct {
			name      string
			arguments string
			err       string
		}{
			{name: "null object", arguments: `null`, err: `parse edit tool arguments: arguments must be a JSON object`},
			{name: "array object", arguments: `[1,2]`, err: `parse edit tool arguments: arguments must be a JSON object`},
			{name: "missing filePath", arguments: `{"new":"x"}`, err: `edit tool filePath is required`},
			{name: "empty filePath", arguments: `{"filePath":"","new":"x"}`, err: `edit tool filePath is required`},
			{name: "null filePath", arguments: `{"filePath":null,"new":"x"}`, err: `parse edit tool arguments: must be a string, not null`},
			{name: "missing new", arguments: `{"filePath":"a.txt"}`, err: `edit tool new is required`},
			{name: "null new", arguments: `{"filePath":"a.txt","new":null}`, err: `parse edit tool arguments: must be a string, not null`},
			{name: "null old", arguments: `{"filePath":"a.txt","old":null,"new":"x"}`, err: `parse edit tool arguments: must be a string, not null`},
			{name: "empty old", arguments: `{"filePath":"a.txt","old":"","new":"x"}`, err: `edit tool old must not be empty`},
			{name: "unknown field", arguments: `{"filePath":"a.txt","new":"x","bogus":1}`, err: `parse edit tool arguments: json: unknown field "bogus"`},
			{name: "trailing JSON", arguments: `{"filePath":"a.txt","new":"x"} {"filePath":"b.txt","new":"y"}`, err: `parse edit tool arguments: invalid character '{' after top-level value`},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				_, err := invoke(t, root, tt.arguments)
				require.EqualError(t, err, tt.err)
			})
		}
	})

	t.Run("rejects oversized raw arguments", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())
		oversized := `{"filePath":"a.txt","new":"` + strings.Repeat("x", (8<<20)+1) + `"}`

		_, err := invoke(t, root, oversized)
		require.EqualError(t, err, "edit tool arguments exceed 8388608 bytes")
	})

	t.Run("bounds path work before creating directories", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			path string
			want string
		}{
			{"NUL byte", "sub/a\x00b", "edit tool filePath contains NUL"},
			{"too long", "sub/" + strings.Repeat("a", 4093), "edit tool filePath exceeds 4096 bytes"},
			{"too deep", strings.Repeat("a/", 128) + "x", "edit tool filePath exceeds 128 components"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				dir := t.TempDir()
				root := openTestRoot(t, dir)
				_, err := invoke(t, root, marshalEditArgs(t, map[string]any{"filePath": tc.path, "new": "x"}))
				require.EqualError(t, err, tc.want)
				entries, err := os.ReadDir(dir)
				require.NoError(t, err)
				require.Empty(t, entries)
			})
		}
	})

	t.Run("rejects non-canonical and escaping paths without leaking host paths", func(t *testing.T) {
		rootDir := t.TempDir()
		outside := t.TempDir()
		writeTestFile(t, filepath.Join(outside, "secret.txt"), "secret")
		require.NoError(t, os.Symlink(outside, filepath.Join(rootDir, "out_dir")))
		require.NoError(t, os.Symlink(filepath.Join(outside, "secret.txt"), filepath.Join(rootDir, "out.txt")))
		writeTestFile(t, filepath.Join(rootDir, "real.txt"), "real")
		require.NoError(t, os.Symlink("real.txt", filepath.Join(rootDir, "in_link.txt")))
		root := openTestRoot(t, rootDir)

		badPaths := []string{
			"../outside.txt",
			"sub/../../outside.txt",
			filepath.Join(rootDir, "a.txt"),
			filepath.Join(outside, "secret.txt"),
			".",
			"..",
			"./a.txt",
			"sub//a.txt",
			"sub/",
			"out_dir/new.txt",
			"out.txt",
			"in_link.txt",
		}
		for _, p := range badPaths {
			_, err := invoke(t, root, marshalEditArgs(t, map[string]any{
				"filePath": p,
				"old":      "real",
				"new":      "changed",
			}))
			require.Error(t, err, "path %q should fail on update", p)
			require.NotContains(t, err.Error(), rootDir)
			require.NotContains(t, err.Error(), outside)

			_, err = invoke(t, root, marshalEditArgs(t, map[string]any{
				"filePath": p,
				"new":      "created",
			}))
			require.Error(t, err, "path %q should fail on create", p)
			require.NotContains(t, err.Error(), rootDir)
			require.NotContains(t, err.Error(), outside)
		}
	})

	t.Run("rejects directory and fifo targets without blocking", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "subdir"), 0o700))
		createFIFO(t, filepath.Join(dir, "pipe"))
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "subdir",
			"old":      "x",
			"new":      "y",
		}))
		require.EqualError(t, err, `edit "subdir": not a regular file`)

		_, err = invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "pipe",
			"old":      "x",
			"new":      "y",
		}))
		require.EqualError(t, err, `edit "pipe": not a regular file`)
	})

	t.Run("rejects binary and invalid UTF-8 content", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "bad_utf8.txt"), []byte{0xff, 0xfe, 'a'}, 0o600))
		require.NoError(t, os.WriteFile(filepath.Join(dir, "bin.txt"), []byte("abc\x00def"), 0o600))
		writeTestFile(t, filepath.Join(dir, "good.txt"), "hello")
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "bad_utf8.txt",
			"old":      "a",
			"new":      "b",
		}))
		require.Error(t, err)

		_, err = invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "bin.txt",
			"old":      "abc",
			"new":      "xyz",
		}))
		require.Error(t, err)

		_, err = invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "good.txt",
			"old":      "hello",
			"new":      "bad\x00text",
		}))
		require.Error(t, err)

		_, err = invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "new_bin.txt",
			"new":      "bad\x00text",
		}))
		require.Error(t, err)
	})

	t.Run("rejects oversized or binary update content before touching target", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "missing.txt",
			"old":      "a",
			"new":      strings.Repeat("c", (1<<20)+1),
		}))
		require.EqualError(t, err, `edit update "missing.txt": content exceeds 1048576 bytes`)

		_, err = invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "missing.txt",
			"old":      "a",
			"new":      "bad\x00text",
		}))
		require.EqualError(t, err, `edit update "missing.txt": binary content`)
	})

	t.Run("enforces 1 MiB cap on existing, created, and updated files", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "oversized.txt"), strings.Repeat("a", (1<<20)+1))
		writeTestFile(t, filepath.Join(dir, "near_cap.txt"), "HEAD\n"+strings.Repeat("b", (1<<20)-10))
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "oversized.txt",
			"old":      "a",
			"new":      "b",
		}))
		require.EqualError(t, err, `edit "oversized.txt": file exceeds 1048576 bytes`)

		_, err = invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "near_cap.txt",
			"old":      "HEAD",
			"new":      strings.Repeat("H", 20),
		}))
		require.EqualError(t, err, `edit update "near_cap.txt": content exceeds 1048576 bytes`)

		_, err = invoke(t, root, marshalEditArgs(t, map[string]any{
			"filePath": "too_big.txt",
			"new":      strings.Repeat("c", (1<<20)+1),
		}))
		require.EqualError(t, err, `edit create "too_big.txt": content exceeds 1048576 bytes`)
	})

	t.Run("detects target swap between lstat and open before reading content", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "swap.txt"), "first")
		writeTestFile(t, filepath.Join(dir, "other.txt"), "other")
		root := openTestRoot(t, dir)

		ctx := &editPreOpenSwapCtx{Context: t.Context(), dir: dir}
		_, err := agent.EditTool().OnInvoke(ctx, &agent.RunContext{Root: root}, marshalEditArgs(t, map[string]any{
			"filePath": "swap.txt",
			"old":      "other",
			"new":      "clobbered",
		}))
		require.EqualError(t, err, `edit "swap.txt": target changed since preflight`)
	})

	t.Run("detects external target replacement during update preparation", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "original\n")
		root := openTestRoot(t, dir)

		ctx := &editTempSwapCtx{Context: t.Context(), dir: dir, swap: func(string) {
			target := filepath.Join(dir, "a.txt")
			require.NoError(t, os.Rename(target, target+".old"))
			writeTestFile(t, target, "replacement\n")
		}}
		_, err := agent.EditTool().OnInvoke(ctx, &agent.RunContext{Root: root}, marshalEditArgs(t, map[string]any{
			"filePath": "a.txt",
			"old":      "original",
			"new":      "mine",
		}))
		require.EqualError(t, err, `edit update "a.txt": target changed since preflight`)

		got, readErr := os.ReadFile(filepath.Join(dir, "a.txt"))
		require.NoError(t, readErr)
		require.Equal(t, "replacement\n", string(got))
	})

	t.Run("rejects an in-place rewrite with unchanged size and timestamp", func(t *testing.T) {
		dir := t.TempDir()
		target := filepath.Join(dir, "a.txt")
		writeTestFile(t, target, "original")
		info, err := os.Stat(target)
		require.NoError(t, err)
		root := openTestRoot(t, dir)
		ctx := &editTempSwapCtx{Context: t.Context(), dir: dir, swap: func(string) {
			writeTestFile(t, target, "external")
			require.NoError(t, os.Chtimes(target, info.ModTime(), info.ModTime()))
		}}

		_, err = agent.EditTool().OnInvoke(ctx, &agent.RunContext{Root: root}, `{"filePath":"a.txt","old":"original","new":"mine"}`)
		require.EqualError(t, err, `edit update "a.txt": target changed since preflight`)
		got, err := os.ReadFile(target)
		require.NoError(t, err)
		require.Equal(t, "external", string(got))
	})

	t.Run("does not undo a concurrent permission restriction", func(t *testing.T) {
		dir := t.TempDir()
		target := filepath.Join(dir, "a.txt")
		writeTestFile(t, target, "original")
		require.NoError(t, os.Chmod(target, 0o644))
		root := openTestRoot(t, dir)
		ctx := &editTempSwapCtx{Context: t.Context(), dir: dir, swap: func(string) {
			require.NoError(t, os.Chmod(target, 0o600))
		}}

		_, err := agent.EditTool().OnInvoke(ctx, &agent.RunContext{Root: root}, `{"filePath":"a.txt","old":"original","new":"mine"}`)
		require.EqualError(t, err, `edit update "a.txt": target changed since preflight`)
		info, err := os.Stat(target)
		require.NoError(t, err)
		require.Equal(t, os.FileMode(0o600), info.Mode().Perm())
	})

	t.Run("refuses to install a replacement temporary file", func(t *testing.T) {
		dir := t.TempDir()
		target := filepath.Join(dir, "a.txt")
		writeTestFile(t, target, "original")
		root := openTestRoot(t, dir)
		var temp string
		ctx := &editTempSwapCtx{Context: t.Context(), dir: dir, swap: func(name string) {
			temp = name
			require.NoError(t, os.Rename(name, name+".old"))
			writeTestFile(t, name, "external")
		}}

		_, err := agent.EditTool().OnInvoke(ctx, &agent.RunContext{Root: root}, `{"filePath":"a.txt","old":"original","new":"mine"}`)
		require.EqualError(t, err, `edit update "a.txt": output file replaced`)
		got, err := os.ReadFile(target)
		require.NoError(t, err)
		require.Equal(t, "original", string(got))
		got, err = os.ReadFile(temp)
		require.NoError(t, err)
		require.Equal(t, "external", string(got))
	})

	for _, cancelCreate := range []bool{false, true} {
		name := "reports a replaced create target"
		if cancelCreate {
			name = "does not remove a replacement file on cancellation"
		}
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			root := openTestRoot(t, dir)
			base, cancel := context.WithCancel(t.Context())
			defer cancel()
			ctx := &editTempSwapCtx{Context: base, dir: dir, watch: "new.txt", swap: func(name string) {
				require.NoError(t, os.Rename(name, name+".old"))
				writeTestFile(t, name, "external")
				if cancelCreate {
					cancel()
				}
			}}

			_, err := agent.EditTool().OnInvoke(ctx, &agent.RunContext{Root: root}, `{"filePath":"new.txt","new":"mine"}`)
			switch {
			case cancelCreate:
				require.ErrorIs(t, err, context.Canceled)
			default:
				require.EqualError(t, err, `edit create "new.txt": output file replaced`)
			}
			got, err := os.ReadFile(filepath.Join(dir, "new.txt"))
			require.NoError(t, err)
			require.Equal(t, "external", string(got))
		})
	}

	t.Run("requires active root and agent validation", func(t *testing.T) {
		tool := agent.EditTool()
		args := `{"filePath":"a.txt","new":"x"}`

		_, err := tool.OnInvoke(t.Context(), nil, args)
		require.EqualError(t, err, "edit tool requires an active Root")

		_, err = tool.OnInvoke(t.Context(), &agent.RunContext{}, args)
		require.EqualError(t, err, "edit tool requires an active Root")

		ag := &agent.Agent{
			Name:  "assistant",
			Model: &fakeModel{responses: []fakeModelResponse{{Output: []agent.Item{agent.AssistantMessage("unused")}}}},
			Tools: []agent.Tool{tool},
		}
		_, err = agent.Run(t.Context(), ag, "edit")
		require.EqualError(t, err, `agent "assistant" tool "edit" requires a Root`)
	})

	t.Run("honors pre-cancelled context", func(t *testing.T) {
		dir := t.TempDir()
		root := openTestRoot(t, dir)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := agent.EditTool().OnInvoke(ctx, &agent.RunContext{Root: root}, `{"filePath":"a.txt","new":"x"}`)
		require.ErrorIs(t, err, context.Canceled)
	})

	t.Run("honors context cancellation while waiting on the root gate", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			dir := t.TempDir()
			root := openTestRoot(t, dir)

			holderCtx := &editGateHoldCtx{
				Context: t.Context(),
				dir:     dir,
				held:    make(chan struct{}),
				release: make(chan struct{}),
			}
			g, _ := errgroup.WithContext(t.Context())
			g.Go(func() error {
				_, err := agent.EditTool().OnInvoke(holderCtx, &agent.RunContext{Root: root}, `{"filePath":"hold.txt","new":"held"}`)
				return err
			})
			<-holderCtx.held

			waiterCtx, cancelWaiter := context.WithCancel(t.Context())
			defer cancelWaiter()
			done := make(chan error, 1)
			go func() {
				_, err := agent.EditTool().OnInvoke(waiterCtx, &agent.RunContext{Root: root}, `{"filePath":"other.txt","new":"x"}`)
				done <- err
			}()
			synctest.Wait()
			blocked := len(done) == 0
			cancelWaiter()
			synctest.Wait()
			cancelled := len(done) == 1
			close(holderCtx.release)
			require.NoError(t, g.Wait())
			require.True(t, blocked, "edit must be waiting for the root gate before cancellation")
			require.True(t, cancelled, "cancelled edit must return while the gate is still held")
			require.ErrorIs(t, <-done, context.Canceled)
		})
	})

	t.Run("serializes concurrent edits across distinct roots for same directory", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "counter.txt"), "start\nEND\n")
		rootA := openTestRoot(t, dir)
		rootB := openTestRoot(t, dir)

		const workers = 8
		const perWorker = 10
		g, gctx := errgroup.WithContext(t.Context())
		for w := range workers {
			root := rootA
			if w%2 == 1 {
				root = rootB
			}
			g.Go(func() error {
				for i := range perWorker {
					marker := string(rune('A'+w)) + "-" + string(rune('0'+i))
					args := marshalEditArgs(t, map[string]any{
						"filePath": "counter.txt",
						"old":      "END\n",
						"new":      marker + "\nEND\n",
					})
					if _, err := agent.EditTool().OnInvoke(gctx, &agent.RunContext{Root: root}, args); err != nil {
						return err
					}
				}
				return nil
			})
		}
		require.NoError(t, g.Wait())

		got, err := os.ReadFile(filepath.Join(dir, "counter.txt"))
		require.NoError(t, err)
		lines := strings.Split(strings.TrimSuffix(string(got), "\n"), "\n")
		require.Len(t, lines, 2+workers*perWorker)
	})

	t.Run("e2e local edit", func(t *testing.T) {
		skipE2EInShortMode(t)
		baseURL := requireE2EEnv(t, aiBaseURLEnv)
		ctx, cancel := e2eContext(t)
		defer cancel()

		client := newLocalE2EClient(t, ctx, baseURL)
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "notes.txt"), "placeholder\n")
		writeTestFile(t, filepath.Join(dir, "config.txt"), "mode=draft\nmarker=OLD_VALUE\n")
		root := openTestRoot(t, dir)

		ag := &agent.Agent{
			Name:         "Edit E2E",
			Instructions: "Use grep, read, and edit tools to inspect and update files inside your workspace, then report done.",
			Model:        client,
			Root:         root,
			Tools:        []agent.Tool{agent.GrepTool(), agent.ReadTool(), agent.EditTool()},
			ModelSettings: agent.ModelSettings{
				Temperature: new(0.0),
				MaxTokens:   new(512),
			},
		}

		prompt := "1) Find the file containing OLD_VALUE and replace OLD_VALUE with SAFEAGENT_E2E_EDIT_9152 using edit. " +
			"2) Create a new file named created.txt containing exactly SAFEAGENT_E2E_CREATED_6043 using edit without old."
		result, err := (&agent.Runner{MaxTurns: 8}).Run(ctx, ag, prompt)

		require.NoError(t, err)
		var usedEdit bool
		for _, item := range result.NewItems {
			if call, ok := item.(agent.ToolCall); ok && call.Name == "edit" {
				usedEdit = true
				break
			}
		}
		require.True(t, usedEdit, "expected model to invoke the edit tool")

		cfgBytes, err := os.ReadFile(filepath.Join(dir, "config.txt"))
		require.NoError(t, err)
		require.Equal(t, "mode=draft\nmarker=SAFEAGENT_E2E_EDIT_9152\n", string(cfgBytes))

		createdBytes, err := os.ReadFile(filepath.Join(dir, "created.txt"))
		require.NoError(t, err)
		require.Contains(t, string(createdBytes), "SAFEAGENT_E2E_CREATED_6043")
	})
}

type editTempSwapCtx struct {
	context.Context
	swap  func(string)
	dir   string
	watch string
	once  sync.Once
}

func (c *editTempSwapCtx) Err() error {
	entries, err := os.ReadDir(c.dir)
	if err != nil {
		return c.Context.Err()
	}
	for _, e := range entries {
		if e.Name() == c.watch || strings.HasPrefix(e.Name(), ".edit.tmp.") {
			c.once.Do(func() { c.swap(filepath.Join(c.dir, e.Name())) })
			break
		}
	}
	return c.Context.Err()
}

type editPreOpenSwapCtx struct {
	context.Context
	dir   string
	calls atomic.Int64
	once  sync.Once
}

func (c *editPreOpenSwapCtx) Err() error {
	// Invoke order: (1) invokeEditTool entry, (2) post-lock before updateEditFile,
	// (3) inside readEditTarget immediately after Lstat and before openReadOnlyNonBlocking.
	if c.calls.Add(1) >= 3 {
		target := filepath.Join(c.dir, "swap.txt")
		c.once.Do(func() {
			if os.Remove(target) == nil {
				_ = os.Symlink("other.txt", target)
			}
		})
	}
	return c.Context.Err()
}

type editGateHoldCtx struct {
	context.Context
	dir     string
	once    sync.Once
	held    chan struct{}
	release chan struct{}
}

func (c *editGateHoldCtx) Err() error {
	if _, err := os.Lstat(filepath.Join(c.dir, "hold.txt")); err == nil {
		c.once.Do(func() { close(c.held) })
		<-c.release
	}
	return c.Context.Err()
}
