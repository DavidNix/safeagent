package agent_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"unicode/utf8"

	"github.com/DavidNix/safeagent/go/agent"
	"github.com/stretchr/testify/require"
)

// GrepTool searches eligible text files under the agent's root for the Go
// regular expression in "pattern". Output is one line per match in the form
// "<root-relative path>:<line>: <preview>", sorted deterministically by path
// then line. "path" defaults to "." and may be a file or directory; "include"
// is an optional glob matched against each file's base name. Results are capped
// at 100 matches and each preview at 2,000 characters without splitting UTF-8.
func TestGrepTool(t *testing.T) {
	t.Parallel()

	invoke := func(t *testing.T, root *os.Root, arguments string) (string, error) {
		t.Helper()
		return agent.GrepTool().OnInvoke(t.Context(), &agent.RunContext{Root: root}, arguments)
	}

	t.Run("registers the tool and searches a file", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "hello world\nnothing here")
		root := openTestRoot(t, dir)

		tool := agent.GrepTool()
		require.Equal(t, "grep", tool.Name)
		require.NotNil(t, tool.OnInvoke)

		out, err := invoke(t, root, `{"pattern":"hello"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:1: hello world", out)
	})

	t.Run("searches a directory recursively with deterministic ordering", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "b.txt"), "needle two")
		require.NoError(t, os.Mkdir(filepath.Join(dir, "sub"), 0o700))
		writeTestFile(t, filepath.Join(dir, "sub", "c.txt"), "needle three")
		writeTestFile(t, filepath.Join(dir, "a.txt"), "needle one")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:1: needle one\nb.txt:1: needle two\nsub/c.txt:1: needle three", out)
	})

	t.Run("quotes paths that would forge additional matches", func(t *testing.T) {
		if os.PathSeparator == '\\' {
			t.Skip("Windows forbids control characters and quotes in file names")
		}
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "fake\nnext.txt"), "needle")
		writeTestFile(t, filepath.Join(dir, `"fake\nnext.txt"`), "needle")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle"}`)
		require.NoError(t, err)
		require.Equal(t, `"\"fake\\nnext.txt\"":1: needle`+"\n"+`"fake\nnext.txt":1: needle`, out)
	})

	t.Run("matches a pattern within a file line and multiple lines", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "alpha beta\ngamma\nbeta delta")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"beta"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:1: alpha beta\na.txt:3: beta delta", out)
	})

	t.Run("searches a path that points to a directory", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "sub"), 0o700))
		writeTestFile(t, filepath.Join(dir, "sub", "a.txt"), "needle here")
		writeTestFile(t, filepath.Join(dir, "top.txt"), "needle too")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle","path":"sub"}`)
		require.NoError(t, err)
		require.Equal(t, "sub/a.txt:1: needle here", out)
	})

	t.Run("defaults path to the root", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "default path match")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"match"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:1: default path match", out)
	})

	t.Run("normalizes uncleaned root-relative paths", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "needle root")
		require.NoError(t, os.Mkdir(filepath.Join(dir, "sub"), 0o700))
		writeTestFile(t, filepath.Join(dir, "sub", "b.txt"), "needle sub")
		root := openTestRoot(t, dir)

		for _, tc := range []struct {
			path string
			want string
		}{
			{path: "./", want: "a.txt:1: needle root\nsub/b.txt:1: needle sub"},
			{path: "./a.txt", want: "a.txt:1: needle root"},
			{path: "sub/", want: "sub/b.txt:1: needle sub"},
			{path: "sub//b.txt", want: "sub/b.txt:1: needle sub"},
		} {
			out, err := invoke(t, root, fmt.Sprintf(`{"pattern":"needle","path":%q}`, tc.path))
			require.NoError(t, err, "path %q", tc.path)
			require.Equal(t, tc.want, out, "path %q", tc.path)
		}
	})

	t.Run("rejects parent components before cleaning the path", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "needle")
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"pattern":"needle","path":"missing/../a.txt"}`)
		require.EqualError(t, err, `grep "a.txt": parent path components are not allowed`)
	})

	t.Run("rejects NUL bytes before cleaning the path", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"pattern":"needle","path":"bad\u0000/.."}`)
		require.EqualError(t, err, "grep tool path contains a NUL byte")
	})

	t.Run("filters files by an include glob recursively", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.go"), "needle in go")
		writeTestFile(t, filepath.Join(dir, "b.txt"), "needle in txt")
		require.NoError(t, os.Mkdir(filepath.Join(dir, "sub"), 0o700))
		writeTestFile(t, filepath.Join(dir, "sub", "c.txt"), "needle nested")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle","include":"*.txt"}`)
		require.NoError(t, err)
		require.Equal(t, "b.txt:1: needle in txt\nsub/c.txt:1: needle nested", out)
	})

	t.Run("returns no output when nothing matches", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "no keywords here")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"absent"}`)
		require.NoError(t, err)
		require.Empty(t, out)
	})

	t.Run("rejects an invalid regular expression", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"pattern":"["}`)
		require.Error(t, err)
		require.ErrorContains(t, err, "invalid regexp")
	})

	t.Run("rejects oversized basename globs before walking", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())
		args := `{"pattern":"needle","include":"` + strings.Repeat("a", 1025) + `"}`

		_, err := invoke(t, root, args)
		require.EqualError(t, err, "grep tool include exceeds 1024 bytes")
	})

	t.Run("rejects an invalid include glob", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"pattern":"x","include":"["}`)
		require.Error(t, err)
		require.ErrorContains(t, err, "invalid include glob")
	})

	t.Run("caps matches at 100", func(t *testing.T) {
		dir := t.TempDir()
		lines := make([]string, 150)
		for i := range lines {
			lines[i] = "needle"
		}
		writeTestFile(t, filepath.Join(dir, "a.txt"), strings.Join(lines, "\n"))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle"}`)
		require.NoError(t, err)
		require.Equal(t, 100, strings.Count(out, "\n")+1)
	})

	t.Run("truncates a preview at 2000 characters without splitting UTF-8", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), strings.Repeat("界", 3000))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"界"}`)
		require.NoError(t, err)
		require.True(t, strings.HasPrefix(out, "a.txt:1: "), "unexpected output: %q", out)
		preview := strings.TrimPrefix(out, "a.txt:1: ")
		require.True(t, utf8.ValidString(preview), "preview splits a UTF-8 rune")
		require.LessOrEqual(t, utf8.RuneCountInString(preview), 2000)
		require.Less(t, utf8.RuneCountInString(preview), 3000, "preview was not truncated")
	})

	t.Run("bounds a huge single-line file", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "huge.txt"), strings.Repeat("x", 4<<20))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"x"}`)
		require.NoError(t, err)
		require.True(t, strings.HasPrefix(out, "huge.txt:1: "), "unexpected output: %q", out)
		preview := strings.TrimPrefix(out, "huge.txt:1: ")
		require.LessOrEqual(t, utf8.RuneCountInString(preview), 2000)
		require.Less(t, len(out), 4<<20)
	})

	t.Run("matches a pattern beyond the retained line prefix", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), strings.Repeat("a", 17000)+"needle")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle"}`)
		require.NoError(t, err)
		require.True(t, strings.HasPrefix(out, "a.txt:1: "), "unexpected output: %q", out)
		require.Equal(t, 1, strings.Count(out, "\n")+1)
	})

	t.Run("does not falsely match an anchored pattern on a longer line", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), strings.Repeat("x", 100000))
		root := openTestRoot(t, dir)

		args, err := json.Marshal(map[string]string{"pattern": "^" + strings.Repeat("x", 2000) + "$"})
		require.NoError(t, err)
		out, err := invoke(t, root, string(args))
		require.NoError(t, err)
		require.Empty(t, out)
	})

	t.Run("anchors a pattern on a CRLF line", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "value\r\n")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"^value$"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:1: value", out)
	})

	t.Run("renders a CRLF preview without a carriage return", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "hello world\r\n")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"world"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:1: hello world", out)
		require.NotContains(t, out, "\r")
	})

	t.Run("treats a standalone carriage return as line content", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "a\rb\n")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"b"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:1: a\rb", out)

		anchored, err := invoke(t, root, `{"pattern":"^b$"}`)
		require.NoError(t, err)
		require.Empty(t, anchored)
	})

	t.Run("searches hidden and git-internal files", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, ".env"), "KEY=secret")
		require.NoError(t, os.Mkdir(filepath.Join(dir, ".git"), 0o700))
		writeTestFile(t, filepath.Join(dir, ".git", "config"), "[core]\nsecret=1")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"secret"}`)
		require.NoError(t, err)
		require.Equal(t, ".env:1: KEY=secret\n.git/config:2: secret=1", out)
	})

	t.Run("follows a file symlink within the root", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "target.txt"), "linked content")
		require.NoError(t, os.Symlink("target.txt", filepath.Join(dir, "link.txt")))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"linked"}`)
		require.NoError(t, err)
		require.Equal(t, "link.txt:1: linked content\ntarget.txt:1: linked content", out)
	})

	t.Run("does not follow a symlinked directory", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "inside"), 0o700))
		writeTestFile(t, filepath.Join(dir, "inside", "a.txt"), "needle here")
		require.NoError(t, os.Symlink("inside", filepath.Join(dir, "linkdir")))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle"}`)
		require.NoError(t, err)
		require.Equal(t, "inside/a.txt:1: needle here", out)
		require.NotContains(t, out, "linkdir")
	})

	t.Run("does not traverse a directly requested symlinked directory", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "real"), 0o700))
		writeTestFile(t, filepath.Join(dir, "real", "a.txt"), "needle here")
		require.NoError(t, os.Symlink("real", filepath.Join(dir, "linkdir")))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle","path":"linkdir"}`)
		require.NoError(t, err)
		require.Empty(t, out)

		outTrailing, err := invoke(t, root, `{"pattern":"needle","path":"linkdir/"}`)
		require.NoError(t, err)
		require.Empty(t, outTrailing)
	})

	t.Run("orders matches by path then numeric line", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "no\nneedle\nno\nno\nno\nno\nno\nno\nno\nneedle")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:2: needle\na.txt:10: needle", out)
	})

	t.Run("skips an excluded escaping symlink", func(t *testing.T) {
		rootDir := t.TempDir()
		outside := t.TempDir()
		writeTestFile(t, filepath.Join(outside, "secret.txt"), "needle secret")
		writeTestFile(t, filepath.Join(rootDir, "a.go"), "needle in go")
		require.NoError(t, os.Symlink(filepath.Join(outside, "secret.txt"), filepath.Join(rootDir, "escape.txt")))
		root := openTestRoot(t, rootDir)

		out, err := invoke(t, root, `{"pattern":"needle","include":"*.go"}`)
		require.NoError(t, err)
		require.Equal(t, "a.go:1: needle in go", out)
	})

	t.Run("rejects a symlink escaping the root", func(t *testing.T) {
		rootDir := t.TempDir()
		outside := t.TempDir()
		writeTestFile(t, filepath.Join(outside, "secret.txt"), "needle secret")
		require.NoError(t, os.Symlink(filepath.Join(outside, "secret.txt"), filepath.Join(rootDir, "escape.txt")))
		root := openTestRoot(t, rootDir)

		_, err := invoke(t, root, `{"pattern":"needle"}`)
		require.Error(t, err)
		require.NotContains(t, err.Error(), outside)
	})

	t.Run("rejects traversal escaping the root", func(t *testing.T) {
		dir := t.TempDir()
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"pattern":"x","path":"../outside.txt"}`)
		require.Error(t, err)
		require.NotContains(t, err.Error(), dir)
	})

	t.Run("rejects an absolute path", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "x")
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, fmt.Sprintf(`{"pattern":"x","path":%q}`, filepath.Join(dir, "a.txt")))
		require.Error(t, err)
		require.NotContains(t, err.Error(), dir)
	})

	t.Run("rejects invalid UTF-8 content", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "bad.dat"), []byte{0xff, 0xfe, 0x01}, 0o600))
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"pattern":"x"}`)
		require.Error(t, err)
		require.ErrorContains(t, err, "UTF-8")
	})

	t.Run("rejects valid-UTF-8 binary content", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "bin.txt"), "a\x00b\x01c")
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"pattern":"a"}`)
		require.EqualError(t, err, `grep "bin.txt": binary content`)
	})

	t.Run("rejects a fifo target without blocking", func(t *testing.T) {
		dir := t.TempDir()
		createFIFO(t, filepath.Join(dir, "pipe"))
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"pattern":"x","path":"pipe"}`)
		require.EqualError(t, err, `grep "pipe": not a regular file`)
	})

	t.Run("skips fifo symlinks during walks but rejects direct requests", func(t *testing.T) {
		dir := t.TempDir()
		createFIFO(t, filepath.Join(dir, "pipe"))
		require.NoError(t, os.Symlink("pipe", filepath.Join(dir, "link")))
		writeTestFile(t, filepath.Join(dir, "a.txt"), "needle")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:1: needle", out)

		_, err = invoke(t, root, `{"pattern":"needle","path":"link"}`)
		require.EqualError(t, err, `grep "link": not a regular file`)
	})

	t.Run("skips non-regular entries during a directory search", func(t *testing.T) {
		dir := t.TempDir()
		createFIFO(t, filepath.Join(dir, "pipe"))
		writeTestFile(t, filepath.Join(dir, "a.txt"), "needle here")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle"}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt:1: needle here", out)
	})

	t.Run("honors context cancellation", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "hello")
		root := openTestRoot(t, dir)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := agent.GrepTool().OnInvoke(ctx, &agent.RunContext{Root: root}, `{"pattern":"hello"}`)
		require.ErrorIs(t, err, context.Canceled)
	})

	t.Run("cancellation aborts a search in progress", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "big.txt"), strings.Repeat("needle line\n", 1<<16))
		root := openTestRoot(t, dir)

		ctx := &countingCancelCtx{Context: t.Context()}
		ctx.n.Store(500)

		out, err := agent.GrepTool().OnInvoke(ctx, &agent.RunContext{Root: root}, `{"pattern":"needle"}`)
		require.Error(t, err)
		require.ErrorIs(t, err, context.Canceled)
		require.Empty(t, out)
	})

	t.Run("rejects a null path", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"pattern":"x","path":null}`)
		require.EqualError(t, err, "parse grep tool arguments: must be a string, not null")
	})

	t.Run("rejects a null include", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"pattern":"x","include":null}`)
		require.EqualError(t, err, "parse grep tool arguments: must be a string, not null")
	})

	t.Run("rejects oversized and overly complex patterns", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		oversized, err := json.Marshal(map[string]string{"pattern": strings.Repeat("a", (4<<10)+1)})
		require.NoError(t, err)
		_, err = invoke(t, root, string(oversized))
		require.EqualError(t, err, "grep tool pattern exceeds 4096 bytes")

		_, err = invoke(t, root, `{"pattern":"((a{1000}){1000}){100}"}`)
		require.EqualError(t, err, "grep tool invalid regexp: error parsing regexp: invalid repeat count: `{1000}`")

		complexPattern, err := json.Marshal(map[string]string{"pattern": strings.Repeat("(a|b){20}", 80)})
		require.NoError(t, err)
		_, err = invoke(t, root, string(complexPattern))
		require.EqualError(t, err, "grep tool pattern exceeds complexity limit (4096 instructions)")
	})

	t.Run("bounds recursion through empty directories", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.MkdirAll(filepath.Join(dir, strings.Repeat("d/", 129)), 0o700))
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"pattern":"needle"}`)
		require.EqualError(t, err, "grep tool exceeds maximum search depth of 128")
	})

	t.Run("bounds total directory entries even when every file is excluded", func(t *testing.T) {
		if testing.Short() {
			t.Skip("requires 100,000 directory entries")
		}
		dir := t.TempDir()
		for i := range 10 {
			sub := filepath.Join(dir, fmt.Sprint(i))
			require.NoError(t, os.Mkdir(sub, 0o700))
			for j := range 10000 {
				writeTestFile(t, filepath.Join(sub, fmt.Sprint(j)), "")
			}
		}
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"pattern":"needle","include":"*.go"}`)
		require.EqualError(t, err, "grep tool search exceeds 100000 directory entries")
	})

	t.Run("rejects a file exceeding the per-file byte limit", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "too_big.txt"), strings.Repeat("a", (8<<20)+1))
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"pattern":"needle"}`)
		require.EqualError(t, err, `grep "too_big.txt": file exceeds 8388608 bytes`)
	})

	t.Run("rejects oversized raw arguments", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())
		oversized := `{"pattern":"` + strings.Repeat("a", (64<<10)+1) + `"}`

		_, err := invoke(t, root, oversized)
		require.EqualError(t, err, "grep tool arguments exceed 65536 bytes")
	})

	t.Run("orders file matches before subdirectory matches on same prefix", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "a"), 0o700))
		lines := make([]string, 100)
		for i := range lines {
			lines[i] = "needle"
		}
		writeTestFile(t, filepath.Join(dir, "a", "z.txt"), strings.Join(lines, "\n"))
		writeTestFile(t, filepath.Join(dir, "a.txt"), "needle in a.txt")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"pattern":"needle"}`)
		require.NoError(t, err)
		require.True(t, strings.HasPrefix(out, "a.txt:1: needle in a.txt"), "unexpected output: %q", out)
	})

	t.Run("requires an active run context root", func(t *testing.T) {
		tool := agent.GrepTool()
		args := `{"pattern":"x"}`

		_, err := tool.OnInvoke(t.Context(), nil, args)
		require.EqualError(t, err, "grep tool requires an active Root")

		_, err = tool.OnInvoke(t.Context(), &agent.RunContext{}, args)
		require.EqualError(t, err, "grep tool requires an active Root")
	})

	t.Run("rejects unknown argument fields", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"pattern":"x","bogus":1}`)
		require.EqualError(t, err, `parse grep tool arguments: json: unknown field "bogus"`)
	})

	t.Run("rejects malformed arguments", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())
		tests := []struct {
			name      string
			arguments string
			err       string
		}{
			{name: "null object", arguments: `null`, err: `parse grep tool arguments: arguments must be a JSON object`},
			{name: "array object", arguments: `[1,2]`, err: `parse grep tool arguments: arguments must be a JSON object`},
			{name: "missing pattern", arguments: `{"path":"."}`, err: `grep tool pattern is required`},
			{name: "null pattern", arguments: `{"pattern":null}`, err: `grep tool pattern is required`},
			{name: "empty pattern", arguments: `{"pattern":""}`, err: `grep tool pattern is required`},
			{name: "trailing JSON", arguments: `{"pattern":"x"} {"pattern":"y"}`, err: `parse grep tool arguments: invalid character '{' after top-level value`},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				_, err := invoke(t, root, tt.arguments)
				require.EqualError(t, err, tt.err)
			})
		}
	})

	t.Run("e2e local grep", func(t *testing.T) {
		skipE2EInShortMode(t)
		baseURL := requireE2EEnv(t, aiBaseURLEnv)
		ctx, cancel := e2eContext(t)
		defer cancel()

		client := newLocalE2EClient(t, ctx, baseURL)
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "unrelated line\n")
		require.NoError(t, os.Mkdir(filepath.Join(dir, "sub"), 0o700))
		writeTestFile(t, filepath.Join(dir, "sub", "target.txt"), "needle_key=SAFEAGENT_E2E_GREP_4829\n")
		root := openTestRoot(t, dir)

		ag := &agent.Agent{
			Name:         "Grep E2E",
			Instructions: "Use the grep tool to search files and answer concisely.",
			Model:        client,
			Root:         root,
			Tools:        []agent.Tool{agent.GrepTool()},
			ModelSettings: agent.ModelSettings{
				Temperature: new(0.0),
				MaxTokens:   new(256),
			},
		}

		result, err := (&agent.Runner{MaxTurns: 5}).Run(ctx, ag, "Search for needle_key and return the exact value after needle_key=.")

		require.NoError(t, err)
		require.Contains(t, result.FinalOutput, "SAFEAGENT_E2E_GREP_4829")
		var usedGrep bool
		for _, item := range result.NewItems {
			if call, ok := item.(agent.ToolCall); ok && call.Name == "grep" {
				usedGrep = true
				break
			}
		}
		require.True(t, usedGrep, "expected model to invoke the grep tool")
	})
}

// countingCancelCtx returns context.Canceled from Err once Err has been called
// more than n times, canceling deterministically mid-processing without any
// timing or scheduling dependence.
type countingCancelCtx struct {
	context.Context
	n atomic.Int64
}

func (c *countingCancelCtx) Err() error {
	if c.n.Add(-1) < 0 {
		return context.Canceled
	}
	return c.Context.Err()
}
