package agent_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/DavidNix/safeagent/go/agent"
	"github.com/stretchr/testify/require"
)

func TestReadTool(t *testing.T) {
	t.Parallel()

	invoke := func(t *testing.T, root *os.Root, arguments string) (string, error) {
		t.Helper()
		return agent.ReadTool().OnInvoke(t.Context(), &agent.RunContext{Root: root}, arguments)
	}

	t.Run("reads a text file with line numbers", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "line one\nline two")
		root := openTestRoot(t, dir)

		tool := agent.ReadTool()
		require.Equal(t, "read", tool.Name)
		require.NotNil(t, tool.OnInvoke)

		out, err := tool.OnInvoke(t.Context(), &agent.RunContext{Root: root}, `{"filePath":"a.txt"}`)
		require.NoError(t, err)
		require.Equal(t, "1: line one\n2: line two", out)
	})

	t.Run("lists a directory", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "b.txt"), "b")
		writeTestFile(t, filepath.Join(dir, "a.txt"), "a")
		require.NoError(t, os.Mkdir(filepath.Join(dir, "sub"), 0o700))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"."}`)
		require.NoError(t, err)
		require.Equal(t, "a.txt\nb.txt\nsub/", out)
	})

	t.Run("quotes misleading names in directory listings", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("Windows does not allow newlines or quotes in filenames")
		}
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "b\nc"), "")
		writeTestFile(t, filepath.Join(dir, "\"file\""), "")
		writeTestFile(t, filepath.Join(dir, "a"), "")
		out, err := invoke(t, openTestRoot(t, dir), `{"filePath":"."}`)
		require.NoError(t, err)
		require.Equal(t, `"\"file\""`+"\na\n"+`"b\nc"`, out)
	})

	t.Run("quotes misleading names in filesystem errors", func(t *testing.T) {
		_, err := invoke(t, openTestRoot(t, t.TempDir()), `{"filePath":"missing\nextra"}`)
		require.Error(t, err)
		require.NotContains(t, err.Error(), "\n")
	})

	t.Run("paginates a file with offset and limit", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "l1\nl2\nl3\nl4\nl5")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"a.txt","offset":2,"limit":2}`)
		require.NoError(t, err)
		require.Equal(t, "2: l2\n3: l3", out)
	})

	t.Run("truncates a file at the default limit", func(t *testing.T) {
		lines := make([]string, 2005)
		for i := range lines {
			lines[i] = fmt.Sprintf("line %d", i+1)
		}
		content := strings.Join(lines, "\n")
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "big.txt"), content)
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"big.txt"}`)
		require.NoError(t, err)
		require.Equal(t, renderLines(content, 1, 2000), out)
		require.Equal(t, 2000, strings.Count(out, "\n")+1)
	})

	t.Run("paginates a directory listing", func(t *testing.T) {
		dir := t.TempDir()
		for _, name := range []string{"e.txt", "d.txt", "c.txt", "b.txt", "a.txt"} {
			writeTestFile(t, filepath.Join(dir, name), name)
		}
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":".","offset":2,"limit":2}`)
		require.NoError(t, err)
		require.Equal(t, "b.txt\nc.txt", out)
	})

	t.Run("follows an in-root symlink", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "target.txt"), "target data")
		require.NoError(t, os.Symlink("target.txt", filepath.Join(dir, "link.txt")))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"link.txt"}`)
		require.NoError(t, err)
		require.Equal(t, "1: target data", out)
	})

	t.Run("reads eligible in-root dot paths", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, ".env"), "KEY=value")
		require.NoError(t, os.Mkdir(filepath.Join(dir, ".git"), 0o700))
		writeTestFile(t, filepath.Join(dir, ".git", "config"), "[core]\n\trepositoryformatversion = 0")
		root := openTestRoot(t, dir)

		envOut, err := invoke(t, root, `{"filePath":".env"}`)
		require.NoError(t, err)
		require.Equal(t, "1: KEY=value", envOut)

		gitOut, err := invoke(t, root, `{"filePath":".git/config"}`)
		require.NoError(t, err)
		require.Equal(t, "1: [core]\n2: \trepositoryformatversion = 0", gitOut)
	})

	t.Run("rejects traversal escaping the root", func(t *testing.T) {
		dir := t.TempDir()
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"filePath":"../outside.txt"}`)
		require.Error(t, err)
		require.NotContains(t, err.Error(), dir)
	})

	t.Run("rejects absolute paths", func(t *testing.T) {
		dir := t.TempDir()
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, fmt.Sprintf(`{"filePath":%q}`, filepath.Join(dir, "a.txt")))
		require.Error(t, err)
		require.NotContains(t, err.Error(), dir)
	})

	t.Run("rejects a symlink escaping the root", func(t *testing.T) {
		rootDir := t.TempDir()
		outside := t.TempDir()
		writeTestFile(t, filepath.Join(outside, "secret.txt"), "secret")
		require.NoError(t, os.Symlink(filepath.Join(outside, "secret.txt"), filepath.Join(rootDir, "escape.txt")))
		root := openTestRoot(t, rootDir)

		_, err := invoke(t, root, `{"filePath":"escape.txt"}`)
		require.Error(t, err)
		require.NotContains(t, err.Error(), outside)
	})

	t.Run("redacts relative root path and preserves in-root subpath on errors", func(t *testing.T) {
		cwd, err := os.Getwd()
		require.NoError(t, err)
		base := t.TempDir()
		secretDir := filepath.Join(base, "secret-root")
		require.NoError(t, os.MkdirAll(filepath.Join(secretDir, "sub"), 0o700))
		rel, err := filepath.Rel(cwd, secretDir)
		require.NoError(t, err)
		root := openTestRoot(t, rel)

		_, err = invoke(t, root, `{"filePath":"sub/missing.txt"}`)
		require.Error(t, err)
		require.NotContains(t, err.Error(), "secret-root")
		require.Contains(t, err.Error(), "sub/missing.txt")
	})

	t.Run("rejects binary content", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "bin.dat"), []byte{0x00, 0xff, 0xfe, 0x01}, 0o600))
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"filePath":"bin.dat"}`)
		require.EqualError(t, err, `read "bin.dat": not valid UTF-8 text`)
	})

	t.Run("rejects unknown argument fields", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"filePath":"a.txt","bogus":1}`)
		require.EqualError(t, err, `parse read tool arguments: json: unknown field "bogus"`)
	})

	t.Run("rejects an offset below one", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"filePath":"a.txt","offset":0}`)
		require.EqualError(t, err, "read tool offset must be at least 1")
	})

	t.Run("rejects a limit below one", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"filePath":"a.txt","limit":0}`)
		require.EqualError(t, err, "read tool limit must be at least 1")
	})

	t.Run("honors context cancellation", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "hello")
		root := openTestRoot(t, dir)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := agent.ReadTool().OnInvoke(ctx, &agent.RunContext{Root: root}, `{"filePath":"a.txt"}`)
		require.ErrorIs(t, err, context.Canceled)
	})

	t.Run("rejects a closed root", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "hello")
		root := openTestRoot(t, dir)
		require.NoError(t, root.Close())

		_, err := invoke(t, root, `{"filePath":"a.txt"}`)
		require.ErrorIs(t, err, os.ErrClosed)
	})

	t.Run("rejects a limit above the maximum", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"filePath":"a.txt","limit":10001}`)
		require.EqualError(t, err, "read tool limit must be at most 10000")
	})

	t.Run("rejects a maximum integer limit without allocating", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())

		_, err := invoke(t, root, `{"filePath":"a.txt","limit":9223372036854775807}`)
		require.EqualError(t, err, "read tool limit must be at most 10000")
	})

	t.Run("handles a maximum integer offset", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "hello")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"a.txt","offset":9223372036854775807}`)
		require.NoError(t, err)
		require.Empty(t, out)
	})

	t.Run("bounds a huge single-line file", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "huge.txt"), strings.Repeat("x", 4<<20))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"huge.txt"}`)
		require.NoError(t, err)
		require.Contains(t, out, "1: ")
		require.LessOrEqual(t, len(out), (1<<20)+8)
		require.Less(t, len(out), 4<<20)
	})

	t.Run("bounds an oversized multi-line file", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "big.txt"), strings.Repeat("x\n", 3<<20))
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"big.txt"}`)
		require.NoError(t, err)
		require.Equal(t, 2000, strings.Count(out, "\n")+1)
		require.LessOrEqual(t, len(out), (1<<20)+8)
	})

	t.Run("bounds an oversized directory listing", func(t *testing.T) {
		dir := t.TempDir()
		for i := range 10001 {
			writeTestFile(t, filepath.Join(dir, fmt.Sprintf("f%04d.txt", i)), "")
		}
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"."}`)
		require.NoError(t, err)
		require.Equal(t, 2000, strings.Count(out, "\n")+1)

		out, err = invoke(t, root, `{"filePath":".","offset":10001}`)
		require.NoError(t, err)
		require.Empty(t, out)
	})

	t.Run("caps directory name bytes within a batch", func(t *testing.T) {
		dir := t.TempDir()
		const size = 250
		const count = (1 << 20) / size
		for i := range count + 1 {
			writeTestFile(t, filepath.Join(dir, fmt.Sprintf("%0250d", i)), "")
		}
		out, err := invoke(t, openTestRoot(t, dir), `{"filePath":".","limit":10000}`)
		require.NoError(t, err)
		require.Equal(t, count, strings.Count(out, "\n")+1)
	})

	t.Run("rejects a valid-UTF-8 binary file", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "bin.txt"), "a\x00b\x01c")
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"filePath":"bin.txt"}`)
		require.EqualError(t, err, `read "bin.txt": binary content`)
	})

	t.Run("rejects a fifo without a writer", func(t *testing.T) {
		dir := t.TempDir()
		createFIFO(t, filepath.Join(dir, "pipe"))
		root := openTestRoot(t, dir)

		_, err := invoke(t, root, `{"filePath":"pipe"}`)
		require.EqualError(t, err, `read "pipe": not a regular file`)
	})

	t.Run("renders an empty file as empty", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "empty.txt"), "")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"empty.txt"}`)
		require.NoError(t, err)
		require.Empty(t, out)
	})

	t.Run("preserves a single blank line", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "blank"), "\n")
		out, err := invoke(t, openTestRoot(t, dir), `{"filePath":"blank"}`)
		require.NoError(t, err)
		require.Equal(t, "1: ", out)
	})

	t.Run("does not emit a phantom line for a trailing newline", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "line one\n")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"a.txt"}`)
		require.NoError(t, err)
		require.Equal(t, "1: line one", out)
	})

	t.Run("preserves internal blank lines", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "one\n\ntwo\n")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"a.txt"}`)
		require.NoError(t, err)
		require.Equal(t, "1: one\n2: \n3: two", out)
	})

	t.Run("preserves trailing blank line before final newline", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "one\n\ntwo\n\n")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"a.txt"}`)
		require.NoError(t, err)
		require.Equal(t, "1: one\n2: \n3: two\n4: ", out)
	})

	t.Run("paginates past the end of a file", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "one\ntwo")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"a.txt","offset":3,"limit":5}`)
		require.NoError(t, err)
		require.Empty(t, out)
	})

	t.Run("clamps a limit past the end of a file", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "a.txt"), "one\ntwo")
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"a.txt","offset":2,"limit":10}`)
		require.NoError(t, err)
		require.Equal(t, "2: two", out)
	})

	t.Run("drops only the multibyte rune that straddles the byte cap", func(t *testing.T) {
		dir := t.TempDir()
		// A valid 4-byte rune straddles the 1 MiB read cap.
		prefix := strings.Repeat("a", 1<<20-2)
		content := prefix + "🎉"
		writeTestFile(t, filepath.Join(dir, "cap.txt"), content)
		root := openTestRoot(t, dir)

		out, err := invoke(t, root, `{"filePath":"cap.txt"}`)
		require.NoError(t, err)
		require.Equal(t, len("1: ")+len(prefix), len(out))
		require.Equal(t, "1: "+prefix, out)
	})

	t.Run("cancellation aborts a read in progress", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "big.txt"), strings.Repeat("x", 256<<10))
		root := openTestRoot(t, dir)

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		// Let validation and the first chunk complete before cancellation.
		inProgress := &cancelReadContext{Context: ctx, cancel: cancel}
		out, err := agent.ReadTool().OnInvoke(inProgress, &agent.RunContext{Root: root}, `{"filePath":"big.txt"}`)
		require.ErrorIs(t, err, context.Canceled)
		require.Empty(t, out)
	})

	t.Run("rejects malformed arguments", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())
		tests := []struct {
			name      string
			arguments string
			err       string
		}{
			{name: "duplicate key", arguments: `{"filePath":"a","file\u0050ath":"b"}`, err: `parse read tool arguments: duplicate field "filePath"`},
			{name: "case alias", arguments: `{"filePath":"a","FILEPATH":"b"}`, err: `parse read tool arguments: json: unknown field "FILEPATH"`},
			{name: "repeated limit", arguments: `{"filePath":"a","limit":1,"limit":2}`, err: `parse read tool arguments: duplicate field "limit"`},
			{name: "null object", arguments: `null`, err: `parse read tool arguments: arguments must be a JSON object`},
			{name: "array object", arguments: `[1,2]`, err: `parse read tool arguments: arguments must be a JSON object`},
			{name: "missing filePath", arguments: `{"offset":1}`, err: `read tool filePath is required`},
			{name: "null filePath", arguments: `{"filePath":null}`, err: `read tool filePath is required`},
			{name: "empty filePath", arguments: `{"filePath":""}`, err: `read tool filePath is required`},
			{name: "null offset", arguments: `{"filePath":"a.txt","offset":null}`, err: `parse read tool arguments: must be an integer, not null`},
			{name: "null limit", arguments: `{"filePath":"a.txt","limit":null}`, err: `parse read tool arguments: must be an integer, not null`},
			{name: "trailing JSON", arguments: `{"filePath":"a.txt"} {"filePath":"b.txt"}`, err: `parse read tool arguments: invalid character '{' after top-level value`},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				_, err := invoke(t, root, tt.arguments)
				require.EqualError(t, err, tt.err)
			})
		}
	})

	t.Run("rejects malformed Unicode without selecting a replacement filename", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "�"), "replacement")
		root := openTestRoot(t, dir)
		for _, args := range []string{
			`{"filePath":"` + "\xff" + `"}`,
			`{"filePath":"\ud800"}`,
			`{"filePath":"\udc00"}`,
		} {
			_, err := invoke(t, root, args)
			require.EqualError(t, err, "parse read tool arguments: invalid Unicode")
		}

		writeTestFile(t, filepath.Join(dir, "🎉"), "valid")
		for _, args := range []string{`{"filePath":"🎉"}`, `{"filePath":"\ud83c\udf89"}`} {
			out, err := invoke(t, root, args)
			require.NoError(t, err)
			require.Equal(t, "1: valid", out)
		}
		out, err := invoke(t, root, `{"filePath":"\ufffd"}`)
		require.NoError(t, err)
		require.Equal(t, "1: replacement", out)
	})

	t.Run("rejects oversized raw arguments", func(t *testing.T) {
		root := openTestRoot(t, t.TempDir())
		oversized := `{"filePath":"` + strings.Repeat("a", (64<<10)+1) + `"}`

		_, err := invoke(t, root, oversized)
		require.EqualError(t, err, "read tool arguments exceed 65536 bytes")
	})

	t.Run("requires an active run context root", func(t *testing.T) {
		tool := agent.ReadTool()
		args := `{"filePath":"a.txt"}`

		_, err := tool.OnInvoke(t.Context(), nil, args)
		require.EqualError(t, err, "read tool requires an active Root")

		_, err = tool.OnInvoke(t.Context(), &agent.RunContext{}, args)
		require.EqualError(t, err, "read tool requires an active Root")
	})

	t.Run("e2e local read", func(t *testing.T) {
		skipE2EInShortMode(t)
		baseURL := requireE2EEnv(t, aiBaseURLEnv)
		ctx, cancel := e2eContext(t)
		defer cancel()

		client := newLocalE2EClient(t, ctx, baseURL)
		dir := t.TempDir()
		writeTestFile(t, filepath.Join(dir, "secret.txt"), "header=ignore\nmarker=SAFEAGENT_E2E_READ_7391\n")
		root := openTestRoot(t, dir)

		ag := &agent.Agent{
			Name:         "Read E2E",
			Instructions: "Use the read tool to inspect files and answer concisely.",
			Model:        client,
			Root:         root,
			Tools:        []agent.Tool{agent.ReadTool()},
			ModelSettings: agent.ModelSettings{
				Temperature: new(0.0),
				MaxTokens:   new(256),
			},
		}

		result, err := (&agent.Runner{MaxTurns: 5}).Run(ctx, ag, "Read secret.txt and return the exact value after marker=.")

		require.NoError(t, err)
		require.Contains(t, result.FinalOutput, "SAFEAGENT_E2E_READ_7391")
		var usedRead bool
		for _, item := range result.NewItems {
			if call, ok := item.(agent.ToolCall); ok && call.Name == "read" {
				usedRead = true
				break
			}
		}
		require.True(t, usedRead, "expected model to invoke the read tool")
	})
}

type cancelReadContext struct {
	context.Context
	cancel context.CancelFunc
	checks atomic.Int32
}

func (ctx *cancelReadContext) Err() error {
	if ctx.checks.Add(1) == 3 {
		ctx.cancel()
	}
	return ctx.Context.Err()
}

// openTestRoot opens an os.Root over dir and registers a cleanup that closes it.
func openTestRoot(t *testing.T, dir string) *os.Root {
	t.Helper()
	root, err := os.OpenRoot(dir)
	require.NoError(t, err)
	t.Cleanup(func() { _ = root.Close() })
	return root
}

// writeTestFile writes content into dir/<name> and returns dir.
func writeTestFile(t *testing.T, name, content string) string {
	t.Helper()
	require.NoError(t, os.WriteFile(name, []byte(content), 0o600))
	return filepath.Dir(name)
}

// renderLines renders content as line-numbered output, windowed to the given
// 1-based offset and limit. It mirrors the read tool's file output format.
func renderLines(content string, offset, limit int) string {
	lines := strings.Split(content, "\n")
	parts := make([]string, 0, limit)
	for i := offset - 1; i < len(lines) && len(parts) < limit; i++ {
		parts = append(parts, fmt.Sprintf("%d: %s", i+1, lines[i]))
	}
	return strings.Join(parts, "\n")
}
