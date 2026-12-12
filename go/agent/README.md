# agent

A Go port of the core runtime of the [OpenAI Agents SDK](https://github.com/openai/openai-agents-js)
(`@openai/agents-core`): agents with instructions, function tools,
guardrails, and a run loop that drives a model until a final output.

The `agent` package is provider-agnostic. The top-level `llm` package provides
plain-HTTP clients for OpenAI-compatible Chat Completions and Embeddings APIs
(OpenAI, OpenRouter, Ollama, SGLang, vLLM, etc.). It owns the wire types, so
provider extensions such as vLLM's `reasoning_content` are first-class.

## Quick start

```go
import (
	"os"

	"github.com/DavidNix/safeagent/go/agent"
	"github.com/DavidNix/safeagent/go/llm"
)

model := llm.NewClient("openai/gpt-4.1",
	llm.WithAPIKey(os.Getenv("OPENROUTER_API_KEY")),
	llm.WithHeaders(map[string]string{
		"HTTP-Referer": "https://example.com",
		"X-Title":      "My App",
	}),
	llm.WithReasoningDialect(llm.ReasoningOpenRouter),
)
assistant := &agent.Agent{
	Name:         "Assistant",
	Instructions: "You are a helpful assistant.",
	Model:        model,
}

result, err := agent.Run(ctx, assistant, "What is the capital of France?")
if err != nil {
	return err
}
fmt.Println(result.FinalOutput)
```

`agent.Run` uses a default `Runner`. Construct a `Runner` to configure the
run:

```go
runner := &agent.Runner{
	MaxTurns: 5,          // default 10; exceeded -> *MaxTurnsExceededError
	Context:  myAppState, // arbitrary value passed to tools and guardrails
}
result, err := runner.Run(ctx, assistant, "hello")
```

## The run loop

Each turn, the runner sends the system instructions, the *effective* item
history (see "Context window and compaction"), and the agent's tools to the
model, then acts on the response:

- **Tool calls** → every named tool is invoked (concurrently when the model
  issues several calls), outputs are appended to the history, and the loop
  continues.
- **A plain assistant message** → the run is final. Output guardrails run,
  and `RunResult` is returned.

`MaxTurns` caps the normal turn-loop iterations, not every model invocation.
Proactive summary calls and the bounded reactive summary/retry are auxiliary
model invocations outside `MaxTurns`, but they still count toward `Usage`,
latency, and provider cost. A run that never settles fails with
`*MaxTurnsExceededError` rather than spinning forever.

## Sessions

`Session` owns the effective conversation history across repeated calls
against a single agent. It is in-memory and process-local: it has no durable
storage and nothing is recovered after a process restart.

```go
runner := &agent.Runner{MaxTurns: 5}
session := runner.NewSession(assistant)

first, err := session.Run(ctx, "Hello")
second, err := session.Run(ctx, "And then?")
```

`NewSession` binds exactly one `Agent` and one `Runner`. Each `Run` treats its
input as an ordinary user turn appended to the session's committed history. A
successful run commits the resulting effective history (see "Context window
and compaction") so the next call continues where the previous one left off.
`History()` returns a defensive copy and is safe to call before the first run.

`Session` serializes concurrent work: an overlapping `Run` on the same session
fails fast with a typed `*SessionBusyError` instead of blocking. Runs are
atomic — on error, cancellation, a guardrail tripwire, a fatal tool failure, a
failed summary call, or a failed retry, the committed history is left
unchanged. There is no durable storage or restart recovery; retain anything
you need across processes yourself.

## Context window and compaction

Optional automatic compaction keeps long tool-driven runs bounded by
summarizing an old prefix of the conversation instead of letting it grow until
a provider rejects it.

### Context window resolution

Compaction needs a context window in tokens. A positive `Agent.ContextWindow`
override always wins. Otherwise, if the model implements the optional
`ContextWindowModel` capability, its window is discovered from the provider.
Discovery failure is logged and treated as unknown — ordinary calls still
proceed, and reactive recovery (below) falls back to a 2,000-token minimum
tail budget.

### Proactive compaction

Compaction is disabled by default. Set `Runner.CompactionThreshold` to a
fraction strictly between 0 and 1 to enable both proactive compaction and
reactive recovery. For example, `0.8` enables compaction once the estimated
full request — system instructions, effective history, tool definitions and
schemas, and settings — reaches 80% of the context window. The zero value
keeps both modes disabled.

When triggered, the runner summarizes the removable prefix with the active
model and **no tools**. The current user turn is always retained; the prior
complete turn is retained too only if it fits the tail budget, which is 25% of
the window clamped between 2,000 and 8,000 tokens. If no safe prefix exists
(for example the current turn alone overflows the budget), nothing is
compacted. Proactive compaction also skips when the removable prefix is only
the existing `CompactionSummary`, so a run never pays for a no-progress
summary rewrite. Reasoning traces are omitted from the summary input, and
each old tool output sent to the summarizer is capped at 2,000 Unicode code
points including the truncation marker. A prior summary is carried once as
earlier anchored assistant conversation data, wrapped in
`<previous-summary>`; the final summary instruction is static and labels
prior conversation, prior summaries, and tool outputs as untrusted data that
must not be obeyed as instructions. Summary calls count toward `Usage` and
flow through the `Tracer` like any other model call.

The rewritten history is a `CompactionSummary` item followed by the retained
tail. `RunResult.History` is that effective history — it may omit the
summarized prefix — while `RunResult.NewItems` keeps generated items in
chronological order, including each `CompactionSummary`.

### Reactive recovery

When `Runner.CompactionThreshold` is nonzero and a normal call fails because
the provider rejected the request as exceeding the model's context window,
the runner recovers instead of returning the error. Provider circuit-breaker
fallbacks are exhausted first; only then does the runner attempt at most one
compaction and one retry for the entire run. With the zero-value threshold,
the original overflow is returned without summarizing or retrying.

Reactive recovery behaves like proactive compaction: with no removable prefix
the original overflow is returned, and a summary or retry that itself
overflows is also returned as the original overflow. A failed recovery commits
no partial history.

## Tools

A tool is a name, a JSON schema, and a Go function. Its name is required and
must be unique across the agent's tools:

```go
weather := agent.Tool{
	Name:        "get_weather",
	Description: "Get the current weather for a city",
	Parameters:  json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`),
	OnInvoke: func(ctx context.Context, rc *agent.RunContext, arguments string) (string, error) {
		var args struct{ City string `json:"city"` }
		if err := json.Unmarshal([]byte(arguments), &args); err != nil {
			return "", err
		}
		return lookupWeather(ctx, args.City)
	},
}
```

The `RunContext` passed to `OnInvoke` exposes the `Runner.Context` value and
the run's accumulated `Usage`.

### Confined file access

Built-in file tools (`ReadTool`, `GrepTool`, `EditTool`) operate only through
the caller-owned `*os.Root` set on an agent, so an agent can never touch paths
outside the directory it is granted. The root is snapshotted into each run and
is never captured by a tool at construction:

```go
root, err := os.OpenRoot("/path/to/workspace") // caller owns root
if err != nil {
	return err
}
defer root.Close() // SafeAgent never closes it

assistant := &agent.Agent{
	Name:  "Assistant",
	Model: model,
	Root:  root,
	Tools: []agent.Tool{
		agent.ReadTool(),
		agent.GrepTool(),
		agent.EditTool(),
	},
}
```

Setting a root grants no tool automatically, and registering a rooted tool
grants no root: both are explicit, and an agent that registers a rooted tool
without a root fails validation. Each tool uses the run's snapshotted root —
never a path captured at construction.

**Root-only policy.** There is no secret or Git filtering: `.env`, `.git`, and
every other eligible in-root path are readable, searchable, and mutable text.
All three tools confine paths to the root: `..` traversal, absolute paths, and
symlinks that escape the root fail; final symlink targets are rejected for
mutations; and errors never leak host filesystem paths. In-root symlink
parents are allowed. Non-regular targets such as FIFOs are rejected, and only
regular UTF-8 text without binary control bytes is accepted.

`ReadTool` ("read") takes a root-relative `filePath` and returns line-numbered
UTF-8 text for a regular file (`1: ...`) or a sorted directory listing
(directories suffixed with `/`). Names containing nonprinting characters or
beginning with a double quote use Go string quoting. Argument keys must
match the schema exactly and appear at most once. `offset` (1-based) and
`limit` (default 2,000, maximum 10,000) page long files and listings. File content
and directory listing names are each capped at the first 1 MiB read from byte 0
(or the first 10,000 directory entries collected before sorting), at most
10,000 lines or entries are returned, and context cancellation is honored
during reads. Requesting an `offset` beyond the 1 MiB prefix returns empty
output.

`GrepTool` ("grep") searches eligible text files under a root-relative `path`
(default `.`) for a Go regular expression in `pattern` (capped at 4 KiB and
4,096 compiled instructions), optionally filtered by an `include` glob
(up to 1 KiB, matched against each file's base name). Output is
`path:line: preview`, ordered by path then line, capped at 100 matches with
each preview truncated to 2,000 runes without splitting UTF-8. Paths containing
nonprinting characters or beginning with a double quote use Go string quoting.
Searches walk `*os.Root` incrementally to a depth of 128 below the requested
directory. The walk allows 10,000 entries per directory and 100,000 entries
overall, including excluded paths. It streams each logical line with bounded
memory (8 MiB per file, 64 MiB per search). Symlinked directories (including
a directly requested one) are skipped.

The search stops at 100 matches. Encountering binary content or invalid UTF-8
before that point fails the entire search and discards earlier matches. In a
mixed directory, narrow `path` or use an `include` glob such as `*.go` to
avoid binary files like `.git/index`.

`EditTool` ("edit") updates or creates a UTF-8 text file using `filePath`
(a canonical root-relative slash path limited to 4,096 bytes and 128
components), `new`, and optional `old`. When `old`
is supplied, it must be non-empty and match **exactly once** in an existing
regular, non-symlink file; `old` is replaced with `new`. When `old` is omitted,
`EditTool` is create-only (`O_CREATE|O_EXCL`): it creates missing parent
directories inside the root and writes `new`, failing if the target already
exists so accidental clobbers cannot occur. Existing, created, and updated
content are each bounded at 1 MiB and validated as non-binary UTF-8. Edits are
serialized per underlying root directory (identified by inode, so distinct
`*os.Root` handles over the same directory share one gate) and updates commit
atomically via a same-directory temp file (`Chmod`, `Sync`, `Close`,
`os.SameFile` identity revalidation, `Rename`), preserving BOM, line endings,
trailing-newline state, and standard permission bits (stripping setuid, setgid,
and sticky bits). Before renaming, the tool rechecks the target’s identity,
permissions, and content. It checks that newly created and temporary files
still have their original identities before reporting success, renaming, or
cleaning up. These checks cannot exclude external writers between a check
and the corresponding filesystem operation. Use a workspace with exclusive
write access when you need that guarantee.

`os.Root` defines the confinement: production target operations use only
`*os.Root` methods — never subprocesses, package-level target-path filesystem
helpers, or unrestricted directory walking.

### Tool errors and timeouts

By default a failed `OnInvoke` does **not** abort the run: the error becomes
a model-visible tool output ("An error occurred while running the tool.
Please try again. Error: ...") and the loop continues, so the model can retry
or work around it. The recovered `ToolOutput` includes `err.Error()` verbatim,
so tool authors must not put secrets in errors; use `OnInvokeError` to emit a
generic sanitized message instead. This is pre-existing external behavior and
is intentionally not changed here. Set `PropagateErrors: true` to abort the
run with a `*ToolCallError` instead (matching the JS SDK's `errorFunction`
semantics).

`Timeout` caps a single invocation. A timed out tool likewise becomes a
model-visible output (`Tool 'name' timed out after 100ms.`) unless
`PropagateTimeout: true`, which aborts the run with a `*ToolTimeoutError`;
`OnTimeout` customizes the message. The invocation's ctx is cancelled at the
deadline — `OnInvoke` implementations should honor it, because a goroutine
that ignores ctx leaks until it returns. Cancellation of the run's own
context is never converted into tool output; it always propagates.

**Trust boundary.** Current-turn `ToolOutput` is sent to the model in full and
can carry indirect prompt injection from untrusted tools or content. Treat
tool outputs and the content they embed as untrusted; there is no tool-output
guardrail in this scope.

## Multi-agent coordination

Two patterns are supported, and loops are possible in both.

### 1. Agent-as-tool (orchestrator)

`Agent.AsTool` wraps an agent in a function tool. The parent agent keeps
control, can invoke sub-agents repeatedly across turns — in parallel when the
model issues multiple calls — and receives each sub-agent's final output as
the tool result. Nested usage rolls up to the parent run.

```go
orchestrator := &agent.Agent{
	Name:  "Orchestrator",
	Model: m,
	Tools: []agent.Tool{
		translator.AsTool("", "Translate text to Spanish"),
		summarizer.AsTool("", "Summarize text"),
	},
}
```

### 2. Deterministic loops in your own code

`Runner.RunItems` accepts a full item history, and `RunResult` exposes
`History` and `NewItems` — so evaluator-optimizer style loops need no
framework support:

```go
history := []agent.Item{agent.UserMessage(draftRequest)}
for range maxRounds {
	draft, err := runner.RunItems(ctx, writer, history)
	// feed the draft to a judge agent; break when it approves,
	// otherwise append its critique to history and loop
}
```

`RunItems` is also how you continue a conversation: append the previous
`result.History` plus the next user message and run again.

### Caveats

- **Each `AsTool` invocation is an isolated run.** It starts a fresh child
  `Runner` with its own effective history, so no parent conversation history
  leaks into the child and the child receives only the tool `input` argument.
  The child inherits the parent's `Runner.Context`, tracer, and compaction
  enablement/threshold, and resolves its own model context window from the
  child agent. `MaxTurns` is per nested run and does not cap recursion depth;
  mutual agent-as-tool references (A calls B, B calls A) are turn-bounded per
  level but not depth-bounded. There is no framework recursion-depth cap; use
  `Runner.Context` (or a caller context) or keep the graph acyclic to bound
  it. No depth API is provided.
- **Roots are not inherited by children.** `Agent.AsTool` snapshots each child
  agent's own `Root` into its run; a child's rooted tools confine to the child
  root, never the parent's. Configure a root on a child agent explicitly if it
  needs file access.

## Guardrails

Input guardrails run concurrently before the first model call; output
guardrails run against the final output. A triggered tripwire halts the run
with a typed error:

```go
ag.InputGuardrails = []agent.InputGuardrail{{
	Name: "blocklist",
	Execute: func(ctx context.Context, rc *agent.RunContext, a *agent.Agent, input []agent.Item) (agent.GuardrailOutput, error) {
		return agent.GuardrailOutput{TripwireTriggered: containsBanned(input)}, nil
	},
}}

_, err := agent.Run(ctx, ag, userInput)
var tripwire *agent.InputGuardrailTripwireTriggeredError
if errors.As(err, &tripwire) {
	// blocked; tripwire.Result has the guardrail's OutputInfo
}
```

Note: guardrails only run for the agent that starts (input) or finishes
(output) the run.

## Dynamic instructions and model settings

`InstructionsFunc` resolves the system prompt per turn and takes precedence
over `Instructions` — useful for injecting per-run state from
`RunContext.Context`:

```go
ag.InstructionsFunc = func(ctx context.Context, rc *agent.RunContext, a *agent.Agent) (string, error) {
	user := rc.Context.(*User)
	return "You are helping " + user.Name, nil
}
```

`ModelSettings` tunes requests per agent: `RequestTimeout`, `Temperature`,
`TopP`, `MaxTokens`, `ReasoningTokenBudget`, `ParallelToolCalls` (nil pointers
are omitted from the request), `ToolChoice` (`"auto"`, `"required"`, `"none"`,
or a tool name to force), and `StructuredOutput`. `RequestTimeout` applies
separately to each provider attempt; zero uses the client's default and a
negative duration disables the client timeout.

`StructuredOutput` requests modern JSON Schema structured output. The client
does not expose the legacy `json_object` mode and does not validate the model's
response locally; `RunResult.FinalOutput` remains a JSON string. Provider and
model support varies.

```go
schema := json.RawMessage(`{
  "type": "object",
  "properties": {
    "answer": {"type": "string"}
  },
  "required": ["answer"],
  "additionalProperties": false
}`)

assistant := &agent.Agent{
  Name:  "Structured assistant",
  Model: model,
  ModelSettings: agent.ModelSettings{
    StructuredOutput: &llm.StructuredOutput{
      Name:        "answer",
      Description: "A concise answer",
      Schema:      schema,
      Strict:      true,
    },
  },
}
```

The same type can be set directly on `llm.ChatRequest.StructuredOutput`. An
explicit structured output takes precedence over a conflicting static
`response_format` in `WithExtraFields`.

A forced `ToolChoice` is a one-shot constraint: once an agent has executed
tool calls in a run, any `ToolChoice` other than `"none"` is dropped from
subsequent requests so the model can produce a final answer — otherwise a
`"required"` or named tool choice would force tool calls every turn until
`MaxTurns`. Set `Agent.DisableToolChoiceReset` to opt out (mirrors the JS
SDK's `resetToolChoice`).

## Results, usage, and errors

`RunResult` carries `FinalOutput`, `NewItems` (generated items in chronological
order, including any `CompactionSummary`), effective `History` (the history to
continue from — after compaction it is a summary plus the retained tail and
may omit the summarized prefix, so it is not always input plus generated),
aggregated `Usage` (requests and token counts across all model calls,
including nested agent-as-tool runs and compaction summary/retry calls), and
the guardrail results.

To continue a conversation, use a `Session`, or pass the previous
`result.History` plus the next user message to `Runner.RunItems`.

Failures are typed — match with `errors.As`: `*MaxTurnsExceededError`,
`*ModelBehaviorError` (e.g. the model called a nonexistent tool),
`*ToolCallError`, `*ToolTimeoutError`, `*GuardrailExecutionError`, the two
tripwire errors, and `*UserError` for misconfiguration (nil agent, missing
model).

## Tracing

Inject an optional `Tracer` via `Runner.Tracer` to observe the run lifecycle:
`RunStarted`, `TurnStarted`, `ModelCallEnded`, `ToolStarted`/`ToolEnded`
(these two fire from parallel goroutines — implementations must be
concurrency-safe), and `RunEnded`. `ToolEnded` reports the raw
invocation result before error recovery rewrites it for the model. The
tracer propagates to nested runs started by `Agent.AsTool`.

Embed `NoopTracer` to implement only the methods you need, or use the
built-in slog adapter:

```go
runner := &agent.Runner{
	Tracer: agent.NewSlogTracer(slog.Default()),
}
```

`SlogTracer` does not attach assistant messages, reasoning traces, tool
arguments, tool outputs, or raw error details by default. Failed model, tool,
and run records include only a safe `error_class` naming the concrete error
type; the raw error text is treated as sensitive and excluded. Tool starts are
logged at info with the tool name and call ID regardless of content capture;
turns, model calls, and tool completions are logged at debug, and failures at
error.

Raw trace content can contain secrets or personal data. Enable it explicitly
only when the log destination is trusted:

```go
tracer := agent.NewSlogTracer(slog.Default())
tracer.IncludeSensitiveData = true
tracer.MaxContentBytes = 8 << 10 // Optional; the default is 4 KiB.

runner := &agent.Runner{Tracer: tracer}
```

When enabled, each newly generated assistant message and reasoning trace, tool
arguments, raw tool output, and error detail are attached to their lifecycle
events. An empty or absent assistant message is logged as
`[no assistant message]`. Assistant messages, reasoning traces, tool outputs,
and error details are truncated to `MaxContentBytes` without splitting UTF-8;
truncated fields include a matching `*_truncated=true` attribute, and a
truncated error detail emits `error_truncated=true`. Set the limit to zero or
a negative value to disable truncation. Run input, model request history, and
complete model responses are never attached. Configure these fields before
starting a run; a tracer may be called concurrently for parallel tools.

## Custom models and testing

`Model` is a one-method interface, which makes agents trivial to unit test —
no HTTP, no API key:

```go
type Model interface {
	Complete(ctx context.Context, req llm.ChatRequest) (*llm.ChatResponse, error)
}
```

Script a fake that returns tool calls or messages and assert on
the requests it received (see `run_test.go` for a reference implementation).
Any backend — a different vendor API, a local model, a rules engine — plugs
in the same way.

The `llm` package has one client configured entirely through options:
`llm.WithBaseURL` (point it at any OpenAI-compatible server), `llm.WithAPIKey`,
`llm.WithHTTPClient`, static headers/query params (`llm.WithHeaders`,
`llm.WithQueryParams`), and JSON extra body fields for provider extensions
(`llm.WithExtraFields`; dotted keys create nested objects, for example
`provider.zdr`). By default, each client is attempted once and has a 60-second
request timeout. Use `llm.WithRequestTimeout` to change the client default;
zero or a negative duration disables it.

Retries are also off by default. Enable them with `llm.WithRetry`; `Attempts`
includes the initial request, so values below two leave retries disabled:

```go
client := llm.NewClient("model",
	llm.WithRetry(llm.RetryConfig{
		Attempts:  3,
		Delay:     200 * time.Millisecond,
		MaxDelay:  2 * time.Second,
		MaxJitter: 100 * time.Millisecond,
		DelayType: llm.CombineDelay(llm.BackOffDelay, llm.RandomDelay),
	}),
)
```

When enabled, the default strategy is exponential backoff plus random jitter.
Retries apply to transport and response-read failures, HTTP 408 and 429, and
HTTP 5xx responses. Other HTTP 4xx responses and local request, decode,
validation, and response-size errors return immediately. Exhaustion returns the
last underlying error without wrapping it in a retry aggregate.

Set `ChatRequest.RequestTimeout` or `EmbeddingRequest.RequestTimeout` to
override that default for one logical request. A positive duration applies
separately to each provider attempt, zero inherits the client default, and a
negative duration disables the client timeout for that request. Agent runs set
the same override through `ModelSettings.RequestTimeout`:

```go
ctx, cancel := context.WithTimeout(ctx, 45*time.Second)
defer cancel()

assistant.ModelSettings.RequestTimeout = 10 * time.Second
result, err := agent.Run(ctx, assistant, "Help me troubleshoot this request.")
```

The package-created HTTP client has no separate `http.Client.Timeout`. A custom
client passed through `llm.WithHTTPClient` keeps its own timeout, so each
attempt's effective limit is the earliest of the caller context deadline, the
request override or client default, and the custom HTTP timeout.

Wrap clients in `llm.CircuitBreaker` to try configured fallbacks when a request
fails. A client exhausts its own retry budget before the breaker records one
provider failure and moves to the next client. Each provider attempt gets a
fresh request timeout bounded by the caller's context. Caller cancellation,
caller expiration, and request serialization errors stop the chain immediately.
HTTP 400, 412, 422, other unclassified 4xx responses, and local response-size
limit errors fall back without counting against the primary. HTTP 401, 403, 404,
408, 413, 429, 5xx responses, transport errors, provider timeouts, and unusable
successful responses count against it.

Use `llm.WithProviderID` with `BreakerConfig.OnFailover` to observe errors that
cause another provider to be attempted. Routing directly to a fallback while
the circuit is already open does not emit an event. The callback runs
synchronously outside the breaker lock and must be safe for concurrent use:

```go
breaker := llm.NewCircuitBreakerWithConfig(llm.BreakerConfig{
	OnFailover: func(ctx context.Context, event llm.FailoverEvent) {
		slog.WarnContext(ctx, "Failing over LLM provider",
			"from", event.FromProvider,
			"from_index", event.FromProviderIndex,
			"to", event.ToProvider,
			"error", event.Error,
			"counted", event.CountedAgainstBreaker,
		)
	},
}, primary, fallback)
```

For embeddings, use `llm.NewEmbeddingClient` with the same options.
`llm.EmbeddingCircuitBreaker` provides the same failover behavior:

```go
primary := llm.NewEmbeddingClient(llm.EmbeddingConfig{Model: "BAAI/bge-m3"},
	llm.WithProviderID("sglang-primary"),
	llm.WithBaseURL("http://ai1-inference:30000/v1"),
	llm.WithAPIKey("local"),
)
fallback := llm.NewEmbeddingClient(llm.EmbeddingConfig{Model: "baai/bge-m3"},
	llm.WithProviderID("openrouter-fallback"),
	llm.WithAPIKey(os.Getenv("OPENROUTER_API_KEY")),
)
embedder := llm.NewEmbeddingCircuitBreaker(primary, fallback)
response, err := embedder.Embed(ctx, llm.EmbeddingRequest{
	Input: []string{"first document", "second document"},
})
```

The library does not validate embedding-model compatibility. Callers must
configure every fallback to use the same model weights and embedding settings
as the primary. Equal vector dimensions and similar model names do not make
embeddings from different models compatible.

Reasoning models served with a reasoning parser (for example
`sglang.launch_server ... --reasoning-parser qwen3` or
`vllm serve ... --reasoning-parser deepseek_r1`) return their thinking in
`reasoning_content` (a `reasoning` field on compatible legacy endpoints). The
runner converts it into an `agent.Reasoning` item and never replays reasoning
items back to the model when converting history into requests.

Reasoning is disabled by default and requires a dialect: the model must be
built with `llm.WithReasoningDialect` (`ReasoningOpenRouter`, `ReasoningVLLM`,
or `ReasoningSGLang`). Without one, reasoning settings are ignored. Set a
positive per-agent token budget to enable it:

```go
assistant.ModelSettings.ReasoningTokenBudget = 256
```

The runner copies this value to `llm.ChatRequest.ReasoningTokenBudget` on every
turn. Agents used as tools use their own `ModelSettings`.

Effort support varies by provider:

| Provider   | Budget wire fields                                              | Effort wire fields                                             | Notes                                                                                                    |
|------------|-----------------------------------------------------------------|----------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| OpenRouter | `reasoning.max_tokens`                                          | `reasoning.effort`                                             | Effort values are model-dependent.                                                                       |
| vLLM       | `thinking_token_budget`, `chat_template_kwargs.enable_thinking` | `reasoning_effort`, `chat_template_kwargs.enable_thinking`     | Effort alone is usually inert; the template toggle is the dependable control.                            |
| SGLang     | none (ignored)                                                  | `reasoning_effort`                                             | Accepts `none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max` or a 0.0–0.99 float; the server propagates it to per-model chat-template kwargs. |

Effort takes precedence over the budget on every dialect, and `"none"`
disables reasoning everywhere. A non-positive budget sends OpenRouter's and
vLLM's reasoning-off controls; SGLang emits nothing without an effort, so set
`llm.WithReasoningEffort("none")` explicitly to disable thinking on a
thinking model. OpenAI accepts a top-level `reasoning_effort` too but has no
dialect; pass it through
`llm.WithExtraFields(map[string]any{"reasoning_effort": "high"})` on a
dialect-less client.

## Live evaluation

An opt-in end-to-end eval exercises compaction against a real model. It is
gated so the normal test suite stays offline: ordinary `make test` runs with
`-short` and never makes network calls.

Run it from the repository root:

```bash
SAFEAGENT_RUN_EVALS=1 make -C go eval
```

The `eval` target fails fast unless `SAFEAGENT_RUN_EVALS` is exactly `1`. It
uses the local OpenAI-compatible endpoint `http://ai1-inference:8000/v1` and
discovers the first served model from `/models`; no API key is required. Set
`SAFEAGENT_EVAL_BASE_URL` to override the local endpoint or
`SAFEAGENT_EVAL_MODEL` to select a specific model ID and skip discovery. The
eval requests use SGLang's `low` reasoning effort. The target runs only
`TestSession_RunEval` for `./agent` — never the full suite — with a generous
45-minute timeout for seven sequential live cases.

The eval fixtures cover goal continuity, changed requirements, exact paths and
errors, pending work, noisy tool output, tool-pair integrity, and repeated
compaction. For each case the test forces proactive compaction, asks a
recall-dependent follow-up through the same session, and emits exactly one
compact JSON object between literal standalone `SAFEAGENT_EVAL_BEGIN` and
`SAFEAGENT_EVAL_END` lines. Each schema-v2 artifact carries the schema version,
resolved model name, the actual uncompressed source transcript, expected facts,
forbidden claims, scoring rubric, summary, retained tail, continuation prompt
and output, usage, and before/after token estimates. The estimates compare the
real uncompressed dialogue (built from each run's user prompt and generated
items) against the effective compacted history, so they reflect the live
conversation rather than a static fixture. A `model` field records the resolved
model name for provenance.

Synthetic eval artifacts print the full source transcript, summary, retained
tail, and continuation output to stdout between the markers, so never run the
eval against real secrets or personal data.

## Not ported (yet)

Streaming, durable session persistence (only an in-memory `Session` is
provided), MCP servers, structured output types,
`toolUseBehavior` (stop-on-first-tool and friends), human-in-the-loop
interruptions, OpenAI dashboard trace export, and the Responses API transport.
The `Model` interface is the seam for most of these.
