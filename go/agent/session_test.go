package agent_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/DavidNix/safeagent/go/agent"
	"github.com/DavidNix/safeagent/go/llm"
	"github.com/stretchr/testify/require"
)

// blockingModel blocks its first Complete call until the release channel is
// closed or the context is done, then always returns the scripted response.
type blockingModel struct {
	once    sync.Once
	started chan struct{}
	release chan struct{}
	resp    *llm.ChatResponse
}

func (m *blockingModel) Complete(ctx context.Context, _ llm.ChatRequest) (*llm.ChatResponse, error) {
	m.once.Do(func() { close(m.started) })
	select {
	case <-m.release:
		return m.resp, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func TestSession_Run(t *testing.T) {
	t.Parallel()

	t.Run("happy path replays committed history and appends each turn", func(t *testing.T) {
		model := &fakeModel{responses: []fakeModelResponse{
			{Output: []agent.Item{agent.AssistantMessage("hello")}},
			{Output: []agent.Item{agent.AssistantMessage("world")}},
		}}
		ag := &agent.Agent{Name: "assistant", Model: model}

		sess := (&agent.Runner{}).NewSession(ag)

		res1, err := sess.Run(t.Context(), "first")
		require.NoError(t, err)
		require.Equal(t, "hello", res1.FinalOutput)
		require.Equal(t, []agent.Item{agent.UserMessage("first"), agent.AssistantMessage("hello")}, sess.History())

		res2, err := sess.Run(t.Context(), "second")
		require.NoError(t, err)
		require.Equal(t, "world", res2.FinalOutput)
		require.Equal(t, []agent.Item{
			agent.UserMessage("first"),
			agent.AssistantMessage("hello"),
			agent.UserMessage("second"),
			agent.AssistantMessage("world"),
		}, sess.History())

		// The second call replayed committed history plus the new turn.
		require.Equal(t, []agent.Item{
			agent.UserMessage("first"),
			agent.AssistantMessage("hello"),
			agent.UserMessage("second"),
		}, model.requests[1].Input)
	})

	t.Run("session commits and reuses effective compacted history", func(t *testing.T) {
		model := &fakeModel{responses: []fakeModelResponse{
			{Output: []agent.Item{agent.AssistantMessage(strings.Repeat("a", 8000))}}, // run 1 normal
			{Output: []agent.Item{agent.AssistantMessage("second final")}},            // run 2 normal
			{Output: []agent.Item{agent.AssistantMessage("summary three")}},           // run 3 summary
			{Output: []agent.Item{agent.AssistantMessage("third final")}},             // run 3 normal
			{Output: []agent.Item{agent.AssistantMessage("fourth final")}},            // run 4 normal
		}}
		ag := &agent.Agent{Name: "assistant", Instructions: "Be helpful", Model: model, ContextWindow: 2000}
		sess := (&agent.Runner{MaxTurns: 1}).NewSession(ag)

		// Run 1 is a single small turn; no removable prefix, no compaction.
		_, err := sess.Run(t.Context(), "first")
		require.NoError(t, err)
		require.Len(t, model.requests, 1)

		// Run 2 has only two user turns, so there is still no removable prefix.
		_, err = sess.Run(t.Context(), "second")
		require.NoError(t, err)
		require.Len(t, model.requests, 2)

		// Run 3 reaches three user turns and the big assistant reply crosses the
		// threshold, so it compacts once (summary + normal call).
		res3, err := sess.Run(t.Context(), "third")
		require.NoError(t, err)
		require.Equal(t, "third final", res3.FinalOutput)
		require.Len(t, model.requests, 4)

		hist := sess.History()
		cs, ok := hist[0].(agent.CompactionSummary)
		require.True(t, ok)
		require.Equal(t, "summary three", cs.Content)

		// Run 4 replays the committed effective history: the summary pair is
		// serialized into the request instead of the old full conversation.
		_, err = sess.Run(t.Context(), "fourth")
		require.NoError(t, err)
		require.Len(t, model.requests, 5)
		require.Contains(t, model.requests[4].Input, agent.Item(agent.UserMessage("What did we do so far?")))
		require.Contains(t, model.requests[4].Input, agent.Item(agent.AssistantMessage("summary three")))
	})

	t.Run("overlapping run returns typed busy error without blocking model work", func(t *testing.T) {
		started := make(chan struct{})
		release := make(chan struct{})
		blocking := &blockingModel{
			started: started,
			release: release,
			resp:    chatResponseFromItems(fakeModelResponse{Output: []agent.Item{agent.AssistantMessage("done")}}),
		}
		ag := &agent.Agent{Name: "assistant", Model: blocking}
		sess := (&agent.Runner{}).NewSession(ag)

		var firstErr error
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, firstErr = sess.Run(t.Context(), "first")
		}()

		<-started // the first run is now blocked inside the model

		// A second run fails fast with a typed busy error while the first run
		// is still executing model work.
		var busy *agent.SessionBusyError
		_, err := sess.Run(t.Context(), "second")
		require.ErrorAs(t, err, &busy)

		close(release) // let the first run finish
		wg.Wait()
		require.NoError(t, firstErr)

		// Once the in-flight run finishes, another run can proceed.
		_, err = sess.Run(t.Context(), "third")
		require.NoError(t, err)
	})

	t.Run("cancellation cleans up and does not commit history", func(t *testing.T) {
		started := make(chan struct{})
		release := make(chan struct{})
		blocking := &blockingModel{
			started: started,
			release: release,
			resp:    chatResponseFromItems(fakeModelResponse{Output: []agent.Item{agent.AssistantMessage("done")}}),
		}
		ag := &agent.Agent{Name: "assistant", Model: blocking}
		sess := (&agent.Runner{}).NewSession(ag)

		ctx, cancel := context.WithCancel(t.Context())
		var firstErr error
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, firstErr = sess.Run(ctx, "first")
		}()

		<-started
		cancel()
		wg.Wait()
		require.ErrorIs(t, firstErr, context.Canceled)

		// The cancelled run committed nothing.
		require.Empty(t, sess.History())

		// A later run can proceed after the cancelled run is cleaned up.
		close(release)
		_, err := sess.Run(t.Context(), "second")
		require.NoError(t, err)
	})

	t.Run("already-canceled call never commits history", func(t *testing.T) {
		model := &fakeModel{responses: []fakeModelResponse{
			{Output: []agent.Item{agent.AssistantMessage("first")}},
		}}
		ag := &agent.Agent{Name: "assistant", Model: model}
		sess := (&agent.Runner{}).NewSession(ag)

		// Establish a baseline of committed history.
		_, err := sess.Run(t.Context(), "first")
		require.NoError(t, err)

		// A canceled call must not commit even though the model returns
		// success without observing cancellation.
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err = sess.Run(ctx, "second")
		require.ErrorIs(t, err, context.Canceled)
		require.Equal(t, []agent.Item{agent.UserMessage("first"), agent.AssistantMessage("first")}, sess.History())

		// A later call can proceed after the canceled call cleans up.
		model.responses = []fakeModelResponse{{Output: []agent.Item{agent.AssistantMessage("second")}}}
		_, err = sess.Run(t.Context(), "third")
		require.NoError(t, err)
		require.Equal(t, []agent.Item{
			agent.UserMessage("first"),
			agent.AssistantMessage("first"),
			agent.UserMessage("third"),
			agent.AssistantMessage("second"),
		}, sess.History())
	})

	t.Run("model failure preserves committed history", func(t *testing.T) {
		model := &fakeModel{responses: []fakeModelResponse{
			{Output: []agent.Item{agent.AssistantMessage("hello")}},
		}}
		ag := &agent.Agent{Name: "assistant", Model: model}
		sess := (&agent.Runner{}).NewSession(ag)

		_, err := sess.Run(t.Context(), "first")
		require.NoError(t, err)

		_, err = sess.Run(t.Context(), "second")
		require.EqualError(t, err, `model response for agent "assistant": fake model has no scripted responses`)

		require.Equal(t, []agent.Item{agent.UserMessage("first"), agent.AssistantMessage("hello")}, sess.History())
	})

	t.Run("guardrail failure preserves committed history", func(t *testing.T) {
		var calls int
		model := &fakeModel{responses: []fakeModelResponse{
			{Output: []agent.Item{agent.AssistantMessage("hello")}},
		}}
		ag := &agent.Agent{
			Name:  "assistant",
			Model: model,
			InputGuardrails: []agent.InputGuardrail{{
				Name: "flaky",
				Execute: func(_ context.Context, _ *agent.RunContext, _ *agent.Agent, _ []agent.Item) (agent.GuardrailOutput, error) {
					calls++
					if calls > 1 {
						return agent.GuardrailOutput{}, errors.New("kaboom")
					}
					return agent.GuardrailOutput{}, nil
				},
			}},
		}
		sess := (&agent.Runner{}).NewSession(ag)

		_, err := sess.Run(t.Context(), "first")
		require.NoError(t, err)

		_, err = sess.Run(t.Context(), "second")
		require.EqualError(t, err, `guardrail "flaky" failed: kaboom`)

		require.Equal(t, []agent.Item{agent.UserMessage("first"), agent.AssistantMessage("hello")}, sess.History())
	})

	t.Run("fatal tool failure preserves committed history", func(t *testing.T) {
		model := &fakeModel{responses: []fakeModelResponse{
			{Output: []agent.Item{agent.AssistantMessage("hello")}},
			{Output: []agent.Item{agent.ToolCall{ID: "call_1", Name: "explode", Arguments: "{}"}}},
		}}
		tool := agent.Tool{
			Name:            "explode",
			PropagateErrors: true,
			OnInvoke: func(_ context.Context, _ *agent.RunContext, _ string) (string, error) {
				return "", errors.New("kaboom")
			},
		}
		ag := &agent.Agent{Name: "assistant", Model: model, Tools: []agent.Tool{tool}}
		sess := (&agent.Runner{}).NewSession(ag)

		_, err := sess.Run(t.Context(), "first")
		require.NoError(t, err)

		_, err = sess.Run(t.Context(), "second")
		require.EqualError(t, err, `tool "explode" failed: kaboom`)

		require.Equal(t, []agent.Item{agent.UserMessage("first"), agent.AssistantMessage("hello")}, sess.History())
	})
}

func TestSession_History(t *testing.T) {
	t.Parallel()

	t.Run("is safe to read before the first run", func(t *testing.T) {
		ag := &agent.Agent{Name: "assistant", Model: &fakeModel{}}
		sess := (&agent.Runner{}).NewSession(ag)

		require.Empty(t, sess.History())
	})

	t.Run("returns a defensive slice copy", func(t *testing.T) {
		model := &fakeModel{responses: []fakeModelResponse{
			{Output: []agent.Item{agent.AssistantMessage("hello")}},
		}}
		ag := &agent.Agent{Name: "assistant", Model: model}
		sess := (&agent.Runner{}).NewSession(ag)

		_, err := sess.Run(t.Context(), "first")
		require.NoError(t, err)

		hist := sess.History()
		hist[0] = agent.UserMessage("tampered")

		require.Equal(t, []agent.Item{agent.UserMessage("first"), agent.AssistantMessage("hello")}, sess.History())
	})
}