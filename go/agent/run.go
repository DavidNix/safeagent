package agent

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/DavidNix/safeagent/go/llm"
	"golang.org/x/sync/errgroup"
)

// DefaultMaxTurns is the turn budget used when Runner.MaxTurns is zero.
const DefaultMaxTurns = 10

// Runner executes agent runs.
type Runner struct {
	// MaxTurns caps the normal turn-loop iterations per run, not every model
	// invocation. Zero means DefaultMaxTurns. Proactive summary calls and the
	// bounded reactive summary/retry are auxiliary model invocations outside
	// MaxTurns but still count toward Usage, latency, and provider cost.
	MaxTurns int
	// CompactionThreshold is the fraction of the context window at which
	// proactive compaction triggers before a normal model call. Zero selects
	// DefaultCompactionThreshold; explicit values must be greater than zero and
	// less than one.
	CompactionThreshold float64
	// DisableCompaction disables proactive compaction and reactive overflow
	// recovery for this run.
	DisableCompaction bool
	// Context is an arbitrary value passed to tools and guardrails via
	// RunContext.
	Context any
	// Tracer observes the run lifecycle. Nil disables tracing. The tracer
	// propagates to nested runs started by Agent.AsTool.
	Tracer Tracer
}

// Run executes agent with a plain text user input using a default Runner.
func Run(ctx context.Context, agent *Agent, input string) (*RunResult, error) {
	runner := &Runner{}
	return runner.Run(ctx, agent, input)
}

// Run executes agent with a plain text user input until the agent produces a
// final output. It returns an error when the run exceeds MaxTurns, a
// guardrail tripwire triggers, a tool fails fatally, or the model misbehaves.
func (r *Runner) Run(ctx context.Context, agent *Agent, input string) (*RunResult, error) {
	return r.RunItems(ctx, agent, []Item{UserMessage(input)})
}

// RunItems executes agent with a full input item list. See Run.
func (r *Runner) RunItems(ctx context.Context, agent *Agent, input []Item) (*RunResult, error) {
	if agent == nil {
		return nil, &UserError{Message: "agent is nil"}
	}
	if err := agent.validate(); err != nil {
		return nil, err
	}
	tracer := r.Tracer
	if tracer == nil {
		tracer = NoopTracer{}
	}
	tracer.RunStarted(ctx, agent, input)
	result, err := r.runItems(ctx, tracer, agent, input)
	tracer.RunEnded(ctx, agent, result, err)
	return result, err
}

func (r *Runner) runItems(ctx context.Context, tracer Tracer, agent *Agent, input []Item) (*RunResult, error) {
	maxTurns := r.MaxTurns
	if maxTurns <= 0 {
		maxTurns = DefaultMaxTurns
	}
	if err := validateCompactionThreshold(r.CompactionThreshold); err != nil {
		return nil, err
	}
	rc := &RunContext{
		Context:             r.Context,
		tracer:              tracer,
		DisableCompaction:   r.DisableCompaction,
		CompactionThreshold: r.CompactionThreshold,
	}
	history := make([]Item, len(input))
	copy(history, input)
	result := &RunResult{}
	usedTools := false
	// recovered bounds reactive overflow recovery to once per run rather than
	// once per turn.
	recovered := false

	inputResults, err := runInputGuardrails(ctx, rc, agent, input)
	result.InputGuardrailResults = inputResults
	if err != nil {
		return nil, err
	}

	for turn := 1; turn <= maxTurns; turn++ {
		tracer.TurnStarted(ctx, agent, turn)
		if err := agent.validate(); err != nil {
			return nil, err
		}
		instructions, err := agent.resolveInstructions(ctx, rc)
		if err != nil {
			return nil, err
		}
		settings := agent.ModelSettings
		if !agent.DisableToolChoiceReset && usedTools && settings.ToolChoice != "none" {
			settings.ToolChoice = ""
		}
		newHistory, summaryItem, compacted, err := r.maybeCompact(ctx, rc, tracer, agent, instructions, history, settings)
		if err != nil {
			return nil, err
		}
		if compacted {
			history = newHistory
			result.NewItems = append(result.NewItems, summaryItem)
		}
		output, usage, reactiveSummary, newHistory, err := r.completeTurn(ctx, rc, tracer, agent, instructions, history, settings, &recovered)
		if err != nil {
			return nil, err
		}
		history = newHistory
		rc.AddUsage(usage)
		if reactiveSummary != nil {
			result.NewItems = append(result.NewItems, reactiveSummary)
		}
		history = append(history, output...)
		result.NewItems = append(result.NewItems, output...)

		outputs, err := processTurn(ctx, rc, tracer, agent, output)
		if err != nil {
			return nil, err
		}
		if len(outputs) > 0 {
			usedTools = true
		}
		history = append(history, outputs...)
		result.NewItems = append(result.NewItems, outputs...)
		if len(outputs) > 0 {
			continue
		}

		result.FinalOutput = lastAssistantText(output)
		result.History = history
		outputResults, err := runOutputGuardrails(ctx, rc, agent, result.FinalOutput)
		result.OutputGuardrailResults = outputResults
		if err != nil {
			return nil, err
		}
		result.Usage = rc.Usage()
		return result, nil
	}
	return nil, &MaxTurnsExceededError{MaxTurns: maxTurns}
}

// completeTurn performs the turn's normal model call, tracing each model
// invocation. When the call fails with a context overflow and compaction is
// enabled and the run-scoped recovery budget is still available, it compacts the
// removable prefix once and retries the exact failed turn once, recording the
// reactive summary and consuming the budget. It returns the final parsed output
// and usage, the reactive summary item to append to NewItems, and the effective
// history (rewritten when reactive compaction succeeded).
func (r *Runner) completeTurn(ctx context.Context, rc *RunContext, tracer Tracer, agent *Agent, instructions string, history []Item, settings ModelSettings, recovered *bool) ([]Item, Usage, Item, []Item, error) {
	req := buildChatRequest(instructions, history, settings, agent.toolDefinitions())
	resp, err := agent.Model.Complete(ctx, req)
	var reactiveSummary Item
	if err != nil {
		tracer.ModelCallEnded(ctx, agent, req, resp, err)
		if r.DisableCompaction || *recovered {
			return nil, Usage{}, nil, history, fmt.Errorf("model response for agent %q: %w", agent.Name, err)
		}
		overflow := terminalOverflow(err)
		if overflow == nil {
			return nil, Usage{}, nil, history, fmt.Errorf("model response for agent %q: %w", agent.Name, err)
		}
		newHistory, summary, retryReq, retryResp, recErr := r.recoverOverflow(ctx, rc, tracer, agent, instructions, history, settings, overflow)
		if recErr != nil {
			return nil, Usage{}, nil, history, recErr
		}
		*recovered = true
		reactiveSummary = summary
		history = newHistory
		req = retryReq
		resp = retryResp
	}
	output, usage, err := parseChatResponse(resp)
	tracer.ModelCallEnded(ctx, agent, req, resp, err)
	if err != nil {
		return nil, Usage{}, reactiveSummary, history, fmt.Errorf("model response for agent %q: %w", agent.Name, err)
	}
	return output, usage, reactiveSummary, history, nil
}

// recoverOverflow compacts the removable prefix once and retries the exact
// failed normal turn once after a context overflow. On success it returns the
// rewritten effective history, the reactive summary item, and the retried
// response for the caller to parse and trace. On a bounded failure it returns
// the original first overflow when no prefix is removable, the summary call
// terminal-branch overflows, or the retry terminal-branch overflows; a
// non-overflow terminal summary or retry failure is returned as that
// operation's failure.
func (r *Runner) recoverOverflow(ctx context.Context, rc *RunContext, tracer Tracer, agent *Agent, instructions string, history []Item, settings ModelSettings, firstOverflow error) ([]Item, Item, llm.ChatRequest, *llm.ChatResponse, error) {
	window, ok := resolveContextWindow(ctx, agent)
	if !ok {
		window = compactionTailBudgetMin
	}
	prefix, tail, ok := selectCompaction(history, window)
	if !ok {
		return nil, nil, llm.ChatRequest{}, nil, fmt.Errorf("model response for agent %q: %w", agent.Name, firstOverflow)
	}

	summaryReq := llm.ChatRequest{
		Messages:             buildSummaryRequest(prefix),
		RequestTimeout:       settings.RequestTimeout,
		Temperature:          settings.Temperature,
		TopP:                 settings.TopP,
		MaxTokens:            settings.MaxTokens,
		ReasoningTokenBudget: settings.ReasoningTokenBudget,
		ParallelToolCalls:    settings.ParallelToolCalls,
	}
	resp, err := agent.Model.Complete(ctx, summaryReq)
	if err != nil {
		tracer.ModelCallEnded(ctx, agent, summaryReq, resp, err)
		if terminalOverflow(err) != nil {
			return nil, nil, llm.ChatRequest{}, nil, fmt.Errorf("model response for agent %q: %w", agent.Name, firstOverflow)
		}
		return nil, nil, llm.ChatRequest{}, nil, fmt.Errorf("model response for agent %q: %w", agent.Name, err)
	}
	output, usage, err := parseChatResponse(resp)
	var summaryText string
	if err == nil {
		summaryText, err = assistantContent(output)
	}
	// Emit exactly one ModelCallEnded for the summary invocation, carrying the
	// parse or semantic-validation error.
	tracer.ModelCallEnded(ctx, agent, summaryReq, resp, err)
	if err != nil {
		return nil, nil, llm.ChatRequest{}, nil, fmt.Errorf("model response for agent %q: %w", agent.Name, err)
	}
	rc.AddUsage(usage)

	summary := CompactionSummary{Content: summaryText}
	newHistory := make([]Item, 0, len(tail)+1)
	newHistory = append(newHistory, summary)
	newHistory = append(newHistory, tail...)

	retryReq := buildChatRequest(instructions, newHistory, settings, agent.toolDefinitions())
	retryResp, err := agent.Model.Complete(ctx, retryReq)
	if err != nil {
		tracer.ModelCallEnded(ctx, agent, retryReq, retryResp, err)
		if terminalOverflow(err) != nil {
			return nil, nil, llm.ChatRequest{}, nil, fmt.Errorf("model response for agent %q: %w", agent.Name, firstOverflow)
		}
		return nil, nil, llm.ChatRequest{}, nil, fmt.Errorf("model response for agent %q: %w", agent.Name, err)
	}
	return newHistory, summary, retryReq, retryResp, nil
}

// terminalOverflow returns the *llm.ContextOverflowError reached by following
// err's terminal branch, or nil when that branch is not an overflow. Ordinary
// single-error wrappers (such as fmt.Errorf %w) are followed normally; an
// aggregate (errors.Join) is followed only along its last non-nil branch,
// matching provider-attempt ordering so an earlier provider's overflow cannot
// override a terminal non-overflow.
func terminalOverflow(err error) *llm.ContextOverflowError {
	for err != nil {
		if ov, ok := err.(*llm.ContextOverflowError); ok {
			return ov
		}
		switch u := err.(type) {
		case interface{ Unwrap() []error }:
			err = lastNonNil(u.Unwrap())
		case interface{ Unwrap() error }:
			err = u.Unwrap()
		default:
			return nil
		}
	}
	return nil
}

// lastNonNil returns the last non-nil error in errs, or nil if all are nil.
func lastNonNil(errs []error) error {
	for i := len(errs) - 1; i >= 0; i-- {
		if errs[i] != nil {
			return errs[i]
		}
	}
	return nil
}

func buildChatRequest(instructions string, input []Item, settings ModelSettings, tools []ToolDefinition) llm.ChatRequest {
	return llm.ChatRequest{
		Messages:             buildChatMessages(instructions, input),
		Tools:                buildChatTools(tools),
		RequestTimeout:       settings.RequestTimeout,
		Temperature:          settings.Temperature,
		TopP:                 settings.TopP,
		MaxTokens:            settings.MaxTokens,
		ReasoningTokenBudget: settings.ReasoningTokenBudget,
		ParallelToolCalls:    settings.ParallelToolCalls,
		ToolChoice:           toolChoiceValue(settings.ToolChoice),
		StructuredOutput:     settings.StructuredOutput,
	}
}

func buildChatMessages(instructions string, input []Item) []llm.ChatMessage {
	var messages []llm.ChatMessage
	if instructions != "" {
		messages = append(messages, llm.ChatMessage{Role: "system", Content: instructions})
	}
	var pendingCalls []llm.ChatToolCall
	flush := func() {
		if len(pendingCalls) > 0 {
			messages = append(messages, llm.ChatMessage{Role: "assistant", ToolCalls: pendingCalls})
			pendingCalls = nil
		}
	}
	for _, item := range input {
		switch v := item.(type) {
		case Message:
			flush()
			messages = append(messages, llm.ChatMessage{Role: string(v.Role), Content: v.Content})
		case ToolCall:
			pendingCalls = append(pendingCalls, llm.ChatToolCall{
				ID:       v.ID,
				Type:     "function",
				Function: llm.ChatFunctionCall{Name: v.Name, Arguments: v.Arguments},
			})
		case ToolOutput:
			flush()
			messages = append(messages, llm.ChatMessage{Role: "tool", Content: v.Output, ToolCallID: v.CallID})
		case Reasoning:
			// Reasoning traces are output-only and never replayed to the model.
		case CompactionSummary:
			// Anchored conversation context: a probe question answered by the
			// effective summary, never a system instruction.
			flush()
			messages = append(messages, llm.ChatMessage{Role: "user", Content: compactionProbeQuestion})
			messages = append(messages, llm.ChatMessage{Role: "assistant", Content: v.Content})
		}
	}
	flush()
	return messages
}

func buildChatTools(tools []ToolDefinition) []llm.ChatTool {
	chatTools := make([]llm.ChatTool, 0, len(tools))
	for _, tool := range tools {
		chatTools = append(chatTools, llm.ChatTool{
			Type: "function",
			Function: llm.ChatFunctionDefinition{
				Name:        tool.Name,
				Description: tool.Description,
				Parameters:  tool.Parameters,
				Strict:      tool.Strict,
			},
		})
	}
	if len(chatTools) == 0 {
		return nil
	}
	return chatTools
}

func toolChoiceValue(choice string) any {
	switch choice {
	case "":
		return nil
	case "auto", "required", "none":
		return choice
	default:
		return map[string]any{
			"type":     "function",
			"function": map[string]any{"name": choice},
		}
	}
}

func parseChatResponse(resp *llm.ChatResponse) ([]Item, Usage, error) {
	if resp == nil {
		return nil, Usage{}, errors.New("chat completions returned nil response")
	}
	usage := Usage{
		Requests:     1,
		InputTokens:  resp.Usage.PromptTokens,
		OutputTokens: resp.Usage.CompletionTokens,
		TotalTokens:  resp.Usage.TotalTokens,
	}
	if len(resp.Choices) == 0 {
		return nil, usage, errors.New("chat completions returned no choices")
	}

	choice := resp.Choices[0]
	if choice.Message.Refusal != "" {
		return nil, usage, &ModelBehaviorError{Message: "model refused to produce output: " + choice.Message.Refusal}
	}
	if choice.FinishReason != "" && choice.FinishReason != "stop" && choice.FinishReason != "tool_calls" {
		return nil, usage, &ModelBehaviorError{Message: fmt.Sprintf("model stopped with finish reason %q", choice.FinishReason)}
	}
	if choice.FinishReason == "tool_calls" && len(choice.Message.ToolCalls) == 0 {
		return nil, usage, &ModelBehaviorError{Message: "model stopped for tool calls without returning any"}
	}

	var output []Item
	if choice.Message.ReasoningContent != "" {
		output = append(output, Reasoning{Content: choice.Message.ReasoningContent})
	}
	if choice.Message.Content != "" {
		output = append(output, AssistantMessage(choice.Message.Content))
	}
	for _, call := range choice.Message.ToolCalls {
		output = append(output, ToolCall{
			ID:        call.ID,
			Name:      call.Function.Name,
			Arguments: call.Function.Arguments,
		})
	}

	return output, usage, nil
}

type pendingToolCall struct {
	call ToolCall
	tool Tool
}

// processTurn executes the tool calls in a model response. It returns the tool
// output items to append to the history. Empty outputs mean the turn is final.
func processTurn(ctx context.Context, rc *RunContext, tracer Tracer, agent *Agent, output []Item) ([]Item, error) {
	var pending []pendingToolCall

	for _, item := range output {
		call, ok := item.(ToolCall)
		if !ok {
			continue
		}
		tool, found := agent.toolByName(call.Name)
		if !found {
			return nil, &ModelBehaviorError{
				Message: fmt.Sprintf("tool %q not found on agent %q", call.Name, agent.Name),
			}
		}
		pending = append(pending, pendingToolCall{call: call, tool: tool})
	}

	toolOutputs := make([]Item, len(pending))
	g, gctx := errgroup.WithContext(ctx)
	for i, p := range pending {
		g.Go(func() error {
			tracer.ToolStarted(gctx, agent, p.call)
			out, err := invokeTool(gctx, rc, p.tool, p.call)
			tracer.ToolEnded(gctx, agent, p.call, out, err)
			if err != nil {
				out, err = recoverToolError(gctx, rc, p.tool, p.call, err)
				if err != nil {
					return err
				}
			}
			toolOutputs[i] = ToolOutput{CallID: p.call.ID, Name: p.call.Name, Output: out}
			return nil
		})
	}
	if err := g.Wait(); err != nil {
		return nil, err
	}

	return toolOutputs, nil
}

// invokeTool runs a single tool invocation, enforcing Tool.Timeout when set.
// A timed out invocation yields a *ToolTimeoutError; the caller applies the
// tool's recovery policy.
func invokeTool(ctx context.Context, rc *RunContext, tool Tool, call ToolCall) (string, error) {
	if tool.Timeout <= 0 {
		return tool.OnInvoke(ctx, rc, call.Arguments)
	}
	tctx, cancel := context.WithTimeout(ctx, tool.Timeout)
	defer cancel()

	type invokeResult struct {
		out string
		err error
	}
	done := make(chan invokeResult, 1)
	go func() {
		out, err := tool.OnInvoke(tctx, rc, call.Arguments)
		done <- invokeResult{out: out, err: err}
	}()

	timedOut := func() bool {
		return errors.Is(tctx.Err(), context.DeadlineExceeded) && ctx.Err() == nil
	}
	select {
	case res := <-done:
		if res.err != nil && timedOut() {
			return "", &ToolTimeoutError{ToolName: call.Name, Timeout: tool.Timeout}
		}
		return res.out, res.err
	case <-tctx.Done():
		if timedOut() {
			return "", &ToolTimeoutError{ToolName: call.Name, Timeout: tool.Timeout}
		}
		return "", fmt.Errorf("tool %q: %w", call.Name, ctx.Err())
	}
}

// recoverToolError applies the tool's failure policy: convert the error into
// a model-visible output string, or return an error that aborts the run.
func recoverToolError(ctx context.Context, rc *RunContext, tool Tool, call ToolCall, err error) (string, error) {
	var timeoutErr *ToolTimeoutError
	switch {
	case errors.As(err, &timeoutErr):
		if tool.PropagateTimeout {
			return "", timeoutErr
		}
		if tool.OnTimeout != nil {
			return tool.OnTimeout(ctx, rc, timeoutErr), nil
		}
		return timeoutErr.Error(), nil
	case ctx.Err() != nil && (errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)):
		return "", fmt.Errorf("tool %q: %w", call.Name, err)
	case tool.PropagateErrors:
		return "", &ToolCallError{ToolName: call.Name, Err: err}
	case tool.OnInvokeError != nil:
		return tool.OnInvokeError(ctx, rc, err), nil
	default:
		return fmt.Sprintf("An error occurred while running the tool. Please try again. Error: %v", err), nil
	}
}

func runInputGuardrails(ctx context.Context, rc *RunContext, agent *Agent, input []Item) ([]InputGuardrailResult, error) {
	if len(agent.InputGuardrails) == 0 {
		return nil, nil
	}
	results := make([]InputGuardrailResult, len(agent.InputGuardrails))
	g, gctx := errgroup.WithContext(ctx)
	for i, guardrail := range agent.InputGuardrails {
		g.Go(func() error {
			output, err := guardrail.Execute(gctx, rc, agent, input)
			if err != nil {
				return &GuardrailExecutionError{GuardrailName: guardrail.Name, Err: err}
			}
			results[i] = InputGuardrailResult{GuardrailName: guardrail.Name, Output: output}
			if output.TripwireTriggered {
				return &InputGuardrailTripwireTriggeredError{Result: results[i]}
			}
			return nil
		})
	}
	if err := g.Wait(); err != nil {
		return results, err
	}
	return results, nil
}

func runOutputGuardrails(ctx context.Context, rc *RunContext, agent *Agent, finalOutput string) ([]OutputGuardrailResult, error) {
	if len(agent.OutputGuardrails) == 0 {
		return nil, nil
	}
	results := make([]OutputGuardrailResult, len(agent.OutputGuardrails))
	g, gctx := errgroup.WithContext(ctx)
	for i, guardrail := range agent.OutputGuardrails {
		g.Go(func() error {
			output, err := guardrail.Execute(gctx, rc, agent, finalOutput)
			if err != nil {
				return &GuardrailExecutionError{GuardrailName: guardrail.Name, Err: err}
			}
			results[i] = OutputGuardrailResult{GuardrailName: guardrail.Name, Output: output}
			if output.TripwireTriggered {
				return &OutputGuardrailTripwireTriggeredError{Result: results[i]}
			}
			return nil
		})
	}
	if err := g.Wait(); err != nil {
		return results, err
	}
	return results, nil
}

func lastAssistantText(output []Item) string {
	for _, o := range slices.Backward(output) {
		msg, ok := o.(Message)
		if ok && msg.Role == RoleAssistant {
			return msg.Content
		}
	}
	return ""
}
