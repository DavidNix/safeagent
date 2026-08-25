package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"strings"

	"github.com/DavidNix/safeagent/go/llm"
)

// DefaultCompactionThreshold is the fraction of the context window at which
// proactive compaction triggers when Runner.CompactionThreshold is zero.
const DefaultCompactionThreshold = 0.85

const (
	// compactionTailBudgetMin and compactionTailBudgetMax clamp the recent-tail
	// token budget selected as 25% of the context window.
	compactionTailBudgetMin = 2000
	compactionTailBudgetMax = 8000
	// compactionToolOutputLimit caps how much of an old tool output is sent to
	// the summarizer.
	compactionToolOutputLimit = 2000
	// compactionTruncationMarker is appended to a truncated tool output so the
	// summarizer can tell the content was cut.
	compactionTruncationMarker = "\n... [output truncated] ...\n"
	// compactionProbeQuestion anchors a persisted summary in the conversation
	// as a user/assistant pair.
	compactionProbeQuestion = "What did we do so far?"
)

// CompactionSummary is an effective history produced by proactive compaction.
// It belongs to the user-visible conversation context, never the system
// instruction: when serialized it becomes a user probe question followed by an
// assistant message carrying Content.
type CompactionSummary struct {
	Content string
}

func (CompactionSummary) isItem() {}

// validateCompactionThreshold rejects explicit ratios that are not strictly
// between zero and one. Zero selects the default threshold and is valid.
func validateCompactionThreshold(threshold float64) error {
	if threshold == 0 {
		return nil
	}
	if threshold < 0 || threshold >= 1 {
		return &UserError{Message: fmt.Sprintf("compaction threshold must be greater than 0 and less than 1, got %v", threshold)}
	}
	return nil
}

// resolveContextWindow returns a positive context window in tokens. A positive
// Agent.ContextWindow override always wins. Otherwise an optional
// ContextWindowModel is queried; discovery failure is logged and treated as an
// unknown window so ordinary execution can proceed.
func resolveContextWindow(ctx context.Context, agent *Agent) (int, bool) {
	if agent.ContextWindow > 0 {
		return agent.ContextWindow, true
	}
	cwm, ok := agent.Model.(ContextWindowModel)
	if !ok {
		return 0, false
	}
	window, err := cwm.ContextWindow(ctx)
	if err != nil {
		slog.Error("Failed to discover model context window", "error", err)
		return 0, false
	}
	if window <= 0 {
		return 0, false
	}
	return window, true
}

// maybeCompact runs one proactive compaction rewrite when the estimated full
// request has reached the threshold and a safe removable prefix exists. On
// success it returns the effective rewritten history and the CompactionSummary
// item for the caller to record, having already added the summary call's usage.
func (r *Runner) maybeCompact(ctx context.Context, rc *RunContext, tracer Tracer, agent *Agent, instructions string, history []Item, settings ModelSettings) ([]Item, Item, bool, error) {
	if r.DisableCompaction {
		return history, nil, false, nil
	}
	threshold := r.CompactionThreshold
	if threshold == 0 {
		threshold = DefaultCompactionThreshold
	}
	window, ok := resolveContextWindow(ctx, agent)
	if !ok {
		return history, nil, false, nil
	}

	est := estimateChatRequest(buildChatRequest(instructions, history, settings, agent.toolDefinitions()))
	if float64(est) < threshold*float64(window) {
		return history, nil, false, nil
	}

	prefix, tail, ok := selectCompaction(history, window)
	if !ok {
		return history, nil, false, nil
	}

	prompt := buildSummaryPrompt(prefix)
	summaryReq := llm.ChatRequest{
		Messages:             []llm.ChatMessage{{Role: "user", Content: prompt}},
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
		return history, nil, false, fmt.Errorf("model response for agent %q: %w", agent.Name, err)
	}
	output, usage, err := parseChatResponse(resp)
	tracer.ModelCallEnded(ctx, agent, summaryReq, resp, err)
	if err != nil {
		return history, nil, false, fmt.Errorf("model response for agent %q: %w", agent.Name, err)
	}
	summaryText, err := assistantContent(output)
	if err != nil {
		return history, nil, false, err
	}
	rc.AddUsage(usage)

	summary := CompactionSummary{Content: summaryText}
	newHistory := make([]Item, 0, len(tail)+1)
	newHistory = append(newHistory, summary)
	newHistory = append(newHistory, tail...)
	return newHistory, summary, true, nil
}

func assistantContent(output []Item) (string, error) {
	for _, it := range output {
		if m, ok := it.(Message); ok && m.Role == RoleAssistant && m.Content != "" {
			return m.Content, nil
		}
	}
	return "", &ModelBehaviorError{Message: "model returned no summary content"}
}

// selectCompaction splits history into a removable prefix and a preserved tail.
// A safe prefix requires at least one old user turn ahead of the current turn.
func selectCompaction(history []Item, window int) (prefix, tail []Item, ok bool) {
	userTurns := countUserTurns(history)
	if userTurns < 2 {
		return nil, nil, false
	}
	budget := compactionTailBudget(window)
	if userTurns == 2 {
		// A two-turn conversation has no removable prefix unless the two recent
		// turns fit within the tail budget; otherwise it is an oversized turn
		// that cannot be safely compacted.
		if estimateItems(history) > budget {
			return nil, nil, false
		}
		prefix = history[:lastUserTurnIndex(history)]
		tail = history[lastUserTurnIndex(history):]
		return prefix, tail, true
	}

	start := tailStartIndex(history, budget)
	if start <= 0 {
		return nil, nil, false
	}
	return history[:start], history[start:], true
}

func countUserTurns(items []Item) int {
	n := 0
	for _, it := range items {
		if m, ok := it.(Message); ok && m.Role == RoleUser {
			n++
		}
	}
	return n
}

func lastUserTurnIndex(items []Item) int {
	for i := len(items) - 1; i >= 0; i-- {
		if m, ok := items[i].(Message); ok && m.Role == RoleUser {
			return i
		}
	}
	return 0
}

// tailStartIndex returns the index where the preserved tail begins: the most
// recent up-to-two user turns that fit the tail budget, always keeping the
// current turn. It never splits a ToolCall/ToolOutput group because the tail is
// a contiguous suffix.
func tailStartIndex(items []Item, budget int) int {
	last := lastUserTurnIndex(items)
	start := last
	// Try to extend the tail back to the previous user turn.
	prev := -1
	for i := last - 1; i >= 0; i-- {
		if m, ok := items[i].(Message); ok && m.Role == RoleUser {
			prev = i
			break
		}
	}
	if prev >= 0 && estimateItems(items[prev:]) <= budget {
		start = prev
	}
	return start
}

func compactionTailBudget(window int) int {
	budget := int(math.Round(0.25 * float64(window)))
	if budget < compactionTailBudgetMin {
		budget = compactionTailBudgetMin
	}
	if budget > compactionTailBudgetMax {
		budget = compactionTailBudgetMax
	}
	return budget
}

func estimateChatRequest(req llm.ChatRequest) int {
	data, err := json.Marshal(req)
	if err != nil {
		return 0
	}
	return estimateTokens(data)
}

func estimateItems(items []Item) int {
	data, err := json.Marshal(buildChatMessages("", items))
	if err != nil {
		return 0
	}
	return estimateTokens(data)
}

func estimateTokens(b []byte) int {
	return int(math.Round(float64(len(b)) / 4))
}

// buildSummaryPrompt renders the ordered OpenCode summary template plus the
// prior summary (if any) inside <previous-summary> and the old conversation.
func buildSummaryPrompt(prefix []Item) string {
	prior := ""
	var old strings.Builder
	for _, it := range prefix {
		switch v := it.(type) {
		case CompactionSummary:
			prior = v.Content
		case Message:
			fmt.Fprintf(&old, "%s: %s\n", v.Role, v.Content)
		case ToolCall:
			fmt.Fprintf(&old, "tool call: %s (%s)\n", v.Name, v.Arguments)
		case ToolOutput:
			output := v.Output
			if len(output) > compactionToolOutputLimit {
				output = output[:compactionToolOutputLimit] + compactionTruncationMarker
			}
			fmt.Fprintf(&old, "tool output: %s\n", output)
		case Reasoning:
			// Reasoning traces are omitted from the summary input.
		}
	}

	var b strings.Builder
	b.WriteString("Summarize what we have done so far. Use exactly the section headings below.\n\n")
	b.WriteString("## Goal\n- \n\n")
	b.WriteString("## Constraints & Preferences\n- \n\n")
	b.WriteString("## Progress\n- Done: \n- In Progress: \n- Blocked: \n\n")
	b.WriteString("## Key Decisions\n- \n\n")
	b.WriteString("## Next Steps\n- \n\n")
	b.WriteString("## Critical Context\n- \n\n")
	b.WriteString("## Relevant Files\n- \n\n")
	b.WriteString("Rules:\n")
	b.WriteString("- Use terse bullet points.\n")
	b.WriteString("- Preserve exact paths, commands, errors, and identifiers.\n")
	b.WriteString("- Preserve facts that are still true and remove stale facts.\n")
	b.WriteString("- Do not mention compaction or summarization.\n")
	if prior != "" {
		b.WriteString("\n<previous-summary>\n")
		b.WriteString(prior)
		b.WriteString("\n</previous-summary>\n")
	}
	b.WriteString("\nConversation:\n")
	b.WriteString(old.String())
	return b.String()
}
