package agent

// RunResult is the outcome of an agent run.
type RunResult struct {
	// FinalOutput is the text of the final assistant message.
	FinalOutput string
	// NewItems are the items generated during the run in chronological order:
	// model output, tool outputs, and any proactive or reactive
	// CompactionSummary.
	NewItems []Item
	// History is the effective conversation for continuing the run. It is not
	// always the run input followed by NewItems: a later reactive rewrite
	// supersedes prior effective context while NewItems stays chronological.
	History []Item
	// Usage is the total model usage across the run.
	Usage Usage
	// InputGuardrailResults are the results of the input guardrails that ran.
	InputGuardrailResults []InputGuardrailResult
	// OutputGuardrailResults are the results of the output guardrails that ran.
	OutputGuardrailResults []OutputGuardrailResult
}
