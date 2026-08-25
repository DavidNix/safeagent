package agent

// RunResult is the outcome of an agent run.
type RunResult struct {
	// FinalOutput is the text of the final assistant message.
	FinalOutput string
	// NewItems are the items generated during the run: model output, tool
	// outputs, and any CompactionSummary produced by proactive compaction, in
	// order.
	NewItems []Item
	// History is the effective conversation for continuing the run: the run
	// input (or a CompactionSummary that replaced an older prefix) followed by
	// NewItems.
	History []Item
	// Usage is the total model usage across the run.
	Usage Usage
	// InputGuardrailResults are the results of the input guardrails that ran.
	InputGuardrailResults []InputGuardrailResult
	// OutputGuardrailResults are the results of the output guardrails that ran.
	OutputGuardrailResults []OutputGuardrailResult
}
