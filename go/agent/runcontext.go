package agent

import (
	"os"
	"sync"
)

// RunContext carries the caller-provided context value and accumulated model
// usage through a single agent run. It is passed to tools and guardrails, and
// its compaction policy propagates to nested agent tools.
type RunContext struct {
	// Context is the value supplied via Runner.Context.
	Context any

	// Root is the caller-owned *os.Root snapshot for this run, used by rooted
	// built-in tools such as ReadTool. It is never closed by SafeAgent.
	Root *os.Root

	tracer Tracer

	// CompactionThreshold is the proactive compaction threshold for this run,
	// inherited by nested agent tools. Zero disables proactive and reactive
	// compaction.
	CompactionThreshold float64

	mu    sync.Mutex
	usage Usage
}

// AddUsage accumulates model usage into the run total. Safe for concurrent
// use by tools running in parallel.
func (rc *RunContext) AddUsage(u Usage) {
	rc.mu.Lock()
	defer rc.mu.Unlock()
	rc.usage.Add(u)
}

// Usage returns a snapshot of the accumulated usage for the run so far.
func (rc *RunContext) Usage() Usage {
	rc.mu.Lock()
	defer rc.mu.Unlock()
	return rc.usage
}
