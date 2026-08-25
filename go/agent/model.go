package agent

import (
	"context"
	"encoding/json"

	"github.com/DavidNix/safeagent/go/llm"
)

// ToolDefinition is the serialized form of a tool sent to the model.
type ToolDefinition struct {
	Name        string
	Description string
	Parameters  json.RawMessage
	Strict      bool
}

// Model is the agent call-site interface for an OpenAI-compatible Chat
// Completions model.
type Model interface {
	// Complete returns a single Chat Completions response for the request.
	Complete(ctx context.Context, req llm.ChatRequest) (*llm.ChatResponse, error)
}

// ContextWindowModel is an optional capability for a Model that can report its
// maximum context window in tokens. The base Model interface does not require
// it so agents remain compatible with models that cannot discover the limit.
type ContextWindowModel interface {
	// ContextWindow returns the model's maximum context window in tokens.
	ContextWindow(ctx context.Context) (int, error)
}
