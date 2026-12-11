package agent

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// Agent is a configured LLM agent: instructions, a model, and the tools
// and guardrails available during a run.
type Agent struct {
	// Name identifies the agent in results.
	Name string
	// Instructions is the static system prompt for the agent.
	Instructions string
	// InstructionsFunc, when set, resolves the system prompt dynamically and
	// takes precedence over Instructions.
	InstructionsFunc func(ctx context.Context, rc *RunContext, agent *Agent) (string, error)
	// Model produces responses for the agent.
	Model Model
	// Root confines built-in file tools to a caller-owned *os.Root. It is
	// snapshotted into each run's RunContext and never closed by SafeAgent;
	// callers open it with os.OpenRoot and close it after all runs. Setting
	// Root grants no tools automatically; register built-in file tools
	// explicitly.
	Root *os.Root
	// ContextWindow overrides the model's discovered context window in tokens.
	// Zero discovers the limit from the model when it supports ContextWindowModel;
	// a positive value takes precedence over discovery.
	ContextWindow int
	// ModelSettings tunes model request and generation parameters.
	ModelSettings ModelSettings
	// Tools are the function tools available to the model.
	Tools []Tool
	// InputGuardrails run against the run input before the first model call.
	InputGuardrails []InputGuardrail
	// OutputGuardrails run against the final output of the run.
	OutputGuardrails []OutputGuardrail
	// DisableToolChoiceReset keeps sending ModelSettings.ToolChoice on every
	// turn. By default any ToolChoice other than "none" is dropped from
	// requests once this agent has executed tool calls in the run, so a
	// forced tool choice cannot loop the run to MaxTurns.
	DisableToolChoiceReset bool
}

// AsTool exposes the agent as a function tool that runs the agent to
// completion on a string input and returns its final output. The nested
// run's usage is added to the parent run.
func (a *Agent) AsTool(name, description string) Tool {
	toolName := cmp.Or(name, toFunctionToolName(a.Name))
	return Tool{
		Name:        toolName,
		Description: description,
		Parameters:  json.RawMessage(`{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}`),
		OnInvoke: func(ctx context.Context, rc *RunContext, arguments string) (string, error) {
			var args struct {
				Input string `json:"input"`
			}
			if err := json.Unmarshal([]byte(arguments), &args); err != nil {
				return "", fmt.Errorf("parse input for agent tool %q: %w", toolName, err)
			}
			runner := &Runner{
				Context:             rc.Context,
				Tracer:              rc.tracer,
				CompactionThreshold: rc.CompactionThreshold,
			}
			result, err := runner.Run(ctx, a, args.Input)
			if err != nil {
				return "", fmt.Errorf("run agent %q as tool: %w", a.Name, err)
			}
			rc.AddUsage(result.Usage)
			return result.FinalOutput, nil
		},
	}
}

func (a *Agent) resolveInstructions(ctx context.Context, rc *RunContext) (string, error) {
	if a.InstructionsFunc != nil {
		instructions, err := a.InstructionsFunc(ctx, rc, a)
		if err != nil {
			return "", fmt.Errorf("resolve instructions for agent %q: %w", a.Name, err)
		}
		return instructions, nil
	}
	return a.Instructions, nil
}

func (a *Agent) toolByName(name string) (Tool, bool) {
	for _, tool := range a.Tools {
		if tool.Name == name {
			return tool, true
		}
	}
	return Tool{}, false
}

func (a *Agent) toolDefinitions() []ToolDefinition {
	defs := make([]ToolDefinition, 0, len(a.Tools))
	for _, tool := range a.Tools {
		defs = append(defs, tool.definition())
	}
	return defs
}

func (a *Agent) validate() error {
	if a.Model == nil {
		return &UserError{Message: fmt.Sprintf("agent %q has no model", a.Name)}
	}

	functionNames := make(map[string]struct{}, len(a.Tools))
	for _, tool := range a.Tools {
		if strings.TrimSpace(tool.Name) == "" {
			return &UserError{Message: fmt.Sprintf("agent %q has tool with empty name", a.Name)}
		}
		if tool.OnInvoke == nil {
			return &UserError{Message: fmt.Sprintf("agent %q tool %q has no OnInvoke callback", a.Name, tool.Name)}
		}
		if tool.rooted && a.Root == nil {
			return &UserError{Message: fmt.Sprintf("agent %q tool %q requires a Root", a.Name, tool.Name)}
		}
		if _, exists := functionNames[tool.Name]; exists {
			return &UserError{Message: fmt.Sprintf("agent %q has duplicate function name %q", a.Name, tool.Name)}
		}
		functionNames[tool.Name] = struct{}{}
	}
	for _, guardrail := range a.InputGuardrails {
		if guardrail.Execute == nil {
			return &UserError{Message: fmt.Sprintf("agent %q input guardrail %q has no Execute callback", a.Name, guardrail.Name)}
		}
	}
	for _, guardrail := range a.OutputGuardrails {
		if guardrail.Execute == nil {
			return &UserError{Message: fmt.Sprintf("agent %q output guardrail %q has no Execute callback", a.Name, guardrail.Name)}
		}
	}
	return nil
}

// toFunctionToolName converts an agent name into a valid function tool name.
func toFunctionToolName(name string) string {
	var b strings.Builder
	for _, r := range name {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '_', r == '-':
			b.WriteRune(r)
		default:
			b.WriteRune('_')
		}
	}
	return b.String()
}
