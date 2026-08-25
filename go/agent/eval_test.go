package agent_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/DavidNix/safeagent/go/agent"
	"github.com/DavidNix/safeagent/go/llm"
	"github.com/stretchr/testify/require"
)

const (
	evalSchemaVersion = 1
	evalRunEvalsEnv   = "SAFEAGENT_RUN_EVALS"
	evalAPIKeyEnv     = "OPENROUTER_API_KEY"
	evalModelEnv      = "SAFEAGENT_EVAL_MODEL"
	evalDefaultModel  = "qwen/qwen3.6-35b-a3b"
	evalBeginMarker   = "SAFEAGENT_EVAL_BEGIN"
	evalEndMarker     = "SAFEAGENT_EVAL_END"
	evalCaseTimeout   = 5 * time.Minute
)

// evalFixtures is the parsed form of testdata/eval_cases.json.
type evalFixtures struct {
	SchemaVersion int        `json:"schema_version"`
	Cases         []evalCase `json:"cases"`
}

// evalCase is one synthetic compaction fixture.
type evalCase struct {
	Name               string   `json:"name"`
	Instructions       string   `json:"instructions"`
	ContextWindow      int      `json:"context_window"`
	MaxTurns           int      `json:"max_turns"`
	MinCompactions     int      `json:"min_compactions"`
	UseTool            bool     `json:"use_tool"`
	ToolName           string   `json:"tool_name"`
	ToolDescription    string   `json:"tool_description"`
	ToolOutput         string   `json:"tool_output"`
	SetupPrompts       []string `json:"setup_prompts"`
	ContinuationPrompt string   `json:"continuation_prompt"`
	ExpectedFacts      []string `json:"expected_facts"`
	ForbiddenClaims    []string `json:"forbidden_claims"`
	ScoringRubric      string   `json:"scoring_rubric"`
	SourceTranscript   string   `json:"source_transcript"`
}

type evalUsage struct {
	Requests     int `json:"requests"`
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

// evalArtifact is the judge-facing JSON payload emitted per case between the
// SAFEGENT_EVAL_BEGIN and SAFEAGENT_EVAL_END markers.
type evalArtifact struct {
	SchemaVersion       int       `json:"schema_version"`
	CaseName            string    `json:"case_name"`
	SourceTranscript    string    `json:"source_transcript"`
	ExpectedFacts       []string  `json:"expected_facts"`
	ForbiddenClaims     []string  `json:"forbidden_claims"`
	ScoringRubric       string    `json:"scoring_rubric"`
	Summary             string    `json:"summary"`
	RetainedTail        string    `json:"retained_tail"`
	ContinuationPrompt  string    `json:"continuation_prompt"`
	ContinuationOutput  string    `json:"continuation_output"`
	Usage               evalUsage `json:"usage"`
	BeforeTokenEstimate int       `json:"before_token_estimate"`
	AfterTokenEstimate  int       `json:"after_token_estimate"`
}

func TestSession_RunEval(t *testing.T) {
	t.Parallel()

	if testing.Short() {
		t.Skip("skipping live eval in short mode")
	}
	if os.Getenv(evalRunEvalsEnv) != "1" {
		t.Skip("skipping live eval; set SAFEAGENT_RUN_EVALS=1 to run")
	}
	apiKey := os.Getenv(evalAPIKeyEnv)
	require.NotEmpty(t, apiKey, "%s must be set when running live evals", evalAPIKeyEnv)

	modelName := os.Getenv(evalModelEnv)
	if modelName == "" {
		modelName = evalDefaultModel
	}
	client := llm.NewClient(modelName,
		llm.WithAPIKey(apiKey),
		llm.WithHeaders(map[string]string{
			"HTTP-Referer": "https://github.com/DavidNix/safeagent",
			"X-Title":      "SafeAgent Eval",
		}),
		llm.WithReasoningDialect(llm.ReasoningOpenRouter),
	)

	fixtures := loadEvalFixtures(t)
	require.Equal(t, evalSchemaVersion, fixtures.SchemaVersion)
	require.GreaterOrEqual(t, len(fixtures.Cases), 7)

	// Cases run sequentially inside the parallel top-level test for
	// deterministic marker ordering in stdout.
	for _, tc := range fixtures.Cases {
		tc := tc
		t.Run(tc.Name, func(t *testing.T) {
			artifact := runEvalCase(t, client, tc)
			requireArtifact(t, artifact)
			raw, err := json.Marshal(artifact)
			require.NoError(t, err)
			fmt.Println(evalBeginMarker)
			fmt.Println(string(raw))
			fmt.Println(evalEndMarker)
		})
	}
}

func runEvalCase(t *testing.T, client *llm.Client, tc evalCase) evalArtifact {
	t.Helper()

	temperature := 0.0
	maxTokens := 512
	ag := &agent.Agent{
		Name:          tc.Name,
		Instructions:  tc.Instructions,
		Model:         client,
		ContextWindow: tc.ContextWindow,
		ModelSettings: agent.ModelSettings{
			Temperature: &temperature,
			MaxTokens:   &maxTokens,
			ToolChoice:  tc.ToolName,
		},
	}
	if tc.UseTool {
		require.NotEmpty(t, tc.ToolName)
		ag.Tools = []agent.Tool{{
			Name:        tc.ToolName,
			Description: tc.ToolDescription,
			OnInvoke: func(_ context.Context, _ *agent.RunContext, _ string) (string, error) {
				return tc.ToolOutput, nil
			},
		}}
	}

	runner := &agent.Runner{MaxTurns: tc.MaxTurns}
	sess := runner.NewSession(ag)

	ctx, cancel := context.WithTimeout(t.Context(), evalCaseTimeout)
	defer cancel()

	total := agent.Usage{}
	compactions := 0
	lastSummary := agent.CompactionSummary{}

	for _, prompt := range tc.SetupPrompts {
		res, err := sess.Run(ctx, prompt)
		require.NoError(t, err)
		total.Add(res.Usage)
		compactions += countSummaries(res.NewItems, &lastSummary)
	}

	beforeEstimate := estimateTokens(tc.SourceTranscript)

	res, err := sess.Run(ctx, tc.ContinuationPrompt)
	require.NoError(t, err)
	total.Add(res.Usage)
	compactions += countSummaries(res.NewItems, &lastSummary)

	// Structural invariants. Subjective recall is left to the external judge.
	require.GreaterOrEqual(t, compactions, tc.MinCompactions)
	require.NotEmpty(t, lastSummary.Content)
	require.Greater(t, total.Requests, 0)
	require.NotEmpty(t, res.FinalOutput)

	finalHistory := sess.History()
	afterEstimate := estimateItems(finalHistory)
	require.Less(t, afterEstimate, beforeEstimate)
	require.True(t, containsUserMessage(finalHistory, tc.ContinuationPrompt))
	if tc.UseTool {
		requireCompleteToolPairs(t, finalHistory)
	}
	require.NotEmpty(t, renderTail(finalHistory))

	return evalArtifact{
		SchemaVersion:       evalSchemaVersion,
		CaseName:            tc.Name,
		SourceTranscript:    tc.SourceTranscript,
		ExpectedFacts:       tc.ExpectedFacts,
		ForbiddenClaims:     tc.ForbiddenClaims,
		ScoringRubric:       tc.ScoringRubric,
		Summary:             lastSummary.Content,
		RetainedTail:        renderTail(finalHistory),
		ContinuationPrompt:  tc.ContinuationPrompt,
		ContinuationOutput:  res.FinalOutput,
		Usage:               evalUsage{Requests: total.Requests, InputTokens: total.InputTokens, OutputTokens: total.OutputTokens, TotalTokens: total.TotalTokens},
		BeforeTokenEstimate: beforeEstimate,
		AfterTokenEstimate:  afterEstimate,
	}
}

// countSummaries tallies the CompactionSummary items produced by a run and
// records the most recent one into last.
func countSummaries(items []agent.Item, last *agent.CompactionSummary) int {
	count := 0
	for _, it := range items {
		if cs, ok := it.(agent.CompactionSummary); ok {
			count++
			*last = cs
		}
	}
	return count
}

func requireArtifact(t *testing.T, a evalArtifact) {
	t.Helper()
	require.Equal(t, evalSchemaVersion, a.SchemaVersion)
	require.NotEmpty(t, a.CaseName)
	require.NotEmpty(t, a.SourceTranscript)
	require.NotEmpty(t, a.ExpectedFacts)
	require.NotEmpty(t, a.ScoringRubric)
	require.NotEmpty(t, a.Summary)
	require.NotEmpty(t, a.RetainedTail)
	require.NotEmpty(t, a.ContinuationPrompt)
	require.NotEmpty(t, a.ContinuationOutput)
	require.Greater(t, a.Usage.Requests, 0)
	require.Greater(t, a.BeforeTokenEstimate, 0)
	require.Greater(t, a.AfterTokenEstimate, 0)
	require.Less(t, a.AfterTokenEstimate, a.BeforeTokenEstimate)

	raw, err := json.Marshal(a)
	require.NoError(t, err)
	var back map[string]any
	require.NoError(t, json.Unmarshal(raw, &back))
	for _, key := range []string{
		"schema_version", "case_name", "source_transcript", "expected_facts",
		"forbidden_claims", "scoring_rubric", "summary", "retained_tail",
		"continuation_prompt", "continuation_output", "usage",
		"before_token_estimate", "after_token_estimate",
	} {
		_, ok := back[key]
		require.True(t, ok, "artifact missing required field %q", key)
	}
}

// requireCompleteToolPairs asserts every ToolCall has a matching ToolOutput and
// every ToolOutput has a matching ToolCall in the effective history.
func requireCompleteToolPairs(t *testing.T, items []agent.Item) {
	t.Helper()
	calls := map[string]bool{}
	outputs := map[string]bool{}
	for _, it := range items {
		switch v := it.(type) {
		case agent.ToolCall:
			calls[v.ID] = true
		case agent.ToolOutput:
			outputs[v.CallID] = true
		}
	}
	for id := range calls {
		require.True(t, outputs[id], "tool call %q has no matching tool output", id)
	}
	for id := range outputs {
		require.True(t, calls[id], "tool output %q has no matching tool call", id)
	}
}

// renderTail renders the effective history after the last CompactionSummary,
// preserving the retained current tail.
func renderTail(items []agent.Item) string {
	start := 0
	for i, it := range items {
		if _, ok := it.(agent.CompactionSummary); ok {
			start = i + 1
		}
	}
	var b strings.Builder
	for _, it := range items[start:] {
		renderItem(&b, it)
		b.WriteString("\n")
	}
	return strings.TrimRight(b.String(), "\n")
}

func renderItem(b *strings.Builder, it agent.Item) {
	switch v := it.(type) {
	case agent.Message:
		fmt.Fprintf(b, "%s: %s", v.Role, v.Content)
	case agent.ToolCall:
		fmt.Fprintf(b, "tool_call(%s %s): %s", v.Name, v.ID, v.Arguments)
	case agent.ToolOutput:
		fmt.Fprintf(b, "tool_output(%s %s): %s", v.Name, v.CallID, v.Output)
	case agent.CompactionSummary:
		fmt.Fprintf(b, "summary: %s", v.Content)
	case agent.Reasoning:
		fmt.Fprintf(b, "reasoning: %s", v.Content)
	}
}

func containsUserMessage(items []agent.Item, content string) bool {
	for _, it := range items {
		if m, ok := it.(agent.Message); ok && m.Role == agent.RoleUser && m.Content == content {
			return true
		}
	}
	return false
}

func estimateTokens(s string) int {
	return len(s) / 4
}

func estimateItems(items []agent.Item) int {
	var b strings.Builder
	for _, it := range items {
		renderItem(&b, it)
	}
	return len(b.String()) / 4
}

func loadEvalFixtures(t *testing.T) evalFixtures {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "eval_cases.json"))
	require.NoError(t, err)
	var fixtures evalFixtures
	require.NoError(t, json.Unmarshal(data, &fixtures))
	require.NotEmpty(t, fixtures.Cases)
	return fixtures
}
