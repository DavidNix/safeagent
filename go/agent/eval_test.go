package agent_test

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/DavidNix/safeagent/go/agent"
	"github.com/DavidNix/safeagent/go/llm"
	"github.com/stretchr/testify/require"
)

const (
	evalSchemaVersion   = 2
	evalRunEvalsEnv     = "SAFEAGENT_RUN_EVALS"
	evalBaseURLEnv      = "SAFEAGENT_EVAL_BASE_URL"
	evalModelEnv        = "SAFEAGENT_EVAL_MODEL"
	evalDefaultBaseURL  = "http://ai1-inference:8000/v1"
	evalBeginMarker     = "SAFEAGENT_EVAL_BEGIN"
	evalEndMarker       = "SAFEAGENT_EVAL_END"
	evalCaseTimeout     = 5 * time.Minute
	evalReasoningEffort = "low"
	// evalMaxTokens accommodates local models that emit substantial reasoning
	// before their visible response.
	evalMaxTokens = 4096
)

// evalFixtures is the parsed form of testdata/eval_cases.json.
type evalFixtures struct {
	SchemaVersion int        `json:"schema_version"`
	Cases         []evalCase `json:"cases"`
}

// evalCase is one synthetic compaction fixture.
type evalCase struct {
	Name                    string   `json:"name"`
	Instructions            string   `json:"instructions"`
	ContextWindow           int      `json:"context_window"`
	MaxTurns                int      `json:"max_turns"`
	MinCompactions          int      `json:"min_compactions"`
	UseTool                 bool     `json:"use_tool"`
	ToolName                string   `json:"tool_name"`
	ToolDescription         string   `json:"tool_description"`
	ToolOutputs             []string `json:"tool_outputs"`
	RequireRetainedToolPair bool     `json:"require_retained_tool_pair"`
	SetupPrompts            []string `json:"setup_prompts"`
	ContinuationPrompt      string   `json:"continuation_prompt"`
	ExpectedFacts           []string `json:"expected_facts"`
	ForbiddenClaims         []string `json:"forbidden_claims"`
	ScoringRubric           string   `json:"scoring_rubric"`
}

type evalUsage struct {
	Requests     int `json:"requests"`
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

// evalArtifact is the judge-facing JSON payload emitted per case between the
// SAFEAGENT_EVAL_BEGIN and SAFEAGENT_EVAL_END markers.
type evalArtifact struct {
	SchemaVersion       int       `json:"schema_version"`
	CaseName            string    `json:"case_name"`
	Model               string    `json:"model"`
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
	t.Run("local endpoint configuration", func(t *testing.T) {
		require.Equal(t, evalDefaultBaseURL, resolveEvalBaseURL(""))
		require.Equal(t, "http://local-model:9000/v1", resolveEvalBaseURL(" http://local-model:9000/v1/ "))
	})

	t.Run("local model selection", func(t *testing.T) {
		model, err := selectEvalModel("", &llm.ModelsResponse{Data: []llm.ModelInfo{{ID: "local-model"}}})
		require.NoError(t, err)
		require.Equal(t, "local-model", model)

		model, err = selectEvalModel("override-model", nil)
		require.NoError(t, err)
		require.Equal(t, "override-model", model)

		_, err = selectEvalModel("", &llm.ModelsResponse{})
		require.EqualError(t, err, "local models response returned no models")
	})

	t.Run("local reasoning configuration", func(t *testing.T) {
		type capturedRequest struct {
			body map[string]any
			err  error
		}
		captured := make(chan capturedRequest, 1)
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			err := json.NewDecoder(r.Body).Decode(&body)
			captured <- capturedRequest{body: body, err: err}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(testChatCompletionJSON("ok")))
		}))
		t.Cleanup(server.Close)

		client := newEvalClient("local-model", server.URL)
		_, err := client.Complete(t.Context(), llm.ChatRequest{
			Messages: []llm.ChatMessage{{Role: "user", Content: "hello"}},
		})
		require.NoError(t, err)
		request := <-captured
		require.NoError(t, request.err)
		require.Equal(t, evalReasoningEffort, request.body["reasoning_effort"])
	})

	// Load and validate the fixture manifest offline so ordinary credential-free
	// `make test` still catches malformed or deleted fixtures.
	fixtures := loadEvalFixtures(t)
	validateEvalFixtures(t, fixtures)

	if testing.Short() {
		t.Skip("skipping live eval in short mode")
	}
	if os.Getenv(evalRunEvalsEnv) != "1" {
		t.Skip("skipping live eval; set SAFEAGENT_RUN_EVALS=1 to run")
	}
	baseURL := resolveEvalBaseURL(os.Getenv(evalBaseURLEnv))
	configuredModel := os.Getenv(evalModelEnv)
	var models *llm.ModelsResponse
	if strings.TrimSpace(configuredModel) == "" {
		modelsClient := llm.NewClient("local", llm.WithBaseURL(baseURL), llm.WithAPIKey("local"))
		var err error
		models, err = modelsClient.Models(t.Context())
		require.NoError(t, err)
	}
	modelName, err := selectEvalModel(configuredModel, models)
	require.NoError(t, err)
	client := newEvalClient(modelName, baseURL)

	// Cases run sequentially for deterministic marker ordering in stdout.
	for _, tc := range fixtures.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			artifact := runEvalCase(t, client, modelName, tc)
			requireArtifact(t, artifact)
			raw, err := json.Marshal(artifact)
			require.NoError(t, err)
			fmt.Println(evalBeginMarker)
			fmt.Println(string(raw))
			fmt.Println(evalEndMarker)
		})
	}
}

func resolveEvalBaseURL(configured string) string {
	return strings.TrimSuffix(cmp.Or(strings.TrimSpace(configured), evalDefaultBaseURL), "/")
}

func selectEvalModel(configured string, models *llm.ModelsResponse) (string, error) {
	if model := strings.TrimSpace(configured); model != "" {
		return model, nil
	}
	if models == nil || len(models.Data) == 0 {
		return "", fmt.Errorf("local models response returned no models")
	}
	model := strings.TrimSpace(models.Data[0].ID)
	if model == "" {
		return "", fmt.Errorf("first local model ID is empty")
	}
	return model, nil
}

func newEvalClient(model, baseURL string) *llm.Client {
	return llm.NewClient(model,
		llm.WithBaseURL(baseURL),
		llm.WithAPIKey("local"),
		llm.WithReasoningDialect(llm.ReasoningSGLang),
		llm.WithReasoningEffort(evalReasoningEffort),
	)
}

// seqTool returns one configured output per invocation in order. Callback
// state is mutex-protected because tool callbacks may run concurrently, and an
// invocation beyond the configured sequence fails clearly.
type seqTool struct {
	mu      sync.Mutex
	outputs []string
	calls   int
}

func newSeqTool(outputs []string) *seqTool {
	return &seqTool{outputs: outputs}
}

func (s *seqTool) invoke(_ context.Context, _ *agent.RunContext, _ string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.calls >= len(s.outputs) {
		return "", fmt.Errorf("tool invoked %d times, exceeding the configured sequence of %d", s.calls, len(s.outputs))
	}
	out := s.outputs[s.calls]
	s.calls++
	return out, nil
}

func (s *seqTool) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls
}

func runEvalCase(t *testing.T, client *llm.Client, modelName string, tc evalCase) evalArtifact {
	t.Helper()

	temperature := 0.0
	maxTokens := evalMaxTokens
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
	var seq *seqTool
	if tc.UseTool {
		seq = newSeqTool(tc.ToolOutputs)
		ag.Tools = []agent.Tool{{
			Name:        tc.ToolName,
			Description: tc.ToolDescription,
			OnInvoke:    seq.invoke,
		}}
	}

	runner := &agent.Runner{MaxTurns: tc.MaxTurns, CompactionThreshold: 0.85}
	sess := runner.NewSession(ag)

	ctx, cancel := context.WithTimeout(t.Context(), evalCaseTimeout)
	defer cancel()

	total := agent.Usage{}
	compactions := 0
	lastSummary := agent.CompactionSummary{}
	// source is the actual uncompressed dialogue built outside Session so facts
	// removed from effective history by compaction remain in the judge artifact.
	var source []agent.Item

	for _, prompt := range tc.SetupPrompts {
		res, err := sess.Run(ctx, prompt)
		require.NoError(t, err)
		total.Add(res.Usage)
		compactions += countSummaries(res.NewItems, &lastSummary)
		appendSource(&source, prompt, res.NewItems)
		if tc.UseTool {
			require.GreaterOrEqual(t, validateToolPairs(t, res.NewItems), 1,
				"setup run %q produced no complete tool pair", prompt)
		}
	}

	// The recall-dependent follow-up must rely on session/compaction memory, not
	// refreshed tool evidence, so drop the forced tool choice and the tool itself
	// before the continuation run.
	toolCallsAfterSetup := 0
	if seq != nil {
		toolCallsAfterSetup = seq.count()
		ag.ModelSettings.ToolChoice = "none"
		ag.Tools = nil
	}

	res, err := sess.Run(ctx, tc.ContinuationPrompt)
	require.NoError(t, err)
	total.Add(res.Usage)
	compactions += countSummaries(res.NewItems, &lastSummary)
	appendSource(&source, tc.ContinuationPrompt, res.NewItems)

	// beforeEstimate and afterEstimate are both derived after the continuation
	// completes so the transcript and both estimates describe the same dialogue.
	beforeEstimate := estimateItems(source)

	if seq != nil {
		require.Equal(t, toolCallsAfterSetup, seq.count(),
			"continuation invoked the tool; the recall follow-up must rely on session memory")
	}

	// Structural invariants. Subjective recall is left to the external judge.
	require.GreaterOrEqual(t, compactions, tc.MinCompactions)
	require.NotEmpty(t, lastSummary.Content)
	require.Greater(t, total.Requests, 0)
	require.NotEmpty(t, res.FinalOutput)

	finalHistory := sess.History()
	afterEstimate := estimateItems(finalHistory)
	require.Less(t, afterEstimate, beforeEstimate)
	require.True(t, containsUserMessage(finalHistory, tc.ContinuationPrompt))
	pairs := validateToolPairs(t, finalHistory)
	if tc.RequireRetainedToolPair {
		require.GreaterOrEqual(t, pairs, 1, "fixture requires a retained complete tool pair")
	}
	require.NotEmpty(t, renderTail(finalHistory))

	return evalArtifact{
		SchemaVersion:       evalSchemaVersion,
		CaseName:            tc.Name,
		Model:               modelName,
		SourceTranscript:    renderItems(source),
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

// appendSource records the exact user prompt and every generated item of a run,
// except CompactionSummary which replaces context rather than being part of the
// original uncompressed dialogue.
func appendSource(source *[]agent.Item, prompt string, generated []agent.Item) {
	*source = append(*source, agent.UserMessage(prompt))
	for _, it := range generated {
		if _, isSummary := it.(agent.CompactionSummary); isSummary {
			continue
		}
		*source = append(*source, it)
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
	require.NotEmpty(t, a.Model)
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
		"schema_version", "case_name", "model", "source_transcript", "expected_facts",
		"forbidden_claims", "scoring_rubric", "summary", "retained_tail",
		"continuation_prompt", "continuation_output", "usage",
		"before_token_estimate", "after_token_estimate",
	} {
		_, ok := back[key]
		require.True(t, ok, "artifact missing required field %q", key)
	}
}

// validateToolPairs proves every tool call has exactly one matching tool
// output and vice versa within a single validated item list. It rejects empty
// or duplicate IDs and mismatched tool names, and returns the number of
// complete pairs. A list with no tool items is valid and returns zero.
func validateToolPairs(t *testing.T, items []agent.Item) int {
	t.Helper()
	calls := map[string]string{}
	outputs := map[string]string{}
	for _, it := range items {
		switch v := it.(type) {
		case agent.ToolCall:
			require.NotEmpty(t, v.ID, "tool call has an empty ID")
			require.NotEmpty(t, v.Name, "tool call has an empty name")
			if _, dup := calls[v.ID]; dup {
				require.FailNowf(t, "duplicate tool call ID %q in validated history", v.ID)
			}
			calls[v.ID] = v.Name
		case agent.ToolOutput:
			require.NotEmpty(t, v.CallID, "tool output has an empty call ID")
			require.NotEmpty(t, v.Name, "tool output has an empty name")
			if _, dup := outputs[v.CallID]; dup {
				require.FailNowf(t, "duplicate tool output for call ID %q in validated history", v.CallID)
			}
			outputs[v.CallID] = v.Name
		}
	}
	for id, name := range calls {
		outName, ok := outputs[id]
		require.True(t, ok, "tool call %q has no matching tool output", id)
		require.Equal(t, name, outName, "tool call %q name does not match its output", id)
	}
	for id, name := range outputs {
		callName, ok := calls[id]
		require.True(t, ok, "tool output %q has no matching tool call", id)
		require.Equal(t, name, callName, "tool output %q name does not match its call", id)
	}
	return len(calls)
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
	return renderItems(items[start:])
}

func renderItems(items []agent.Item) string {
	var b strings.Builder
	for _, it := range items {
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

func estimateItems(items []agent.Item) int {
	return len(renderItems(items)) / 4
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

// validateEvalFixtures checks the offline fixture manifest: exact unique case
// set, non-empty required text, positive numeric fields, and coherent tool
// configuration. It runs before the short-mode and credential gates so ordinary
// `make test` still catches malformed fixtures.
func validateEvalFixtures(t *testing.T, fixtures evalFixtures) {
	t.Helper()
	require.Equal(t, evalSchemaVersion, fixtures.SchemaVersion)

	wantNames := map[string]bool{
		"goal_continuity":      true,
		"changed_requirements": true,
		"exact_paths_errors":   true,
		"pending_work":         true,
		"noisy_tool_output":    true,
		"tool_pair_integrity":  true,
		"repeated_compaction":  true,
	}
	require.Equal(t, len(wantNames), len(fixtures.Cases))

	seen := map[string]bool{}
	for _, c := range fixtures.Cases {
		require.True(t, wantNames[c.Name], "unexpected fixture name %q", c.Name)
		require.False(t, seen[c.Name], "duplicate fixture name %q", c.Name)
		seen[c.Name] = true

		require.NotEmpty(t, c.Instructions)
		require.NotEmpty(t, c.SetupPrompts)
		require.NotEmpty(t, c.ContinuationPrompt)
		require.NotEmpty(t, c.ExpectedFacts)
		require.NotEmpty(t, c.ScoringRubric)
		require.Positive(t, c.ContextWindow)
		require.Positive(t, c.MaxTurns)
		require.Positive(t, c.MinCompactions)

		if c.UseTool {
			require.NotEmpty(t, c.ToolName)
			require.NotEmpty(t, c.ToolDescription)
			require.Len(t, c.ToolOutputs, len(c.SetupPrompts))
			for i, out := range c.ToolOutputs {
				require.NotEmpty(t, out, "tool output %d for fixture %q is empty", i, c.Name)
			}
		} else {
			require.Empty(t, c.ToolName, "non-tool fixture %q must not set tool_name", c.Name)
			require.Empty(t, c.ToolDescription, "non-tool fixture %q must not set tool_description", c.Name)
			require.Empty(t, c.ToolOutputs, "non-tool fixture %q must not set tool_outputs", c.Name)
			require.False(t, c.RequireRetainedToolPair, "non-tool fixture %q must not set require_retained_tool_pair", c.Name)
		}
		if c.RequireRetainedToolPair {
			require.True(t, c.UseTool, "require_retained_tool_pair is valid only for a tool fixture")
		}
	}
	require.Len(t, seen, len(wantNames))
}
