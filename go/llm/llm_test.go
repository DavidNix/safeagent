package llm_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/DavidNix/safeagent/go/agent"
	"github.com/DavidNix/safeagent/go/llm"
	"github.com/stretchr/testify/require"
)

func TestClient_Complete(t *testing.T) {
	t.Parallel()

	t.Run("default base url points to openrouter", func(t *testing.T) {
		require.Equal(t, "https://openrouter.ai/api/v1", llm.DefaultBaseURL)
	})

	t.Run("e2e openrouter client", func(t *testing.T) {
		skipE2EInShortMode(t)
		apiKey := requireE2EEnv(t, openRouterAPIKeyEnv)
		ctx, cancel := e2eContext(t)
		defer cancel()

		client := newOpenRouterE2EClient(apiKey, "")

		runLLME2ECompletion(t, ctx, client, "SAFEAGENT_LLM_OPENROUTER_E2E")
	})

	t.Run("e2e openrouter reasoning", func(t *testing.T) {
		skipE2EInShortMode(t)
		apiKey := requireE2EEnv(t, openRouterAPIKeyEnv)
		ctx, cancel := e2eContext(t)
		defer cancel()

		client := newOpenRouterReasoningE2EClient(apiKey, "")

		runLLMReasoningE2ECompletion(t, ctx, client, "SAFEAGENT_LLM_OPENROUTER_REASONING_E2E")
	})

	t.Run("e2e openrouter structured output", func(t *testing.T) {
		skipE2EInShortMode(t)
		apiKey := requireE2EEnv(t, openRouterAPIKeyEnv)
		ctx, cancel := e2eContext(t)
		defer cancel()

		client := newOpenRouterE2EClient(apiKey, "")

		runLLMStructuredOutputE2E(t, ctx, client, "SAFEAGENT_LLM_OPENROUTER_STRUCTURED_E2E")
	})

	t.Run("e2e local client", func(t *testing.T) {
		skipE2EInShortMode(t)
		baseURL := requireE2EEnv(t, aiBaseURLEnv)
		ctx, cancel := e2eContext(t)
		defer cancel()

		client := newLocalE2EClient(t, ctx, baseURL)

		runLLME2ECompletion(t, ctx, client, "SAFEAGENT_LLM_LOCAL_E2E")
	})

	t.Run("e2e local reasoning", func(t *testing.T) {
		skipE2EInShortMode(t)
		baseURL := requireE2EEnv(t, aiBaseURLEnv)
		ctx, cancel := e2eContext(t)
		defer cancel()

		client := newLocalReasoningE2EClient(t, ctx, baseURL)

		runLLMReasoningE2ECompletion(t, ctx, client, "SAFEAGENT_LLM_LOCAL_REASONING_E2E")
	})

	t.Run("e2e local structured output", func(t *testing.T) {
		skipE2EInShortMode(t)
		baseURL := requireE2EEnv(t, aiBaseURLEnv)
		ctx, cancel := e2eContext(t)
		defer cancel()

		client := newLocalE2EClient(t, ctx, baseURL)

		runLLMStructuredOutputE2E(t, ctx, client, "SAFEAGENT_LLM_LOCAL_STRUCTURED_E2E")
	})

	t.Run("happy path sends chat completion request and decodes api response", func(t *testing.T) {
		request := &capturedRequest{}
		server := chatCompletionServer(t, http.StatusOK, "It is sunny.", request, nil)
		t.Cleanup(server.Close)

		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL), llm.WithAPIKey("test-key"))
		resp, err := client.Complete(t.Context(), llm.ChatRequest{
			RequestTimeout: time.Minute,
			Messages: []llm.ChatMessage{
				{Role: "system", Content: "Be helpful"},
				{Role: "user", Content: "What is the weather in SF?"},
				{Role: "assistant", ToolCalls: []llm.ChatToolCall{{ID: "call_1", Type: "function", Function: llm.ChatFunctionCall{Name: "get_weather", Arguments: `{"city":"SF"}`}}}},
				{Role: "tool", Content: "sunny", ToolCallID: "call_1"},
			},
			Tools: []llm.ChatTool{{
				Type: "function",
				Function: llm.ChatFunctionDefinition{
					Name:        "get_weather",
					Description: "Get weather",
					Parameters:  json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`),
					Strict:      true,
				},
			}},
			Temperature:       new(0.5),
			TopP:              new(0.9),
			MaxTokens:         new(100),
			ParallelToolCalls: new(true),
			ToolChoice:        "auto",
		})

		require.NoError(t, err)
		require.Equal(t, "/chat/completions", request.Path)
		require.Equal(t, "Bearer test-key", request.Header.Get("Authorization"))
		require.JSONEq(t, `{
			"model": "gpt-test",
			"messages": [
				{"role":"system","content":"Be helpful"},
				{"role":"user","content":"What is the weather in SF?"},
				{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"SF\"}"}}]},
				{"role":"tool","content":"sunny","tool_call_id":"call_1"}
			],
			"tools": [
				{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"strict":true}}
			],
			"temperature": 0.5,
			"top_p": 0.9,
			"max_completion_tokens": 100,
			"parallel_tool_calls": true,
			"tool_choice": "auto"
		}`, string(request.Body))
		require.Equal(t, "chatcmpl-test", resp.ID)
		require.Equal(t, "It is sunny.", resp.Choices[0].Message.Content)
		require.Equal(t, []llm.ChatToolCall{{ID: "call_2", Type: "function", Function: llm.ChatFunctionCall{Name: "get_weather", Arguments: "{}"}}}, resp.Choices[0].Message.ToolCalls)
		require.Equal(t, llm.ChatUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15}, resp.Usage)
	})

	t.Run("decodes vllm reasoning field", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusOK, `{
			"id":"chatcmpl-test",
			"choices":[{"message":{"role":"assistant","content":"final","reasoning":"hidden chain"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}
		}`)
		t.Cleanup(server.Close)

		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL), llm.WithAPIKey("test-key"))

		resp, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hello"}}})

		require.NoError(t, err)
		require.Equal(t, "hidden chain", resp.Choices[0].Message.ReasoningContent)
		require.Equal(t, "final", resp.Choices[0].Message.Content)
	})

	t.Run("structured output serializes json schema and overrides extra fields", func(t *testing.T) {
		request := &capturedRequest{}
		server := chatCompletionServer(t, http.StatusOK, `{"answer":"done"}`, request, nil)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test",
			llm.WithBaseURL(server.URL),
			llm.WithExtraFields(map[string]any{
				"response_format": map[string]any{"type": "conflicting"},
			}),
		)
		schema := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}`)

		_, err := client.Complete(t.Context(), llm.ChatRequest{
			Messages: []llm.ChatMessage{{Role: "user", Content: "answer"}},
			StructuredOutput: &llm.StructuredOutput{
				Name:        "answer",
				Description: "A concise answer",
				Schema:      schema,
				Strict:      true,
			},
		})

		require.NoError(t, err)
		responseFormat, err := json.Marshal(request.JSONBody["response_format"])
		require.NoError(t, err)
		require.JSONEq(t, `{
			"type":"json_schema",
			"json_schema":{
				"name":"answer",
				"description":"A concise answer",
				"schema":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false},
				"strict":true
			}
		}`, string(responseFormat))
	})

	t.Run("invalid structured output schema fails before provider request", func(t *testing.T) {
		var hits atomic.Int32
		server := chatCompletionServer(t, http.StatusOK, "unused", nil, &hits)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{
			StructuredOutput: &llm.StructuredOutput{Name: "invalid", Schema: json.RawMessage(`{`)},
		})

		require.EqualError(t, err, "marshal chat completions request: json: error calling MarshalJSON for type json.RawMessage: unexpected end of JSON input")
		require.Equal(t, int32(0), hits.Load())
	})

	t.Run("provider option recipes apply openrouter and vllm configuration", func(t *testing.T) {
		primaryRequest := &capturedRequest{}
		primaryServer := chatCompletionServer(t, http.StatusServiceUnavailable, "", primaryRequest, nil)
		t.Cleanup(primaryServer.Close)

		fallbackRequest := &capturedRequest{}
		fallbackServer := chatCompletionServer(t, http.StatusOK, `{"fallback":true}`, fallbackRequest, nil)
		t.Cleanup(fallbackServer.Close)

		primary := llm.NewClient("vllm-chat",
			llm.WithProviderID("vllm-primary"),
			llm.WithAPIKey("local"),
			llm.WithBaseURL(primaryServer.URL),
			llm.WithReasoningDialect(llm.ReasoningVLLM),
			llm.WithExtraFields(map[string]any{
				"reasoning":                            map[string]any{"effort": "none"},
				"reasoning_effort":                     "none",
				"thinking_token_budget":                1,
				"chat_template_kwargs.test_value":      "preserved",
				"chat_template_kwargs.enable_thinking": false,
			}),
		)
		fallback := llm.NewClient("openrouter-chat",
			llm.WithProviderID("openrouter-fallback"),
			llm.WithAPIKey("openrouter-key"),
			llm.WithBaseURL(fallbackServer.URL),
			llm.WithHeaders(map[string]string{
				"HTTP-Referer":      "https://safeagent.example",
				"X-Title":           "SafeAgent",
				"X-OpenRouter-Test": "yes",
			}),
			llm.WithQueryParams(map[string]string{"route": "openrouter"}),
			llm.WithExtraFields(map[string]any{
				"provider":         map[string]any{"zdr": true},
				"reasoning":        map[string]any{"effort": "none", "exclude": true},
				"reasoning_effort": "high",
			}),
			llm.WithReasoningDialect(llm.ReasoningOpenRouter),
		)
		events := make(chan llm.FailoverEvent, 1)
		breaker := llm.NewCircuitBreakerWithConfig(llm.BreakerConfig{
			OnFailover: func(_ context.Context, event llm.FailoverEvent) {
				events <- event
			},
		}, primary, fallback)

		resp, err := breaker.Complete(t.Context(), llm.ChatRequest{
			Messages:             []llm.ChatMessage{{Role: "user", Content: "hello"}},
			ReasoningTokenBudget: 128,
		})

		require.NoError(t, err)
		require.NotNil(t, resp)
		require.Equal(t, "vllm-chat", primaryRequest.JSONBody["model"])
		require.InDelta(t, 128, primaryRequest.JSONBody["thinking_token_budget"], 0.0001)
		chatTemplateKwargs, ok := primaryRequest.JSONBody["chat_template_kwargs"].(map[string]any)
		require.True(t, ok)
		require.Equal(t, true, chatTemplateKwargs["enable_thinking"])
		require.Equal(t, "preserved", chatTemplateKwargs["test_value"])
		require.NotContains(t, primaryRequest.JSONBody, "reasoning")
		require.NotContains(t, primaryRequest.JSONBody, "reasoning_effort")

		require.Equal(t, "openrouter-chat", fallbackRequest.JSONBody["model"])
		require.Equal(t, "Bearer openrouter-key", fallbackRequest.Header.Get("Authorization"))
		require.Equal(t, "https://safeagent.example", fallbackRequest.Header.Get("HTTP-Referer"))
		require.Equal(t, "SafeAgent", fallbackRequest.Header.Get("X-Title"))
		require.Equal(t, "yes", fallbackRequest.Header.Get("X-OpenRouter-Test"))
		require.Equal(t, "openrouter", fallbackRequest.Query.Get("route"))
		require.NotContains(t, fallbackRequest.JSONBody, "thinking_token_budget")
		reasoning, ok := fallbackRequest.JSONBody["reasoning"].(map[string]any)
		require.True(t, ok)
		require.InDelta(t, 128, reasoning["max_tokens"], 0.0001)
		require.NotContains(t, reasoning, "effort")
		require.Equal(t, true, reasoning["exclude"])
		require.NotContains(t, fallbackRequest.JSONBody, "reasoning_effort")
		provider, ok := fallbackRequest.JSONBody["provider"].(map[string]any)
		require.True(t, ok)
		require.Equal(t, true, provider["zdr"])
		event := <-events
		require.Equal(t, "vllm-primary", event.FromProvider)
		require.Equal(t, "openrouter-fallback", event.ToProvider)
	})

	t.Run("reasoning options translate per dialect", func(t *testing.T) {
		tests := []struct {
			name     string
			opts     []llm.Option
			budget   int
			wantBody string
		}{
			{
				name:     "openrouter budget",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningOpenRouter)},
				budget:   128,
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning":{"max_tokens":128}}`,
			},
			{
				name:     "openrouter budget disabled",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningOpenRouter)},
				budget:   0,
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning":{"effort":"none"}}`,
			},
			{
				name:     "openrouter effort beats budget",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningOpenRouter), llm.WithReasoningEffort("high")},
				budget:   128,
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning":{"effort":"high"}}`,
			},
			{
				name:     "openrouter effort none",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningOpenRouter), llm.WithReasoningEffort("none")},
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning":{"effort":"none"}}`,
			},
			{
				name:     "vllm budget",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningVLLM)},
				budget:   128,
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"thinking_token_budget":128,"chat_template_kwargs":{"enable_thinking":true}}`,
			},
			{
				name:     "vllm budget disabled",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningVLLM)},
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":false}}`,
			},
			{
				name:     "vllm effort beats budget",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningVLLM), llm.WithReasoningEffort("high")},
				budget:   128,
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":true}}`,
			},
			{
				name:     "vllm effort none disables thinking",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningVLLM), llm.WithReasoningEffort("none")},
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":false}}`,
			},
			{
				name:     "sglang effort beats budget",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningSGLang), llm.WithReasoningEffort("high")},
				budget:   128,
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning_effort":"high"}`,
			},
			{
				name:     "sglang without effort emits nothing",
				opts:     []llm.Option{llm.WithReasoningDialect(llm.ReasoningSGLang)},
				budget:   128,
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}]}`,
			},
			{
				name:     "no dialect emits no reasoning fields",
				opts:     []llm.Option{llm.WithReasoningEffort("high")},
				budget:   128,
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}]}`,
			},
			{
				name: "openrouter effort overrides extra fields",
				opts: []llm.Option{llm.WithReasoningDialect(llm.ReasoningOpenRouter), llm.WithReasoningEffort("low"), llm.WithExtraFields(map[string]any{
					"reasoning": map[string]any{"effort": "max"},
				})},
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning":{"effort":"low"}}`,
			},
			{
				name: "sglang effort overrides extra fields",
				opts: []llm.Option{llm.WithReasoningDialect(llm.ReasoningSGLang), llm.WithReasoningEffort("low"), llm.WithExtraFields(map[string]any{
					"reasoning_effort": "max",
				})},
				wantBody: `{"model":"chat","messages":[{"role":"user","content":"hello"}],"reasoning_effort":"low"}`,
			},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				request := &capturedRequest{}
				server := chatCompletionServer(t, http.StatusOK, "ok", request, nil)
				t.Cleanup(server.Close)
				client := llm.NewClient("chat", append([]llm.Option{llm.WithBaseURL(server.URL)}, test.opts...)...)

				_, err := client.Complete(t.Context(), llm.ChatRequest{
					Messages:             []llm.ChatMessage{{Role: "user", Content: "hello"}},
					ReasoningTokenBudget: test.budget,
				})

				require.NoError(t, err)
				require.JSONEq(t, test.wantBody, string(request.Body))
			})
		}
	})

	t.Run("retry recovers from transient errors with dialect options", func(t *testing.T) {
		tests := []struct {
			name      string
			newClient func(string) *llm.Client
		}{
			{
				name: "vllm",
				newClient: func(baseURL string) *llm.Client {
					return llm.NewClient("vllm-chat",
						llm.WithBaseURL(baseURL),
						llm.WithReasoningDialect(llm.ReasoningVLLM),
						llm.WithRetry(llm.RetryConfig{Attempts: 2, Delay: time.Nanosecond, DelayType: llm.FixedDelay}),
					)
				},
			},
			{
				name: "openrouter",
				newClient: func(baseURL string) *llm.Client {
					return llm.NewClient("openrouter-chat",
						llm.WithBaseURL(baseURL),
						llm.WithReasoningDialect(llm.ReasoningOpenRouter),
						llm.WithRetry(llm.RetryConfig{Attempts: 2, Delay: time.Nanosecond, DelayType: llm.FixedDelay}),
					)
				},
			},
		}
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				var attempts atomic.Int32
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					if attempts.Add(1) == 1 {
						w.WriteHeader(http.StatusServiceUnavailable)
						return
					}
					writeChatCompletion(w, "recovered")
				}))
				t.Cleanup(server.Close)

				resp, err := test.newClient(server.URL).Complete(t.Context(), llm.ChatRequest{})

				require.NoError(t, err)
				require.Equal(t, "recovered", resp.Choices[0].Message.Content)
				require.Equal(t, int32(2), attempts.Load())
			})
		}
	})

	t.Run("zero data retention extra fields compose with provider order", func(t *testing.T) {
		var missingZDR atomic.Bool
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			if err != nil {
				missingZDR.Store(true)
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			var payload map[string]any
			if err := json.Unmarshal(body, &payload); err != nil {
				missingZDR.Store(true)
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			provider, ok := payload["provider"].(map[string]any)
			if !ok || provider["zdr"] != true || provider["order"] == nil {
				missingZDR.Store(true)
			}
			writeChatCompletion(w, "ok")
		}))
		t.Cleanup(server.Close)

		client := llm.NewClient("test",
			llm.WithBaseURL(server.URL),
			llm.WithExtraFields(map[string]any{
				"provider":     map[string]any{"order": []string{"test-provider"}},
				"provider.zdr": true,
			}),
		)
		for range 100 {
			_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hello"}}})
			require.NoError(t, err)
		}

		require.False(t, missingZDR.Load())
	})

	t.Run("empty message content is serialized by role", func(t *testing.T) {
		request := &capturedRequest{}
		server := chatCompletionServer(t, http.StatusOK, "ok", request, nil)
		t.Cleanup(server.Close)
		client := llm.NewClient("test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{
			{Role: "system"},
			{Role: "user"},
			{Role: "assistant", ToolCalls: []llm.ChatToolCall{{ID: "call_1", Type: "function", Function: llm.ChatFunctionCall{Name: "empty", Arguments: "{}"}}}},
			{Role: "tool", ToolCallID: "call_1"},
		}})

		require.NoError(t, err)
		messages := request.JSONBody["messages"].([]any)
		require.Equal(t, "", messages[0].(map[string]any)["content"])
		require.Equal(t, "", messages[1].(map[string]any)["content"])
		require.NotContains(t, messages[2].(map[string]any), "content")
		require.Equal(t, "", messages[3].(map[string]any)["content"])
	})

	t.Run("reasoning is disabled by default for vllm dialect", func(t *testing.T) {
		request := &capturedRequest{}
		server := chatCompletionServer(t, http.StatusOK, `{"ok":true}`, request, nil)
		t.Cleanup(server.Close)

		client := llm.NewClient("vllm-chat",
			llm.WithAPIKey("local-key"),
			llm.WithBaseURL(server.URL),
			llm.WithHeaders(map[string]string{"X-VLLM-Header": "present"}),
			llm.WithQueryParams(map[string]string{"backend": "vllm"}),
			llm.WithReasoningDialect(llm.ReasoningVLLM),
		)

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hello"}}})

		require.NoError(t, err)
		require.Equal(t, "Bearer local-key", request.Header.Get("Authorization"))
		require.Equal(t, "present", request.Header.Get("X-VLLM-Header"))
		require.Equal(t, "vllm", request.Query.Get("backend"))
		require.NotContains(t, request.JSONBody, "thinking_token_budget")
		require.Equal(t, "none", request.JSONBody["reasoning_effort"])
		chatTemplateKwargs, ok := request.JSONBody["chat_template_kwargs"].(map[string]any)
		require.True(t, ok)
		require.Equal(t, false, chatTemplateKwargs["enable_thinking"])
		require.NotContains(t, request.JSONBody, "reasoning")
	})

	t.Run("reasoning is disabled by default for openrouter dialect", func(t *testing.T) {
		request := &capturedRequest{}
		server := chatCompletionServer(t, http.StatusOK, `{"ok":true}`, request, nil)
		t.Cleanup(server.Close)
		client := llm.NewClient("openrouter-chat",
			llm.WithBaseURL(server.URL),
			llm.WithReasoningDialect(llm.ReasoningOpenRouter),
		)

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hello"}}})

		require.NoError(t, err)
		reasoning, ok := request.JSONBody["reasoning"].(map[string]any)
		require.True(t, ok)
		require.Equal(t, "none", reasoning["effort"])
		require.NotContains(t, reasoning, "max_tokens")
		require.NotContains(t, request.JSONBody, "reasoning_effort")
	})

	t.Run("status error makes one request", func(t *testing.T) {
		var attempts atomic.Int32
		server := chatCompletionServer(t, http.StatusBadRequest, "", nil, &attempts)
		t.Cleanup(server.Close)

		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		require.EqualError(t, err, "chat completions returned status 400")
		require.Equal(t, int32(1), attempts.Load())
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("server error makes one request", func(t *testing.T) {
		var attempts atomic.Int32
		server := chatCompletionServer(t, http.StatusInternalServerError, "", nil, &attempts)
		t.Cleanup(server.Close)

		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		require.EqualError(t, err, "chat completions returned status 500")
		require.Equal(t, int32(1), attempts.Load())
	})

	t.Run("configured attempts recover from transient status errors", func(t *testing.T) {
		var attempts atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			if attempts.Add(1) < 3 {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			writeChatCompletion(w, "recovered")
		}))
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test",
			llm.WithBaseURL(server.URL),
			llm.WithRetry(llm.RetryConfig{Attempts: 3, Delay: time.Nanosecond, DelayType: llm.FixedDelay}),
		)

		resp, err := client.Complete(t.Context(), llm.ChatRequest{})

		require.NoError(t, err)
		require.Equal(t, "recovered", resp.Choices[0].Message.Content)
		require.Equal(t, int32(3), attempts.Load())
	})

	t.Run("configured retries skip permanent status errors", func(t *testing.T) {
		for _, status := range []int{
			http.StatusBadRequest,
			http.StatusUnauthorized,
			http.StatusForbidden,
			http.StatusNotFound,
			http.StatusRequestEntityTooLarge,
		} {
			t.Run(http.StatusText(status), func(t *testing.T) {
				var attempts atomic.Int32
				server := chatCompletionServer(t, status, "", nil, &attempts)
				t.Cleanup(server.Close)
				client := llm.NewClient("gpt-test",
					llm.WithBaseURL(server.URL),
					llm.WithRetry(llm.RetryConfig{Attempts: 3, Delay: -1, DelayType: llm.FixedDelay}),
				)

				_, err := client.Complete(t.Context(), llm.ChatRequest{})

				require.EqualError(t, err, fmt.Sprintf("chat completions returned status %d", status))
				require.Equal(t, int32(1), attempts.Load())
			})
		}
	})

	t.Run("configured retries recover from transport errors", func(t *testing.T) {
		var attempts atomic.Int32
		client := llm.NewClient("gpt-test",
			llm.WithRetry(llm.RetryConfig{Attempts: 2, Delay: time.Nanosecond, DelayType: llm.FixedDelay}),
			llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				if attempts.Add(1) == 1 {
					return nil, errors.New("connection failed")
				}
				return testHTTPResponse(http.StatusOK, "recovered"), nil
			})}),
		)

		resp, err := client.Complete(t.Context(), llm.ChatRequest{})

		require.NoError(t, err)
		require.Equal(t, "recovered", resp.Choices[0].Message.Content)
		require.Equal(t, int32(2), attempts.Load())
	})

	t.Run("configured retries recover from response read errors", func(t *testing.T) {
		var attempts atomic.Int32
		client := llm.NewClient("gpt-test",
			llm.WithRetry(llm.RetryConfig{Attempts: 2, Delay: time.Nanosecond, DelayType: llm.FixedDelay}),
			llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				if attempts.Add(1) == 1 {
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     make(http.Header),
						Body:       readErrorBody{},
					}, nil
				}
				return testHTTPResponse(http.StatusOK, "recovered"), nil
			})}),
		)

		resp, err := client.Complete(t.Context(), llm.ChatRequest{})

		require.NoError(t, err)
		require.Equal(t, "recovered", resp.Choices[0].Message.Content)
		require.Equal(t, int32(2), attempts.Load())
	})

	t.Run("enabled retry defaults use backoff without a maximum delay", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			var attempts atomic.Int32
			client := llm.NewClient("gpt-test",
				llm.WithRetry(llm.RetryConfig{Attempts: 2, MaxJitter: -1}),
				llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
					if attempts.Add(1) == 1 {
						return testHTTPResponse(http.StatusServiceUnavailable, ""), nil
					}
					return testHTTPResponse(http.StatusOK, "recovered"), nil
				})}),
			)
			start := time.Now()

			resp, err := client.Complete(t.Context(), llm.ChatRequest{})

			require.NoError(t, err)
			require.Equal(t, "recovered", resp.Choices[0].Message.Content)
			require.Equal(t, llm.DefaultRetryDelay, time.Since(start))
		})
	})

	t.Run("delay strategy and maximum delay control retry wait", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			var attempts atomic.Int32
			client := llm.NewClient("gpt-test",
				llm.WithRetry(llm.RetryConfig{
					Attempts:  2,
					Delay:     3 * time.Second,
					MaxDelay:  2 * time.Second,
					MaxJitter: 4 * time.Second,
					DelayType: func(attempt uint, err error, config llm.DelayContext) time.Duration {
						require.Equal(t, uint(1), attempt)
						require.EqualError(t, err, "chat completions returned status 503")
						require.Equal(t, 3*time.Second, config.Delay())
						require.Equal(t, 2*time.Second, config.MaxDelay())
						require.Equal(t, 4*time.Second, config.MaxJitter())
						return time.Hour
					},
				}),
				llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
					if attempts.Add(1) == 1 {
						return testHTTPResponse(http.StatusServiceUnavailable, ""), nil
					}
					return testHTTPResponse(http.StatusOK, "recovered"), nil
				})}),
			)
			start := time.Now()

			resp, err := client.Complete(t.Context(), llm.ChatRequest{})

			require.NoError(t, err)
			require.Equal(t, "recovered", resp.Choices[0].Message.Content)
			require.Equal(t, 2*time.Second, time.Since(start))
		})
	})

	t.Run("caller deadline stops retry delay", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			var attempts atomic.Int32
			client := llm.NewClient("gpt-test",
				llm.WithRetry(llm.RetryConfig{Attempts: 3, Delay: time.Hour, DelayType: llm.FixedDelay}),
				llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
					attempts.Add(1)
					return testHTTPResponse(http.StatusServiceUnavailable, ""), nil
				})}),
			)
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()

			_, err := client.Complete(ctx, llm.ChatRequest{})

			require.ErrorIs(t, err, context.DeadlineExceeded)
			require.Equal(t, int32(1), attempts.Load())
		})
	})

	t.Run("request timeout is refreshed for each retry", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			var attempts atomic.Int32
			client := llm.NewClient("gpt-test",
				llm.WithRequestTimeout(time.Second),
				llm.WithRetry(llm.RetryConfig{Attempts: 2, Delay: time.Nanosecond, DelayType: llm.FixedDelay}),
				llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
					deadline, ok := req.Context().Deadline()
					require.True(t, ok)
					require.Equal(t, time.Second, time.Until(deadline))
					if attempts.Add(1) == 1 {
						<-req.Context().Done()
						return nil, req.Context().Err()
					}
					return testHTTPResponse(http.StatusOK, "recovered"), nil
				})}),
			)

			resp, err := client.Complete(t.Context(), llm.ChatRequest{})

			require.NoError(t, err)
			require.Equal(t, "recovered", resp.Choices[0].Message.Content)
			require.Equal(t, int32(2), attempts.Load())
		})
	})

	t.Run("request timeout cancels one provider attempt", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			client := llm.NewClient("gpt-test",
				llm.WithRequestTimeout(time.Second),
				llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
					<-req.Context().Done()
					return nil, req.Context().Err()
				})}),
			)

			_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

			require.ErrorIs(t, err, context.DeadlineExceeded)
		})
	})

	t.Run("request timeout overrides client default", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			client := llm.NewClient("gpt-test",
				llm.WithRequestTimeout(time.Second),
				llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
					deadline, ok := req.Context().Deadline()
					require.True(t, ok)
					require.Equal(t, 2*time.Second, time.Until(deadline))
					return testHTTPResponse(http.StatusOK, "ok"), nil
				})}),
			)

			resp, err := client.Complete(t.Context(), llm.ChatRequest{
				Messages:       []llm.ChatMessage{{Role: "user", Content: "hi"}},
				RequestTimeout: 2 * time.Second,
			})

			require.NoError(t, err)
			require.Equal(t, "ok", resp.Choices[0].Message.Content)
		})
	})

	t.Run("negative request timeout disables client default", func(t *testing.T) {
		client := llm.NewClient("gpt-test",
			llm.WithRequestTimeout(time.Second),
			llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				_, hasDeadline := req.Context().Deadline()
				require.False(t, hasDeadline)
				return testHTTPResponse(http.StatusOK, "ok"), nil
			})}),
		)

		resp, err := client.Complete(t.Context(), llm.ChatRequest{
			Messages:       []llm.ChatMessage{{Role: "user", Content: "hi"}},
			RequestTimeout: -1,
		})

		require.NoError(t, err)
		require.Equal(t, "ok", resp.Choices[0].Message.Content)
	})

	t.Run("caller cancellation takes precedence over serialization", func(t *testing.T) {
		client := llm.NewClient("gpt-test")
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := client.Complete(ctx, llm.ChatRequest{ToolChoice: func() {}})

		require.ErrorIs(t, err, context.Canceled)
	})

	t.Run("zero request timeout disables client deadline", func(t *testing.T) {
		client := llm.NewClient("gpt-test",
			llm.WithRequestTimeout(0),
			llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				_, hasDeadline := req.Context().Deadline()
				require.False(t, hasDeadline)
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     make(http.Header),
					Body:       io.NopCloser(strings.NewReader(chatCompletionJSON("ok"))),
				}, nil
			})}),
		)

		resp, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		require.NoError(t, err)
		require.Equal(t, "ok", resp.Choices[0].Message.Content)
	})

	t.Run("response body exceeding limit returns typed error", func(t *testing.T) {
		server := chatCompletionServer(t, http.StatusOK, "too large", nil, nil)
		t.Cleanup(server.Close)

		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL), llm.WithMaxResponseBytes(8))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		require.EqualError(t, err, "read chat completions response: chat completions response exceeded 8 bytes")
		var tooLarge *llm.ResponseTooLargeError
		require.ErrorAs(t, err, &tooLarge)
		require.Equal(t, int64(8), tooLarge.Limit)
	})

	for _, status := range []int{http.StatusTooManyRequests, http.StatusServiceUnavailable} {
		t.Run(fmt.Sprintf("oversized status %d response falls back", status), func(t *testing.T) {
			primaryServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(status)
				_, _ = w.Write([]byte(strings.Repeat("x", 32)))
			}))
			t.Cleanup(primaryServer.Close)
			fallbackServer := chatCompletionServer(t, http.StatusOK, "fallback", nil, nil)
			t.Cleanup(fallbackServer.Close)

			primary := llm.NewClient("primary", llm.WithBaseURL(primaryServer.URL), llm.WithMaxResponseBytes(8))
			fallback := llm.NewClient("fallback", llm.WithBaseURL(fallbackServer.URL))
			breaker := llm.NewCircuitBreaker(primary, fallback)

			resp, err := breaker.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hello"}}})

			require.NoError(t, err)
			require.Equal(t, "fallback", resp.Choices[0].Message.Content)
		})
	}

	t.Run("openrouter structured overflow returns typed error that unwraps to status error", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{
			"error":{
				"message":"This model's maximum context length is 200000 tokens",
				"code":400,
				"metadata":{"error_type":"context_length_exceeded"}
			}
		}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.ErrorAs(t, err, &overflow)
		var statusErr *llm.StatusError
		require.ErrorAs(t, overflow, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("openrouter legacy overflow code returns typed error", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"code":"context_length_exceeded","message":"context too long"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.ErrorAs(t, err, &overflow)
	})

	t.Run("vllm narrow overflow message returns typed error", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"Input length 5000 exceeds the maximum context length of 4096"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.ErrorAs(t, err, &overflow)
	})

	t.Run("vllm direct overflow without filler returns typed error", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"Input length 5000 exceeds context length 4096"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.ErrorAs(t, err, &overflow)
	})

	t.Run("vllm direct overflow phrase without allowed count is not overflow", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"Input length 5000 exceeds context length"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.False(t, errors.As(err, &overflow))
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("vllm upload limit message is not overflow", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"Input length 5000 bytes exceeds upload limit 4096"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		// "exceeds upload limit" is unrelated to context length and must not
		// be classified as a context overflow.
		var overflow *llm.ContextOverflowError
		require.False(t, errors.As(err, &overflow))
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("vllm complete canonical overflow messages return typed error", func(t *testing.T) {
		messages := []string{
			"This model's maximum context length is 4096 tokens. However, you requested 5000 tokens.",
			"This model's maximum context length is 4096 tokens. However, your messages resulted in 5000 tokens.",
		}
		for _, message := range messages {
			t.Run(message, func(t *testing.T) {
				body := `{"error":{"message":"` + message + `"}}`
				server := rawJSONServer(t, http.StatusBadRequest, body)
				t.Cleanup(server.Close)
				client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

				_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

				var overflow *llm.ContextOverflowError
				require.ErrorAs(t, err, &overflow)
			})
		}
	})

	t.Run("vllm canonical message without requested count is not overflow", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"This model's maximum context length is 4096 tokens."}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.False(t, errors.As(err, &overflow))
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("structured error type overrides conflicting legacy code and message", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"metadata":{"error_type":"server_error"},"code":"context_length_exceeded","message":"Input length 5000 exceeds the maximum context length of 4096"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.False(t, errors.As(err, &overflow))
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("auxiliary json text containing overflow phrase is not classified", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"unrelated failure","echoed_input":"This model's maximum context length is 4096 tokens. However, you requested 5000 tokens"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.False(t, errors.As(err, &overflow))
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("unrelated bad request is not overflow", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"invalid prompt"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.False(t, errors.As(err, &overflow))
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("vllm text mentioning context length without narrow pattern is not overflow", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"This model's maximum context length is 4096 tokens. Please reduce the length of the messages."}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.False(t, errors.As(err, &overflow))
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("vllm engine prompt length overflow returns typed error wrapping status", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"The engine prompt length 1327246 exceeds the max_model_len 131072"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.ErrorAs(t, err, &overflow)
		var statusErr *llm.StatusError
		require.ErrorAs(t, overflow, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("vllm prompt length exceeds model length overflow returns typed error wrapping status", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"prompt length 200000 exceeds maximum model length 131072"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.ErrorAs(t, err, &overflow)
		var statusErr *llm.StatusError
		require.ErrorAs(t, overflow, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("vllm raw body engine prompt length overflow returns typed error", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `The engine prompt length 1327246 exceeds the max_model_len 131072`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.ErrorAs(t, err, &overflow)
		var statusErr *llm.StatusError
		require.ErrorAs(t, overflow, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("vllm engine prompt length without numeric limits is not overflow", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"The engine prompt length exceeds the max_model_len"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		var overflow *llm.ContextOverflowError
		require.False(t, errors.As(err, &overflow))
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("vllm prompt upload length message is not overflow", func(t *testing.T) {
		server := rawJSONServer(t, http.StatusBadRequest, `{"error":{"message":"prompt length 200000 exceeds the max upload prompt length 131072"}}`)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		// The upload-length wording is unrelated to the context window and must
		// not be classified as a context overflow.
		var overflow *llm.ContextOverflowError
		require.False(t, errors.As(err, &overflow))
		var statusErr *llm.StatusError
		require.ErrorAs(t, err, &statusErr)
		require.Equal(t, http.StatusBadRequest, statusErr.StatusCode)
	})

	t.Run("response body close error is ignored", func(t *testing.T) {
		closeErr := errors.New("close boom")
		client := llm.NewClient("gpt-test", llm.WithHTTPClient(&http.Client{
			Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       errorOnCloseBody{Reader: strings.NewReader(chatCompletionJSON("ok")), err: closeErr},
				}, nil
			}),
		}))

		resp, err := client.Complete(t.Context(), llm.ChatRequest{Messages: []llm.ChatMessage{{Role: "user", Content: "hi"}}})

		require.NoError(t, err)
		require.Equal(t, "ok", resp.Choices[0].Message.Content)
	})
}

func TestClient_Models(t *testing.T) {
	t.Parallel()

	t.Run("happy path", func(t *testing.T) {
		request := &capturedRequest{}
		server := modelsServer(t, http.StatusOK, `{
			"object":"list",
			"data":[{"id":"qwen3.6-35b-a3b-nvfp4","object":"model","created":123,"owned_by":"vllm"}]
		}`, request)
		t.Cleanup(server.Close)

		client := llm.NewClient("ignored",
			llm.WithBaseURL(server.URL),
			llm.WithAPIKey("test-key"),
			llm.WithHeaders(map[string]string{"X-Test-Header": "yes"}),
			llm.WithQueryParams(map[string]string{"backend": "vllm"}),
		)

		resp, err := client.Models(t.Context())

		require.NoError(t, err)
		require.Equal(t, http.MethodGet, request.Method)
		require.Equal(t, "/models", request.Path)
		require.Equal(t, "Bearer test-key", request.Header.Get("Authorization"))
		require.Equal(t, "yes", request.Header.Get("X-Test-Header"))
		require.Equal(t, "vllm", request.Query.Get("backend"))
		require.Equal(t, &llm.ModelsResponse{
			Object: "list",
			Data: []llm.ModelInfo{{
				ID:      "qwen3.6-35b-a3b-nvfp4",
				Object:  "model",
				Created: 123,
				OwnedBy: "vllm",
			}},
		}, resp)
	})

	t.Run("decodes openrouter context length and vllm max model len", func(t *testing.T) {
		server := modelsServer(t, http.StatusOK, `{
			"object":"list",
			"data":[
				{"id":"openrouter-model","object":"model","context_length":200000},
				{"id":"vllm-model","object":"model","max_model_len":8192}
			]
		}`, nil)
		t.Cleanup(server.Close)

		client := llm.NewClient("ignored", llm.WithBaseURL(server.URL))

		resp, err := client.Models(t.Context())

		require.NoError(t, err)
		require.Equal(t, 200000, resp.Data[0].ContextLength)
		require.Equal(t, 8192, resp.Data[1].MaxModelLen)
	})

	t.Run("status error", func(t *testing.T) {
		server := modelsServer(t, http.StatusServiceUnavailable, "down", nil)
		t.Cleanup(server.Close)

		client := llm.NewClient("ignored", llm.WithBaseURL(server.URL))

		_, err := client.Models(t.Context())

		require.EqualError(t, err, "models returned status 503: down")
	})

	t.Run("configured attempts recover from transient status errors", func(t *testing.T) {
		var attempts atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			if attempts.Add(1) == 1 {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"recovered"}]}`))
		}))
		t.Cleanup(server.Close)
		client := llm.NewClient("ignored",
			llm.WithBaseURL(server.URL),
			llm.WithRetry(llm.RetryConfig{Attempts: 2, Delay: time.Nanosecond, DelayType: llm.FixedDelay}),
		)

		resp, err := client.Models(t.Context())

		require.NoError(t, err)
		require.Equal(t, "recovered", resp.Data[0].ID)
		require.Equal(t, int32(2), attempts.Load())
	})

	t.Run("request timeout", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			client := llm.NewClient("ignored",
				llm.WithRequestTimeout(time.Second),
				llm.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
					<-req.Context().Done()
					return nil, req.Context().Err()
				})}),
			)

			_, err := client.Models(t.Context())

			require.ErrorIs(t, err, context.DeadlineExceeded)
		})
	})
}

func TestClient_ContextWindow(t *testing.T) {
	t.Parallel()

	t.Run("selects configured model by exact id and uses context length", func(t *testing.T) {
		server := modelsServer(t, http.StatusOK, `{
			"object":"list",
			"data":[
				{"id":"other","context_length":512},
				{"id":"gpt-test","context_length":4096,"max_model_len":128}
			]
		}`, nil)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		window, err := client.ContextWindow(t.Context())

		require.NoError(t, err)
		require.Equal(t, 4096, window)
	})

	t.Run("uses max model len when context length is absent", func(t *testing.T) {
		server := modelsServer(t, http.StatusOK, `{
			"object":"list",
			"data":[{"id":"gpt-test","max_model_len":8192}]
		}`, nil)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		window, err := client.ContextWindow(t.Context())

		require.NoError(t, err)
		require.Equal(t, 8192, window)
	})

	t.Run("missing model returns contextual error", func(t *testing.T) {
		server := modelsServer(t, http.StatusOK, `{"object":"list","data":[{"id":"other","context_length":4096}]}`, nil)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.ContextWindow(t.Context())

		require.Error(t, err)
	})

	t.Run("zero metadata returns contextual error", func(t *testing.T) {
		server := modelsServer(t, http.StatusOK, `{"object":"list","data":[{"id":"gpt-test"}]}`, nil)
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.ContextWindow(t.Context())

		require.Error(t, err)
	})

	t.Run("caches successful discovery", func(t *testing.T) {
		var hits atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			hits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"gpt-test","context_length":4096}]}`))
		}))
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		window, err := client.ContextWindow(t.Context())
		require.NoError(t, err)
		require.Equal(t, 4096, window)

		window, err = client.ContextWindow(t.Context())
		require.NoError(t, err)
		require.Equal(t, 4096, window)

		require.Equal(t, int32(1), hits.Load())
	})

	t.Run("does not cache transient discovery failure", func(t *testing.T) {
		var hits atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			if hits.Add(1) == 1 {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"gpt-test","context_length":4096}]}`))
		}))
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		_, err := client.ContextWindow(t.Context())
		require.Error(t, err)

		window, err := client.ContextWindow(t.Context())
		require.NoError(t, err)
		require.Equal(t, 4096, window)

		require.Equal(t, int32(2), hits.Load())
	})

	t.Run("concurrent discoveries converge on one published value", func(t *testing.T) {
		var requests atomic.Int32
		arrived := make(chan struct{}, 2)
		both := make(chan struct{})
		go func() {
			<-arrived
			<-arrived
			close(both)
		}()
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			n := requests.Add(1)
			arrived <- struct{}{}
			<-both
			w.Header().Set("Content-Type", "application/json")
			if n == 1 {
				_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"gpt-test","context_length":4096}]}`))
				return
			}
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"gpt-test","context_length":8192}]}`))
		}))
		t.Cleanup(server.Close)
		client := llm.NewClient("gpt-test", llm.WithBaseURL(server.URL))

		type result struct {
			window int
			err    error
		}
		results := make(chan result, 2)
		for range 2 {
			go func() {
				window, err := client.ContextWindow(t.Context())
				results <- result{window: window, err: err}
			}()
		}
		first := <-results
		second := <-results
		require.NoError(t, first.err)
		require.NoError(t, second.err)
		require.Equal(t, first.window, second.window)
		require.Contains(t, []int{4096, 8192}, first.window)

		window, err := client.ContextWindow(t.Context())
		require.NoError(t, err)
		require.Equal(t, first.window, window)
		require.Equal(t, int32(2), requests.Load())
	})

	t.Run("client satisfies agent context window model capability", func(t *testing.T) {
		var model agent.ContextWindowModel = llm.NewClient("gpt-test")

		require.NotNil(t, model)
	})

	t.Run("agent context window override is available", func(t *testing.T) {
		a := agent.Agent{ContextWindow: 8192}

		require.Equal(t, 8192, a.ContextWindow)
	})
}

type capturedRequest struct {
	Method   string
	Path     string
	Query    url.Values
	Header   http.Header
	Body     []byte
	JSONBody map[string]any
}

func chatCompletionServer(t *testing.T, status int, content string, captured *capturedRequest, hits *atomic.Int32) *httptest.Server {
	t.Helper()

	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hits != nil {
			hits.Add(1)
		}
		if err := captureJSONRequest(r, captured); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if status >= http.StatusBadRequest {
			w.WriteHeader(status)
			return
		}
		writeChatCompletion(w, content)
	}))
}

func modelsServer(t *testing.T, status int, body string, captured *capturedRequest) *httptest.Server {
	t.Helper()

	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		bodyBytes, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if captured != nil {
			captured.Method = r.Method
			captured.Path = r.URL.Path
			captured.Query = r.URL.Query()
			captured.Header = r.Header.Clone()
			captured.Body = bodyBytes
		}
		if status >= http.StatusBadRequest {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(body))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(body))
	}))
}

func rawJSONServer(t *testing.T, status int, body string) *httptest.Server {
	t.Helper()

	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := captureJSONRequest(r, nil); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if status >= http.StatusBadRequest {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(body))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(body))
	}))
}

func captureJSONRequest(r *http.Request, captured *capturedRequest) error {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return fmt.Errorf("read request body: %w", err)
	}
	var jsonBody map[string]any
	if err := json.Unmarshal(body, &jsonBody); err != nil {
		return fmt.Errorf("decode request body: %w", err)
	}
	if captured == nil {
		return nil
	}
	captured.Method = r.Method
	captured.Path = r.URL.Path
	captured.Query = r.URL.Query()
	captured.Header = r.Header.Clone()
	captured.Body = body
	captured.JSONBody = jsonBody
	return nil
}

func writeChatCompletion(w http.ResponseWriter, content string) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(chatCompletionJSON(content)))
}

func chatCompletionJSON(content string) string {
	body, err := json.Marshal(map[string]any{
		"id":     "chatcmpl-test",
		"object": "chat.completion",
		"model":  "test-chat-model",
		"choices": []map[string]any{
			{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": content,
					"tool_calls": []map[string]any{
						{"id": "call_2", "type": "function", "function": map[string]any{"name": "get_weather", "arguments": "{}"}},
					},
				},
				"finish_reason": "stop",
			},
		},
		"usage": map[string]any{
			"prompt_tokens":     10,
			"completion_tokens": 5,
			"total_tokens":      15,
		},
	})
	if err != nil {
		panic(err)
	}
	return string(body)
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

type errorOnCloseBody struct {
	*strings.Reader
	err error
}

func (b errorOnCloseBody) Close() error {
	return b.err
}

type readErrorBody struct{}

func (readErrorBody) Read([]byte) (int, error) {
	return 0, errors.New("read failed")
}

func (readErrorBody) Close() error {
	return nil
}
