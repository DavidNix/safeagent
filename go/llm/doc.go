// Package llm provides plain-HTTP clients for OpenAI-compatible Chat
// Completions and Embeddings APIs.
//
// Client and EmbeddingClient own the wire-level request and response types and
// can be configured for any compatible endpoint with Options: WithBaseURL,
// WithAPIKey, WithHeaders, WithQueryParams, WithExtraFields, WithRetry,
// WithRequestTimeout, WithHTTPClient, WithMaxResponseBytes, and the reasoning
// options described below.
//
// # Configuring providers
//
// There is one client. Configure a provider by composing options:
//
//	// OpenRouter. DefaultBaseURL already points at it.
//	client := llm.NewClient("openai/gpt-4.1",
//		llm.WithAPIKey(os.Getenv("OPENROUTER_API_KEY")),
//		llm.WithHeaders(map[string]string{
//			"HTTP-Referer": "https://example.com",
//			"X-Title":      "My App",
//		}),
//		llm.WithReasoningDialect(llm.ReasoningOpenRouter),
//	)
//
//	// SGLang or any other self-hosted server. Local deployments commonly
//	// ignore auth, so a placeholder key works.
//	client := llm.NewClient(model,
//		llm.WithBaseURL("http://localhost:30000/v1"),
//		llm.WithAPIKey("local"),
//		llm.WithReasoningDialect(llm.ReasoningSGLang),
//		llm.WithReasoningEffort("high"),
//	)
//
//	// vLLM.
//	client := llm.NewClient(model,
//		llm.WithBaseURL("http://localhost:8000/v1"),
//		llm.WithAPIKey("local"),
//		llm.WithReasoningDialect(llm.ReasoningVLLM),
//	)
//
// WithExtraFields adds static JSON body fields to every request; dotted keys
// create nested objects. For example, OpenRouter zero data retention is
// WithExtraFields(map[string]any{"provider.zdr": true}) and provider routing
// is WithExtraFields(map[string]any{"provider.order": []string{"..."}}).
//
// Embeddings use the same options through NewEmbeddingClient:
//
//	embedder := llm.NewEmbeddingClient(llm.EmbeddingConfig{Model: "baai/bge-m3"},
//		llm.WithBaseURL("http://localhost:30000/v1"),
//		llm.WithAPIKey("local"),
//	)
//
// # Reasoning
//
// Reasoning-capable providers use incompatible request fields, so reasoning
// requires a dialect: WithReasoningDialect(ReasoningOpenRouter,
// ReasoningVLLM, or ReasoningSGLang). Without a dialect, reasoning controls
// are ignored and requests carry only what extra fields add.
//
// With a dialect set, two controls apply: ChatRequest.ReasoningTokenBudget (a
// token count) and WithReasoningEffort (a qualitative level). Effort takes
// precedence over the budget on every dialect. Responses decode
// reasoning_content (and the legacy "reasoning" field) into
// ChatMessage.ReasoningContent regardless of dialect.
//
// Wire mapping by dialect:
//
//	Dialect	Budget wire fields	Effort wire fields	Effort values
//	OpenRouter	reasoning.max_tokens	reasoning.effort	model-dependent, e.g. low, medium, high
//	vLLM	thinking_token_budget and chat_template_kwargs.enable_thinking	reasoning_effort and chat_template_kwargs.enable_thinking	model- and template-dependent
//	SGLang	none (ignored)	reasoning_effort	none, minimal, low, medium, high, xhigh, max, or a float in [0, 0.99]
//
// A non-positive budget with no effort configured emits reasoning-off
// controls on OpenRouter (reasoning.effort "none") and vLLM (reasoning_effort
// "none" with enable_thinking false). SGLang emits nothing without an effort,
// so set WithReasoningEffort("none") to disable thinking explicitly. Setting
// effort to "none" disables reasoning on every dialect. Effort values pass
// through unvalidated; providers reject values they do not support.
//
// Two caveats worth knowing. vLLM accepts reasoning_effort on the wire but
// most chat templates ignore it, so the dialect pairs effort with the
// chat_template_kwargs.enable_thinking toggle, which is the dependable
// control. SGLang instead propagates reasoning_effort into per-model
// chat-template kwargs server-side, so effort alone controls reasoning across
// model families.
//
// OpenAI's API also accepts a top-level reasoning_effort but has no dialect
// here. Use a dialect-less client with
// WithExtraFields(map[string]any{"reasoning_effort": "high"}), or compose
// extra fields for any other provider the dialects do not cover.
//
// # Retries and failover
//
// Retries are disabled by default. RetryConfig and WithRetry enable bounded,
// context-aware retries for transient transport, response-read, and provider
// status errors.
//
// CircuitBreaker and EmbeddingCircuitBreaker add ordered provider failover.
// They classify transport and provider errors, temporarily bypass an
// unavailable primary, and periodically probe it for recovery.
//
// This package does not depend on the agent runtime. Client and CircuitBreaker
// satisfy agent.Model without requiring an adapter.
package llm
