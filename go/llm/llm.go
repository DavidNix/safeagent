package llm

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultBaseURL is the OpenRouter OpenAI-compatible API base URL.
	DefaultBaseURL = "https://openrouter.ai/api/v1"
	// DefaultRequestTimeout is the default maximum duration of one provider request.
	DefaultRequestTimeout = 60 * time.Second
	// DefaultMaxResponseBytes caps response bodies at 64 MiB. This is generous
	// for current OpenAI-compatible max completion sizes while still preventing
	// accidental unbounded reads. Use WithMaxResponseBytes(0) to disable it.
	DefaultMaxResponseBytes = 64 << 20

	defaultDialTimeout         = 5 * time.Second
	defaultFailureThreshold    = 3
	defaultOpenDuration        = 60 * time.Second
	defaultSuccessfulProbePass = 1
	defaultLocalAPIKey         = "local"
)

// Client calls an OpenAI-compatible Chat Completions API.
type Client struct {
	providerID      string
	model           string
	apiKey          string
	baseURL         string
	reasoning       ReasoningDialect
	reasoningEffort string
	httpClient      *http.Client
	headers         map[string]string
	queryParams     map[string]string
	extraFields     map[string]any
	maxRespBody     int64
	requestTimeout  time.Duration
	retry           *retryConfig
	contextWindowMu sync.Mutex
	contextWindow   int
}

// ReasoningDialect selects the provider-specific wire format used to enable,
// disable, and size reasoning. The zero value emits no reasoning controls;
// reasoning options are ignored without a dialect.
type ReasoningDialect uint8

// Supported reasoning dialects.
const (
	// ReasoningOpenRouter targets OpenRouter: a "reasoning" object with either
	// "max_tokens" (token budget) or "effort" (qualitative level).
	ReasoningOpenRouter ReasoningDialect = iota + 1
	// ReasoningVLLM targets vLLM: "thinking_token_budget" plus
	// "chat_template_kwargs.enable_thinking", or "reasoning_effort".
	ReasoningVLLM
	// ReasoningSGLang targets SGLang: top-level "reasoning_effort". SGLang has
	// no token budget parameter, so ReasoningTokenBudget is ignored and only
	// WithReasoningEffort controls reasoning.
	ReasoningSGLang
)

// Option customizes a Client.
type Option func(*Client)

// WithAPIKey overrides the bearer token used for API requests.
func WithAPIKey(key string) Option {
	return func(c *Client) { c.apiKey = key }
}

// WithProviderID identifies the provider in circuit-breaker failover events.
func WithProviderID(providerID string) Option {
	return func(c *Client) { c.providerID = providerID }
}

// WithBaseURL overrides the API base URL, for example to point at vLLM or
// another OpenAI-compatible server.
func WithBaseURL(baseURL string) Option {
	return func(c *Client) { c.baseURL = strings.TrimSuffix(baseURL, "/") }
}

// WithHTTPClient overrides the HTTP client used to execute requests.
func WithHTTPClient(httpClient *http.Client) Option {
	return func(c *Client) { c.httpClient = httpClient }
}

// WithHeaders adds static headers to every request made by the client.
func WithHeaders(headers map[string]string) Option {
	return func(c *Client) { c.headers = maps.Clone(headers) }
}

// WithQueryParams adds static query parameters to every request made by the
// client.
func WithQueryParams(queryParams map[string]string) Option {
	return func(c *Client) { c.queryParams = maps.Clone(queryParams) }
}

// WithExtraFields adds static JSON body fields to every request made by the
// client. Dotted keys create nested objects, for example "provider.zdr".
func WithExtraFields(extraFields map[string]any) Option {
	return func(c *Client) { c.extraFields = maps.Clone(extraFields) }
}

// WithMaxResponseBytes overrides the maximum response body size read by the
// client. Zero or a negative value disables the limit.
func WithMaxResponseBytes(n int64) Option {
	return func(c *Client) { c.maxRespBody = n }
}

// WithRequestTimeout overrides the client's default maximum duration of one
// provider request. Zero or a negative duration disables the client default.
func WithRequestTimeout(timeout time.Duration) Option {
	return func(c *Client) { c.requestTimeout = timeout }
}

// WithReasoningDialect selects the provider-specific wire format for reasoning
// controls. Without a dialect, reasoning options are ignored.
func WithReasoningDialect(dialect ReasoningDialect) Option {
	return func(c *Client) { c.reasoning = dialect }
}

// WithReasoningEffort sets a qualitative reasoning level, for example "none",
// "low", "medium", or "high". Providers define the accepted values; the effort
// is passed through unvalidated. Effort takes precedence over
// ReasoningTokenBudget and requires a reasoning dialect.
func WithReasoningEffort(effort string) Option {
	return func(c *Client) { c.reasoningEffort = effort }
}

// NewClient builds a Chat Completions client for model. By default it uses
// DefaultBaseURL.
func NewClient(model string, opts ...Option) *Client {
	c := &Client{
		model:          model,
		baseURL:        DefaultBaseURL,
		httpClient:     newDefaultHTTPClient(),
		headers:        map[string]string{},
		queryParams:    map[string]string{},
		extraFields:    map[string]any{},
		maxRespBody:    DefaultMaxResponseBytes,
		requestTimeout: DefaultRequestTimeout,
	}
	for _, opt := range opts {
		opt(c)
	}
	if c.httpClient == nil {
		c.httpClient = newDefaultHTTPClient()
	}
	if c.headers == nil {
		c.headers = map[string]string{}
	}
	if c.queryParams == nil {
		c.queryParams = map[string]string{}
	}
	if c.extraFields == nil {
		c.extraFields = map[string]any{}
	}
	return c
}

// ChatRequest is an OpenAI-compatible Chat Completions request without the
// model field. Client injects its configured model into each request.
type ChatRequest struct {
	Messages    []ChatMessage `json:"messages"`
	Tools       []ChatTool    `json:"tools,omitempty"`
	Temperature *float64      `json:"temperature,omitempty"`
	TopP        *float64      `json:"top_p,omitempty"`
	MaxTokens   *int          `json:"max_completion_tokens,omitempty"`
	// ReasoningTokenBudget enables reasoning when greater than zero and a
	// reasoning dialect is configured. ReasoningOpenRouter and ReasoningVLLM
	// translate non-positive values into provider-specific reasoning-off
	// payloads; ReasoningSGLang ignores the budget in favor of
	// WithReasoningEffort.
	ReasoningTokenBudget int               `json:"-"`
	ParallelToolCalls    *bool             `json:"parallel_tool_calls,omitempty"`
	ToolChoice           any               `json:"tool_choice,omitempty"`
	StructuredOutput     *StructuredOutput `json:"-"`
	// RequestTimeout overrides the client timeout for each provider attempt.
	// Zero uses the client default; a negative duration disables it.
	RequestTimeout time.Duration `json:"-"`
}

// StructuredOutput constrains a chat completion to a JSON Schema. Providers
// must support OpenAI-compatible strict structured outputs.
//
// Example:
//
//	request := llm.ChatRequest{
//		Messages: []llm.ChatMessage{{Role: "user", Content: "Give me an answer."}},
//		StructuredOutput: &llm.StructuredOutput{
//			Name:   "answer",
//			Schema: json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}`),
//			Strict: true,
//		},
//	}
type StructuredOutput struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Schema      json.RawMessage `json:"schema"`
	Strict      bool            `json:"strict,omitempty"`
}

// ChatFunctionCall is a tool/function call payload in a chat message.
type ChatFunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ChatToolCall is an OpenAI-compatible tool call.
type ChatToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function ChatFunctionCall `json:"function"`
}

// ChatMessage is an OpenAI-compatible chat message. ReasoningContent and
// Refusal are response fields exposed by compatible providers.
type ChatMessage struct {
	Role             string         `json:"role"`
	Content          string         `json:"content,omitempty"`
	ReasoningContent string         `json:"reasoning_content,omitempty"`
	Refusal          string         `json:"refusal,omitempty"`
	ToolCalls        []ChatToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string         `json:"tool_call_id,omitempty"`
}

func (m ChatMessage) MarshalJSON() ([]byte, error) {
	var content *string
	if m.Role != "assistant" || len(m.ToolCalls) == 0 || m.Content != "" {
		content = &m.Content
	}
	return json.Marshal(struct {
		Role             string         `json:"role"`
		Content          *string        `json:"content,omitempty"`
		ReasoningContent string         `json:"reasoning_content,omitempty"`
		Refusal          string         `json:"refusal,omitempty"`
		ToolCalls        []ChatToolCall `json:"tool_calls,omitempty"`
		ToolCallID       string         `json:"tool_call_id,omitempty"`
	}{
		Role:             m.Role,
		Content:          content,
		ReasoningContent: m.ReasoningContent,
		Refusal:          m.Refusal,
		ToolCalls:        m.ToolCalls,
		ToolCallID:       m.ToolCallID,
	})
}

func (m *ChatMessage) UnmarshalJSON(data []byte) error {
	type chatMessage ChatMessage
	var raw struct {
		chatMessage
		Reasoning string `json:"reasoning,omitempty"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	*m = ChatMessage(raw.chatMessage)
	if m.ReasoningContent == "" {
		m.ReasoningContent = raw.Reasoning
	}
	return nil
}

// ChatFunctionDefinition describes a function tool.
type ChatFunctionDefinition struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters"`
	Strict      bool            `json:"strict,omitempty"`
}

// ChatTool is an OpenAI-compatible tool definition.
type ChatTool struct {
	Type     string                 `json:"type"`
	Function ChatFunctionDefinition `json:"function"`
}

// ChatChoice is a single Chat Completions choice.
type ChatChoice struct {
	Message      ChatMessage `json:"message"`
	FinishReason string      `json:"finish_reason"`
}

// ChatUsage is token usage returned by the Chat Completions API.
type ChatUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// ChatResponse is an OpenAI-compatible Chat Completions response.
type ChatResponse struct {
	ID      string       `json:"id"`
	Choices []ChatChoice `json:"choices"`
	Usage   ChatUsage    `json:"usage"`
}

// ModelInfo describes one model returned by an OpenAI-compatible Models API.
type ModelInfo struct {
	ID      string `json:"id"`
	Object  string `json:"object,omitempty"`
	Created int64  `json:"created,omitempty"`
	OwnedBy string `json:"owned_by,omitempty"`
	// ContextLength is the OpenRouter context window in tokens.
	ContextLength int `json:"context_length,omitempty"`
	// MaxModelLen is the vLLM context window in tokens.
	MaxModelLen int `json:"max_model_len,omitempty"`
}

// ModelsResponse is the OpenAI-compatible Models API response.
type ModelsResponse struct {
	Object string      `json:"object"`
	Data   []ModelInfo `json:"data"`
}

// StatusError reports a non-200 response from a provider API.
type StatusError struct {
	StatusCode int
	Body       string
	operation  string
}

func (e *StatusError) Error() string {
	operation := cmp.Or(e.operation, "chat completions")
	body := strings.TrimSpace(e.Body)
	if body == "" {
		return fmt.Sprintf("%s returned status %d", operation, e.StatusCode)
	}
	return fmt.Sprintf("%s returned status %d: %s", operation, e.StatusCode, body)
}

// ContextOverflowError reports that the provider rejected the request because
// the input exceeded the model's context window. It wraps the underlying
// provider error so callers can still inspect the original status.
type ContextOverflowError struct {
	// Err is the wrapped provider error, typically a *StatusError.
	Err error
}

func (e *ContextOverflowError) Error() string {
	return e.Err.Error()
}

func (e *ContextOverflowError) Unwrap() error {
	return e.Err
}

// ResponseTooLargeError reports a response body that exceeded the configured
// maximum response size.
type ResponseTooLargeError struct {
	Limit     int64
	operation string
}

func (e *ResponseTooLargeError) Error() string {
	operation := cmp.Or(e.operation, "chat completions")
	return fmt.Sprintf("%s response exceeded %d bytes", operation, e.Limit)
}

type wireChatRequest struct {
	Model          string              `json:"model"`
	ResponseFormat *wireResponseFormat `json:"response_format,omitempty"`
	ChatRequest
}

type wireResponseFormat struct {
	Type       string            `json:"type"`
	JSONSchema *StructuredOutput `json:"json_schema"`
}

type requestSerializationError struct {
	operation string
	err       error
}

func (e *requestSerializationError) Error() string {
	return fmt.Sprintf("marshal %s request: %v", e.operation, e.err)
}

func (e *requestSerializationError) Unwrap() error {
	return e.err
}

// Complete sends a Chat Completions request.
func (c *Client) Complete(ctx context.Context, req ChatRequest) (*ChatResponse, error) {
	body, err := c.prepareChatRequest(ctx, req)
	if err != nil {
		return nil, err
	}
	return c.complete(ctx, body, req.RequestTimeout)
}

func (c *Client) prepareChatRequest(ctx context.Context, req ChatRequest) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	body, err := c.marshalRequest(req)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, &requestSerializationError{operation: "chat completions", err: err}
	}
	return body, nil
}

func (c *Client) complete(ctx context.Context, body []byte, requestTimeout time.Duration) (*ChatResponse, error) {
	return doWithRetry(ctx, c.retry, func() (*ChatResponse, error) {
		attemptCtx, cancel := c.requestContext(ctx, requestTimeout)
		defer cancel()
		return c.roundTrip(attemptCtx, body)
	})
}

// Models returns the models advertised by the configured OpenAI-compatible API.
func (c *Client) Models(ctx context.Context) (*ModelsResponse, error) {
	return doWithRetry(ctx, c.retry, func() (*ModelsResponse, error) {
		attemptCtx, cancel := c.requestContext(ctx, 0)
		defer cancel()
		return c.models(attemptCtx)
	})
}

// ContextWindow returns the configured model's maximum context window in
// tokens, discovered through the Models API. Successful positive results are
// cached; transient discovery failures are not, so a later call can succeed.
// Concurrent discoveries converge on a single published value.
func (c *Client) ContextWindow(ctx context.Context) (int, error) {
	c.contextWindowMu.Lock()
	cached := c.contextWindow
	c.contextWindowMu.Unlock()
	if cached > 0 {
		return cached, nil
	}

	models, err := c.Models(ctx)
	if err != nil {
		return 0, fmt.Errorf("discover context window: %w", err)
	}
	for _, info := range models.Data {
		if info.ID != c.model {
			continue
		}
		window := positiveContextWindow(info)
		if window <= 0 {
			return 0, fmt.Errorf("model %q has no context window metadata", c.model)
		}
		c.contextWindowMu.Lock()
		if c.contextWindow > 0 {
			window = c.contextWindow
		} else {
			c.contextWindow = window
		}
		c.contextWindowMu.Unlock()
		return window, nil
	}
	return 0, fmt.Errorf("model %q not found in models response", c.model)
}

func positiveContextWindow(info ModelInfo) int {
	if info.ContextLength > 0 {
		return info.ContextLength
	}
	return info.MaxModelLen
}

var (
	// inputLengthPattern matches vLLM's "Input length N exceeds context length M"
	// overflow structure, including the canonical "Input length N exceeds the
	// maximum context length of M" form. It requires the context-length wording
	// and both numeric values so unrelated messages such as upload limits stay
	// unclassified.
	inputLengthPattern = regexp.MustCompile(`(?i)input length \d+ exceeds .*context length (?:of )?\d+`)
	// maxContextPattern matches vLLM's complete canonical overflow messages that
	// state a numeric maximum context length and a numeric requested or observed
	// token count.
	maxContextPattern = regexp.MustCompile(`(?is)maximum context length is \d+ tokens?.+(?:you requested|your messages resulted in) \d+ tokens?`)
	// maxModelLenPattern matches vLLM's max-model overflow structure that names a
	// numeric prompt length and a numeric maximum model length, either as
	// max_model_len or as "maximum model length". It requires both numeric
	// values and the exact max-model wording so unrelated prompt/upload limits
	// and messages omitting a count stay unclassified.
	maxModelLenPattern = regexp.MustCompile(`(?i)(?:engine )?prompt length \d+ exceeds (?:the )?(?:max_model_len|maximum model length) \d+`)
)

// overflowMessage reports whether a vLLM message matches a strict overflow
// structure. Patterns are deliberately narrow and require both a numeric
// maximum and a numeric requested or observed count.
func overflowMessage(message string) bool {
	return inputLengthPattern.MatchString(message) || maxContextPattern.MatchString(message) || maxModelLenPattern.MatchString(message)
}

// classifyOverflow wraps a 400 StatusError as a ContextOverflowError when the
// provider indicates the input exceeded the model's context window. Structured
// OpenRouter metadata is authoritative when present; otherwise the legacy error
// code and, for JSON bodies, error.message are considered in order. Raw-body
// matching applies only to non-JSON responses so overflow-like text echoed in
// auxiliary JSON fields is ignored.
func classifyOverflow(statusErr *StatusError) error {
	if statusErr.StatusCode != http.StatusBadRequest {
		return statusErr
	}
	body := statusErr.Body
	var payload struct {
		Error struct {
			Code     json.RawMessage `json:"code"`
			Metadata struct {
				ErrorType *string `json:"error_type"`
			} `json:"metadata"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(body), &payload); err == nil {
		if payload.Error.Metadata.ErrorType != nil {
			if *payload.Error.Metadata.ErrorType == "context_length_exceeded" {
				return &ContextOverflowError{Err: statusErr}
			}
			return statusErr
		}
		if string(payload.Error.Code) == `"context_length_exceeded"` {
			return &ContextOverflowError{Err: statusErr}
		}
		if overflowMessage(payload.Error.Message) {
			return &ContextOverflowError{Err: statusErr}
		}
		return statusErr
	}
	if overflowMessage(body) {
		return &ContextOverflowError{Err: statusErr}
	}
	return statusErr
}

func (c *Client) models(ctx context.Context) (*ModelsResponse, error) {
	endpoint, err := c.endpoint("models")
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, fmt.Errorf("build models request: %w", err)
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	for key, value := range c.headers {
		httpReq.Header.Set(key, value)
	}

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, transient(fmt.Errorf("call models: %w", err))
	}
	defer func() { _ = resp.Body.Close() }()

	respBody, err := readResponseBody(resp.Body, c.maxRespBody)
	if err != nil {
		wrapped := fmt.Errorf("read models response: %w", err)
		if _, ok := errors.AsType[*ResponseTooLargeError](err); ok {
			return nil, wrapped
		}
		return nil, transient(wrapped)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, &modelsStatusError{StatusCode: resp.StatusCode, Body: string(respBody)}
	}

	var parsed ModelsResponse
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return nil, fmt.Errorf("decode models response: %w", err)
	}
	return &parsed, nil
}

func (c *Client) marshalRequest(req ChatRequest) ([]byte, error) {
	wireReq := wireChatRequest{Model: c.model, ChatRequest: req}
	if req.StructuredOutput != nil {
		wireReq.ResponseFormat = &wireResponseFormat{Type: "json_schema", JSONSchema: req.StructuredOutput}
	}
	body, err := json.Marshal(wireReq)
	if err != nil {
		return nil, err
	}
	if len(c.extraFields) == 0 && c.reasoning == 0 {
		return body, nil
	}
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil, err
	}
	responseFormat := payload["response_format"]
	applyExtraFields(payload, c.extraFields)
	applyReasoning(payload, c.reasoning, req.ReasoningTokenBudget, c.reasoningEffort)
	if responseFormat != nil {
		payload["response_format"] = responseFormat
	}
	return json.Marshal(payload)
}

func (c *Client) roundTrip(ctx context.Context, body []byte) (*ChatResponse, error) {
	endpoint, err := c.endpoint("chat/completions")
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build chat completions request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	for key, value := range c.headers {
		httpReq.Header.Set(key, value)
	}

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, transient(fmt.Errorf("call chat completions: %w", err))
	}
	defer func() { _ = resp.Body.Close() }()

	respBody, err := readResponseBody(resp.Body, c.maxRespBody)
	if resp.StatusCode != http.StatusOK {
		var tooLarge *ResponseTooLargeError
		if err != nil && !errors.As(err, &tooLarge) {
			return nil, transient(fmt.Errorf("read chat completions response: %w", err))
		}
		return nil, classifyOverflow(&StatusError{
			StatusCode: resp.StatusCode,
			Body:       string(respBody),
		})
	}
	if err != nil {
		wrapped := fmt.Errorf("read chat completions response: %w", err)
		if _, ok := errors.AsType[*ResponseTooLargeError](err); ok {
			return nil, wrapped
		}
		return nil, transient(wrapped)
	}

	var parsed ChatResponse
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return nil, fmt.Errorf("decode chat completions response: %w", err)
	}
	return &parsed, nil
}

func (c *Client) endpoint(path string) (string, error) {
	endpoint := c.baseURL + "/" + strings.TrimPrefix(path, "/")
	if len(c.queryParams) == 0 {
		return endpoint, nil
	}
	req, err := http.NewRequest(http.MethodPost, endpoint, nil)
	if err != nil {
		return "", fmt.Errorf("build chat completions endpoint: %w", err)
	}
	q := req.URL.Query()
	for key, value := range c.queryParams {
		q.Set(key, value)
	}
	req.URL.RawQuery = q.Encode()
	return req.URL.String(), nil
}

type modelsStatusError struct {
	StatusCode int
	Body       string
}

func (e *modelsStatusError) Error() string {
	body := strings.TrimSpace(e.Body)
	if body == "" {
		return fmt.Sprintf("models returned status %d", e.StatusCode)
	}
	return fmt.Sprintf("models returned status %d: %s", e.StatusCode, body)
}

func readResponseBody(r io.Reader, limit int64) ([]byte, error) {
	if limit <= 0 {
		return io.ReadAll(r)
	}
	body, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(body)) > limit {
		return body[:limit], &ResponseTooLargeError{Limit: limit}
	}
	return body, nil
}

func (c *Client) requestContext(ctx context.Context, requestTimeout time.Duration) (context.Context, context.CancelFunc) {
	timeout := cmp.Or(requestTimeout, c.requestTimeout)
	if timeout <= 0 {
		return ctx, func() {}
	}
	return context.WithTimeout(ctx, timeout)
}

func newDefaultHTTPClient() *http.Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.DialContext = (&net.Dialer{Timeout: defaultDialTimeout}).DialContext
	return &http.Client{
		Transport: transport,
	}
}

func applyExtraFields(payload map[string]any, extraFields map[string]any) {
	keys := make([]string, 0, len(extraFields))
	for key := range extraFields {
		keys = append(keys, key)
	}
	sort.Slice(keys, func(i, j int) bool {
		leftDepth := strings.Count(keys[i], ".")
		rightDepth := strings.Count(keys[j], ".")
		if leftDepth != rightDepth {
			return leftDepth < rightDepth
		}
		return keys[i] < keys[j]
	})
	for _, key := range keys {
		value := extraFields[key]
		setJSONPath(payload, strings.Split(key, "."), value)
	}
}

func setJSONPath(payload map[string]any, path []string, value any) {
	if len(path) == 1 {
		payload[path[0]] = value
		return
	}
	next, ok := payload[path[0]].(map[string]any)
	if !ok {
		next = map[string]any{}
		payload[path[0]] = next
	}
	setJSONPath(next, path[1:], value)
}

// applyReasoning translates reasoning controls into provider-specific payload
// fields. A non-empty effort takes precedence over the token budget.
func applyReasoning(payload map[string]any, dialect ReasoningDialect, budget int, effort string) {
	switch dialect {
	case ReasoningOpenRouter:
		reasoning, ok := payload["reasoning"].(map[string]any)
		if !ok {
			reasoning = map[string]any{}
		}
		delete(reasoning, "effort")
		delete(reasoning, "enabled")
		delete(reasoning, "max_tokens")
		switch {
		case effort != "":
			reasoning["effort"] = effort
		case budget > 0:
			reasoning["max_tokens"] = budget
		default:
			reasoning["effort"] = "none"
		}
		payload["reasoning"] = reasoning
		delete(payload, "reasoning_effort")
	case ReasoningVLLM:
		delete(payload, "reasoning")
		switch {
		case effort != "":
			delete(payload, "thinking_token_budget")
			payload["reasoning_effort"] = effort
			setJSONPath(payload, []string{"chat_template_kwargs", "enable_thinking"}, effort != "none")
		case budget > 0:
			delete(payload, "reasoning_effort")
			payload["thinking_token_budget"] = budget
			setJSONPath(payload, []string{"chat_template_kwargs", "enable_thinking"}, true)
		default:
			delete(payload, "thinking_token_budget")
			payload["reasoning_effort"] = "none"
			setJSONPath(payload, []string{"chat_template_kwargs", "enable_thinking"}, false)
		}
	case ReasoningSGLang:
		if effort == "" {
			return
		}
		delete(payload, "reasoning")
		delete(payload, "thinking_token_budget")
		payload["reasoning_effort"] = effort
	}
}
