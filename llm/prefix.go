package llm

import "context"

// PromptPrefix carries the invariant prompt prefix of an active conversation
// turn (system prompt segments, Anthropic cache boundary, leading system
// reminder message, and active tool schemas). Sub-requests that replay the
// conversation history — such as AutoCompact summarization — can reuse this
// prefix so prefix-caching backends (Anthropic, vLLM/RadixAttention, OpenAI)
// serve the replayed history from KV cache instead of cold-prefilling it.
type PromptPrefix struct {
	System          []string
	DynamicBoundary int
	SystemReminder  string
	Tools           []ToolSchema
}

// Empty reports whether no prefix fields are populated.
func (p PromptPrefix) Empty() bool {
	return len(p.System) == 0 && p.SystemReminder == "" && len(p.Tools) == 0
}

type promptPrefixKey struct{}

// WithPromptPrefix attaches a PromptPrefix to ctx for downstream consumers
// (e.g. compaction.ProviderSummarizer). Returns ctx unchanged when p is empty.
func WithPromptPrefix(ctx context.Context, p PromptPrefix) context.Context {
	if p.Empty() {
		return ctx
	}
	return context.WithValue(ctx, promptPrefixKey{}, p)
}

// PromptPrefixFromContext retrieves the PromptPrefix attached via
// WithPromptPrefix, if any.
func PromptPrefixFromContext(ctx context.Context) (PromptPrefix, bool) {
	if ctx == nil {
		return PromptPrefix{}, false
	}
	p, ok := ctx.Value(promptPrefixKey{}).(PromptPrefix)
	return p, ok && !p.Empty()
}
