package llm

import (
	"context"
	"testing"
)

func TestPromptPrefixContextRoundTrip(t *testing.T) {
	if _, ok := PromptPrefixFromContext(nil); ok {
		t.Fatal("nil context must not report a prefix")
	}
	if _, ok := PromptPrefixFromContext(context.Background()); ok {
		t.Fatal("plain context must not report a prefix")
	}

	emptyCtx := WithPromptPrefix(context.Background(), PromptPrefix{})
	if _, ok := PromptPrefixFromContext(emptyCtx); ok {
		t.Fatal("empty prefix must not be attached")
	}

	want := PromptPrefix{
		System:          []string{"sys-static", "sys-dynamic"},
		DynamicBoundary: 1,
		SystemReminder:  "<system-reminder>today</system-reminder>",
		Tools:           []ToolSchema{{Name: "Read", Description: "read file"}},
	}
	ctx := WithPromptPrefix(context.Background(), want)
	got, ok := PromptPrefixFromContext(ctx)
	if !ok {
		t.Fatal("expected PromptPrefix from context")
	}
	if len(got.System) != 2 || got.System[0] != "sys-static" || got.DynamicBoundary != 1 {
		t.Fatalf("unexpected system/boundary: %+v", got)
	}
	if got.SystemReminder != want.SystemReminder {
		t.Fatalf("SystemReminder=%q, want %q", got.SystemReminder, want.SystemReminder)
	}
	if len(got.Tools) != 1 || got.Tools[0].Name != "Read" {
		t.Fatalf("unexpected tools: %+v", got.Tools)
	}
}
