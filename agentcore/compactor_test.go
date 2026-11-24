package agentcore

import (
	"context"
	"encoding/json"
	"iter"
	"reflect"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/compaction"
	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

type stubCompactor struct{}

func (stubCompactor) Pre(_ context.Context, msgs []llm.Message, _ int) []llm.Message { return msgs }
func (stubCompactor) Reactive(_ context.Context, msgs []llm.Message) ([]llm.Message, bool) {
	return msgs, false
}
func (stubCompactor) IsOverflow(error) bool { return false }

// Compactor and Compaction are mutually exclusive context managers. The session
// holds exactly one, so they can never both run.
func TestCompactorWinsOverCompaction(t *testing.T) {
	var warns []string
	s := NewSession(Options{
		Compactor:  stubCompactor{},
		Compaction: &compaction.Config{ContextWindow: 200000},
		OnWarn:     func(m string) { warns = append(warns, m) },
	})
	if s.compactor == nil {
		t.Fatal("session has no compactor")
	}
	if _, ok := s.compactor.(stubCompactor); !ok {
		t.Fatalf("compactor = %T, want the host-supplied stubCompactor (Compaction must be ignored)", s.compactor)
	}
	if len(warns) != 1 {
		t.Fatalf("OnWarn called %d times, want 1 for the Compactor+Compaction clash: %v", len(warns), warns)
	}
	if !strings.Contains(warns[0], "Compaction is IGNORED") {
		t.Fatalf("warning = %q, want it to say Compaction is ignored", warns[0])
	}
}

// Setting only one of them is not a misconfiguration — no warning.
func TestNoWarnWhenOnlyOneContextManager(t *testing.T) {
	for name, opts := range map[string]Options{
		"compactor only":  {Compactor: stubCompactor{}},
		"compaction only": {Compaction: &compaction.Config{ContextWindow: 200000}},
		"neither":         {},
	} {
		var warns []string
		o := opts
		o.OnWarn = func(m string) { warns = append(warns, m) }
		NewSession(o)
		if len(warns) != 0 {
			t.Fatalf("%s: OnWarn called with %v, want no warnings", name, warns)
		}
	}
}

// The SDK must stay silent when the host did not ask for warnings.
func TestNilOnWarnIsSafe(t *testing.T) {
	s := NewSession(Options{
		Compactor:  stubCompactor{},
		Compaction: &compaction.Config{ContextWindow: 200000},
	})
	if _, ok := s.compactor.(stubCompactor); !ok {
		t.Fatalf("compactor = %T, want stubCompactor", s.compactor)
	}
}

func TestCompactorOnly(t *testing.T) {
	s := NewSession(Options{Compactor: stubCompactor{}})
	if _, ok := s.compactor.(stubCompactor); !ok {
		t.Fatalf("compactor = %T, want stubCompactor", s.compactor)
	}
}

// Without Compactor the built-in compaction is used — the pre-noa behaviour.
func TestCompactionUsedWhenNoCompactor(t *testing.T) {
	s := NewSession(Options{Compaction: &compaction.Config{ContextWindow: 200000}})
	if s.compactor == nil {
		t.Fatal("Compaction set but session has no compactor")
	}
	if _, ok := s.compactor.(*compaction.Compactor); !ok {
		t.Fatalf("compactor = %T, want *compaction.Compactor", s.compactor)
	}
}

func TestNoContextManagerByDefault(t *testing.T) {
	s := NewSession(Options{})
	if s.compactor != nil {
		t.Fatalf("compactor = %T, want nil when neither Compactor nor Compaction is set", s.compactor)
	}
}

// A plain Compactor must not accidentally satisfy ContextView: hosts opt into
// taking over the projection by implementing the extra method.
func TestPlainCompactorIsNotContextView(t *testing.T) {
	var c harness.Compactor = stubCompactor{}
	if _, ok := c.(harness.ContextView); ok {
		t.Fatal("stubCompactor unexpectedly satisfies harness.ContextView")
	}
	var built harness.Compactor = compaction.New(compaction.Config{}, nil)
	if _, ok := built.(harness.ContextView); ok {
		t.Fatal("compaction.Compactor must not satisfy harness.ContextView — its Pre rewrites messages in place")
	}
}

type prefixCaptureProvider struct {
	reqs []llm.CompletionRequest
}

func (p *prefixCaptureProvider) Stream(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.reqs = append(p.reqs, req)
	last := req.Messages[len(req.Messages)-1].Text()
	return func(yield func(llm.StreamEvent, error) bool) {
		if strings.Contains(last, "CRITICAL: Respond with TEXT ONLY") {
			yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "<summary>COMPACT_DIGEST</summary>"}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
			return
		}
		// Turn 1: report large input tokens so turn 2 triggers AutoCompact, and call echo.
		if len(p.reqs) == 1 {
			yield(llm.StreamEvent{Type: llm.SEMessageStart, Usage: llm.Usage{InputTokens: 35000}}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "c1", ToolName: "echo"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{}`}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use", Usage: llm.Usage{OutputTokens: 500}}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
			return
		}
		// Post-compaction turn: complete cleanly.
		yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "all done"}, nil)
		yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
		yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
	}
}

func (p *prefixCaptureProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	acc := llm.NewAccumulator()
	for ev, err := range p.Stream(ctx, req) {
		if err != nil {
			return llm.Message{}, "", llm.Usage{}, err
		}
		acc.Add(ev)
	}
	return acc.Message(), acc.StopReason, acc.Usage, nil
}

// End-to-end check: when agentcore.Session triggers AutoCompact, the summary
// request must carry the exact same System (including UntrustedOutputBoundary),
// DynamicBoundary, Tools (excluding DeferredTools), leading SystemReminder
// message, and Thinking mode as the preceding main turn so KV prefix caches hit.
func TestSessionAutoCompactPreservesExactRequestPrefix(t *testing.T) {
	prov := &prefixCaptureProvider{}
	echoTool := tool.Build(tool.Spec{
		Name:   "echo",
		Schema: map[string]any{"type": "object"},
		Run: func(_ context.Context, _ json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			return tool.Text("ok"), nil
		},
	})
	hiddenTool := tool.Build(tool.Spec{
		Name:   "hidden_deferred",
		Schema: map[string]any{"type": "object"},
		Run: func(_ context.Context, _ json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			return tool.Text("secret"), nil
		},
	})

	s := NewSession(Options{
		Provider:                prov,
		SystemPrompt:            []string{"static-role", "session-context"},
		DynamicBoundary:         1,
		SystemReminderFunc:      func() string { return "extra-reminder" },
		Tools:                   []tool.CoreTool{echoTool, hiddenTool},
		DeferredTools:           []string{"hidden_deferred"},
		DisableBackgroundTasks:  true,
		UntrustedOutputBoundary: true,
		PermissionMode:          permission.ModeBypass,
		WorkingDir:              t.TempDir(),
		Compaction: &compaction.Config{
			ContextWindow:   40000,
			MaxOutputTokens: 4000,
			KeepRecent:      1,
		},
	})
	defer s.Close()

	for _, err := range s.Prompt(context.Background(), "start task") {
		if err != nil {
			t.Fatal(err)
		}
	}
	if len(prov.reqs) != 3 {
		t.Fatalf("want 3 provider requests (turn 1, autocompact summary, post-compact turn 2), got %d", len(prov.reqs))
	}
	mainReq := prov.reqs[0]
	summaryReq := prov.reqs[1]

	if !reflect.DeepEqual(summaryReq.System, mainReq.System) {
		t.Fatalf("summary System=%v != main System=%v", summaryReq.System, mainReq.System)
	}
	if summaryReq.DynamicBoundary != mainReq.DynamicBoundary {
		t.Fatalf("summary DynamicBoundary=%d != main %d", summaryReq.DynamicBoundary, mainReq.DynamicBoundary)
	}
	if !reflect.DeepEqual(summaryReq.Tools, mainReq.Tools) {
		t.Fatalf("summary Tools=%+v != main Tools=%+v", summaryReq.Tools, mainReq.Tools)
	}
	for _, ts := range summaryReq.Tools {
		if ts.Name == "hidden_deferred" {
			t.Fatal("deferred tool leaked into summary request schemas")
		}
	}
	if summaryReq.Thinking != mainReq.Thinking {
		t.Fatalf("summary Thinking=%q != main Thinking=%q", summaryReq.Thinking, mainReq.Thinking)
	}
	if len(summaryReq.Messages) < 2 || summaryReq.Messages[0].Text() != mainReq.Messages[0].Text() {
		t.Fatalf("summary leading message %q != main SystemReminder %q", summaryReq.Messages[0].Text(), mainReq.Messages[0].Text())
	}
	if summaryReq.Messages[1].Text() != mainReq.Messages[1].Text() {
		t.Fatalf("summary user message %q != main user message %q", summaryReq.Messages[1].Text(), mainReq.Messages[1].Text())
	}
}
