package harness

import (
	"context"
	"encoding/json"
	"iter"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// drainWithCtx is drain() over a caller-supplied ctx, so a test can cancel the
// parent (pause/kill/shutdown) independently of the run's own MaxDuration budget.
func drainWithCtx(t *testing.T, ctx context.Context, in QueryInput, deps QueryDeps) *Terminal {
	t.Helper()
	var term *Terminal
	for ev, err := range Query(ctx, in, deps) {
		if err != nil {
			t.Fatalf("event err: %v", err)
		}
		if ev.Kind == KindResult {
			term = ev.Terminal
		}
	}
	if term == nil {
		t.Fatal("no terminal event")
	}
	return term
}

// When a tool overruns the MaxDuration wall-clock budget, the tool is interrupted
// at the deadline and the run enters the WRAP-UP phase (settlement) on the live
// ctx — finishing with ReasonTimeout and the wrap-up prompt injected — instead of
// dying with ReasonAbortedTools. This is the hung/slow-tool case that the old
// turn-boundary-only budget check could never settle.
func TestSettlementOnToolOverrunsBudget(t *testing.T) {
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		toolTurn("s1", "sleep", `{"seconds":3600}`), // hangs far past MaxDuration
		textTurn("已写回事实并总结"),                        // settlement turn → natural stop
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(tool.NewSleep()),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		MaxDuration:    100 * time.Millisecond, // budget the run so the sleep overruns it
		Settlement:     &Settlement{Prompt: "SETTLE_ON_TIMEOUT 请写回事实"},
	}
	term := drainWithCtx(t, context.Background(), in, QueryDeps{CallModel: m.call})

	if term.Reason != ReasonTimeout {
		t.Fatalf("reason=%v, want ReasonTimeout（工具超墙→就地收尾，非 aborted_tools）", term.Reason)
	}
	found := false
	for _, msg := range term.Messages {
		for _, c := range msg.Content {
			if strings.Contains(c.Text, "SETTLE_ON_TIMEOUT") {
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("超墙收尾提示未被注入到对话")
	}
	if m.calls != 2 {
		t.Fatalf("应有 2 次模型调用(主+收尾)，得 %d", m.calls)
	}
}

// Regression guard: a PARENT-ctx cancellation (pause / planner kill / shutdown) —
// as opposed to the run's own budget — still aborts with ReasonAbortedTools and
// does NOT enter the wrap-up phase.
func TestParentCancelStillAbortsNoSettlement(t *testing.T) {
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		toolTurn("s1", "sleep", `{"seconds":3600}`),
		textTurn("would-be settlement"), // must NOT be reached
	}}
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(tool.NewSleep()),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		// no MaxDuration: the only deadline is the parent ctx above
		Settlement: &Settlement{Prompt: "SHOULD_NOT_APPEAR"},
	}
	term := drainWithCtx(t, ctx, in, QueryDeps{CallModel: m.call})

	if term.Reason != ReasonAbortedTools {
		t.Fatalf("reason=%v, want ReasonAbortedTools（父 ctx 取消=真中断，不收尾）", term.Reason)
	}
	for _, msg := range term.Messages {
		for _, c := range msg.Content {
			if strings.Contains(c.Text, "SHOULD_NOT_APPEAR") {
				t.Fatalf("父 ctx 取消时不应进入收尾，却注入了收尾提示")
			}
		}
	}
	if m.calls != 1 {
		t.Fatalf("父取消后不应再调用模型收尾，模型调用数=%d，want 1", m.calls)
	}
}

type delayOnToolResultRecorder struct {
	delay   time.Duration
	delayed bool
}

func (r *delayOnToolResultRecorder) RecordMessage(m llm.Message, _ llm.Usage) {
	if r.delayed || m.Role != llm.RoleUser {
		return
	}
	for _, b := range m.Content {
		if b.Type == llm.BlockToolResult {
			r.delayed = true
			time.Sleep(r.delay)
			return
		}
	}
}

func (*delayOnToolResultRecorder) RecordBoundary(llm.BoundaryMeta) {}

// Regression guard: when MaxDuration expires at a turn boundary (after turn 1's
// tool finished cleanly with aborted=false, so beginSettlement is entered from
// the hitTime branch rather than the mid-tool-abort branch), beginSettlement
// must still reset toolCtx to the live parent ctx. Otherwise settlement tools
// immediately see context.DeadlineExceeded ("tool execution interrupted") and
// wrap-up aborts without writing back findings.
func TestSettlementOnTurnBoundaryTimeoutResetsToolCtx(t *testing.T) {
	var recordCalls atomic.Int32
	var recordCtxErr atomic.Value
	recordTool := tool.Build(tool.Spec{
		Name:   "record_fact",
		Schema: map[string]any{"type": "object"},
		Run: func(ctx context.Context, _ json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			recordCalls.Add(1)
			if err := ctx.Err(); err != nil {
				recordCtxErr.Store(err)
				return tool.Errorf("ctx err: " + err.Error()), nil
			}
			return tool.Text("recorded"), nil
		},
	})
	probeTool := tool.Build(tool.Spec{
		Name:   "fast_probe",
		Schema: map[string]any{"type": "object"},
		Run: func(_ context.Context, _ json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			return tool.Text("ok"), nil
		},
	})

	m := &scriptedModel{turns: [][]llm.StreamEvent{
		toolTurn("p1", "fast_probe", `{}`),  // completes before MaxDuration; recorder pushes past deadline before hitTime check
		toolTurn("r1", "record_fact", `{}`), // settlement turn 1: must execute with live ctx
		textTurn("done"),                    // settlement turn 2: natural stop
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(probeTool, recordTool),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		MaxDuration:    40 * time.Millisecond,
		Recorder:       &delayOnToolResultRecorder{delay: 70 * time.Millisecond},
		Settlement:     &Settlement{Prompt: "SETTLE_BOUNDARY", MaxTurns: 2},
	}
	term := drainWithCtx(t, context.Background(), in, QueryDeps{CallModel: m.call})

	if term.Reason != ReasonTimeout {
		t.Fatalf("reason=%v, want ReasonTimeout", term.Reason)
	}
	if got := recordCalls.Load(); got != 1 {
		t.Fatalf("record_fact calls=%d, want 1 (settlement tool must execute)", got)
	}
	if v := recordCtxErr.Load(); v != nil {
		t.Fatalf("record_fact observed cancelled ctx: %v", v)
	}
	if m.calls != 3 {
		t.Fatalf("model calls=%d, want 3 (main + settle tool + settle finish)", m.calls)
	}
	for _, msg := range term.Messages {
		for _, c := range msg.Content {
			if c.Type == llm.BlockToolResult && c.ToolUseID == "r1" && c.IsError {
				t.Fatalf("settlement tool_result unexpectedly errored: %+v", c.Content)
			}
		}
	}
}

// Regression guard: when MaxTurns triggers settlement while MaxDuration is also
// configured, settlement tools must continue to run on the live parent ctx even
// if MaxDuration elapses while the settlement turn is streaming.
func TestSettlementOnMaxTurnsIgnoresMaxDurationDeadline(t *testing.T) {
	var recordCalls atomic.Int32
	recordTool := tool.Build(tool.Spec{
		Name:   "record_fact",
		Schema: map[string]any{"type": "object"},
		Run: func(ctx context.Context, _ json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			recordCalls.Add(1)
			if err := ctx.Err(); err != nil {
				return tool.Errorf("ctx err: " + err.Error()), nil
			}
			return tool.Text("recorded"), nil
		},
	})
	probeTool := tool.Build(tool.Spec{
		Name:   "fast_probe",
		Schema: map[string]any{"type": "object"},
		Run: func(_ context.Context, _ json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			return tool.Text("ok"), nil
		},
	})

	turns := [][]llm.StreamEvent{
		toolTurn("p1", "fast_probe", `{}`),
		toolTurn("r1", "record_fact", `{}`),
		textTurn("done"),
	}
	calls := 0
	call := func(_ context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		i := calls
		calls++
		if i == 1 {
			// Settlement turn 1 takes longer than the original MaxDuration.
			time.Sleep(80 * time.Millisecond)
		}
		evs := turns[i]
		return func(yield func(llm.StreamEvent, error) bool) {
			for _, ev := range evs {
				if !yield(ev, nil) {
					return
				}
			}
		}
	}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(probeTool, recordTool),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		MaxTurns:       1,
		MaxDuration:    40 * time.Millisecond,
		Settlement:     &Settlement{Prompt: "SETTLE_TURNS", MaxTurns: 2},
	}
	term := drainWithCtx(t, context.Background(), in, QueryDeps{CallModel: call})

	if term.Reason != ReasonMaxTurns {
		t.Fatalf("reason=%v, want ReasonMaxTurns", term.Reason)
	}
	if got := recordCalls.Load(); got != 1 {
		t.Fatalf("record_fact calls=%d, want 1", got)
	}
	if calls != 3 {
		t.Fatalf("model calls=%d, want 3", calls)
	}
}
