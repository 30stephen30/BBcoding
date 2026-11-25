"""Tests for the Textual TUI: event-to-UI mapping, approval gate, and modal."""

import threading

from textual.widgets import Input, Label

from mokioclaw.cli.tui.app import AgentEventMessage, MokioClawTuiApp
from mokioclaw.cli.tui.approval import ApprovalGate, ApprovalModal, ApprovalRequestedMessage
from mokioclaw.core.approval import ApprovalDecision, ApprovalRequest


def _plan_graph_event():
    return {
        "type": "graph_event",
        "event": {
            "planner": {
                "plan_summary": "Build a Flask app",
                "todos": [
                    {"id": "1", "content": "write code", "status": "completed", "note": ""},
                    {"id": "2", "content": "run tests", "status": "in_progress", "note": ""},
                    {"id": "3", "content": "ship", "status": "pending", "note": ""},
                ],
            }
        },
    }


class _FakeToolMessage:
    tool_call_id = "call-1"
    status = "success"
    content = "Created Flask app"


async def test_app_composes_with_expected_widgets(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.query_one("#plan") is not None
        assert app.query_one("#events") is not None
        assert app.query_one("#task-input", Input) is not None
        assert app.session_id
        assert "session:" in str(app.query_one("#status-bar", Label).render())


async def test_plan_panel_renders_todo_statuses(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        app.post_message(AgentEventMessage(_plan_graph_event()))
        await pilot.pause()
        text = str(app.query_one("#plan").render())
        assert "Build a Flask app" in text
        assert "✅" in text and "🔄" in text and "⬜" in text
        assert "write code" in text and "run tests" in text and "ship" in text


async def test_tool_events_resolve_names_and_status(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        app.post_message(
            AgentEventMessage(
                {
                    "type": "custom_event",
                    "event": {
                        "event": "tool_start",
                        "node": "codeAgent",
                        "tool_call": {
                            "name": "FileWriteTool",
                            "args": {"file_path": "app.py"},
                            "id": "call-1",
                            "type": "tool_call",
                        },
                    },
                }
            )
        )
        await pilot.pause()
        app.post_message(
            AgentEventMessage(
                {
                    "type": "custom_event",
                    "event": {
                        "event": "tool_result",
                        "node": "codeAgent",
                        "message": _FakeToolMessage(),
                    },
                }
            )
        )
        await pilot.pause()
        assert any("🔧 FileWriteTool" in line for line in app._event_lines)
        assert any("✅ FileWriteTool → Created Flask app" in line for line in app._event_lines)


async def test_handoff_checkpoint_and_route_events(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        for envelope in [
            {
                "type": "custom_event",
                "event": {
                    "type": "handoff",
                    "from": "planner",
                    "to": "codeAgent",
                    "instruction": "implement it",
                },
            },
            {
                "type": "custom_event",
                "event": {
                    "type": "checkpoint_saved",
                    "node": "planner",
                    "attempt": 1,
                    "data": {"status": "running", "path": ".mokioclaw/checkpoints/x"},
                },
            },
            {
                "type": "custom_event",
                "event": {
                    "node": "intent_router",
                    "event": "intent_route",
                    "route": "workflow",
                    "reason": "needs tools",
                    "confidence": 0.9,
                },
            },
        ]:
            app.post_message(AgentEventMessage(envelope))
            await pilot.pause()
        assert any("🔄 Handoff: planner → codeAgent" in line for line in app._event_lines)
        assert any("💾 Checkpoint: running" in line for line in app._event_lines)
        assert any("🧭 路由: 🔧 workflow" in line for line in app._event_lines)


async def test_final_answer_and_session_events(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        for envelope in [
            {"type": "session_event", "event": {"type": "user_turn", "turn": 1, "content": "你好"}},
            {
                "type": "graph_event",
                "event": {"chat_responder": {"final_answer": "你好！很高兴见到你。"}},
            },
            {
                "type": "session_event",
                "event": {"type": "assistant_turn", "turn": 1, "route": "chat"},
            },
        ]:
            app.post_message(AgentEventMessage(envelope))
            await pilot.pause()
        assert any("💬 你 (turn 1): 你好" in line for line in app._event_lines)
        assert any("🏁 [chat_responder] 最终结果: 你好！" in line for line in app._event_lines)
        assert any("🐾 turn 1 [聊天] 已记录" in line for line in app._event_lines)


async def test_graph_events_do_not_log_noisy_message_only_updates(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        app.post_message(
            AgentEventMessage(
                {"type": "graph_event", "event": {"context_monitor": {"messages": ["x"]}}}
            )
        )
        await pilot.pause()
        assert not any("context_monitor" in line for line in app._event_lines)


# ---- 审批：线程 gate ---------------------------------------------------------


def test_approval_gate_blocks_bash_thread_until_approved():
    received = []

    class FakeApp:
        def post_message(self, message):
            received.append(message)

    gate = ApprovalGate(FakeApp())
    request = ApprovalRequest(
        id="a1", command="pip install flask", risk_reason="Python package installation"
    )
    decisions = []
    thread = threading.Thread(target=lambda: decisions.append(gate.request(request)))
    thread.start()
    for _ in range(200):
        if received:
            break
        threading.Event().wait(0.01)
    assert received, "gate must post a request message"
    assert isinstance(received[0], ApprovalRequestedMessage)
    assert received[0].gate is gate
    assert thread.is_alive(), "request() must block until resolve()"
    received[0].gate.resolve(True)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert decisions == [ApprovalDecision(True, "Approved by user")]


def test_approval_gate_deny_unblocks_with_false():
    received = []

    class FakeApp:
        def post_message(self, message):
            received.append(message)

    gate = ApprovalGate(FakeApp())
    request = ApprovalRequest(
        id="a2", command="uv sync", risk_reason="Dependency synchronization with uv sync"
    )
    decisions = []
    thread = threading.Thread(target=lambda: decisions.append(gate.request(request)))
    thread.start()
    for _ in range(200):
        if received:
            break
        threading.Event().wait(0.01)
    assert received
    received[0].gate.resolve(False)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert decisions == [ApprovalDecision(False, "Denied by user")]


# ---- 审批：Modal ------------------------------------------------------------


async def test_approval_modal_shows_request_details(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    request = ApprovalRequest(
        id="a3", command="uv add textual", risk_reason="Project dependency change with uv add"
    )
    async with app.run_test() as pilot:
        app.push_screen(ApprovalModal(request, tmp_path))
        await pilot.pause()
        text = " ".join(str(label.render()) for label in app.query(Label))
        assert "uv add textual" in text
        assert "Project dependency change with uv add" in text
        assert str(tmp_path) in text


async def test_approval_modal_approve_key_dismisses_true(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    request = ApprovalRequest(
        id="a4", command="npm install", risk_reason="Node package installation"
    )
    async with app.run_test() as pilot:
        result = []
        app.push_screen(ApprovalModal(request, tmp_path), callback=result.append)
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()
        assert result == [True]


async def test_approval_modal_deny_key_dismisses_false(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    request = ApprovalRequest(id="a5", command="rm -rf x", risk_reason="unclassified")
    async with app.run_test() as pilot:
        result = []
        app.push_screen(ApprovalModal(request, tmp_path), callback=result.append)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert result == [False]


async def test_app_approval_request_pops_modal_and_resolves_gate(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    request = ApprovalRequest(
        id="a6", command="curl -O http://example.com/x", risk_reason="Network download command"
    )
    gate = ApprovalGate(app)
    async with app.run_test() as pilot:
        app.post_message(ApprovalRequestedMessage(request, gate))
        await pilot.pause()
        assert isinstance(app.screen, ApprovalModal)
        await pilot.press("y")
        await pilot.pause()
        assert gate._approved is True
        assert any("✅ 命令已批准" in line for line in app._event_lines)


# ---- 多轮提交 -----------------------------------------------------------------


async def test_submit_runs_one_session_turn(tmp_path, monkeypatch):
    from mokioclaw.core import agent as agent_mod

    def fake_stream(task, **kwargs):
        assert task == "你好"
        assert kwargs["approval_mode"] == "inline"
        yield {"type": "session_event", "event": {"type": "user_turn", "turn": 1, "content": task}}
        yield {
            "type": "session_event",
            "event": {"type": "assistant_turn", "turn": 1, "route": "chat"},
        }

    monkeypatch.setattr(agent_mod, "stream_session_events", fake_stream)
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        inp = app.input_widget
        inp.focus()
        await pilot.pause()
        inp.value = "你好"
        await pilot.press("enter")
        for _ in range(200):
            if not app._turn_running and any("💬 你 (turn 1)" in line for line in app._event_lines):
                break
            await pilot.pause(0.02)
        assert any("💬 你 (turn 1): 你好" in line for line in app._event_lines)
        assert not app._turn_running
        assert not inp.disabled
