"""TUI 阶段端到端集成测试。

覆盖链路（尽量真实）：
    TUI 输入框提交 → stream_session_events（真实实现）
    → 入口图 chat/workflow 路由（FakeGraph 替代模型调用）
    → 事件信封回流 UI → 事件流 / Plan 面板渲染
    → session.json / SESSION_SUMMARY.md 持久化
    → Bash 线程审批弹窗闭环（拒绝路径，零外部副作用）

monkeypatch 范围：仅替换图构建函数（FakeGraph 产出预先编排的事件序列）与
CheckpointManager（no-op，避免测试依赖 git 快照）；会话、上下文、事件桥接、
UI 渲染全部走真实代码。
"""

import json
import threading

from langchain_core.messages import ToolMessage

from mokioclaw.cli.tui.app import MokioClawTuiApp
from mokioclaw.cli.tui.approval import ApprovalModal
from mokioclaw.core import agent
from mokioclaw.core.state import create_runtime
from mokioclaw.tools.bash_tool import BashTool


class FakeGraph:
    """替代 LangGraph：按编排顺序产出 (mode, event) 对，并记录输入。"""

    def __init__(self, events, *, storage=None):
        self.events = events
        self.inputs = None
        self.storage = storage

    def stream(self, inputs, **kwargs):
        self.inputs = dict(inputs)
        if self.storage is not None:
            self.storage["graph"] = self
        yield from self.events


class NoopCheckpointManager:
    """替代 CheckpointManager：不落盘、不 git，只保留 mode 供分支判断。"""

    mode = "off"

    def __init__(self, runtime, task=None):
        pass

    def save(self, current_state, *, status, latest_node, event=None):
        return None


def _chat_graph(answer, *, storage=None):
    return FakeGraph(
        [
            (
                "updates",
                {
                    "intent_router": {
                        "intent_route": "chat",
                        "intent_reason": "greeting",
                        "intent_confidence": 0.95,
                    }
                },
            ),
            ("updates", {"chat_responder": {"chat_response": answer, "final_answer": answer}}),
        ],
        storage=storage,
    )


def _workflow_graph():
    todos_start = [
        {"id": "1", "content": "write code", "status": "completed", "note": ""},
        {"id": "2", "content": "run tests", "status": "in_progress", "note": ""},
        {"id": "3", "content": "ship", "status": "pending", "note": ""},
    ]
    todos_done = [
        {"id": "1", "content": "write code", "status": "completed", "note": ""},
        {"id": "2", "content": "run tests", "status": "completed", "note": ""},
        {"id": "3", "content": "ship", "status": "completed", "note": ""},
    ]
    return FakeGraph(
        [
            (
                "updates",
                {
                    "intent_router": {
                        "intent_route": "workflow",
                        "intent_reason": "needs tools",
                        "intent_confidence": 0.9,
                    }
                },
            ),
            (
                "updates",
                {"planner": {"plan_summary": "搭建 Flask 应用", "todos": todos_start}},
            ),
            (
                "custom",
                {
                    "node": "codeAgent",
                    "event": "tool_start",
                    "step": 1,
                    "tool_call": {
                        "name": "FileWriteTool",
                        "args": {"file_path": "app.py", "content": "from flask import Flask"},
                        "id": "call-1",
                        "type": "tool_call",
                    },
                },
            ),
            (
                "custom",
                {
                    "node": "codeAgent",
                    "event": "tool_result",
                    "step": 1,
                    "message": ToolMessage(
                        content="Created Flask app",
                        tool_call_id="call-1",
                        name="FileWriteTool",
                        status="success",
                    ),
                },
            ),
            (
                "custom",
                {
                    "type": "handoff",
                    "from": "codeAgent",
                    "to": "verifier",
                    "instruction": "verify the app boots",
                },
            ),
            (
                "updates",
                {
                    "final": {
                        "final_answer": "Status: PASSED",
                        "passed": True,
                        "todos": todos_done,
                    }
                },
            ),
        ]
    )


def _session_payload(workspace):
    path = workspace / ".mokioclaw" / "session" / "session.json"
    return json.loads(path.read_text(encoding="utf-8"))


async def _wait_turn_finished(app, pilot, *, timeout=10):
    for _ in range(int(timeout / 0.02)):
        if not app._turn_running:
            return
        await pilot.pause(0.02)
    raise AssertionError("session turn did not finish in time")


def _install_graph_mocks(monkeypatch):
    """替换图构建与 checkpoint，保持其余链路真实。"""
    monkeypatch.setattr(agent, "CheckpointManager", NoopCheckpointManager)


async def test_e2e_chat_turn_shows_answer_and_persists_session(tmp_path, monkeypatch):
    _install_graph_mocks(monkeypatch)
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: _chat_graph("你好！世界"))
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        inp = app.input_widget
        inp.focus()
        await pilot.pause()
        inp.value = "你好"
        await pilot.press("enter")
        await _wait_turn_finished(app, pilot)
        assert any("💬 你 (turn 1): 你好" in line for line in app._event_lines)
        assert any("🏁 [chat_responder] 最终结果: 你好！世界" in line for line in app._event_lines)
        assert any("🐾 turn 1 [聊天] 已记录" in line for line in app._event_lines)
        assert not inp.disabled
        session = _session_payload(tmp_path)
        assert session["turn_index"] == 1
        assert [turn["role"] for turn in session["recent_turns"]] == ["user", "assistant"]
        assert session["recent_turns"][-1]["route"] == "chat"
        assert session["recent_turns"][-1]["content"] == "你好！世界"


async def test_e2e_workflow_turn_updates_plan_logs_tools_and_final(tmp_path, monkeypatch):
    _install_graph_mocks(monkeypatch)
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: FakeGraph([]))
    monkeypatch.setattr(agent, "build_complex_workflow", _workflow_graph)
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        inp = app.input_widget
        inp.focus()
        await pilot.pause()
        inp.value = "搭建一个 Flask 应用"
        await pilot.press("enter")
        await _wait_turn_finished(app, pilot)
        plan_text = str(app.query_one("#plan").render())
        assert "搭建 Flask 应用" in plan_text
        assert "✅ write code" in plan_text
        assert "✅ run tests" in plan_text
        assert "✅ ship" in plan_text
        assert any("🔧 FileWriteTool" in line for line in app._event_lines)
        assert any("✅ FileWriteTool → Created Flask app" in line for line in app._event_lines)
        assert any("🔄 Handoff: codeAgent → verifier" in line for line in app._event_lines)
        assert any("🏁 [final] 最终结果: Status: PASSED" in line for line in app._event_lines)
        assert any("🐾 turn 1 [任务] 已记录" in line for line in app._event_lines)
        session = _session_payload(tmp_path)
        assert session["recent_turns"][-1]["route"] == "workflow"
        assert session["recent_turns"][-1]["content"] == "Status: PASSED"


async def test_e2e_second_turn_sees_prior_context(tmp_path, monkeypatch):
    _install_graph_mocks(monkeypatch)
    first = {}
    second = {}
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: _chat_graph("回答一", storage=first))
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        inp = app.input_widget
        inp.focus()
        await pilot.pause()
        inp.value = "问题一"
        await pilot.press("enter")
        await _wait_turn_finished(app, pilot)
        monkeypatch.setattr(
            agent, "build_entry_workflow", lambda: _chat_graph("回答二", storage=second)
        )
        inp.value = "问题二"
        await pilot.press("enter")
        await _wait_turn_finished(app, pilot)
        assert any("💬 你 (turn 2): 问题二" in line for line in app._event_lines)
        session = _session_payload(tmp_path)
        assert session["turn_index"] == 2
        assert [t["content"] for t in session["recent_turns"] if t["role"] == "user"] == [
            "问题一",
            "问题二",
        ]
        context = second["graph"].inputs["session_context"]
        assert "问题一" in context and "回答一" in context


async def test_e2e_bash_approval_deny_via_modal_unblocks_worker(tmp_path):
    """Bash 线程 → ApprovalGate → 弹窗 → 拒绝 → 线程放行（拒绝路径不执行命令）。"""
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        state = create_runtime(
            tmp_path,
            approval_mode="inline",
            approval_handler=app._approve,
            checkpoint_mode="off",
            trace_mode="off",
        )
        tool = BashTool(state)
        results = []
        thread = threading.Thread(target=lambda: results.append(tool.run("pip install flask")))
        thread.start()
        for _ in range(300):
            if isinstance(app.screen, ApprovalModal):
                break
            await pilot.pause(0.02)
        assert isinstance(app.screen, ApprovalModal), "approval modal must pop up"
        await pilot.press("n")
        thread.join(timeout=10)
        assert not thread.is_alive(), "bash thread must unblock after deny"
        assert results, "bash tool must return a decision"
        assert results[0]["ok"] is False
        assert results[0]["approved"] is False
        assert "Denied by user" in results[0]["stderr"]
        assert any("⛔ 命令已拒绝" in line for line in app._event_lines)
