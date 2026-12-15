"""Textual TUI for multi-turn MokioClaw sessions.

Layout (per design):
    ┌─────────────────────────────────────────────┐
    │ 🐾 MokioClaw                   session: xxx │  Header + 状态栏
    ├─────────────────────────────────────────────┤
    │  [Plan] todo-1 ✅ todo-2 🔄 todo-3 ⬜      │  Plan 面板
    │  🔧 FileWriteTool → app.py                  │  事件流（可滚动）
    │  🔄 Handoff: planner → codeAgent            │
    │  💬 Input: _________________________        │  输入框
    └─────────────────────────────────────────────┘

Core mechanics:
    1. A background thread runs ``stream_session_events`` for each turn.
    2. Raw stream envelopes are bridged to the UI thread via
       ``AgentEventMessage(Message)`` (``post_message`` is thread-safe).
    3. The UI maps envelope types to screen regions: plan_snapshot updates
       the plan panel, tool_call/tool_result/handoff/checkpoint_saved feed
       the event log, approval_requested pops the modal, final_answer is
       shown as the turn's result.
    4. Every Input submission starts a new session turn.
"""

import argparse
import asyncio
import json
from pathlib import Path

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Footer, Header, Input, Label, RichLog, Static

from mokioclaw.core import agent as agent_core
from mokioclaw.core.approval import ApprovalDecision, ApprovalRequest
from mokioclaw.core.session import load_or_create_session

from .approval import ApprovalGate, ApprovalModal, ApprovalRequestedMessage
from .logo import LOGO_LINE_DELAY, build_logo_lines

TODO_ICONS = {
    "pending": "⬜",
    "in_progress": "🔄",
    "completed": "✅",
    "blocked": "⛔",
}


def _short(text: str, limit: int) -> str:
    """Truncate a string to ``limit`` characters, preserving the tail marker."""
    text = text.replace("\r", "").replace("\n", " ⏎ ")
    return text if len(text) <= limit else text[:limit] + "…"


class AgentEventMessage(Message):
    """Carry one raw stream envelope from the session thread to the UI thread."""

    def __init__(self, envelope: dict) -> None:
        super().__init__()
        self.envelope = envelope


class MokioClawTuiApp(App[None]):
    """TUI entry: one background session turn per Input submission."""

    TITLE = "🐾 MokioClaw"
    CSS = """
    MokioClawTuiApp {
        background: #1e1e2e;
    }

    #status-bar {
        height: 1;
        background: #313244;
        color: #a6adc8;
        padding: 0 1;
    }

    #plan {
        height: auto;
        max-height: 9;
        border: round #89b4fa;
        background: #181825;
        padding: 0 1;
        margin: 0 1;
    }

    #events {
        height: 1fr;
        border: round #a6e3a1;
        background: #181825;
        padding: 0 1;
        margin: 0 1;
    }

    #input-row {
        height: 3;
        padding: 0 1;
    }

    .prompt {
        width: 3;
        padding-top: 1;
    }

    #task-input {
        height: 3;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "quit", "退出"),
        Binding("q", "quit", "退出"),
    ]

    def __init__(
        self,
        *,
        session_workspace: str | Path | None = None,
        sandbox_mode: str = "local",
        mcp_config: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.session_workspace = (
            Path(session_workspace).expanduser().resolve()
            if session_workspace is not None
            else Path.cwd() / "workspace"
        )
        self.sandbox_mode = sandbox_mode
        self.mcp_config = Path(mcp_config).expanduser().resolve() if mcp_config else None
        self.session_id = ""
        self._tool_names: dict[str, str] = {}
        self._turn_running = False
        self._plan_summary = ""
        self._event_lines: list[str] = []

    # ---- 布局 ---------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Label("", id="status-bar")
        with Vertical(id="body"):
            yield Static("", id="plan")
            yield RichLog(id="events", wrap=True, markup=True, highlight=True)
        with Horizontal(id="input-row"):
            yield Label("💬", classes="prompt")
            yield Input(
                placeholder="输入任务或聊天内容，回车提交（多轮会话）",
                id="task-input",
            )
        yield Footer()

    def on_mount(self) -> None:
        session = load_or_create_session(self.session_workspace)
        self.session_id = session["session_id"]
        self.update_status()
        self.query_one("#task-input", Input).focus()
        self._animate_logo()

    @work(thread=False, group="logo")
    async def _animate_logo(self) -> None:
        """Reveal the startup logo line by line into the event log."""
        for line in build_logo_lines():
            self.log_event(line)
            await asyncio.sleep(LOGO_LINE_DELAY)
        self.log_event("🐾 就绪。输入任务或聊天内容，回车提交。")

    def update_status(self) -> None:
        self.query_one("#status-bar", Label).update(
            f"session: {_short(self.session_id, 8)} · 工作区: {self.session_workspace}"
        )

    def log_event(self, text: str | Text) -> None:
        """Append one line to the event log (and to the test-readable mirror)."""
        self._event_lines.append(str(text))
        try:
            self.query_one("#events", RichLog).write(text)
        except NoMatches:
            pass  # 应用关闭中 widget 已卸载，仅保留镜像列表

    # ---- 多轮对话：每次提交 = 一个 session turn --------------------------------

    def on_input_submitted(self, event: Input.Submitted) -> None:
        task = event.value.strip()
        if not task or self._turn_running:
            return
        event.input.value = ""
        event.input.disabled = True
        self._turn_running = True
        self.run_turn(task)

    @work(thread=True, exclusive=True, group="session")
    def run_turn(self, task: str) -> None:
        """Run one session turn on a background thread; bridge events via messages."""
        try:
            extra_kwargs: dict = {}
            if self.sandbox_mode != "local":
                extra_kwargs["sandbox_mode"] = self.sandbox_mode
            if self.mcp_config is not None:
                extra_kwargs["mcp_config"] = self.mcp_config
            for envelope in agent_core.stream_session_events(
                task,
                session_workspace=self.session_workspace,
                approval_handler=self._approve,
                approval_mode="inline",
                **extra_kwargs,
            ):
                self.post_message(AgentEventMessage(envelope))
        except Exception as exc:
            self.post_message(
                AgentEventMessage(
                    {
                        "type": "session_event",
                        "event": {"type": "error", "message": f"{type(exc).__name__}: {exc}"},
                    }
                )
            )
        finally:
            self.call_from_thread(self._turn_finished)

    def _turn_finished(self) -> None:
        self._turn_running = False
        input_widget = self.query_one("#task-input", Input)
        input_widget.disabled = False
        input_widget.focus()

    # ---- 审批弹窗 ------------------------------------------------------------

    def _approve(self, request: ApprovalRequest) -> ApprovalDecision:
        """Called on the Bash tool thread; blocks until the modal is resolved."""
        return ApprovalGate(self).request(request)

    def on_approval_requested_message(self, message: ApprovalRequestedMessage) -> None:
        self.log_event(f"⚠️ 审批请求 [{message.request.id}]: {message.request.risk_reason}")
        self.push_screen(
            ApprovalModal(message.request, self.session_workspace),
            callback=lambda decision: self._approval_resolved(message, decision),
        )

    def _approval_resolved(self, message: ApprovalRequestedMessage, decision: bool | None) -> None:
        message.gate.resolve(decision is True)
        self.log_event("✅ 命令已批准" if decision is True else "⛔ 命令已拒绝")

    # ---- 事件流 → UI 映射 -----------------------------------------------------

    def on_agent_event_message(self, message: AgentEventMessage) -> None:
        envelope = message.envelope
        kind = envelope.get("type")
        event = envelope.get("event", {})
        if kind == "session_event":
            self._handle_session_event(event)
        elif kind == "graph_event":
            self._handle_graph_event(event)
        elif kind == "custom_event":
            self._handle_custom_event(event)

    def _handle_session_event(self, event: dict) -> None:
        event_type = event.get("type")
        if event_type == "user_turn":
            content = _short(event.get("content", ""), 400)
            self.log_event(f"💬 你 (turn {event.get('turn')}): {content}")
        elif event_type == "assistant_turn":
            route = "任务" if event.get("route") == "workflow" else "聊天"
            self.log_event(f"🐾 turn {event.get('turn')} [{route}] 已记录")
        elif event_type == "error":
            self.log_event(f"❌ {_short(event.get('message', ''), 400)}")

    def _handle_graph_event(self, event: dict) -> None:
        for node, update in event.items():
            if node == "__interrupt__":
                continue
            if not isinstance(update, dict):
                continue
            if "final_answer" in update:
                self.log_event(f"🏁 [{node}] 最终结果: {_short(str(update['final_answer']), 600)}")
            has_plan = "todos" in update or "plan_summary" in update
            if has_plan:
                self._render_plan(update)
            if node == "intent_router" and "intent_route" in update:
                route = update["intent_route"]
                icon = "💬" if route == "chat" else "🔧"
                self.log_event(
                    f"🧭 意图路由: {icon} {route} "
                    f"(confidence {update.get('intent_confidence', '?')})"
                )
                continue
            if has_plan:
                continue  # 计划面板已展示，不再打重复行
            meaningful = {
                k: v
                for k, v in update.items()
                if k not in {"messages", "chat_response", "final_answer"}
            }
            if meaningful:
                summary = ", ".join(
                    f"{k}={_short(str(v), 80)}" for k, v in sorted(meaningful.items())
                )
                self.log_event(f"📊 [{node}] {_short(summary, 400)}")

    def _render_plan(self, update: dict) -> None:
        todos = update.get("todos")
        if not isinstance(todos, list):
            return
        if update.get("plan_summary"):
            self._plan_summary = str(update["plan_summary"])
        lines = ["[b][Plan][/b]"]
        if self._plan_summary:
            lines.append(f"  {_short(self._plan_summary, 200)}")
        for todo in todos:
            if not isinstance(todo, dict):
                continue
            icon = TODO_ICONS.get(str(todo.get("status", "")), "⬜")
            lines.append(f"  {icon} {_short(str(todo.get('content', '')), 200)}")
        self.query_one("#plan", Static).update("\n".join(lines))

    def _handle_custom_event(self, event: dict) -> None:
        event_type = event.get("type", event.get("event"))
        node = event.get("node", "")
        if event_type == "tool_start":
            call = event.get("tool_call") or {}
            name = call.get("name", "工具")
            self._tool_names[str(call.get("id", ""))] = name
            args = _short(json.dumps(call.get("args", {}), ensure_ascii=False), 240)
            self.log_event(f"🔧 {name} {args}")
        elif event_type == "tool_result":
            message = event.get("message")
            tool_id = getattr(message, "tool_call_id", "") if message is not None else ""
            name = self._tool_names.pop(str(tool_id), "工具")
            status = getattr(message, "status", "") if message is not None else ""
            content = _short(str(getattr(message, "content", "")), 300)
            icon = "✅" if status != "error" else "❌"
            self.log_event(f"{icon} {name} → {content}")
        elif event_type == "handoff":
            instruction = event.get("instruction")
            suffix = f": {_short(str(instruction), 200)}" if instruction else ""
            self.log_event(f"🔄 Handoff: {event.get('from')} → {event.get('to')}{suffix}")
        elif event_type == "intent_route":
            route = event.get("route", "workflow")
            icon = "💬" if route == "chat" else "🔧"
            reason = _short(str(event.get("reason", "")), 120)
            self.log_event(f"🧭 路由: {icon} {route} ({event.get('confidence', '?')}) {reason}")
        elif event_type == "checkpoint_saved":
            data = event.get("data") or {}
            self.log_event(f"💾 Checkpoint: {data.get('status', '')} → {data.get('path', '')}")
        elif event_type == "final":
            self.log_event(f"🤖 [{node}] 完成: {_short(str(event.get('summary', '')), 300)}")
        elif event_type == "loop_limit":
            self.log_event(f"⚠️ [{node}] 达到循环上限: {_short(str(event.get('summary', '')), 300)}")
        elif event_type in {"model_start", "model_response", "memory"}:
            pass  # 噪音事件，不展示
        else:
            self.log_event(f"📊 [{node}] {event_type}")

    # ---- 退出 ----------------------------------------------------------------

    def action_quit(self) -> None:
        self.exit()

    @property
    def input_widget(self) -> Input:
        return self.query_one("#task-input", Input)


def run(argv: list[str] | None = None) -> None:
    """Console-script entry: launch the TUI, optionally pinned to a workspace.

    ``python -m mokioclaw.cli.tui --workspace <dir>`` and ``mokioclaw-tui
    --workspace <dir>`` both route here. Without the flag the workspace
    defaults to ``./workspace`` under the current directory.
    """
    parser = argparse.ArgumentParser(
        prog="mokioclaw-tui", description="MokioClaw 多轮对话 TUI"
    )
    parser.add_argument(
        "--workspace", type=Path, default=None, metavar="DIR",
        help="工作区目录（session/checkpoint/产物都放在这里；默认 ./workspace）",
    )
    parser.add_argument(
        "--sandbox-mode", choices=["local", "docker"], default="local",
        help="命令执行沙箱模式（local 或 docker）",
    )
    parser.add_argument(
        "--mcp-config", type=Path, default=None, metavar="FILE",
        help="MCP 服务器配置文件路径（默认尝试 <workspace>/.mokioclaw/mcp.json）",
    )
    args = parser.parse_args(argv)
    MokioClawTuiApp(
        session_workspace=args.workspace,
        sandbox_mode=args.sandbox_mode,
        mcp_config=args.mcp_config,
    ).run()


if __name__ == "__main__":
    run()
