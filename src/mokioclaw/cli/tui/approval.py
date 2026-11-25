"""Risky-command approval: modal screen plus a cross-thread gate.

The Bash tool runs on a worker thread and blocks in ``ApprovalGate.wait``
until the TUI (running on the main thread) shows ``ApprovalModal`` and the
user picks Approve/Deny. The gate bridges the two threads through
``ApprovalRequestedMessage`` and an ``threading.Event``.
"""

import threading
from pathlib import Path

from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Label

from mokioclaw.core.approval import ApprovalDecision, ApprovalRequest


class ApprovalRequestedMessage(Message):
    """Posted from the Bash tool thread; the app pops the approval modal."""

    def __init__(self, request: ApprovalRequest, gate: "ApprovalGate") -> None:
        super().__init__()
        self.request = request
        self.gate = gate


class ApprovalModal(ModalScreen[bool]):
    """Ask the user to approve or deny one risky command."""

    BINDINGS = [
        Binding("y", "approve", "批准"),
        Binding("enter", "approve", "批准"),
        Binding("n", "deny", "拒绝"),
        Binding("escape", "deny", "拒绝"),
    ]

    def __init__(self, request: ApprovalRequest, workspace: Path) -> None:
        super().__init__()
        self.request = request
        self.workspace = Path(workspace)

    def compose(self) -> None:
        with Vertical(id="approval-dialog"):
            yield Label("⚠️  命令审批", id="approval-title")
            yield Label(f"工具: {self.request.tool_name}")
            yield Label(f"风险原因: {self.request.risk_reason}")
            yield Label(f"工作区: {self.workspace}")
            yield Label("命令:")
            yield Label(self.request.command, id="approval-command")
            with Horizontal(id="approval-buttons"):
                yield Button("✅ 批准 (Y)", variant="primary", id="approve")
                yield Button("⛔ 拒绝 (N)", variant="error", id="deny")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#approve", Button).focus()

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "approve":
            self.action_approve()
        elif event.button.id == "deny":
            self.action_deny()


class ApprovalGate:
    """Synchronize a blocking approval request between threads.

    The Bash tool thread calls ``request()`` (posts the modal request and
    blocks); the TUI resolves the gate from the modal's result, which
    unblocks ``request()`` and returns the decision.
    """

    def __init__(self, app) -> None:
        self._app = app
        self._event = threading.Event()
        self._approved = False

    def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """Block the calling (Bash tool) thread until the user decides."""
        self._approved = False
        self._event.clear()
        self._app.post_message(ApprovalRequestedMessage(request, self))
        self._event.wait()
        return ApprovalDecision(
            self._approved,
            "Approved by user" if self._approved else "Denied by user",
        )

    def resolve(self, approved: bool) -> None:
        """Called from the TUI thread after the modal is dismissed."""
        self._approved = approved
        self._event.set()
