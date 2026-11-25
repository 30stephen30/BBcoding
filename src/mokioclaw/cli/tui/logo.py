"""MokioClaw ASCII-art logo, rendered with rich (colors + reveal animation).

    🐾 MokioClaw
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Stage 6 · MultiAgent + Context/Harness
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

``render_logo`` prints the static colored logo; ``play_logo`` reveals it
line by line (typewriter-style). The TUI startup animation reuses
``build_logo_lines`` to stream the same colored lines into the event log.
"""

import time

from rich.console import Console
from rich.text import Text

LOGO_TITLE = "🐾 MokioClaw"
LOGO_SEPARATOR = "━" * 34
LOGO_SUBTITLE = "Stage 6 · MultiAgent + Context/Harness"
LOGO_LINE_DELAY = 0.06

_TITLE_BASE_STYLE = "bold #b4befe"
_SEPARATOR_STYLE = "dim #6c7086"
_SUBTITLE_STYLE = "bold #a6e3a1"


def _title_line() -> Text:
    """Line 1: paw + gradient title (paw, "Mokio", "Claw" in distinct colors)."""
    text = Text(" ")
    text.append("🐾", style="bold #f9e2af")
    text.append(" ", style=_TITLE_BASE_STYLE)
    text.append("Mokio", style="bold #f38ba8")
    text.append("Claw", style="bold #89b4fa")
    return text


def build_logo_lines() -> list[Text]:
    """Return the four logo lines as styled rich Text objects."""
    return [
        _title_line(),
        Text(LOGO_SEPARATOR, style=_SEPARATOR_STYLE),
        Text(f" {LOGO_SUBTITLE}", style=_SUBTITLE_STYLE),
        Text(LOGO_SEPARATOR, style=_SEPARATOR_STYLE),
    ]


def build_logo_text() -> Text:
    """Return the whole logo as one Text (newline-separated, per-line colors)."""
    text = Text()
    for index, line in enumerate(build_logo_lines()):
        if index:
            text.append("\n")
        text.append_text(line)
    return text


def render_logo(console: Console | None = None) -> None:
    """Print the static logo with colors."""
    console = console or Console()
    console.print(build_logo_text())


def play_logo(console: Console | None = None, *, line_delay: float = LOGO_LINE_DELAY) -> None:
    """Reveal the logo line by line (typewriter-style animation)."""
    console = console or Console()
    for line in build_logo_lines():
        console.print(line)
        time.sleep(line_delay)


if __name__ == "__main__":
    play_logo()
