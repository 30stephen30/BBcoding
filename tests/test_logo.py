"""Tests for the rich-rendered ASCII logo and its TUI startup animation."""

from rich.console import Console

from mokioclaw.cli.tui.app import MokioClawTuiApp
from mokioclaw.cli.tui.logo import (
    LOGO_SEPARATOR,
    LOGO_SUBTITLE,
    LOGO_TITLE,
    build_logo_lines,
    build_logo_text,
    play_logo,
    render_logo,
)


def _recorded_console():
    return Console(record=True, force_terminal=True, color_system="truecolor", width=120)


def test_logo_lines_match_spec_layout():
    lines = build_logo_lines()
    assert len(lines) == 4
    assert str(lines[0]) == f" {LOGO_TITLE}"
    assert str(lines[1]) == LOGO_SEPARATOR
    assert str(lines[2]) == f" {LOGO_SUBTITLE}"
    assert str(lines[3]) == LOGO_SEPARATOR


def test_build_logo_text_joins_lines_with_newlines():
    rendered = str(build_logo_text())
    assert rendered.startswith(f" {LOGO_TITLE}")
    assert LOGO_SUBTITLE in rendered
    assert LOGO_SEPARATOR in rendered
    assert rendered.count("\n") == 3


def test_render_logo_emits_colored_output():
    console = _recorded_console()
    render_logo(console)
    output = console.export_text(styles=True)
    # ANSI 码会拆分连写的标题，分别断言片段
    assert "Mokio" in output and "Claw" in output and "Stage 6" in output
    assert "\x1b[" in output  # ANSI 颜色码已应用


def test_play_logo_reveals_all_lines():
    console = _recorded_console()
    play_logo(console, line_delay=0.001)
    out = console.export_text()
    assert "MokioClaw" in out and "Stage 6" in out


async def test_tui_startup_animates_logo_into_event_stream(tmp_path):
    app = MokioClawTuiApp(session_workspace=tmp_path)
    async with app.run_test() as pilot:
        for _ in range(120):
            if any("就绪" in line for line in app._event_lines):
                break
            await pilot.pause(0.03)
        assert any("🐾 MokioClaw" in line for line in app._event_lines)
        assert any("Stage 6 · MultiAgent + Context/Harness" in line for line in app._event_lines)
        assert any("就绪" in line for line in app._event_lines)
        # 分隔线也完整呈现
        assert any(LOGO_SEPARATOR in line for line in app._event_lines)
