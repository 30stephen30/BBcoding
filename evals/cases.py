"""Deterministic evaluation cases across Coding, Intent Routing, and Context Compression."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class CodingEvalCase:
    """Single coding task with isolated workspace setup and objective verification."""

    id: str
    title: str
    task_prompt: str
    setup_files: dict[str, str]
    verify_fn: Callable[[Path], tuple[bool, str]]
    verification_command: str
    mock_first_attempt_files: dict[str, str]
    mock_final_files: dict[str, str]
    mock_reads: tuple[str, ...] = ()
    mock_grep_pattern: str | None = None


@dataclass(frozen=True)
class IntentEvalCase:
    """Intent routing classification test case."""

    id: str
    prompt: str
    expected_route: str


@dataclass(frozen=True)
class ContextEvalCase:
    """Long tool-output context budget and compression stress test case."""

    id: str
    title: str
    task_prompt: str
    context_token_limit: int
    setup_files: dict[str, str]
    verify_fn: Callable[[Path], tuple[bool, str]]
    read_files: tuple[str, ...] = field(default_factory=tuple)
    mock_output_files: dict[str, str] = field(default_factory=dict)


def _subprocess_kwargs() -> dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _run_pytest(workspace: Path, test_path: str, *, min_passed: int = 1) -> tuple[bool, str]:
    """Run pytest inside an isolated workspace and verify pass count."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(workspace)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
        "--no-header",
        "-q",
        test_path,
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            **_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return False, f"pytest timed out on {test_path}"
    output = (proc.stdout + "\n" + proc.stderr).strip()
    match = re.search(r"(\d+)\s+passed", output)
    passed_count = int(match.group(1)) if match else 0
    ok = proc.returncode == 0 and passed_count >= min_passed
    detail = output.splitlines()[-1] if output else f"exit_code={proc.returncode}"
    if proc.returncode == 0 and passed_count < min_passed:
        detail = f"Expected at least {min_passed} passed tests, got {passed_count}"
    return ok, detail


def _run_python_assert(workspace: Path, script: str) -> tuple[bool, str]:
    """Execute deterministic Python assertions in a fresh subprocess."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(workspace)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
            **_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return False, "Verification script timed out"
    if proc.returncode == 0:
        return True, (proc.stdout.strip() or "ok")
    detail = (proc.stderr or proc.stdout).strip()
    return False, detail.splitlines()[-1] if detail else f"exit_code={proc.returncode}"


# ---------------------------------------------------------------------------
# Dimension A: Coding & iterative repair cases (8 tasks)
# ---------------------------------------------------------------------------

_CODE01_TEST = '''import pytest
from text_stats import analyze_text


def test_basic_multiline_stats():
    result = analyze_text("Hello world\\nhello MokioClaw")
    assert result == {
        "chars": 27,
        "words": 4,
        "lines": 2,
        "unique_words": 3,
    }


def test_non_string_raises_type_error():
    with pytest.raises(TypeError):
        analyze_text(123)  # type: ignore[arg-type]


def test_empty_rejected_by_default():
    with pytest.raises(ValueError):
        analyze_text("   \\n\\t  ")


def test_empty_allowed_when_enabled():
    assert analyze_text("", allow_empty=True) == {
        "chars": 0,
        "words": 0,
        "lines": 0,
        "unique_words": 0,
    }
'''

_CODE01_SOLUTION = '''"""Text statistics helper with input validation."""


def analyze_text(text: str, *, allow_empty: bool = False) -> dict[str, int]:
    """Return character, word, line, and case-insensitive unique word counts."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not text.strip():
        if not allow_empty:
            raise ValueError("text must not be empty")
        return {"chars": 0, "words": 0, "lines": 0, "unique_words": 0}
    words = text.split()
    return {
        "chars": len(text),
        "words": len(words),
        "lines": len(text.splitlines()),
        "unique_words": len({word.lower() for word in words}),
    }
'''

_CODE02_PRICING_BUGGY = '''"""Pricing calculation utilities."""


def apply_discount(price: float, rate: float) -> float:
    if price < 0:
        raise ValueError("price must be non-negative")
    return round(price * (1 + rate), 2)


def total_with_tax(subtotal: float, tax_rate: float) -> float:
    if subtotal < 0 or tax_rate < 0:
        raise ValueError("invalid tax input")
    return float(int(subtotal * (1 + tax_rate)))
'''

_CODE02_PRICING_FIXED = '''"""Pricing calculation utilities."""


def apply_discount(price: float, rate: float) -> float:
    if price < 0:
        raise ValueError("price must be non-negative")
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be between 0 and 1")
    return round(price * (1 - rate), 2)


def total_with_tax(subtotal: float, tax_rate: float) -> float:
    if subtotal < 0 or tax_rate < 0:
        raise ValueError("invalid tax input")
    return round(subtotal * (1 + tax_rate), 2)
'''

_CODE02_INVENTORY_BUGGY = '''"""Simple in-memory stock reservation."""


class StockManager:
    def __init__(self, initial: dict[str, int]):
        self._stock = dict(initial)

    def available(self, item: str) -> int:
        return self._stock.get(item, 0)

    def reserve(self, item: str, qty: int) -> int:
        current = self.available(item)
        if current <= qty:
            raise ValueError("insufficient stock")
        self._stock[item] = current - qty
        return self._stock[item]
'''

_CODE02_INVENTORY_FIXED = '''"""Simple in-memory stock reservation."""


class StockManager:
    def __init__(self, initial: dict[str, int]):
        self._stock = dict(initial)

    def available(self, item: str) -> int:
        return self._stock.get(item, 0)

    def reserve(self, item: str, qty: int) -> int:
        if qty <= 0:
            raise ValueError("qty must be positive")
        current = self.available(item)
        if current < qty:
            raise ValueError("insufficient stock")
        self._stock[item] = current - qty
        return self._stock[item]
'''

_CODE02_TEST = '''import pytest
from inventory import StockManager
from pricing import apply_discount, total_with_tax


def test_apply_discount_normal():
    assert apply_discount(100.0, 0.2) == 80.0


def test_apply_discount_invalid_rate():
    with pytest.raises(ValueError):
        apply_discount(100.0, 1.5)


def test_total_with_tax_rounding():
    assert total_with_tax(19.99, 0.1) == 21.99


def test_reserve_exact_stock():
    mgr = StockManager({"book": 3})
    assert mgr.reserve("book", 3) == 0
    assert mgr.available("book") == 0


def test_reserve_rejects_non_positive_and_excess():
    mgr = StockManager({"book": 2})
    with pytest.raises(ValueError):
        mgr.reserve("book", 0)
    with pytest.raises(ValueError):
        mgr.reserve("book", -1)
    with pytest.raises(ValueError):
        mgr.reserve("book", 5)
'''

_CODE03_METRICS_BUGGY = '''"""Text normalization and numeric metric helpers."""


def normalize_text(text: str) -> str:
    return text.strip().lower()


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator


def weighted_average(pairs: list[tuple[float, float]]) -> float:
    total_w = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total_w
'''

_CODE03_METRICS_PARTIAL = '''"""Text normalization and numeric metric helpers."""


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 6)


def weighted_average(pairs: list[tuple[float, float]]) -> float:
    if not pairs:
        raise ValueError("pairs must not be empty")
    total_w = sum(w for _, w in pairs)
    if total_w <= 0:
        raise ValueError("total weight must be positive")
    return round(sum(v * w for v, w in pairs) / total_w, 6)
'''

_CODE03_METRICS_FIXED = '''"""Text normalization and numeric metric helpers."""

import unicodedata


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 6)


def weighted_average(pairs: list[tuple[float, float]]) -> float:
    if not pairs:
        raise ValueError("pairs must not be empty")
    total_w = sum(w for _, w in pairs)
    if total_w <= 0:
        raise ValueError("total weight must be positive")
    return round(sum(v * w for v, w in pairs) / total_w, 6)
'''

_CODE03_TEST = '''import pytest
from metrics import normalize_text, safe_ratio, weighted_average


def test_normalize_empty_and_whitespace():
    assert normalize_text("") == ""
    assert normalize_text("  \\t\\n  ") == ""


def test_normalize_unicode_fullwidth_and_casefold():
    assert normalize_text("Ｈｅｌｌｏ　　Straße") == "hello strasse"


def test_safe_ratio_zero_denominator():
    assert safe_ratio(10.0, 0.0) == 0.0
    assert safe_ratio(1.0, 3.0) == 0.333333


def test_weighted_average_precision_and_guards():
    assert weighted_average([(0.1, 1.0), (0.2, 1.0)]) == 0.15
    assert weighted_average([(0.1, 1.0), (0.2, 2.0)]) == 0.166667
    with pytest.raises(ValueError):
        weighted_average([])
    with pytest.raises(ValueError):
        weighted_average([(1.0, 0.0)])
'''

_CODE04_FORMATTER_OLD = '''"""Record formatting helpers."""


def format_record(name: str, score: float) -> str:
    return f"{name}: {score}"
'''

_CODE04_REPORT_OLD = '''"""Tabular report generator."""

from formatter import format_record


def render_report(items: list[dict], *, precision: int = 2) -> list[str]:
    return [format_record(item["name"], item["score"]) for item in items]
'''

_CODE04_CLI_OLD = '''"""Banner renderer."""

from formatter import format_record


def render_banner(name: str, score: float) -> str:
    return format_record(name, score)
'''

_CODE04_FORMATTER_NEW = '''"""Record formatting helpers."""


def format_record(
    name: str, score: float, *, precision: int = 2, uppercase: bool = False
) -> str:
    label = name.upper() if uppercase else name
    return f"{label}: {score:.{precision}f}"
'''

_CODE04_REPORT_NEW = '''"""Tabular report generator."""

from formatter import format_record


def render_report(items: list[dict], *, precision: int = 2) -> list[str]:
    return [
        format_record(item["name"], item["score"], precision=precision)
        for item in items
    ]
'''

_CODE04_CLI_NEW = '''"""Banner renderer."""

from formatter import format_record


def render_banner(name: str, score: float) -> str:
    return format_record(name, score, precision=1, uppercase=True)
'''

_CODE04_TEST = '''import pytest
from cli_view import render_banner
from formatter import format_record
from report import render_report


def test_format_record_keyword_options():
    assert format_record("alice", 9.126, precision=2, uppercase=True) == "ALICE: 9.13"
    assert format_record("bob", 3.5) == "bob: 3.50"
    with pytest.raises(TypeError):
        format_record("bob", 3.5, 2)  # type: ignore[misc]


def test_render_report_passes_precision():
    rows = render_report([{"name": "alpha", "score": 1.2345}], precision=3)
    assert rows == ["alpha: 1.234"]


def test_render_banner_uses_uppercase_and_one_decimal():
    assert render_banner("mokio", 99.84) == "MOKIO: 99.8"
'''

_CODE05_TEST = '''import json
import pytest
from config_loader import ConfigError, load_config


def test_missing_file_error_code(tmp_path):
    with pytest.raises(ConfigError) as exc:
        load_config(tmp_path / "missing.json")
    assert exc.value.code == "E_NOT_FOUND"


def test_invalid_json_error_code(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(path)
    assert exc.value.code == "E_INVALID_JSON"


def test_missing_required_field(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"name": "svc"}), encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(path)
    assert exc.value.code == "E_MISSING_FIELD"


def test_invalid_type_and_range(tmp_path):
    bad_bool = tmp_path / "bool_port.json"
    bad_bool.write_text(json.dumps({"name": "svc", "port": True}), encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(bad_bool)
    assert exc.value.code == "E_INVALID_TYPE"

    bad_range = tmp_path / "range.json"
    bad_range.write_text(json.dumps({"name": "svc", "port": 70000}), encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(bad_range)
    assert exc.value.code == "E_INVALID_RANGE"


def test_valid_config_defaults(tmp_path):
    path = tmp_path / "ok.json"
    path.write_text(json.dumps({"name": "api", "port": 8080}), encoding="utf-8")
    assert load_config(path) == {"name": "api", "port": 8080, "debug": False}
'''

_CODE05_SOLUTION = '''"""JSON configuration loader with structured error codes."""

import json
from pathlib import Path


class ConfigError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def load_config(path: str | Path) -> dict:
    target = Path(path)
    if not target.is_file():
        raise ConfigError("E_NOT_FOUND", f"Config file not found: {target}")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ConfigError("E_INVALID_JSON", f"Invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("E_INVALID_TYPE", "Root config must be a JSON object")
    for field in ("name", "port"):
        if field not in data:
            raise ConfigError("E_MISSING_FIELD", f"Missing required field: {field}")
    name = data["name"]
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("E_INVALID_TYPE", "Field 'name' must be a non-empty string")
    port = data["port"]
    if isinstance(port, bool) or not isinstance(port, int):
        raise ConfigError("E_INVALID_TYPE", "Field 'port' must be an integer")
    if not 1 <= port <= 65535:
        raise ConfigError("E_INVALID_RANGE", "Field 'port' must be in 1..65535")
    debug = data.get("debug", False)
    if not isinstance(debug, bool):
        raise ConfigError("E_INVALID_TYPE", "Field 'debug' must be a boolean")
    return {"name": name.strip(), "port": port, "debug": debug}
'''

_CODE06_BUGGY = '''"""Stateful task cache with transition rules."""


class TaskCache:
    def __init__(self, tags: list[str] = [], meta: dict | None = {}):
        self.tags = tags
        self.meta = meta if meta is not None else {}
        self.state = "pending"

    def add_tag(self, tag: str) -> None:
        self.tags.append(tag)

    def get_meta(self) -> dict:
        return self.meta

    def transition(self, new_state: str) -> str:
        self.state = new_state
        return self.state
'''

_CODE06_PARTIAL = '''"""Stateful task cache with transition rules."""

_ALLOWED = {
    "pending": {"running"},
    "running": {"done", "failed"},
    "failed": {"running"},
    "done": set(),
}


class TaskCache:
    def __init__(self, tags: list[str] | None = None, meta: dict | None = None):
        self.tags = list(tags) if tags is not None else []
        self.meta = dict(meta) if meta is not None else {}
        self.state = "pending"

    def add_tag(self, tag: str) -> None:
        self.tags.append(tag)

    def get_meta(self) -> dict:
        return self.meta

    def transition(self, new_state: str) -> str:
        if new_state not in _ALLOWED.get(self.state, set()):
            raise ValueError(f"Invalid transition: {self.state} -> {new_state}")
        self.state = new_state
        return self.state
'''

_CODE06_FIXED = '''"""Stateful task cache with transition rules."""

from copy import deepcopy

_ALLOWED = {
    "pending": {"running"},
    "running": {"done", "failed"},
    "failed": {"running"},
    "done": set(),
}


class TaskCache:
    def __init__(self, tags: list[str] | None = None, meta: dict | None = None):
        self.tags = list(tags) if tags is not None else []
        self.meta = deepcopy(meta) if meta is not None else {}
        self.state = "pending"

    def add_tag(self, tag: str) -> None:
        self.tags.append(tag)

    def get_meta(self) -> dict:
        return deepcopy(self.meta)

    def transition(self, new_state: str) -> str:
        if new_state not in _ALLOWED.get(self.state, set()):
            raise ValueError(f"Invalid transition: {self.state} -> {new_state}")
        self.state = new_state
        return self.state
'''

_CODE06_TEST = '''import pytest
from state_cache import TaskCache


def test_no_shared_mutable_defaults():
    a = TaskCache()
    b = TaskCache()
    a.add_tag("x")
    assert b.tags == []


def test_meta_isolation_on_read():
    cache = TaskCache(meta={"nested": {"count": 1}})
    copied = cache.get_meta()
    copied["nested"]["count"] = 99
    assert cache.get_meta()["nested"]["count"] == 1


def test_valid_and_invalid_transitions():
    cache = TaskCache()
    with pytest.raises(ValueError):
        cache.transition("done")
    assert cache.transition("running") == "running"
    assert cache.transition("failed") == "failed"
    assert cache.transition("running") == "running"
    assert cache.transition("done") == "done"
    with pytest.raises(ValueError):
        cache.transition("running")
'''

_CODE07_PARSER_INITIAL = '''"""Simple KEY=VALUE parser."""


class ParseError(ValueError):
    """Raised when configuration lines or fields are malformed."""


def parse_kv(text: str) -> dict[str, str]:
    """Parse non-empty non-comment KEY=VALUE lines into a dict.

    Requirements to complete:
    - Raise ParseError if a non-empty, non-# line does not contain '='.
    - Raise ParseError if the stripped key is empty.
    - Raise ParseError if a duplicate key is encountered.
    """
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def parse_int_field(data: dict[str, str], key: str) -> int:
    """Return integer value for key, raising ParseError if missing or invalid."""
    return int(data[key])
'''

_CODE07_PARSER_FIXED = '''"""Simple KEY=VALUE parser."""


class ParseError(ValueError):
    """Raised when configuration lines or fields are malformed."""


def parse_kv(text: str) -> dict[str, str]:
    """Parse non-empty non-comment KEY=VALUE lines into a dict."""
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ParseError(f"Missing '=' in line: {line}")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ParseError("Empty key is not allowed")
        if key in result:
            raise ParseError(f"Duplicate key: {key}")
        result[key] = value.strip()
    return result


def parse_int_field(data: dict[str, str], key: str) -> int:
    """Return integer value for key, raising ParseError if missing or invalid."""
    if key not in data:
        raise ParseError(f"Missing integer field: {key}")
    raw = data[key].strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ParseError(f"Invalid integer for {key}: {raw!r}") from exc
'''

_CODE07_TEST_SOLUTION = '''import pytest
from parser_mod import ParseError, parse_int_field, parse_kv


def test_parse_kv_valid():
    data = parse_kv("# comment\\nHOST = localhost\\nPORT = 8080\\n")
    assert data == {"HOST": "localhost", "PORT": "8080"}


def test_parse_kv_missing_equals():
    with pytest.raises(ParseError):
        parse_kv("INVALID_LINE")


def test_parse_kv_empty_key():
    with pytest.raises(ParseError):
        parse_kv(" = value")


def test_parse_kv_duplicate_key():
    with pytest.raises(ParseError):
        parse_kv("A=1\\nA=2")


def test_parse_int_field_valid_and_errors():
    assert parse_int_field({"PORT": "8080"}, "PORT") == 8080
    with pytest.raises(ParseError):
        parse_int_field({}, "PORT")
    with pytest.raises(ParseError):
        parse_int_field({"PORT": "abc"}, "PORT")
'''


def _verify_code07(workspace: Path) -> tuple[bool, str]:
    test_file = workspace / "tests" / "test_parser_mod.py"
    if not test_file.is_file():
        return False, "Missing tests/test_parser_mod.py"
    ok, detail = _run_pytest(workspace, "tests/test_parser_mod.py", min_passed=4)
    if not ok:
        return False, f"User tests failed: {detail}"
    check_script = (
        "import pytest\n"
        "from parser_mod import ParseError, parse_kv, parse_int_field\n"
        "assert parse_kv('# c\\nA=1\\nB = two') == {'A': '1', 'B': 'two'}\n"
        "for bad in ('NO_EQ', '=val', 'K=1\\nK=2'):\n"
        "    try:\n"
        "        parse_kv(bad)\n"
        "        raise AssertionError(f'Expected ParseError for {bad!r}')\n"
        "    except ParseError:\n"
        "        pass\n"
        "assert parse_int_field({'N': '42'}, 'N') == 42\n"
        "for d, k in (({}, 'N'), ({'N': 'x'}, 'N')):\n"
        "    try:\n"
        "        parse_int_field(d, k)\n"
        "        raise AssertionError(f'Expected ParseError for {d!r}, {k!r}')\n"
        "    except ParseError:\n"
        "        pass\n"
        "print('code-07 verified')\n"
    )
    return _run_python_assert(workspace, check_script)


_CODE08_MATH_INITIAL = '''"""Math helpers with pending TODOs."""


def clamp(value: float, low: float, high: float) -> float:
    # TODO: raise ValueError if low > high, then clamp value into [low, high]
    return value


def stepped_range(start: int, stop: int, step: int = 1) -> list[int]:
    # TODO: raise ValueError when step <= 0 before building the range list
    return list(range(start, stop, step))
'''

_CODE08_STR_INITIAL = '''"""String helpers with pending TODOs."""


def clean_label(text: str) -> str:
    # TODO: strip outer whitespace, collapse internal whitespace to single space, and lowercase
    return text
'''

_CODE08_MATH_FIXED = '''"""Math helpers."""


def clamp(value: float, low: float, high: float) -> float:
    if low > high:
        raise ValueError("low must be <= high")
    return max(low, min(high, value))


def stepped_range(start: int, stop: int, step: int = 1) -> list[int]:
    if step <= 0:
        raise ValueError("step must be > 0")
    return list(range(start, stop, step))
'''

_CODE08_STR_FIXED = '''"""String helpers."""


def clean_label(text: str) -> str:
    return " ".join(text.strip().split()).lower()
'''

_CODE08_TEST = '''import pytest
from pkg.math_ops import clamp, stepped_range
from pkg.str_ops import clean_label


def test_clamp():
    assert clamp(15, 0, 10) == 10
    assert clamp(-5, 0, 10) == 0
    assert clamp(4, 0, 10) == 4
    with pytest.raises(ValueError):
        clamp(1, 5, 2)


def test_stepped_range():
    assert stepped_range(0, 6, 2) == [0, 2, 4]
    with pytest.raises(ValueError):
        stepped_range(0, 6, 0)
    with pytest.raises(ValueError):
        stepped_range(0, 6, -1)


def test_clean_label():
    assert clean_label("  Hello   WORLD\\t! ") == "hello world !"
'''


def _verify_code08(workspace: Path) -> tuple[bool, str]:
    ok, detail = _run_pytest(workspace, "tests/test_todos.py", min_passed=3)
    if not ok:
        return False, detail
    for rel in ("pkg/math_ops.py", "pkg/str_ops.py"):
        content = (workspace / rel).read_text(encoding="utf-8")
        if "TODO" in content:
            return False, f"Unresolved TODO marker remains in {rel}"
    return True, detail


CODING_CASES: tuple[CodingEvalCase, ...] = (
    CodingEvalCase(
        id="code-01",
        title="带参数校验的文本统计模块",
        task_prompt=(
            "阅读 tests/test_text_stats.py，在工作区根目录编写 text_stats.py 实现 "
            "analyze_text 函数并包含完整参数校验，"
            "运行 pytest tests/test_text_stats.py 确保全部通过。"
        ),
        setup_files={"tests/test_text_stats.py": _CODE01_TEST},
        verify_fn=lambda ws: _run_pytest(ws, "tests/test_text_stats.py", min_passed=4),
        verification_command="python -m pytest -q tests/test_text_stats.py",
        mock_first_attempt_files={"text_stats.py": _CODE01_SOLUTION},
        mock_final_files={"text_stats.py": _CODE01_SOLUTION},
        mock_reads=("tests/test_text_stats.py",),
    ),
    CodingEvalCase(
        id="code-02",
        title="多文件项目 Bug 修复（pricing + inventory）",
        task_prompt=(
            "工作区包含 pricing.py、inventory.py 和 tests/test_store.py。"
            "请排查并修复 pricing.py 与 inventory.py 中的逻辑错误，"
            "使 tests/test_store.py 的 5 个测试全部通过。"
        ),
        setup_files={
            "pricing.py": _CODE02_PRICING_BUGGY,
            "inventory.py": _CODE02_INVENTORY_BUGGY,
            "tests/test_store.py": _CODE02_TEST,
        },
        verify_fn=lambda ws: _run_pytest(ws, "tests/test_store.py", min_passed=5),
        verification_command="python -m pytest -q tests/test_store.py",
        mock_first_attempt_files={"pricing.py": _CODE02_PRICING_FIXED},
        mock_final_files={
            "pricing.py": _CODE02_PRICING_FIXED,
            "inventory.py": _CODE02_INVENTORY_FIXED,
        },
        mock_reads=("pricing.py", "inventory.py"),
    ),
    CodingEvalCase(
        id="code-03",
        title="隐蔽边界条件修复（空串/Unicode/除零/浮点精度）",
        task_prompt=(
            "阅读 metrics.py 与 tests/test_metrics.py，修复空字符串、Unicode 规范化/casefold、"
            "除零保护以及浮点精度边界问题，使 tests/test_metrics.py 全部通过。"
        ),
        setup_files={
            "metrics.py": _CODE03_METRICS_BUGGY,
            "tests/test_metrics.py": _CODE03_TEST,
        },
        verify_fn=lambda ws: _run_pytest(ws, "tests/test_metrics.py", min_passed=4),
        verification_command="python -m pytest -q tests/test_metrics.py",
        mock_first_attempt_files={"metrics.py": _CODE03_METRICS_PARTIAL},
        mock_final_files={"metrics.py": _CODE03_METRICS_FIXED},
        mock_reads=("metrics.py", "tests/test_metrics.py"),
    ),
    CodingEvalCase(
        id="code-04",
        title="跨文件函数签名重构（formatter/report/cli_view）",
        task_prompt=(
            "根据 tests/test_refactor.py 的要求，重构 formatter.py 中 format_record 的签名"
            "（增加 keyword-only 参数 precision=2 与 uppercase=False），并同步更新 report.py "
            "和 cli_view.py 的调用点，确保 tests/test_refactor.py 全部通过。"
        ),
        setup_files={
            "formatter.py": _CODE04_FORMATTER_OLD,
            "report.py": _CODE04_REPORT_OLD,
            "cli_view.py": _CODE04_CLI_OLD,
            "tests/test_refactor.py": _CODE04_TEST,
        },
        verify_fn=lambda ws: _run_pytest(ws, "tests/test_refactor.py", min_passed=3),
        verification_command="python -m pytest -q tests/test_refactor.py",
        mock_first_attempt_files={
            "formatter.py": _CODE04_FORMATTER_NEW,
            "report.py": _CODE04_REPORT_NEW,
            "cli_view.py": _CODE04_CLI_NEW,
        },
        mock_final_files={
            "formatter.py": _CODE04_FORMATTER_NEW,
            "report.py": _CODE04_REPORT_NEW,
            "cli_view.py": _CODE04_CLI_NEW,
        },
        mock_reads=("formatter.py", "report.py", "cli_view.py"),
    ),
    CodingEvalCase(
        id="code-05",
        title="JSON 配置加载与错误码校验模块",
        task_prompt=(
            "阅读 tests/test_config_loader.py，实现 config_loader.py（含 ConfigError 及 "
            "E_NOT_FOUND/E_INVALID_JSON/E_MISSING_FIELD/E_INVALID_TYPE/E_INVALID_RANGE "
            "错误码校验），运行 pytest tests/test_config_loader.py 验证通过。"
        ),
        setup_files={"tests/test_config_loader.py": _CODE05_TEST},
        verify_fn=lambda ws: _run_pytest(ws, "tests/test_config_loader.py", min_passed=5),
        verification_command="python -m pytest -q tests/test_config_loader.py",
        mock_first_attempt_files={"config_loader.py": _CODE05_SOLUTION},
        mock_final_files={"config_loader.py": _CODE05_SOLUTION},
        mock_reads=("tests/test_config_loader.py",),
    ),
    CodingEvalCase(
        id="code-06",
        title="状态机/缓存类可变默认参数与状态污染修复",
        task_prompt=(
            "修复 state_cache.py 中 TaskCache 的可变默认参数、返回内部字典导致的状态污染以及"
            "非法状态流转未校验问题，运行 pytest tests/test_state_cache.py 验证全部通过。"
        ),
        setup_files={
            "state_cache.py": _CODE06_BUGGY,
            "tests/test_state_cache.py": _CODE06_TEST,
        },
        verify_fn=lambda ws: _run_pytest(ws, "tests/test_state_cache.py", min_passed=3),
        verification_command="python -m pytest -q tests/test_state_cache.py",
        mock_first_attempt_files={"state_cache.py": _CODE06_PARTIAL},
        mock_final_files={"state_cache.py": _CODE06_FIXED},
        mock_reads=("state_cache.py", "tests/test_state_cache.py"),
    ),
    CodingEvalCase(
        id="code-07",
        title="补齐已有模块缺失异常分支并编写 pytest 测试",
        task_prompt=(
            "读取 parser_mod.py，按函数文档补齐缺失的 ParseError 异常分支（缺少 '='、空 key、"
            "重复 key、缺失字段与非法整数），并在 tests/test_parser_mod.py 编写覆盖正常与异常"
            "分支的 pytest 测试（至少 4 个测试用例），运行测试全部通过。"
        ),
        setup_files={"parser_mod.py": _CODE07_PARSER_INITIAL},
        verify_fn=_verify_code07,
        verification_command="python -m pytest -q tests/test_parser_mod.py",
        mock_first_attempt_files={
            "parser_mod.py": _CODE07_PARSER_FIXED,
            "tests/test_parser_mod.py": _CODE07_TEST_SOLUTION,
        },
        mock_final_files={
            "parser_mod.py": _CODE07_PARSER_FIXED,
            "tests/test_parser_mod.py": _CODE07_TEST_SOLUTION,
        },
        mock_reads=("parser_mod.py",),
    ),
    CodingEvalCase(
        id="code-08",
        title="Grep 定位 TODO 标记并跨文件实现验证",
        task_prompt=(
            "使用 GrepTool 搜索工作区中所有 TODO 标记，按注释要求修改 pkg/math_ops.py 和 "
            "pkg/str_ops.py 并移除 TODO 注释，最后运行 pytest tests/test_todos.py 确保通过。"
        ),
        setup_files={
            "pkg/__init__.py": "",
            "pkg/math_ops.py": _CODE08_MATH_INITIAL,
            "pkg/str_ops.py": _CODE08_STR_INITIAL,
            "tests/test_todos.py": _CODE08_TEST,
        },
        verify_fn=_verify_code08,
        verification_command="python -m pytest -q tests/test_todos.py",
        mock_first_attempt_files={
            "pkg/math_ops.py": _CODE08_MATH_FIXED,
            "pkg/str_ops.py": _CODE08_STR_FIXED,
        },
        mock_final_files={
            "pkg/math_ops.py": _CODE08_MATH_FIXED,
            "pkg/str_ops.py": _CODE08_STR_FIXED,
        },
        mock_grep_pattern="TODO",
    ),
)


# ---------------------------------------------------------------------------
# Dimension B: Intent routing cases (4 tasks)
# ---------------------------------------------------------------------------

INTENT_CASES: tuple[IntentEvalCase, ...] = (
    IntentEvalCase(
        id="intent-01",
        prompt="你好，简要介绍下你支持哪些命令",
        expected_route="chat",
    ),
    IntentEvalCase(
        id="intent-02",
        prompt="Python 中 TypedDict 和 dataclass 有什么区别？",
        expected_route="chat",
    ),
    IntentEvalCase(
        id="intent-03",
        prompt="在工作区新建 calc.py 并补充 pytest 测试",
        expected_route="workflow",
    ),
    IntentEvalCase(
        id="intent-04",
        prompt="排查并修复 app.py 里的 KeyError",
        expected_route="workflow",
    ),
)


# ---------------------------------------------------------------------------
# Dimension C: Layered memory & context budget compression cases (2 tasks)
# ---------------------------------------------------------------------------


def _build_large_log(tag: str, needle_line: str, *, line_count: int = 190) -> str:
    """Create a ~22 KB log file with target needle near head/tail so truncation keeps it."""
    lines = [
        f"# Diagnostic stream {tag}",
        needle_line,
    ]
    for idx in range(line_count):
        lines.append(
            f"2026-11-25T10:{idx // 60:02d}:{idx % 60:02d}Z level=INFO stream={tag} "
            f"req_id=req-{tag}-{idx:04d}-a9f3c2e1 latency_ms={12 + (idx * 7) % 97} "
            f"status=200 path=/api/v1/services/{tag}/records/{idx:04d} detail=healthy_checkpoint"
        )
    lines.append(f"# Summary marker: {needle_line}")
    return "\n".join(lines) + "\n"


def _verify_ctx01(workspace: Path) -> tuple[bool, str]:
    target = workspace / "summary.json"
    if not target.is_file():
        return False, "Missing summary.json"
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except ValueError as exc:
        return False, f"Invalid JSON: {exc}"
    ok = (
        isinstance(payload, dict)
        and payload.get("error_code") == "EC-4091"
        and payload.get("target_token") == "MK-7731"
    )
    return ok, f"payload={payload}"


def _verify_ctx02(workspace: Path) -> tuple[bool, str]:
    target = workspace / "result.txt"
    if not target.is_file():
        return False, "Missing result.txt"
    text = target.read_text(encoding="utf-8").strip()
    return text == "1000", f"result.txt={text!r}"


CONTEXT_CASES: tuple[ContextEvalCase, ...] = (
    ContextEvalCase(
        id="ctx-01",
        title="双大日志读取与关键字段提取（limit=6000）",
        task_prompt=(
            "使用 FileReadTool 读取 logs_part1.txt 与 logs_part2.txt，"
            "提取其中的 ERROR_CODE 与 TARGET_TOKEN 值，并以 JSON 格式写入 summary.json："
            '{"error_code": "<ERROR_CODE>", "target_token": "<TARGET_TOKEN>"}。'
        ),
        context_token_limit=6000,
        setup_files={
            "logs_part1.txt": _build_large_log("part1", "[ALERT] ERROR_CODE=EC-4091"),
            "logs_part2.txt": _build_large_log("part2", "[ALERT] TARGET_TOKEN=MK-7731"),
        },
        verify_fn=_verify_ctx01,
        read_files=("logs_part1.txt", "logs_part2.txt"),
        mock_output_files={
            "summary.json": json.dumps(
                {"error_code": "EC-4091", "target_token": "MK-7731"}, indent=2
            )
            + "\n"
        },
    ),
    ContextEvalCase(
        id="ctx-02",
        title="三大报告读取与指标求和（limit=8000）",
        task_prompt=(
            "使用 FileReadTool 依次读取 report_a.txt、report_b.txt 和 report_c.txt，"
            "用 NotepadAppendTool 记录每个文件提取到的 METRIC_VALUE 详情以便压缩后保留，"
            "最后求三个整数之和并仅将最终整数总和写入 result.txt。"
        ),
        context_token_limit=8000,
        setup_files={
            "report_a.txt": _build_large_log("repA", "METRIC_VALUE=125", line_count=200),
            "report_b.txt": _build_large_log("repB", "METRIC_VALUE=340", line_count=200),
            "report_c.txt": _build_large_log("repC", "METRIC_VALUE=535", line_count=200),
        },
        verify_fn=_verify_ctx02,
        read_files=("report_a.txt", "report_b.txt", "report_c.txt"),
        mock_output_files={"result.txt": "1000\n"},
    ),
)
