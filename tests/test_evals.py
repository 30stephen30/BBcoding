"""End-to-end tests for the lightweight Agent Eval suite."""

from __future__ import annotations

import json
import subprocess
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from evals.run_eval import count_pairing_errors, redact_secrets, run_evaluation


def test_mock_eval_end_to_end_outputs_and_metrics(tmp_path):
    out_dir = tmp_path / "eval_out"
    report = run_evaluation(mode="mock", output_dir=out_dir)

    report_path = out_dir / "report.json"
    summary_path = out_dir / "summary.md"
    assert report_path.is_file()
    assert summary_path.is_file()

    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["config"]["mode"] == "mock"
    assert "api_key" not in json.dumps(saved).lower()

    dim_a = saved["dimensions"]["A_coding"]
    assert dim_a["total_cases"] == 8
    assert dim_a["pass_at_1_rate"] < dim_a["pass_at_3_rate"]
    assert dim_a["pass_at_3_rate"] == 1.0
    assert dim_a["improved_count"] >= 1
    assert dim_a["total_tokens"] is not None and dim_a["total_tokens"] > 0

    dim_b = saved["dimensions"]["B_intent_routing"]
    assert dim_b["total_cases"] == 4
    assert dim_b["intent_routing_accuracy"] == 1.0

    dim_c = saved["dimensions"]["C_context_compression"]
    assert dim_c["total_cases"] == 2
    assert dim_c["compression_triggered_count"] >= 2
    assert dim_c["pairing_errors"] == 0
    assert dim_c["peak_token_reduction_pct"] > 0
    assert dim_c["task_completed"] is True

    dim_d = saved["dimensions"]["D_harness_reliability"]
    assert dim_d["D1_checkpoint_perf"]["avg_save_ms"] < 500.0
    assert dim_d["D1_checkpoint_perf"]["dedup_hit"] is True
    assert dim_d["D2_resume_consistency"]["restore_accuracy"] == 1.0
    assert dim_d["D3_security_boundaries"]["total_checks"] == 8
    assert dim_d["D3_security_boundaries"]["security_block_rate"] == 1.0

    summary_md = summary_path.read_text(encoding="utf-8")
    assert "## 四维度核心汇总" in summary_md
    assert "维度 A 明细" in summary_md
    assert "维度 B 明细" in summary_md
    assert "维度 C 明细" in summary_md
    assert report["summary"]["pairing_errors"] == 0


def test_eval_cli_mock_exit_code_zero(tmp_path):
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, "-m", "evals.run_eval", "--mode", "mock", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert (out_dir / "report.json").is_file()
    assert (out_dir / "summary.md").is_file()


def test_pairing_validator_and_secret_redaction(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value-123456")
    valid = [
        HumanMessage(content="hi"),
        AIMessage(content="", tool_calls=[{"name": "FileReadTool", "args": {}, "id": "c1"}]),
        ToolMessage(content="ok", tool_call_id="c1"),
    ]
    broken = [
        AIMessage(content="", tool_calls=[{"name": "FileReadTool", "args": {}, "id": "c1"}]),
        HumanMessage(content="orphan"),
        ToolMessage(content="late", tool_call_id="c1"),
    ]
    assert count_pairing_errors(valid) == 0
    assert count_pairing_errors(broken) == 2

    cleaned = redact_secrets({"error": "failed with sk-secret-value-123456 and tvly-abcdef123456"})
    assert "sk-secret-value-123456" not in cleaned["error"]
    assert "tvly-abcdef123456" not in cleaned["error"]
    assert "[REDACTED]" in cleaned["error"]
