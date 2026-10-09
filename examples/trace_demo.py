"""Offline demonstration: simulated model responses, real file tools, no API requests."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from mokioclaw.cli.app import run_task
from mokioclaw.core import RuntimeState


class DemoModel:
    model_name = "offline-demo (模拟模型，不调用 API)"

    def __init__(self):
        self.responses = iter(
            [
                AIMessage(
                    content="先发布计划，再委托代码专家。",
                    tool_calls=[
                        {
                            "name": "TodoWriteTool",
                            "id": "demo-plan",
                            "type": "tool_call",
                            "args": {
                                "plan_summary": "创建并验证 greeting 文件",
                                "todos": [
                                    {
                                        "id": "greeting",
                                        "content": "写入并检查 hello.txt",
                                        "status": "pending",
                                        "note": "",
                                    }
                                ],
                                "acceptance_criteria": ["hello.txt 的内容为你好，Agent！"],
                                "verification_commands": [],
                            },
                        },
                        {
                            "name": "CallCodeAgentTool",
                            "id": "demo-code",
                            "type": "tool_call",
                            "args": {"instruction": "写入 hello.txt 并读取确认内容"},
                        },
                    ],
                ),
                AIMessage(
                    content="我将创建 hello.txt。",
                    tool_calls=[
                        {
                            "name": "TodoUpdateTool",
                            "id": "demo-start",
                            "type": "tool_call",
                            "args": {"id": "greeting", "status": "in_progress"},
                        },
                        {
                            "name": "FileWriteTool",
                            "args": {"file_path": "hello.txt", "content": "你好，Agent！"},
                            "id": "demo-write-1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(
                    content="文件已写入，接下来读取它确认内容。",
                    tool_calls=[
                        {
                            "name": "FileReadTool",
                            "args": {"file_path": "hello.txt"},
                            "id": "demo-read-2",
                            "type": "tool_call",
                        },
                        {
                            "name": "TodoUpdateTool",
                            "id": "demo-finish",
                            "type": "tool_call",
                            "args": {
                                "id": "greeting",
                                "status": "completed",
                                "note": "读取确认完成",
                            },
                        },
                    ],
                ),
                AIMessage(content="已创建并读取 hello.txt，内容是：你好，Agent！"),
                AIMessage(content="监督摘要：已委托代码专家完成 greeting，交给独立验证。"),
                AIMessage(
                    content="独立验证文件内容。",
                    tool_calls=[
                        {
                            "name": "FileReadTool",
                            "args": {"file_path": "hello.txt"},
                            "id": "verify-read-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content=json.dumps(
                        {
                            "passed": True,
                            "reason": "独立读取确认内容符合要求",
                            "checks": [
                                {
                                    "name": "Greeting 内容",
                                    "passed": True,
                                    "detail": "文件内容为你好，Agent！",
                                }
                            ],
                            "recommended_next_instruction": "",
                        },
                        ensure_ascii=False,
                    )
                ),
            ]
        )

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if isinstance(messages[-1], ToolMessage) and messages[-1].status == "error":
            raise RuntimeError(f"离线演示工具执行失败：{messages[-1].content}")
        return next(self.responses)


def main():
    # Use temporary files so the demo never overwrites the user's workspace.
    with TemporaryDirectory(prefix="mokioclaw-demo-") as directory:
        state = RuntimeState(workspace=Path(directory))
        model = DemoModel()
        with (
            patch("mokioclaw.graph.nodes.create_model", return_value=model),
            patch("mokioclaw.agents.code_agent.create_model", return_value=model),
        ):
            print(run_task("创建 hello.txt 并读取确认", state))


if __name__ == "__main__":
    main()
