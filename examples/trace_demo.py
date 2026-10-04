"""Offline demonstration: simulated model responses, real file tools, no API requests."""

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
                    content="我将创建 hello.txt。",
                    tool_calls=[
                        {
                            "name": "FileWriteTool",
                            "args": {"file_path": "hello.txt", "content": "你好，Agent！"},
                            "id": "demo-write-1",
                            "type": "tool_call",
                        }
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
                        }
                    ],
                ),
                AIMessage(content="已创建并读取 hello.txt，内容是：你好，Agent！"),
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
        with patch("mokioclaw.cli.app.create_model", return_value=DemoModel()):
            print(run_task("创建 hello.txt 并读取确认", state))


if __name__ == "__main__":
    main()
