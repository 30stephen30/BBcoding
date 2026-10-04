# MokioClaw

使用 Typer 与 LangChain 的 Python CLI 编程助手，采用 `src` 项目布局。
需要 Python 3.11+。默认使用 DeepSeek，无需 OpenAI API Key；也可切换回 OpenAI。

## 安装与运行

在项目目录执行（Windows PowerShell）：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# 在 .env 中填写 DEEPSEEK_API_KEY
.\.venv\Scripts\mokioclaw "创建一个 hello.py，输出 Hello, MokioClaw" --workspace .\workspace
```

虚拟环境激活后可以直接执行：

```sh
mokioclaw "搜索所有 Python 文件中的 TODO" --workspace ./workspace
python -m mokioclaw "读取 hello.py 并解释内容"
mokioclaw --help
```

未指定 `--workspace` 时，自动创建当前目录下的 `workspace/`；指定的目录不存在时也会创建。
`.env` 从命令启动目录向父目录查找，不从任务 workspace 加载。系统环境变量优先于 `.env`。
CLI 默认最多运行 20 次模型调用，可用 `--max-steps` 调整；工具结果回传模型直到生成最终答复。
错误退出码为 1，参数错误退出码为 2。

## 学习 Agent：查看每一轮执行过程

默认开启学习日志，无需添加参数。日志按顺序展示
`Decision -> Action -> Observation -> Context -> Continue / Final`：
模型轮号、消息类型、行动说明、工具名、`tool_call_id`、输入参数、返回结果、状态和耗时。
工具输入/输出中的中文会直接显示，Bash 返回值会展开为 JSON。

```powershell
mokioclaw "创建 hello.txt，写入你好，然后读取确认内容"
mokioclaw "读取 hello.py" --trace-limit 0  # 显示完整输入输出
mokioclaw "读取 hello.py" --no-trace      # 只输出最终答复
```

每个日志事件默认最多显示 4000 字符，截断不会影响回传模型的完整结果。
学习日志写入 stderr，最终答复写入 stdout。Decision 展示可观测决策，
不打印模型内部推理字段。完整流程、图示和日志解读见 [Agent 循环学习说明](docs/agent-loop.md)。

无需 API Key 的离线演示：

```powershell
.\.venv\Scripts\python examples\trace_demo.py
```

演示使用模拟模型与真实文件工具，在临时目录中完成三轮“写入、读取、最终答复”。

## DeepSeek 配置

在 [DeepSeek 控制台](https://platform.deepseek.com/api_keys) 创建 API Key，
填写到项目根目录的 `.env` 中。不要将真实 Key 提交到 Git 或写入任务 workspace。
`.env` 已加入 `.gitignore`。

```dotenv
MOKIOCLAW_PROVIDER=deepseek
DEEPSEEK_API_KEY=填写你的DeepSeek_API_Key
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_THINKING=disabled
```

项目通过 `langchain-deepseek` 的 `ChatDeepSeek` 调用 DeepSeek API，
`OPENAI_API_KEY` 在此模式下不需要配置。
默认使用 `deepseek-flash`，通过 `DEEPSEEK_MODEL` 可以指定账号可用的其他工具调用模型。
默认关闭思考模式；需要时设置 `DEEPSEEK_THINKING=enabled`。
DeepSeek 思考模式的工具调用要求完整回传 `reasoning_content`。
项目在 `ChatDeepSeek` 上补齐请求序列化，保留这些字段，
参见 [DeepSeek 官方文档](https://api-docs.deepseek.com/guides/thinking_mode/)。

切换 OpenAI 时设置 `MOKIOCLAW_PROVIDER=openai`，并配置 `OPENAI_API_KEY`，
可选配置 `OPENAI_MODEL`（默认 `gpt-4o-mini`）和 `OPENAI_BASE_URL`。
两套配置独立，不混用 API Key 或服务地址。

## 工具接口

每个工具类通过 `Tool(state).run(...)` 调用。`build_tools(state)` 返回五个 `StructuredTool`，
工具名分别为 `FileReadTool`、`FileWriteTool`、`FileEditTool`、`GrepTool`、`BashTool`。
工具参数 schema 不包含 `state`，可以直接传给 `model.bind_tools()`。

| 工具 | 行为 |
| --- | --- |
| `FileReadTool(file_path, offset=0, limit=2000)` | UTF-8 读取；offset 为从 0 开始的行偏移，limit 为最大行数 |
| `FileWriteTool(file_path, content)` | UTF-8 创建/覆盖文件，自动创建父目录 |
| `FileEditTool(file_path, old_text, new_text)` | 字面文本替换，须恰好匹配一次；空文本、无匹配、多匹配（含重叠）均报错 |
| `GrepTool(pattern, path=".", glob="*", head_limit=100, ignore_case=False)` | 递归逐行正则搜索，返回 `相对路径:行号:文本`，达到上限时标明截断 |
| `BashTool(command, timeout_seconds=30)` | 在 workspace 启动 shell，返回 shell、stdout、stderr、exit_code、timed_out |

文件读写保留原有换行格式。Grep 的 `*.py` 匹配所有目录中的 Python 文件，
`**/*.py` 包含根目录文件；跳过非 UTF-8、二进制、不可读文件和不安全链接。

```python
from pathlib import Path
from mokioclaw.core import RuntimeState
from mokioclaw.providers import create_model
from mokioclaw.tools.registry import build_tools

state = RuntimeState(workspace=Path("workspace"))
tools = build_tools(state)
model = create_model().bind_tools(tools)
```

`bind_tools()` 负责提供工具定义，实际执行工具和回传结果由 CLI 循环完成，
采用 LangChain 统一消息接口；模型接入使用
[ChatDeepSeek](https://docs.langchain.com/oss/python/integrations/chat/deepseek) 或
[ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)。

## 路径与命令边界

文件工具和 Grep 使用解析后的绝对路径检查 workspace 边界，拦截目录穿越、
指向外部的符号链接/Windows junction、硬链接文件和 Windows ADS。
此检查适用于正常单进程使用，不提供对抗并发恶意文件系统修改的操作系统级隔离。

Bash 按轻量执行方式实现：**只设置 `cwd=workspace`，不提供操作系统沙箱**。
任意命令仍能通过绝对路径、`cd ..` 或程序代码访问外部文件，并继承宿主环境变量。
请只执行可信任务；需要严格隔离时应将整个项目放入隔离容器或专用环境。
超时时会终止普通进程树，返回超时标志和已捕获的输出；主动脱离进程组的进程不在保证范围内。

优先使用 Bash（Windows 优先 Git Bash）。Windows 未安装 Bash 时自动回退到 PowerShell，
此时命令使用 PowerShell 语法，工具输出的 `shell` 字段会标明实际 shell。
Linux/macOS 缺少 Bash 时会明确报错。

## 开发验证

```powershell
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m ruff check .
```

测试使用临时 workspace、模拟模型和 HTTP 响应，不调用真实 DeepSeek/OpenAI API。
