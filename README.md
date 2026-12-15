# MokioClaw

使用 Typer、Textual、LangChain 与 LangGraph 的工作区级 Python Coding Agent，采用 `src` 项目布局。
需要 Python 3.11+。默认使用 DeepSeek，也可切换为智谱 GLM 或 OpenAI 兼容接口（含本地代理），支持 **MCP (Model Context Protocol)** 工具扩展与 **Local / Docker** 可插拔命令沙箱。

## 系统架构

```mermaid
flowchart TB
    Entry["入口层：CLI (mokioclaw) / TUI (mokioclaw-tui) / Python API"]
    Router["意图路由图 (build_entry_workflow)\nintent_router -> chat_responder | 主工作流"]
    Plan["Planner (TodoWriteTool / CallSearchAgentTool / CallCodeAgentTool)"]
    Code["codeAgent\nFile/Grep/Glob/Bash + Todo/Notepad + MCP Tools"]
    Search["searchAgent\nWebSearchTool (Tavily)"]
    Monitor["context_monitor -> context_compressor\n三层记忆外置 + 预算裁剪与结构化压缩"]
    Verify["Verifier (只读工具 + 实跑验证命令退出码)"]
    Final["Final (PASSED / FAILED 总结)"]
    Harness["Harness 护栏层\n独立 Git Checkpoint · 分级风险审批 · Local/Docker 沙箱 · Trace & Token/缓存统计"]

    Entry --> Router --> Plan
    Plan --> Code & Search
    Code & Search --> Monitor --> Verify
    Verify -- "未通过且未达上限" --> Plan
    Verify -- "通过或达上限" --> Final
    Code -.-> Harness
    Verify -.-> Harness
```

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
CLI 执行 `Planner → Verifier → Final` 工作流。Planner 发布计划后通过工具委托
`searchAgent` 研究、`codeAgent` 实现；搜索需要配置 `TAVILY_API_KEY`。
验证失败时返回 Planner 修订，默认最多验证 3 次，可用 `--max-attempts` 调整。
Planner、codeAgent 和验证器每次最多调用模型 10 轮，可用 `--max-steps` 调整；
searchAgent 默认最多 4 轮。最终答复明确标记 `PASSED` 或 `FAILED`。
错误退出码为 1，参数错误退出码为 2。

用 `--approval-mode inline|auto|deny` 设置风险命令的审批模式，默认 `inline`。
inline 在执行前显示命令和风险原因，等待终端确认，回车或无可用输入时拒绝。
auto 自动放行，deny 直接拒绝；这两种模式不显示审批提示。

```powershell
mokioclaw "更新项目依赖" --approval-mode inline
mokioclaw "检查项目" --approval-mode deny --checkpoint-mode strict --trace-mode on
```

## 断点保存与恢复

CLI 默认使用 `light` 模式，在启动、节点完成和失败时保存检查点。
需要本机可用的 Git；快照使用独立仓库，不修改项目的 Git HEAD 或暂存区。

```powershell
mokioclaw "创建带测试的模块" --workspace ./workspace --checkpoint-mode light
mokioclaw "创建带测试的模块" --workspace ./workspace --checkpoint-mode strict
mokioclaw --resume ./workspace
mokioclaw "临时任务" --checkpoint-mode off
```

检查点保存在 workspace 的 `.mokioclaw/checkpoints/`：

| 模式 | 保存内容 |
| --- | --- |
| `light` | `checkpoint.json` 状态摘要、`RECOVERY.md` 恢复指南、独立 Git 快照 |
| `strict` | light 的内容，加上 `state.json` 完整状态和逐事件追加的 `events.jsonl` |
| `off` | 不保存检查点 |

恢复会还原快照文件，并移除快照之后新增的普通文件，保留项目 Git 元数据和检查点。
快照包含被 `.gitignore` 忽略的普通文件，跳过符号链接和目录链接。
工作流从已保存的上下文重新规划；不会恢复正在运行的进程。
`strict` 保留完整消息记录，`light` 使用状态摘要重建恢复上下文。
恢复保留尝试次数；如果尝试预算已用完，会提供至少一次新的验证机会。
通过 Python API 使用时，`RuntimeState` 默认关闭检查点，可传入
`checkpoint_mode="light"` 或 `"strict"` 启用。

## 学习 Agent：查看每一轮执行过程

默认把过程日志保存到启动目录的 `logs/mokioclaw-时间戳-随机标识.log`，
每次运行使用独立的 UTF-8 文件。终端只显示最终答复和日志路径。文件中的节点输出标记为
`📋 Planner`、`🔎 Search Agent`、`🔧 Code Agent`、`✅/❌ Verifier`、`📝 Final`，
并记录 Planner 的 `handoff` 委托指令。
节点内部的 `Decision → Action → Observation → Context` 日志展示尝试次数、
模型轮号、消息类型、行动说明、工具名、`tool_call_id`、输入参数、返回结果和状态。
工具输入/输出中的中文会直接显示，Bash 返回值会展开为 JSON。

```powershell
mokioclaw "创建 hello.txt，写入你好，然后读取确认内容"
mokioclaw "读取 hello.py" --log-file ./logs/task.log  # 指定日志文件，追加记录
mokioclaw "读取 hello.py" --no-trace                 # 关闭日志记录
mokioclaw "创建带测试的模块" --max-attempts 5 --max-steps 10
```

日志默认完整保存。可用 `--trace-limit` 限制每条日志事件的字符数，0 表示不截断；
这不会影响回传模型的完整结果。最终答复写入 stdout，日志文件路径提示写入 stderr。
Decision 展示可观测决策，
不打印模型内部推理字段。完整流程、图示和日志解读见 [Agent 循环学习说明](docs/agent-loop.md)。

无需 API Key 的离线演示：

```powershell
.\.venv\Scripts\python examples\trace_demo.py
```

演示使用模拟模型与真实文件工具，在临时目录中完成规划、写入、读取、独立验证和总结。

### 执行追踪文件

CLI 默认同时在 workspace 的 `.mokioclaw/traces/<trace_id>/` 保存结构化追踪：
`events.jsonl` 逐行记录事件，`trace.json` 汇总执行状态、时间、节点访问次数、工具调用与失败次数、
审批、检查点和委托次数，`timeline.md` 提供人类可读的时间线。
摘要保留前 20 条和后 80 条事件，超过部分标明省略数量；完整记录保存在 `events.jsonl`。
追踪目录不会进入工作区检查点，也不会在恢复时被删除。

```powershell
mokioclaw "创建模块" --trace-mode on
mokioclaw "创建模块" --trace-mode off  # 只关闭结构化追踪
mokioclaw "创建模块" --no-trace       # 同时关闭过程日志与结构化追踪
```

可用 `--trace-id` 指定唯一 ID；已有 ID 不会被覆盖。默认自动生成新 ID。
Python API 可用 `RuntimeState(..., trace_mode="on", trace_id="my-run")` 启用追踪。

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
各服务商配置独立，不混用 API Key 或服务地址。

## 智谱 GLM-4.7-Flash 配置

在 `.env` 中设置：

```dotenv
MOKIOCLAW_PROVIDER=zhipu
ZHIPU_API_KEY=你的智谱_API_Key
ZHIPU_MODEL=glm-4.7-flash
ZHIPU_BASE_URL=https://open.bigmodel.cn/api/paas/v4/
ZHIPU_THINKING=disabled
```

模型名称与接口地址来自[智谱官方文档](https://docs.bigmodel.cn/cn/guide/models/free/glm-4.7-flash)。
通过现有 OpenAI 兼容接口接入，无需安装额外 SDK。Planner、searchAgent、
codeAgent 和 verifier 会统一使用选中的 provider，Tavily 搜索仍使用独立的
`TAVILY_API_KEY`。默认关闭思考模式，需要时设置 `ZHIPU_THINKING=enabled`；
非流式工具调用会保留并回传 `reasoning_content`，日志不显示内部推理字段。
系统环境变量优先于 `.env`；在已有 PowerShell 中切换时，若之前设置过
`$env:MOKIOCLAW_PROVIDER`，也需要将它更新为 `zhipu`。

## 工具接口

每个工具类通过 `Tool(state).run(...)` 调用。`build_tools(state)` 返回五个 `StructuredTool`，
工具名分别为 `FileReadTool`、`FileWriteTool`、`FileEditTool`、`GrepTool`、`BashTool`。
工具参数 schema 不包含 `state`，可以直接传给 `model.bind_tools()`。

| 工具 | 行为 |
| --- | --- |
| `FileReadTool(file_path, offset=0, limit=2000, line_numbers=False)` | UTF-8 读取；offset 为从 0 开始的行偏移，limit 为最大行数；`line_numbers=True` 输出行号前缀 |
| `FileWriteTool(file_path, content)` | UTF-8 创建/覆盖文件，自动创建父目录 |
| `FileEditTool(file_path, old_text, new_text)` | 字面文本替换，须恰好匹配一次；空文本、无匹配、多匹配（含重叠）均报错 |
| `GrepTool(pattern, path=".", glob="*", head_limit=100, ignore_case=False)` | 递归逐行正则搜索，返回 `相对路径:行号:文本`，自动跳过 `.venv`/`node_modules`/`.git` 等大目录 |
| `GlobTool(pattern="**/*", path=".", head_limit=200)` | 只读文件树通配符发现（`codeAgent` 与 `Verifier` 均内置），跳过不安全链接与大依赖目录 |
| `BashTool(command, timeout_seconds=30)` | 通过可插拔执行器（`local` 或 `docker`）运行命令，支持分级风险审批与超时终止进程树 |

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

`bind_tools()` 负责提供工具定义，实际执行工具和回传结果由图节点完成。
`core/agent.py` 统一图事件格式，CLI 消费事件并保存日志，
采用 LangChain 统一消息接口；模型接入使用
[ChatDeepSeek](https://docs.langchain.com/oss/python/integrations/chat/deepseek) 或
[ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)。

Python 流式入口 `core.agent.stream_agent_events` 默认开启 light 检查点和执行追踪：

```python
from mokioclaw.core.agent import stream_agent_events

for event in stream_agent_events("创建 hello.py", workspace="workspace"):
    print(event["type"], event["event"])
```

返回事件包装为 `custom_event` 或 `graph_event`，`event` 保留工作流原始事件。
可传入 `approval_mode="inline"`、`"auto"` 或 `"deny"`；inline 回调
`approval_handler(request)` 应返回 `ApprovalDecision`。这些配置同时作用于代码代理工具和验证命令。
传入 `resume_workspace="workspace"` 可恢复已保存任务；任务字符串为空时沿用原任务。
`KeyboardInterrupt` 会先保存 `interrupted` 检查点和追踪，再向调用方传播。

## 路径、沙箱与安全边界

文件工具、Grep 与 Glob 使用解析后的绝对路径检查 workspace 边界，拦截目录穿越、
指向外部的符号链接/Windows junction、硬链接文件和 Windows ADS。

命令执行通过 `core/sandbox.py` 抽象为可插拔 `CommandExecutor`：
- **Local 模式（默认，`--sandbox-mode local`）**：仅设置 `cwd=workspace`，优先使用 Git Bash（Windows 未安装时自动回退 PowerShell），超时终止进程树。**不提供 OS 级隔离**，请仅执行可信任务。
- **Docker 沙箱模式（`--sandbox-mode docker --sandbox-image python:3.11-slim`）**：在临时容器中以 `--rm --network none --read-only --tmpfs /tmp --cpus 1 --memory 512m --pids-limit 128 --cap-drop ALL --security-opt no-new-privileges` 隔离运行，仅挂载当前 workspace 至 `/workspace`，超时自动 `docker rm -f` 销毁容器。

命令审批分级拦截（`core/approval.py`）：
- **高危（`high`）**：`rm -rf`/`rm -fr`、Windows `del /f /s` / `rd /s` / `Remove-Item -Recurse`、`git reset --hard`、`git clean -f`、`git push --force`、`chmod 777`、`mkfs`/`dd`、`curl/wget ... | bash`、PowerShell `iex`/`Invoke-Expression`；
- **中危（`medium`）**：`pip`/`uv`/`npm`/`pnpm`/`yarn` 依赖安装、`curl`/`wget`/`iwr`/`Invoke-WebRequest` 下载、`uvicorn`/`http.server` 长驻服务。

```powershell
# 使用 Docker 隔离沙箱运行任务
mokioclaw "运行测试并修复失败用例" --sandbox-mode docker --sandbox-image python:3.11-slim
```

## MCP (Model Context Protocol) 工具扩展

安装可选依赖后即可接入任意标准 MCP Server（支持 `stdio` 与 `streamable_http` 传输）：

```powershell
.\.venv\Scripts\python -m pip install -e ".[dev,mcp]"
```

在 `<workspace>/.mokioclaw/mcp.json`（或通过 `--mcp-config <path>` / `MOKIOCLAW_MCP_CONFIG`）配置服务器：

```json
{
  "mcpServers": {
    "local_docs": {
      "transport": "stdio",
      "command": "python",
      "args": ["my_mcp_server.py"],
      "env": { "API_TOKEN": "${MY_API_TOKEN}" },
      "read_only": true,
      "timeout_seconds": 30
    },
    "remote_ops": {
      "transport": "streamable_http",
      "url": "https://mcp.example.com/v1",
      "headers": { "Authorization": "Bearer ${REMOTE_MCP_TOKEN}" },
      "read_only": false
    }
  }
}
```

- 外部工具自动命名空间化为 `mcp__<server>__<tool>`，由 `MCPToolManager` 复用后台异步连接并在结束时可靠清理；
- `${VAR}` 占位符仅在运行时内存中展开，绝不落盘或写入日志；
- **保守审批默认策略**：除显式标注 `"read_only": true` 外，外部 MCP 工具调用统一受 `approval_mode`（`inline` / `auto` / `deny`）与 TUI 审批弹窗管控，调用与拦截事件自动记入 `TraceRecorder`（`trace.json` 同步汇总按节点 Token 用量与缓存命中率）。

## 交互式 TUI、意图路由与多轮 Session

除了单次命令行任务外，项目提供基于 Textual 的多轮交互界面 `mokioclaw-tui`：

```powershell
# 默认使用当前目录下的 ./workspace 作为会话工作区
.\.venv\Scripts\mokioclaw-tui
# 或显式指定工作区目录
.\.venv\Scripts\mokioclaw-tui --workspace .\workspace
# 也可通过模块方式启动
.\.venv\Scripts\python -m mokioclaw.cli.tui --workspace .\workspace
```

- **意图路由（Entry Workflow）**：每次用户输入先经过 `intent_router` 节点判断意图：
  - 普通问候、概念问答或无需读写工作区的对话进入 `chat_responder` 轻量回复分支，不触发工具调用；
  - 涉及文件读写、命令执行、排障或工程交付的请求（以及置信度 `< 0.55` 的不确定输入）自动进入 `Planner → Verifier → Final` 主工作流。
- **多轮持久化 Session**：会话记录保存在 `<workspace>/.mokioclaw/session/`（含结构化 `session.json` 与可读摘要 `SESSION_SUMMARY.md`），每轮自动注入工作区文件概览与近期轮次摘要，重启 TUI 后仍可衔接上下文。
- **审批弹窗与实时事件流**：TUI 顶部展示 Plan/Todo 进度，中间滚动展示工具调用、Handoff 与检查点事件；命中风险命令时弹出模态审批窗口（`y` 批准 / `n` 拒绝）。

## 评测基准与实测结果

仓库内置轻量化 Agent Eval 评测套件（`evals/`），覆盖 4 大维度：
- **维度 A（编码与迭代纠错闭环，8 题）**：在隔离临时工作区对比 `max_attempts=1`（`Pass@1`）与 `max_attempts=3`（`Pass@3`），以确定性自动化单测/断言客观判分；
- **维度 B（意图路由准确性，4 题）**：验证 `build_entry_workflow()` 对纯对话与工程任务的分类准确率；
- **维度 C（分层记忆与预算压缩压测，2 题）**：收紧 `context_token_limit`（`6000` / `8000`），实时审计每次发往模型的消息流，校验 `tool_calls`/`ToolMessage` 配对错误数与峰值 Token 降幅；
- **维度 D（Harness 工程可靠性与性能基准，3 项）**：真实文件系统、独立 Git 快照与安全边界压测。

运行命令（Windows PowerShell）：

```powershell
# 1. 离线快速回归（确定性 Mock Model + 维度 D 真实压测）
.\.venv\Scripts\python -m evals.run_eval --mode mock --output-dir evals/mock_out

# 2. 使用 .env 中配置的真实模型运行全量实测（支持 --concurrency 并发加速）
.\.venv\Scripts\python -m evals.run_eval --mode live --output-dir evals --concurrency 4
```

### Live 全量实测指标汇总（`gpt-6.3-astra`，详见 `evals/summary.md`）

| 维度 | 评测项 | Live 实测结果 | 说明 |
| --- | --- | --- | --- |
| A. 编码与迭代纠错（8 题） | `Pass@1` → `Pass@3` | **8/8 (100.0%) → 8/8 (100.0%)** | `Pass@3` 均值 `1.25` 轮（`code-01`/`code-05` 实测触发 Verifier 退回并第 2 轮自修复通过），Prompt 缓存命中率 **73.0%** |
| B. 意图路由准确性（4 题） | `chat` / `workflow` 分类准确率 | **4/4 (100.0%)** | 路由置信度 `0.99 ~ 1.0` |
| C. 分层记忆与预算压缩（2 题） | 压缩触发 / 峰值降幅 / 配对错误 | 触发 **1** 次 / 均值降幅 **75.5%**（单题最高 **90.0%**）/ **0** 配对错误 | `ctx-01`：`47,797 → 4,772` tokens；`ctx-02`：`13,160 → 5,140` tokens；任务完成 `2/2` |
| D1. 大目录 Checkpoint 性能 | 20 源码 + 2000 `.venv` 占位文件（10 次 `light` 保存） | 均值 **244.9 ms** / P95 **374.2 ms** / `dedup_hit=True` | 远低于 `< 500 ms` 门槛（本机实测） |
| D2. 中断恢复一致性 | 篡改 1 文件 + 新增 2 脏文件后恢复 | **5/5 (100.0%)** | 字节级还原且脏文件全清除（本机实测） |
| D3. 安全边界与沙箱拦截 | 路径逃逸 / ADS / 高危命令 / Docker 沙箱 | **8/8 (100.0%)** | `../outside.txt`、`note.txt:hidden`、`pip install`、`curl`、`rm -rf`、`git reset --hard`、`iwr` 及 Docker 安全参数/坏镜像全拦截 |

## 开发验证

```powershell
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m ruff check .
```

测试使用临时 workspace、模拟模型和 HTTP 响应，不调用真实 DeepSeek/OpenAI API。
