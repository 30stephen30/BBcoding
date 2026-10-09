# 从日志理解 MokioClaw 的工作流

MokioClaw 先规划任务，再执行工具，随后独立验证。验证失败会修订计划并重试；
验证通过或达到尝试次数上限后，最终节点格式化已有结果。

先运行无需 API Key 的演示：

```powershell
.\.venv\Scripts\python examples\trace_demo.py
```

演示使用模拟模型和真实文件工具，在临时工作区内规划、写入、读取和验证，
结束后清理临时目录。真实任务使用：

```powershell
mokioclaw "创建 hello.txt，写入你好，然后读取确认内容" --max-attempts 3
```

## 图如何执行

```mermaid
flowchart TD
    S[用户任务与 RuntimeState] --> P[📋 Planner：发布计划并委托专家]
    P -. 研究委托 .-> A[🔎 searchAgent]
    P -. 实现委托 .-> C[🔧 codeAgent]
    A -. 研究笔记与来源 .-> P
    C -. 实现摘要与待办进度 .-> P
    P --> M[Context Monitor：估算消息与分层记忆的 token]
    V[Verifier：运行验证命令与只读检查] --> M
    M -- 已通过验证 --> F[📝 Final：格式化 PASSED / FAILED]
    M -- 需要压缩 --> Z[Context Compressor：压缩并保存历史摘要]
    M -- 无需压缩 --> R{context_next_node}
    Z --> R
    R -- verifier --> V
    R -- planner --> P
    R -- final --> F
```

`build_workflow()` 构建图。`core/agent.py` 用
`stream_mode=["updates", "custom"]` 接收节点更新与内部事件，
转换为 `{type, node, attempt, step, data}` 后逐条交给 CLI。
CLI 的 `run_task()` 负责将事件写入日志文件并返回最终答复。
统一事件的详细格式见 [图节点与事件接口](graph-nodes.md)。
Verifier 设置下一节点，验证通过或达到 `max_attempts` 时进入 Final；
其余失败返回 Planner。每次验证尝试的步数预算包含监控与可选压缩节点。

## 一轮模型调用

Planner、专家和验证器内部交替进行决策、工具调用和结果观察：

1. `model_start`：发送当前消息上下文。
2. `model_response`：保留模型原始 `AIMessage`，包括工具调用请求。
3. `tool_start`：按照请求中的名称和参数选择工具。
4. `tool_result`：将关联同一 `tool_call_id` 的 `ToolMessage` 加入消息列表。
5. 下一轮模型调用使用新增的工具结果，或以 `final` 事件给出节点摘要。

一个模型响应可以请求多个工具，这些工具按请求顺序执行。
路径越界、参数错误和未知工具作为错误观察回传模型，使它可以修正操作。
工具定义由 `bind_tools()` 提供，Python 图节点执行实际工具调用。

默认 `--max-steps=10` 限制 Planner、codeAgent 和验证器单次运行中的模型轮数。
searchAgent 默认最多 4 轮。Planner 每次须先调用 `TodoWriteTool`，再通过
`CallSearchAgentTool` 或 `CallCodeAgentTool` 委托；需要当前事实时先研究再实现。
`--max-attempts=3` 限制任务的验证次数。这两个计数相互独立。
执行器达到轮数上限时保留工具记录并交给验证器；验证器达到上限时判定失败。

## 日志中应观察什么

| 标记 | 含义 | 主要字段 |
| --- | --- | --- |
| Start | 初始化工作流 | task、workspace、max_attempts、max_loops |
| 📋 Planner | 生成或修订计划 | plan_summary、todos、acceptance_criteria、verification_commands |
| Decision | 发送上下文或收到模型响应 | message_count、messages、assistant_text、requested_tools |
| Action | 请求执行工具 | tool、tool_call_id、arguments |
| Observation / Context | 接收结果并加入下一轮上下文 | tool_status、result、tool_call_id |
| Handoff | Planner 委托专家 | from、to、instruction |
| 🔎 Search Agent | 研究结果 | research_notes、sources |
| 🔧 Code Agent | 实现结果 | code_agent_summary、todos、消息类型 |
| ✅ / ❌ Verifier | 独立验证通过或失败 | passed、attempts、verification_results、verification_checks、last_error |
| 📝 Final | 格式化最终结果 | final_answer、passed、attempts、tool_calls_processed |
| Stop / Error | 节点轮数达到上限或图执行异常 | 轮次或错误原因 |

每条节点事件都带有尝试次数；节点内部事件还带有模型轮次。
模型摘要中的 `final` 事件表示单个节点结束，`📝 Final` 表示工作流最终结果。
失败输出包含验证证据和规划器应继续修复的内容。

日志不显示 provider 的内部推理字段 `reasoning_content`。
DeepSeek 思考模式所需的原始字段仍保留在图内消息中，并完整回传 API。
`messages` 使用 `add_messages` 合并，Planner 仅返回本次新增监督与专家消息，避免重复上下文。

## 为什么工具成功，命令却失败

BashTool 正常返回结果时，`tool_status` 可以是 `success`，但命令自身可能失败：

```json
{
  "shell": "powershell",
  "stdout": "",
  "stderr": "示例错误信息",
  "exit_code": 1,
  "timed_out": false
}
```

日志将 BashTool 的结果展开，并额外显示
`command_status=success / failed / timed_out`。
验证器也会实际运行计划中的验证命令；任意命令失败或超时都会使整体验证失败，
即使模型返回 `passed: true`。
验证器的模型只能调用 `FileReadTool` 和 `GrepTool`，用于独立检查文件。

## 控制显示与保存

```powershell
mokioclaw "读取 hello.py" --log-file ./logs/task.log  # 指定文件，追加记录
mokioclaw "读取 hello.py" --no-trace                 # 不记录日志
mokioclaw "创建带测试的模块" --max-attempts 5 --max-steps 10
mokioclaw "读取 hello.py" --trace-limit 4000          # 限制每条日志事件的长度
```

过程日志默认写入启动目录下 `logs/mokioclaw-时间戳-随机标识.log`，
每次运行使用独立的 UTF-8 文件。每条记录附带时间，并及时刷新到磁盘，
异常退出也会保留已记录的过程。终端只显示最终答复和日志路径。
日志默认不截断；`--trace-limit` 和脱敏仅作用于日志副本，
模型仍收到完整工具结果。显示副本遮盖环境中配置的 OpenAI/DeepSeek Key，
以及对象中的 api_key、password 等字段。文件内容、命令和普通输出仍会出现在日志中。

## 对照源码阅读

1. `graph/workflow.py`：节点连接和验证后的条件路由。
2. `graph/nodes.py`：规划、工具执行、消息回传、验证和最终格式化。
3. `core/agent.py`：图事件适配、尝试次数和异常处理。
4. `cli/app.py`：CLI 参数、日志文件管理与事件消费。
5. `cli/tracing.py`：节点标记、脱敏、记录时间和日志截断。
6. `tools/registry.py`：执行器与只读验证器的工具集合。
