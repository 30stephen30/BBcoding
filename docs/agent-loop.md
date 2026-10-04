# 从日志理解 MokioClaw 的 Agent 循环

MokioClaw 的基本组成是：语言模型、工具、消息列表和一个 Python 循环。
模型选择操作，工具执行操作，结果进入消息列表，模型再根据结果决定下一步。

先运行无需 API Key 的演示：

```powershell
.\.venv\Scripts\python examples\trace_demo.py
```

演示的模型响应是预先写好的，文件工具真实执行；临时目录会在演示结束后清理。
它用于观察消息流，不代表真实模型的推理结果。真实任务使用：

```powershell
mokioclaw "创建 hello.txt，写入你好，然后读取确认内容" --trace-limit 0
```

## 一轮循环发生了什么

```mermaid
flowchart TD
    A[用户任务 HumanMessage] --> B[初始化 messages：system + human]
    B --> C[Decision：model.invoke messages]
    C --> D[保存 AIMessage]
    D --> E{有 tool_calls 吗？}
    E -- 无 --> F[Final：返回最终答复]
    E -- 有 --> G[Action：Python 根据 name 和 args 执行工具]
    G --> H[Observation：获得 ToolMessage]
    H --> I[Context：将 ToolMessage 加入 messages]
    I --> J{这一轮还有工具吗？}
    J -- 有 --> G
    J -- 无 --> K{达到 max_steps 吗？}
    K -- 否 --> C
    K -- 是 --> L[Stop：报告达到上限]
```

模型输出一个工具请求，不会直接运行本机 Python 函数。
`bind_tools(tools)` 将工具名称、说明与输入参数 schema 提供给模型。
`run_task()` 从模型的 `tool_calls` 读取请求，再用 `tool.invoke(call)` 执行。
这个过程对应 [LangChain 官方工具调用循环](https://docs.langchain.com/oss/python/langchain/models)。

## 日志的含义

| 标签 | 发生的事情 | 应观察的字段 |
| --- | --- | --- |
| Start | 初始化任务并绑定工具 | workspace、model、tools、max_steps |
| Decision（发送） | 将累积的消息交给模型 | message_count、messages 的类型与顺序 |
| Decision（返回） | 模型输出说明和工具选择 | assistant_text、requested_tools、token_usage |
| Action | 执行一个工具请求 | tool、tool_call_id、arguments |
| Observation | 获得工具输出或错误 | tool_status、result、elapsed_seconds |
| Context | 将结果写入消息列表 | appended=ToolMessage、tool_call_id、message_count |
| Continue | 同一任务进入下一轮模型调用 | 新轮号 |
| Final | 模型没有请求工具，返回最终答复 | model_calls、tool_calls_processed |
| Error / Stop | 模型错误、无效参数或达到轮数上限 | 错误信息或累计次数 |

`tool_calls_processed` 是已处理的工具请求次数，包含报错和未知工具。
一个模型调用可能返回多个工具请求，MokioClaw 按顺序执行，所以模型轮数与工具次数不一定相同。
默认 `max_steps=20` 限制的是模型调用轮数。

ReAct 将推理与行动交替组织，用环境结果帮助模型调整后续行动，见
[ReAct 原论文](https://arxiv.org/abs/2210.03629)。这里使用结构化工具调用实现 ReAct 式循环。
日志里的 Decision 表示可观测的模型输出和工具选择；行动说明可能为空。
日志不打印模型内部推理字段 `reasoning_content`，也不会虚构 Thought。
启用 DeepSeek 思考模式时，适配器仍会保留 API 所需的字段用于后续请求。

## 跟踪一次写入与读取

下面是离线演示的日志节选，省略上下文列表和耗时：

```text
[轮 1/20] Decision：模型已返回
assistant_text: 我将创建 hello.txt。
requested_tools: [FileWriteTool]

[轮 1] Action 1/1：执行工具
tool: FileWriteTool
tool_call_id: demo-write-1
arguments: {"file_path": "hello.txt", "content": "你好，Agent！"}

[轮 1] Observation：工具返回结果
tool_status: success
result: Wrote 17 bytes to hello.txt

[轮 1] Context：结果已加入下一轮上下文
appended: ToolMessage
tool_call_id: demo-write-1
message_count: 4

[轮 2/20] Decision：向模型发送当前上下文，等待响应
messages: [SystemMessage, HumanMessage, AIMessage, ToolMessage]

[轮 2] Action 1/1：执行工具
tool: FileReadTool
tool_call_id: demo-read-2
arguments: {"file_path": "hello.txt"}

[轮 2] Observation：工具返回结果
tool_status: success
result: 你好，Agent！

[轮 3/20] Decision：模型已返回
requested_tools: []

[Final] 模型未请求工具，任务循环结束
model_calls: 3
tool_calls_processed: 2
已创建并读取 hello.txt，内容是：你好，Agent！
```

其中的 `tool_call_id` 将工具结果对应回模型的原始请求。
第二轮模型看到的消息包括第一轮请求和结果；第三轮又会看到第二轮读取结果。
这些消息只在当前命令运行期间保存在内存中，下次命令会重新开始。
日志中的 `role=human` 是 LangChain 的命名，服务商 HTTP 请求中会转换为 `role=user`。

## 为什么 tool_status=success，命令却失败

BashTool 返回一个对象，例如：

```json
{
  "shell": "powershell",
  "stdout": "",
  "stderr": "示例错误信息",
  "exit_code": 1,
  "timed_out": false
}
```

`tool_status=success` 表示工具函数正常返回了结果。
命令自身是否成功要看 `exit_code` 和 `timed_out`，日志会额外显示
`command_status=success / failed / timed_out`。模型收到的也是完整结果，能够据此继续修复。
路径越界、参数验证失败和未知工具会产生 `tool_status=error`，结果同样回传模型。

## 控制显示与保存

```powershell
# 默认显示学习日志
mokioclaw "读取 hello.py"

# 每个事件最多显示 4000 字符；设置 0 显示全文
mokioclaw "读取 hello.py" --trace-limit 0

# 关闭日志，只输出最终答复
mokioclaw "读取 hello.py" --no-trace

# 学习日志写入 stderr，最终答复写入 stdout；可以分别保存
mokioclaw "读取 hello.py" 2> .\workspace\agent-trace.log
```

显示截断只影响终端日志，模型仍收到完整工具结果。
显示副本会遮盖环境中配置的 OpenAI/DeepSeek Key，以及对象中 api_key、password 等字段。
文件内容、命令内容和普通输出仍会出现在日志中。

## 对照源码阅读

1. `src/mokioclaw/tools/registry.py`：看输入参数如何从函数签名变成工具 schema。
2. `src/mokioclaw/cli/app.py` 的 `run_task()`：看 messages 如何逐轮增长。
3. 同一函数中的 `tool.invoke(call)`：看模型选择如何变成实际执行。
4. 同一函数中的 `messages.append(result)`：看 Observation 如何进入下一轮。
5. `src/mokioclaw/cli/tracing.py`：看显示格式、脱敏和截断为何不会修改原始消息。

读代码时抓住三件事：模型负责选择，Python 负责执行，messages 负责携带结果。
