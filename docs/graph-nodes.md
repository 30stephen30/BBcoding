# LangGraph 节点

`src/mokioclaw/graph/nodes.py` 提供 `planner_node`、
`context_monitor_node`、`context_compressor_node`、`verifier_node`、`final_node`
和对应路由函数。节点输入为 `MokioGraphState`，
其中 `task` 和 `runtime` 必须提供；模型通过现有 `create_model()` 选择服务商。

`src/mokioclaw/graph/workflow.py` 的 `build_complex_workflow()` 返回编译后的图，
`build_workflow()` 保留为同一工作流的入口。Planner 和 Verifier 之后都经过
`context_monitor`，超过 `context_token_limit`（默认 400000）时进入
`context_compressor`，再按 `context_next_node` 恢复到 Verifier、Planner 或 Final。
验证通过或达到 `max_attempts` 后结束；`final` 格式化已有状态并退出到 `END`。
压缩提示词位于 `src/mokioclaw/prompts/stage4.py`，摘要持久化到工作区
`HISTORY_SUMMARY.md`，旧消息由 `RemoveMessage` 替换为摘要消息。

Planner、codeAgent 和 Verifier 在每次执行时重新组装三层 Memory，
将格式化后的 Memory 拼入 HumanMessage 的 `memory` 字段；整条输入保持为 JSON。
内容包含固定规则、当前任务状态和耐久历史，并返回当前输入的 `memory_snapshot`。
有 writer 时，节点在首次模型调用前发出 `memory` 事件，事件持有独立快照副本。

各 Agent 的每次模型调用及压缩请求都先按 `context_token_limit` 检查实际消息，
保留 20% 预算余量给输出和工具定义。超预算时按完整工具交互组移除较早记录，
再限长过大的文本；结构化输入保持有效 JSON，仍无法容纳则在调用前报错。
Tokenizer 不可用时，以 UTF-8 字节数和消息开销作保守估算。
codeAgent 通过分层 Memory 恢复任务，不再把整段消息历史嵌入 `recent_messages`。
压缩器读取按时间排序、去掉重复输入快照并限长后的消息记录，避免压缩请求本身超限。

```python
from pathlib import Path

from mokioclaw.core import RuntimeState
from mokioclaw.graph.workflow import build_workflow

graph = build_workflow()
initial_state = {
    "task": "Create a tested greeting module",
    "runtime": RuntimeState(Path("workspace")),
    "max_attempts": 3,
}
result = graph.invoke(initial_state)
print(result["final_answer"])
```

监督提示词位于 `src/mokioclaw/prompts/stage3.py`。
`FINAL_PROMPT` 定义总结约束；当前 `final_node` 直接格式化状态。

Planner 通过三个工具进行监督：`TodoWriteTool` 发布或修订计划，
`CallSearchAgentTool` 委托研究，`CallCodeAgentTool` 委托实现。
每轮须先通过 `TodoWriteTool` 发布有效计划，才可委托；待办使用结构化
`TodoItem`，状态和唯一 ID 均经过校验。验证失败后携带 `last_error`
与 `recommended_next_instruction` 修订计划，只委托缺失的修复。

searchAgent 仅绑定 WebSearchTool，默认最多 4 轮，结果累积到字符串
`research_notes` 和按 URL 去重的 `sources`，随后 codeAgent 可使用这些资料。
codeAgent 绑定工作区工具、`TodoUpdateTool` 和 Notepad 工具；每次待办更新
保存到工作区 `.mokioclaw/todos.json`，耐久笔记保存在 `.mokioclaw/notepad.md`。
每次委托记录 `agent_handoffs`，包含 `from_agent`、`to_agent`、`instruction`、`result`。
Planner 返回 `code_agent_summary`、`planner_summary` 和本轮新增消息，供
`add_messages` 合并。共享状态中的 `max_loops` 默认 10，可调整 Planner、
codeAgent 和验证器的调用上限；达到上限时保留已有记录并交给验证器。

监督、专家和验证器的 ReAct 循环逐步产生事件。可读取原始图事件：

```python
for mode, data in graph.stream(initial_state, stream_mode=["custom", "updates"]):
    if mode == "custom":
        print(data.get("node", data.get("from")), data.get("event", data.get("type")))
    else:
        print(data)
```

事件包括 `model_start`、`model_response`、`tool_start`、`tool_result`、
`final`、`loop_limit` 和 `handoff`，专家事件使用 `type` 而图节点事件使用 `event`。
`core.agent.run_agent` 将两者转换为统一的 CLI 事件格式。直接调用节点仍返回状态字典。
此方式使用 [LangGraph 的 custom 流](https://reference.langchain.com/python/langgraph/config/get_stream_writer)。

验证器先逐条运行计划中的验证命令，再将退出码、标准输出和错误输出交给
只读 agent。agent 仅可调用 `FileReadTool` 与 `GrepTool`。
验证命令通过既有 `BashTool` 在工作区运行，沿用其默认 30 秒超时。
只读限制针对 agent 的工具集合，验证命令仍可执行测试程序。

最终 `passed` 要求模型判定通过、每项检查通过、所有命令成功且未超时。
JSON 无效、模型不可用、验证循环达到上限，也会记为一次失败。
每次验证将 `attempts` 加一，保存 `verification_results`、
`verification_checks`、`verification_reason` 和下一步建议。
通过时所有待办标记为完成并清空 `last_error`；失败时已完成或正在进行的待办
重新标记为待处理，备注保留失败证据，阻塞项保持阻塞。

验证通过或 `attempts >= max_attempts` 时，路由返回 `final`；否则返回
`planner`。未设置次数时 `attempts` 从 0 开始，`max_attempts` 默认为 3。

## CLI 事件接口

`src/mokioclaw/core/agent.py` 的 `run_agent(task, runtime, max_attempts=3,
max_loops=10)` 调用工作流的 `stream_mode=["updates", "custom"]`，
逐步返回统一格式的事件：

```python
{
    "type": "node_update",  # 或 memory、model_start、tool_start、tool_result 等
    "node": "verifier",
    "attempt": 1,          # 本次验证尝试，从 1 开始
    "step": None,          # 节点内部事件记录模型轮次；节点输出为 None
    "data": {"passed": True, "attempts": 1, "verification_checks": []},
}
```

统一的 `memory` 事件使用节点自身的名称，`step` 为 `None`，
`data["memory"]` 包含该节点实际注入提示词的三层快照。

适配层保留完整工具结果，把 LangChain 消息转换为可显示的字段，
不输出 provider 的内部推理元数据。它根据最大尝试次数设置图的递归上限，
支持超过默认图步数的重试。图异常先产生 `error` 事件，再抛出原始异常；
没有最终答复或被中断的流会明确报错。

CLI 默认将节点及专家的输出保存到启动目录下的 `logs/`，每次运行生成独立的
UTF-8 `.log` 文件。终端保留最终答复和日志文件位置。
`--log-file` 可指定路径，已有文件会追加记录；`--max-attempts` 控制验证次数，
`--max-steps` 控制 Planner、codeAgent 和验证器每次的模型轮数。
`--no-trace` 关闭日志记录，`--trace-limit` 仅截断日志副本（默认 0，完整保存）。
`--context-token-limit` 设置上下文预算（默认 400000），例如：
`mokioclaw "继续任务" --workspace workspace/stage3 --context-token-limit 128000`。
Python 接口也支持 `run_agent(..., context_token_limit=128000)` 和
`run_task(..., context_token_limit=128000)`。
