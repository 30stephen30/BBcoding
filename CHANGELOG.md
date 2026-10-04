# 改动记录

## 2026-10-04：可观察的 Agent 执行循环

- 默认展示 Decision、Action、Observation、Context、Continue、Final 与停止原因。
- 打印工具名称、call ID、输入参数、输出结果、调用状态、耗时和模型 token 用量。
- 展示每轮消息类型与数量，说明工具结果如何进入后续模型上下文。
- 分别展示 Bash 工具调用状态与命令的退出/超时状态。
- 增加 `--no-trace` 与 `--trace-limit`，日志使用 stderr，最终答复使用 stdout。
- 显示时遮盖配置的 API Key 与常见凭据字段；完整原始结果继续回传模型。
- 增加无需 API Key 的离线演示、ReAct 式循环学习文档和回归测试。
- 在循环关键位置补充注释；保留 DeepSeek/OpenAI 接入和五个工作区工具。

仓库此前没有提交，本次同时记录项目基础源码、依赖配置、文档与测试。
`.env`、虚拟环境、任务 workspace 和缓存目录不纳入版本管理。
