# Nano-Gym P0-B — ToolCall / ModelDecision 设计记录

**历史阶段记录：P0-B 已实现且已测试。** 以下记录保留 P0-B 当时的讨论；当前 P0-C、P0-D 已完成，P1 状态见 README。本记录不改变 P0 契约。

## 1. 本次真正负责什么？

`ToolCall` 表示模型提出的一次工具请求（intent），不是工具执行事实。`ModelDecision` 表示一次模型调用提出的动作。两者都是数据契约，不负责模型运行循环、工具执行、HTTP、环境状态或 Verifier。

## 2. 正式不变量

| 编号 | 不变量 | 必要性 |
|---|---|---|
| MD-01 | `model_call_id` 为非空白字符串 | 便于定位模型请求 |
| MD-02 | `tool_calls` 是只含 ToolCall 的 tuple | 不隐式转换列表，保留原始顺序 |
| MD-03 | `tool_calls` 非空 XOR `final_text is not None` | 终止控制流明确 |
| MD-04 | `final_text` 一旦存在就必须为非空白字符串 | 区分「未提供回答」与「空回答」 |
| MD-05 | `tool_call_id` 与 `tool_name` 均为非空白字符串 | 后续归属与路由需要有效身份 |
| MD-06 | 同一次决策内 ToolCall ID 唯一 | 避免结果关联到两个不同调用 |
| MD-07 | `arguments_json` 是原样保存的字符串，允许非法甚至空 JSON | 参数解析和失败观测属于执行器 |
| MD-08 | `__post_init__()` 不调用工具、不访问 World、不解析 JSON | 保持「请求」与「执行」的边界 |

## 3. 合法例子

```python
from nano_gym.contracts import ModelDecision, ToolCall

# 一次模型输出的两个 Tool Calls：合法，但还没有执行。
d = ModelDecision(
    model_call_id="m1",
    tool_calls=(
        ToolCall("t1", "reserve_order", '{"order_id":"O-101"}'),
        ToolCall("t2", "ship_order", '{"order_id":"O-101"}'),
    ),
)
assert [t.tool_call_id for t in d.tool_calls] == ["t1", "t2"]

# 错误 JSON 仍是模型输出，不能在这里丢弃。
bad = ModelDecision(model_call_id="m2", tool_calls=(ToolCall("t3", "reserve_order", '{"order_id":'),))
assert bad.tool_calls[0].arguments_json == '{"order_id":'
```

## 4. 为什么此处不检查 JSON 格式？

如果构造 `ToolCall` 时就因为 JSON 不合法而抛出异常，P1 ToolExecutor 将失去观察这次「参数解析失败」的机会。模型产生函数请求、执行器尝试解析参数和真实工具请求是不同事实，因此需要保留原始工具请求并让 P1 记录解析失败。本项目的实际证据见 [P2 证据链](P2_CHAIN_WALKTHROUGH.md)；固定 NeMo 路径的新集成证据见 [R1 结果](R1_ACTIONS_RESULTS.md)。本记录原先将历史 E8.3 写成已验证，但其独立终端输出仍未恢复，不再用它支持这一判断，也不以新 R1 回填历史证据。

`arguments_json='[1, 2]'` 虽然是合法 JSON，但未必满足某个工具要求的对象参数结构；也应该在 P1 ToolExecutor 中验证，而不是 P0-B。

## 5. 同一模型输出的多个 Tool Calls 怎样执行？

`tuple` 只保留顺序，不会自动执行。P1 的 AgentHarness 才负责遍历，并依次 `await` 每个 ToolExecutor 调用。后一个工具读取前一个已经提交的 World State，但**不会自动得到前一个 Tool Result 作为新模型参数**。需要根据结果改变下一步动作时，应再次调用模型。

如果 t1 成功、t2 失败，v0.1 不自动事务回滚。真实状态和评分必须由 Environment 与 Verifier 检查。

## 6. 留给 P1/P2 的问题

- `model_call_id`、`tool_call_id` 的跨决策、Episode 内唯一性及关联作用域。
- `tool_name` 是否属于允许的工具集，以及 JSON 参数是否符合 Schema。
- 工具业务错误、工具执行异常、超时、部分副作用和结果未知。
- 模型 History、Tool Observation、步数限制及重试。
- Production Responses API 的多模态、混合输出与复杂 Tool Calling。

## 7. 运行验收

```bash
python -m pytest -q tests/test_p0_contracts.py -k 'key or decision'
python -m pytest -q tests/test_p0b_boundaries.py
```

源码比对：
- NeMo Gym v0.7.0 `responses_api_agents/simple_agent/app.py`（工具解析与执行）。
- NeMo Gym v0.7.0 `nemo_gym/rollout_observability.py`（ToolCallObservation / 身份关联）。
- 本项目 `docs/ARCHITECTURE_CONTRACT_v0.1.md` 第 3 节。
