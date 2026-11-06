# 从非法 JSON 到损坏投影：逐步解释一条真实证据链

这份讲解使用 `examples/p2_evidence_demo.py` 的 invalid_json 实例。它对应已有实际运行输出；下文的 e6/e8 是长 event_id 的末尾缩写，关联时仍使用完整身份。

## 1. 先把任务和状态手算清楚

订单 O-101 需要 2 件，初始状态是：

| available | reserved | shipped | status |
|---:|---:|---:|---|
| 5 | 0 | 0 | pending |

真正完成目标，需要先预留，变为 3/2/0，再发货，变为 3/0/2。

本例第一轮模型却产生了下面这条请求：

```python
ToolCall(
    tool_call_id="t1",
    tool_name="reserve_order",
    arguments_json="{invalid",
)
```

`{invalid` 缺少合法 JSON 对象的键和值。它是一次真实的模型输出；P0 ToolCall 只保存原始字符串，尚未解析、更没有执行工具。如果在构造 ToolCall 时丢弃它，后续就难以解释模型到底请求过什么。

## 2. 请求怎样进入执行器

先读 `harness.py`，按实际顺序找到：

1. 调用 generate 之前，Runtime 创建 invocation_id=`model-1`，记录 model_call。
2. generate 返回 model_call_id=`m1`，记录完整 model_output。
3. Harness 遍历模型生成的全部请求，写入 tool_requested，包括原始 `{invalid`。
4. 工具预算允许后，tool_calls 加 1，再进入 ToolExecutor。

本例的 model-1、m1、t1 分别表示运行时模型尝试、模型返回的决策身份、工具请求身份。它们不是三次工具执行。

tool_calls=1 的含义是“一条请求进入执行器处理”，不是“业务工具成功执行一次”。

## 3. 解析在派发之前失败

接着读 `tools.py`。执行器先记录 tool_processing，再调用：

```python
args = json.loads(call.arguments_json, parse_constant=self._reject_constant)
```

这里抛出 JSONDecodeError，执行器返回以下处理结果的关键字段：

```json
{
  "status": "failed_invalid_arguments",
  "dispatch_attempted": false,
  "execution_started": false,
  "result": null,
  "error_type": "JSONDecodeError"
}
```

代码已经从解析错误分支返回，因此不会进入后面的 `await environment.execute(...)`。实际运行中，Environment 的独立入口计数也是 0。控制流检查与独立计数共同支持“本例没有派发”这个结论。

注意项目的命名：tool_execution 记录的是**执行器处理请求的终局结果**。解析失败也有一条这样的记录。业务工具是否开始，必须看专门的阶段和标志。

## 4. Journal 留下了哪四条相关事实

| 序号 | 事件 | 写入边界 | 记录的事实 |
|---:|---|---|---|
| e6 | tool_requested | Harness | 模型提出 t1，原始参数为 `{invalid` |
| e7 | tool_processing | Executor | 执行器开始处理 t1 |
| e8 | tool_execution | Executor | 解析失败，JSONDecodeError，两个执行标志为 false |
| e9 | tool_result | Harness | Harness 实际拿到并反馈给模型的错误结果 |

没有 tool_dispatch 事件。四条事件共享同一个 Episode、Invocation 和 ToolCall 身份，表示同一请求在不同边界的事实；不是四次工具调用。

Journal append 会快照 payload，snapshot 也会切断与内部可变数据的引用。所以后续改动调用者字典或测试快照，不应悄悄改写已经记录的内部事实。

## 5. 模型收到的错误与评分依据

Harness 把错误 Observation 放入 History。下一轮 generate 能看到错误类型和对应 tool_call_id。本例的 ScriptedModel 按预定脚本直接给出最终回答，没有修复请求。

这验证了反馈通路，不代表固定脚本具备自主理解或纠错能力。

订单仍是 5/0/0、pending。Verifier 检查权威状态后得到有效 0 分。它没有因为模型返回了 done 就自动发货，也没有仅凭 JSONDecodeError 直接判定所有后续尝试都必然失败。

如果改成“先错误 JSON，随后正确 reserve→ship”，最终状态仍可以成功，得到有效 1 分。此前的错误事实继续保留。

## 6. Projector 怎样形成工具轨迹

再读 `trajectory.py`。它用 `(episode_id, invocation_id, tool_call_id)` 建立工具关联，不根据“第几个请求”猜测“第几个结果”。工具行同时保留：

- request_event_id → e6，以及原始工具名和参数；
- processing_event_id → e7；
- execution_event_id → e8，以及失败类型和执行标志；
- observation_event_id → e9，以及实际返回的反馈。

模型关联也有明确 ID；在 generate 尚未返回 model_call_id 时，用 Runtime 已分配的 invocation_id 关联那次尝试。

seq 说明事件先后，ID 说明事件归属。缺一条记录时，按列表位置匹配可能把后面所有结果都错配；按身份核对则会显式暴露缺失。

## 7. 为什么失败任务可以拥有 healthy 证据

完整视图正确表达了：请求发生、处理发生、解析失败、业务未派发、反馈已返回。没有已知遗漏或冲突，启用的证据检查有充分依据。

因此本例是：

```text
execution = completed     # Agent Loop 返回最终回答
reward = 0.0              # 订单没有完成
evidence_health = healthy # 已记录事实被准确表示
```

这里 completed 不表示任务成功，healthy 也不表示模型动作正确。

## 8. 破坏实验改动了什么

示例执行如下操作：

```python
damaged = deepcopy(result.record.trajectory)
damaged["tool_calls"].clear()
damaged["gaps"].clear()
damaged_health = HealthChecker().check(result.journal, damaged)
```

原始 Journal、World、Verifier 结果全部保持。只删除复制出来的标准轨迹工具行，并清空 Projector 自报的 Gap，避免检查器依赖它提前承认错误。

## 9. HealthChecker 为什么仍能发现

最后读 `health.py` 的 projection coverage 循环。它从原始 e8 出发，在轨迹工具行中寻找 execution_event_id 精确等于 e8 的记录。

正常时精确对应一条。损坏后找不到，于是产生：

```text
code = projection_missing_tool_execution
event_id = 原始 e8 的完整身份
verdict = unhealthy
```

整条工具行同时承载 e6/e7/e8/e9 的引用，所以删除它还会产生其他缺失 Finding。多个 Finding 不表示发生过多次失败请求，而是一个投影遗漏影响了多个已知事实。

检查器也做反方向核对：轨迹里的记录必须能追溯到正确类型的原始事件。P2 的破坏测试曾发现首版缺少部分反向核对，相关反例现在保留在测试里。

## 10. 缺少执行证据与已知投影遗漏怎样区分

| 情况 | 能确认什么 | 处理 |
|---|---|---|
| 完整解析失败事实 | 明确未派发 | 保留失败；证据可 healthy |
| 只有请求，没有可信终局记录 | 执行结果未被观察到 | execution_unobserved，不推断成功或没有副作用 |
| Journal 有 e8，轨迹漏掉 e8 | 已知事实在投影中丢失 | Finding，unhealthy |

这一承诺限定于实际纳入记录的事实。未被观测的外部活动不能靠这套日志证明不存在；Journal 当前也不是崩溃安全存储。

## 11. 怎样进入 P3

P2 问“记录是否准确保留”。P3 继续问：如果工具已经修改状态后才报错、超时或被取消，哪些结论仍然可信？

依次比较：解析前失败、reserve 后异常、ship 后超时、Verifier 超时、Close 超时。每次分别写下 State、执行计数、Verification、Evidence Health 和 Close 尝试。P3 的具体规则与实验见 P3_RELIABILITY.md。

个人理解仍待独立验收。建议先自己解释：为什么交换两个 ID 即使保持条数不变，也应被发现；为什么一次早期 JSON 错误不强制最终 reward=0。
