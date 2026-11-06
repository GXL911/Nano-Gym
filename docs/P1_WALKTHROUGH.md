# P1 学习入口：订单状态与工具顺序

本轮按你的选择，先从订单状态讲起。工程测试与下面的个人理解练习分别验收；测试通过不表示你已经掌握。

## 1. 先手算，不急着读类定义

任务：库存 5，订单 O-101 要 2 件。依次执行 reserve_order、ship_order。

| 步骤 | available | reserved | shipped | status |
|---|---:|---:|---:|---|
| 初始 | 5 | 0 | 0 | pending |
| reserve 后 | 3 | 2 | 0 | reserved |
| ship 后 | 3 | 0 | 2 | shipped |

三个数量相加始终为 5。预留只是把库存从 available 搬到 reserved；发货再从 reserved 搬到 shipped。

打开 `nano_gym/environments/order_fulfillment.py`，先只读 OrderWorld 与 execute。每个 `state.available -= ...` 都在修改同一个对象。函数没有创建第二个 World。

## 2. 顺序究竟由哪几行保证

在 `nano_gym/harness.py` 中找到：

```python
for index, call in enumerate(decision.tool_calls):
    # 检查预算；允许后才消耗一个请求额度。
    tool_calls += 1
    observation = await executor.execute(call, state, environment, public.tools_allowed)
    history.append(observation.to_history())
```

这里只摘取主干，完整代码包括预算停止与异常分支。

`await` 使当前工具完成或产生错误后，才进入下一轮循环。每次传递的 state 是同一个对象引用，所以 ship 读取的是 reserve 更新后的状态。Runtime 没有使用 gather 或为每个工具复制 World。

模型在产生这批 ToolCall 时就已经给出了两个参数。执行 ship 前没有再次调用模型，因此它不能依据 reserve 的反馈自动改写参数。需要重新决策时，要等下一次 generate。

## 3. 改成 ship → reserve 会怎样

| 步骤 | 状态变化 | 模型观察 |
|---|---|---|
| ship | pending 保持不变 | ToolBusinessError: order_not_reserved |
| reserve | 转为 reserved，库存变为 3/2/0 | 成功的工具结果 |
| final_text="Shipped!" | 状态仍为 reserved | 不触发额外工具执行 |
| Verify | 目标 shipped 未达成 | 有效 reward=0.0 |

如果下一次模型调用真正提出 ship，仍可完成订单。这说明业务拒绝是模型可以修正的信息。已经成功的 reserve 不会因为较早发生过业务错误而被自动撤销。

对应测试：`test_wrong_order_is_a_recoverable_business_error_without_automatic_shipment`、`test_model_can_correct_wrong_order_on_a_later_turn`。

## 4. 预算截断的两个不同位置

工具预算为 1：模型生成 reserve、ship；只处理 reserve，ship 被记录为 not_executed。最终 reserved，有效 0.0，execution=incomplete。

模型预算为 1、工具预算充足：这一次 generate 已生成 reserve、ship，两者都执行；没有机会再调用模型取得最终回答。最终 shipped，有效 1.0，execution=incomplete。

对照两个测试：`test_partial_batch_budget_preserves_both_request_and_skipped_tail`、`test_completed_goal_can_score_one_after_model_budget_exhaustion`。

注意：tool_calls 是执行器处理请求次数。非法 JSON 也消耗一个额度，却不派发给环境。

## 5. 验证与关闭

最后读 engine.py：Runner 等 Harness 停止后调用 Verifier，然后 finally 尝试 close。OrderVerifier 读取六个业务字段与 PrivateSpec，不读取模型最终回答。

close 设置的是 closed 生命周期标志，保留业务状态供教学检查。重复 close 是本地幂等操作；关闭后不能继续执行工具。

run 返回 EpisodeRecord；run_detailed 另外提供 state 和 HarnessResult，用于查看上面的表与 History。P1 checkpoint 的 trajectory/evidence_health 都是 None；当前整合版已包含 P2，会从真实 Journal 构建它们，并额外返回 Journal 快照。调试 History 与可核对的证据来源仍需区分。

## 6. 运行现有四个例子

在安装好的项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -m examples.p1_order_demo
```

输出包括真实发货、假声称、工具预算截断、目标完成后模型预算停止。每条都有 World、EpisodeRecord 和 debug_history。该 JSON 是教学检查输出；当前 [P5](P5_PERSISTENCE_AND_AUDIT.md) 已另行实现正式封套，早期示例并未改成该格式。

## 7. 留给你独立预测的迁移练习

在阅读输出前，先写下这条脚本的结果：

1. 第一轮模型同时请求 ship、reserve。
2. 第二轮模型请求 ship。
3. 第三轮模型准备返回最终回答。
4. max_model_calls=2，max_tool_calls=3。

请预测：每一步的三种库存、最终 status、模型与工具计数、stop_reason、reward、是否尝试 Close。再解释：如果把工具预算改成 2，哪些答案会变化？

本文件不代替你的回答。后续可以直接按这张预测表讨论与运行。
