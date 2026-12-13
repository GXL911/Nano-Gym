# P3：失败以后，哪些结论还能相信

P3 建立在 P2 checkpoint `4168f914c778852a59a0e3b6db71986dbbdcc6ca` 上。它保留现有业务与证据检查，增加系统化故障组合和有限的本地协作超时。

## 1. 先分别回答五件事

每个故障场景都核对：权威状态、真实调用计数、执行停止原因、是否存在可靠评分、是否尝试 Close。Evidence Health 独立说明已记录事实与投影是否一致，不代替其中任何一项。

| 真实情况 | 执行 | 评分 | 清理 |
|---|---|---|---|
| 非法 JSON，本例没有修复 | completed | 状态确认未发货，有效 0.0 | 尝试 Close |
| reserve 后工具异常 | failed | 保留 reserved，有效 0.0 | 尝试 Close |
| ship 已完成，返回前超时 | failed | 状态可靠时仍可有效 1.0 | 尝试 Close |
| 已发货，最终回答前模型预算耗尽 | incomplete | 有效 1.0 | 尝试 Close |
| Verifier 超时 | 保留 Agent 执行摘要 | None、Mask | 尝试 Close |
| Close 超时或异常 | 保留先前执行摘要 | 保留先前评分/Mask | 记录独立 cleanup_failure |

工具报错不保证没有副作用。工具超时也不自动撤销已经提交的状态。当前订单 Verifier 能直接检查本地 World；换成无法可靠读取权威状态的任务时，必须返回不可评分。

## 2. 调用次数与局部超时

调用预算继续使用 max_model_calls/max_tool_calls；它们约束次数，不限制一次 await 的耗时。

EpisodeRunner 新增四个可选参数，默认均为 None：

```python
runner = EpisodeRunner(
    environment, verifier,
    model_timeout_s=1.0,
    tool_timeout_s=1.0,
    verification_timeout_s=1.0,
    close_timeout_s=1.0,
)
```

值必须为有限正秒数。配置会写入 episode_start 的 limits，不进入模型 History。

实现使用 asyncio.timeout。只有该上下文自身过期时才转换为 CallTimeoutError；被调用方自己抛出的 TimeoutError 仍保留原异常。被调用方吞掉取消再返回时，也不能把已过期的调用标成按时成功。

这是对配合事件循环的本地异步调用设置期限，不能抢占阻塞事件循环的代码，也没有远程副作用恢复、自动重试或整体硬时限。[Python timeout 文档](https://docs.python.org/3.12/library/asyncio-task.html#timeouts)

## 3. 超时怎样进入记录

- 模型超时：已尝试的调用计数保留，停止原因为 model_timeout，继续尝试验证状态。
- 工具超时：保留 processing、dispatch、timeout outcome 和 Observation；execution_started=None，不推断副作用撤销；停止原因为 tool_timeout，尾部请求明确未执行。
- Verifier 超时：failure_kind=verifier_timeout、reward=None、mask_sample=True。
- Close 超时：独立 cleanup_failure.kind=close_timeout；不改写先前分数和主停止原因。

完整记录一个 timeout 与确认任务目标是否完成是不同问题。当前四项 Health 检查审计记录与投影，不是通用运行质量目录，因此某些超时场景仍可 healthy。

## 4. P3 实际发现并修复的清理边界

新增注入测试在 P2 checkpoint 上发现两条失败：

1. seed 成功后，写 seed_completed 失败，原代码尚未进入 finally。
2. 写 close_started 失败，原代码尚未调用实际 Close。

两者都会使 Close 尝试数为 0。现在把成功 seed 后的可失败操作移入受保护范围，并让实际 Close 独立于清理事件能否写入。

如果已有主异常或外部取消，清理阶段的 Journal 异常作为异常 note 补充，不替换主异常。若 Journal 无法完成记录且没有待传播的主异常，会在 Close 尝试后显式抛出记录错误，不制造一个完整健康的 EpisodeRecord。这与普通资源 Close 异常不同：普通 Close 异常仍是返回结果中的附加诊断。

这不是通用日志故障恢复系统。原始事件仍在内存里，进程崩溃恢复留在范围之外。

派发前写 `tool_dispatch` 失败时，Runner 尝试 Close 后抛出原证据错误，环境调用次数为零。若写入失败发生在环境执行之后，动作效果按当时状态保留，Runner 仍尝试 Close 并抛出原错误。两种情况下均没有 `episode_end`。

## 5. 外部取消与局部超时的区别

外部 task.cancel() 的 CancelledError 继续传播；成功 seed 后仍尝试 Close。取消发生在模型、工具、Verifier 或 Close 内，返回边界各有不同；不承诺取消时一定返回 EpisodeRecord。

测试通过捕获 Journal 实例检查部分事实：没有结束回执时，不生成假 episode_end；已有发货或验证事实保留；部分证据的完整性判定为 unobserved。普通调用方不会因取消自动取得一份持久化快照。

一次取消不表示已完成操作被撤销；重复取消、进程强杀和阻塞循环也没有恢复保证。[Python CancelledError 文档](https://docs.python.org/3.12/library/asyncio-exceptions.html#asyncio.CancelledError)

Seed 在返回状态以前分配的部分资源，由 Seed 实现自己负责失败清理。Runner 的状态关闭责任从成功返回开始。NeMo 的远程交付/会话管理有不同边界，不能把本地规则扩展成网络 exactly-once。[固定版本 RolloutFailure](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/rollout_outcomes.py)

## 6. 可运行的故障矩阵

```powershell
.\.venv\Scripts\python.exe -m examples.p3_fault_matrix
```

输出 21 种场景，每种分别运行正常 Close 和注入 Close 异常，共 42 条实际摘要。包含 admission、seed、Session、Schema、生成、解析、业务执行、状态不可读、Verifier、预算、模型/工具/验证/清理超时、投影损坏。

测试中的预期表独立于示例的故障实现，核对状态、计数、停止原因、评分通道、Close、Mask 与 Health；模型和 Environment 的真实入口计数也独立核对 Journal。

## 7. G14 的组合证据

以下组合都有实际场景：completed+0+healthy、incomplete+1+healthy、failed+1+healthy、completed+None+healthy、completed+1+unhealthy。附加 Close 异常或超时后，原评分有效性和主停止原因保持。

其中 reward=None 与 EpisodeFailure 仍是不同结果通道。admission/seed 失败没有 VerificationResult，不能凭空补一条 masked score；Verifier 已运行但无法测量时，才返回无效 VerificationResult。

## 8. 学习上的迁移练习

先独立写预期：reserve 成功，ship 已修改状态但在返回前超时，随后 Close 也超时。World、执行状态、Reward、Mask、Cleanup 和 Evidence Health 分别怎样？再把条件改成“Verifier 也超时”，只比较评分通道有什么变化。

工程测试支持这些明确行为；个人理解和对陌生环境的迁移仍需分别验收。P3 当时尚未实现的后续阶段现已整合：[P4 第二环境](P4_ACTION_SCORING.md)、[P5 存储/CLI](P5_PERSISTENCE_AND_AUDIT.md)。本阶段的原测试与故障矩阵仍是历史 checkpoint 的证据。
