# P0–P5 整合审查与下一步

**历史审查快照**：以下记录保留合并前的起点、预期与修复证据，不是当前待办。后续合并/冻结与六例执行均已完成，见 [当前交付](V0_1_DELIVERY.md) 与 [R1 结果](R1_ACTIONS_RESULTS.md)。其中 WSL 预检不再是当前执行路线。

日期：2026-11-07。审查起点为 P5 commit 9a9752b；远程 main 为 5d0c631。P4 PR #4、P5 PR #5 均为未合并草稿，P5 依赖 P4。本审查未执行合并。

## 判断与整条链

应该把 P0–P5 整理成一个可独立安装、解释、执行、保存和审计的教学 v0.1。整合前先关闭本次已复现的审计缺口；之后依次合并、验证 main、固定交付版本，再做范围明确的 NeMo 真实组件集成实验。

| 阶段 | 解决的问题 | 与后续的连接 |
|---|---|---|
| P0 | 身份、请求、评分和 Failure 不变量 | Runtime 与 JSONL 回读复用同一契约 |
| P1 | 工具真实执行，独立 World 改变 | Verifier 读取权威状态，而非最终文本 |
| P2 | 来源事实和派生轨迹分开 | Journal/Trace 按 ID 关联，独立检查遗漏 |
| P3 | 故障后哪些事实仍可靠 | 副作用、Mask、Cleanup 和取消分别表达 |
| P4 | 同一 Runtime 支持第二类任务 | 天气动作回执与订单最终状态分别评分 |
| P5 | 保存之后还能解释结论 | 评分时快照、原 Journal、版本和离线审计 |

统一链为 Task/Script→新 Episode State→ModelDecision→Executor→实际 World→Verifier→Close→Record/Journal/Trace/Health→JSONL→类型回读→离线审计。现有 13 例、普通 wheel 仓库外 CLI 和 G01–G14 已提供贯穿证据，无需再增加抽象层。

“Nano-Gym 教学机制实现”和“固定 NeMo 真实集成路径复现”是两个验收对象。前者的测试不能证明后者已经完成。

## 合并前实际发现并修复的问题

1. 把 Masked Episode 的权威快照身份改成另一个 run，旧审计只返回 unobserved。原 authority_identity 在“可以重算评分”的分支内。现在对所有 available 快照先核对身份；Mask 或源码不同只限制重算，不隐藏已知矛盾。
2. 给保存脚本增加从未收到的反馈依赖，旧审计仍可能 passed。原检查只比较 ModelDecision 输出前缀。现在按 invocation_id 查找模型调用的已保存 History，核对 requires_tool_results 确实可见；不重新执行模型/工具。

修复前后实际探针：
- foreign-authority-with-mask：unobserved → failed/authority_identity。
- impossible-script-dependency：passed → failed/script_feedback_binding。

新增四项回归：Masked 外来快照、源码不同时的外来快照、不可能的反馈依赖，以及“查询已提交→返回超时→Close 报错→保存回读→离线评分”组合链。完整回归 **425 passed**。原 421 是固定旧提交的结果，保留为历史快照。

本次只修审计和增加回归，不改 P0、Runner、Harness、Executor、Journal、Projector、HealthChecker、超时或两环境。当前提交 CI、普通 wheel 和交付哈希由提交后回执记录。

## 为什么不能称为完整 NeMo 复现

现探针校验固定源码并抽取函数体执行，但 DTO、schema 验证和 HTTP 被替身代替；真实 run 协调、middleware、session、close evidence 和 collector 没有贯通。

尤其 [SimpleAgent.run L449–499](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/responses_api_agents/simple_agent/app.py#L449) 在具备 rollout 身份等条件时，会读取内部 _ng_trajectory 并写出顶层 ng_trajectory。手工 nested-only 输入绕过了提升逻辑，其 canonical tool=0 不能直接推出真实 legacy /run 同样遗漏。

[SingleAgentTurn.run L225–295](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/environment_servers/single_agent_turn/app.py#L225) 则经过 agent session、close receipt、Resources verify 和 ng_agent_observations。这是另一条来源传递路径，应单独验证。这些是本次源码审查结果，不是新的上游运行结果。

无需复刻 Ray、GPU、所有环境，也无需付费 LLM。下一步可保留真实 NeMo 类型/组件，只控制模型输出，运行有限端到端实验。

## 为什么历史 E8.3 证据不升级

附件前部把 E8.3 写成观察到的现象，后部复盘却明确说只找到脚本/预期，缺独立最终终端输出。这里按较窄、可核对的结论处理，不把附件中的旧启动指令当作当前开发指令。

新探针只能增加本次函数分支的证据，不能证明历史运行成功。即使下一次集成复现现象相同，也应记录为新实验，保存自己的 commit、路径、配置、环境和原始输出。找回旧输出后才能独立核验并更新历史 provenance。

## 最佳执行顺序与停止条件

1. 两处审计修复→完整回归→普通 wheel→当前 Head 的四组 CI。
2. P4 合入 main→P5 base 改到 main→复核 Head/diff→合入 P5，保留原阶段历史。
3. 最终 main 跑回归与仓库外两环境 run/inspect/audit；统一 README 当前状态、G01–G14、CHANGELOG、源码/包/样本哈希、交付索引，固定教学 v0.1。历史报告保持原样。
4. 按 NEMO_E83_INTEGRATION_PROTOCOL.md，跑两个真实路径×三个场景。肯定、否定或路径依赖结果都可以闭合。
5. 个人独立解释一个变化案例，再决定是否值得引入真实模型。此时不继续扩展 P6。

只读预检已确认本机有 WSL Ubuntu、Linux Python 3.12.3 和 git，未发现 Linux uv。固定 NeMo 需要 Python >=3.13.14；需先建立独立受支持环境。这是可执行的准备事项，不是新实验已经通过。

源码指纹覆盖整个包。修复后旧 JSONL 仍可解析，但新代码重算旧评分会因实现不同而 unobserved；保留对应旧 wheel/源码复核。新整合样本单独命名，不覆盖旧证据。
