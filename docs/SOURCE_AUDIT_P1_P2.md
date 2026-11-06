# P1 准入复核与 P2 资料交叉审查

日期：2026-11-06。NeMo Gym 固定版本：v0.7.0，commit `1f8afc71d45fac14872d86fe300374afa2001e7a`。Nano-Gym P1 checkpoint：`cd085d1e4234d1bf73478f767422a92c3756602a`。

## 结论与验证层次

P1 的状态、顺序、评分与基础异常行为已有 229 项本地回归，以及 Windows/Ubuntu × Python 3.11/3.12 的 CI 证据。本次补查没有发现必须阻止 P2 的 P1 行为问题。因此保留 P1 checkpoint，进入 P2，继续让这些测试约束已有行为。

上一轮主要做了 P0 契约整合、Nano-Gym 行为测试和两处 Agent/生命周期源码阅读；不应称作完整的跨资料验证。本轮补充了两份官方文档、五个源码文件和两个官方测试文件的定点交叉阅读，并把结论转为本项目的可执行反例。

这三层证据分别是：官方文档说明；固定源码与测试断言；本项目实际运行。这里没有安装完整 NeMo Gym 或运行其官方测试，也没有独立复现 E8.x，不把源码阅读写成实验结果。

## 具体参考资料与实现映射

| 来源 | 本轮核查点 | 对 Nano-Gym 的约束 |
|---|---|---|
| [Rollout Evidence 官方说明](https://docs.nvidia.com/nemo/gym/v0.7.0/observability/rollout-evidence/) | 模型 capture、agent observations 与 canonical trajectory 是不同来源/视图；关联需要明确身份 | 运行时分别记录事实；按 ID 投影；缺少信息时不猜测成功 |
| [Rollout Health 官方说明](https://docs.nvidia.com/nemo/gym/v0.7.0/evaluation/rollout-health/) | Health 不改 Reward；缺证据与明确矛盾分开；检查器只读标准轨迹 | 保留三态和只读原则，明确本项目额外的投影核对范围 |
| [simple_agent/app.py，250–341](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/responses_api_agents/simple_agent/app.py#L250) | JSON 解析失败与实际 HTTP 派发分支分开；有失败记录和模型可见反馈 | 非法 JSON：Environment 实际调用 0，执行器失败结果 1，原始请求保留 |
| [base_resources_server.py，107–137](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/base_resources_server.py#L107) | Mask 与诊断 failure_kind 正交 | 沿用 P0 有效零分/不可评分分离；Nano 选择 masked reward=None，未声称 JSON 兼容 |
| [rollout_observability.py，108–136、200–275](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/rollout_observability.py#L108) | ToolObservation 的 ID、状态与错误类型；Gap；轨迹身份约束 | Event 带来源和 ID；重复/缺失/冲突保留为 Gap，不静默合并 |
| [rollout_collection.py，503–671](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/rollout_collection.py#L503) | 从顶层 producer trajectory、ng_agent_observations 与 capture 组装轨迹；工具按 invocation/tool ID 合并 | 不把任意嵌套响应当作已接入的来源；本项目从自己的 Journal 明确投影 |
| [rollout_health.py，108–212](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/rollout_health.py#L108) | 标准轨迹、证据门控、异常检查与 verdict 优先级 | unhealthy 优先于 unobserved，不能因 findings 为空就默认 healthy |
| [test_rollout_observability.py，251–318](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/tests/unit_tests/test_rollout_observability.py#L251) | 模糊引用不猜测；冲突/未匹配引用有明确 Gap | 使用缺 ID、错 ID、跨 Episode 和重复事件反例；顺序不决定归属 |
| [test_rollout_health.py，599–650、707–720](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/tests/unit_tests/test_rollout_health.py#L599) | 投影失败/缺证据与矛盾的不同处理；非 canonical capture 明确被忽略 | 不把本项目的双输入检查描述成对 NeMo 官方 Health 的同构复现 |

## 需要明确的两个设计差异

第一，NeMo 的 HealthChecker 按设计读取已保存的标准轨迹，不重新打开原始 capture。Nano-Gym 的 `HealthChecker.check(journal_snapshot, trajectory)` 增加了 source→projection 核对，用来验证本项目的 G09。这是针对本项目问题的设计扩展。单凭输入来源不同，不能声称 NeMo 的设计有缺陷。

第二，NeMo 的健康目录也包含失败策略模型调用、token 计数等运行质量检查。Nano 当前只启用 journal_integrity、projection_coverage、correlation、lifecycle 四类证据检查，不采集 token，也不冒称执行了 NeMo 的检查目录。一个被完整记录的模型错误可以在 Nano 的证据范围内为 healthy；这不等于模型成功或对应 NeMo verdict 必然相同。

## P2 的独立实现决定

- 完整 EpisodeKey 编码为 episode_id，防止相同 capture_id 在不同 Run/Task 中混淆。
- Runtime 在 generate 前分配 invocation_id；模型失败而没有 model_call_id 时也能定位尝试。
- `tool_execution` 表示执行器处理的终局记录；是否进入业务工具分别由 dispatch/started 字段表达。解析失败不是一次真实业务执行。
- Journal 在 append 与 snapshot 时切断可变引用。Projector 是纯派生操作，Verifier 收到评分前的前缀轨迹，最终轨迹再包含 Verify/Close。
- Health 独立检查双向覆盖：已知事件不能丢；轨迹记录也不能凭空增加。它不使用 Projector 的过滤/关联函数。
- episode_end 是内存内的完成回执，包含计数与结果；无回执时完整性只能 unobserved。它不提供密码学防篡改或崩溃恢复。

## 历史研究证据

上传的聊天导出报告 E8.1/E8.2 的特定受控路径差异，并指出 E8.3 缺少可独立核验的最终终端输出。本次不据此扩大对 NeMo 所有 Harness 的结论。Nano 的非法 JSON 与投影损坏实验是本项目当前实现的独立证据；NeMo 同场景动态对照仍保留到 P5。
