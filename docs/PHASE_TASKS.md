# P1–P5 具体实施卡与资料依据

这份文件细化 PROJECT_PLAN_v0.1.md 的实施任务；Architecture Contract 与 P0 已有契约继续作为边界。P0–P5 已合入 main，当前整合状态见 [V0_1_DELIVERY.md](V0_1_DELIVERY.md)。以下保留阶段实施卡与历史证据；[P2 资料审查](SOURCE_AUDIT_P1_P2.md) 区分官方文档、源码/测试阅读和本项目实测。

## 资料怎样使用

| 资料 | 本轮实际使用的内容 | 适用边界 |
|---|---|---|
| `nano_gym/contracts.py`、四个 P0 测试文件 | 原样复用身份、ModelDecision、评分有效性、EpisodeRecord XOR | 构造器测试不证明 Runtime 或证据完整性 |
| `docs/ARCHITECTURE_CONTRACT_v0.1.md` | 职责、串行批次、私有目标隔离、生命周期、G01–G14 | P1 只完成对应部分，不能提前宣布全合同通过 |
| `docs/P0B_DESIGN_NOTE.md` | 请求与执行分离；批次参数固定但 World 更新 | 旧阶段状态属于历史记录 |
| `docs/P0C_DESIGN_NOTE.md`、P0D 说明 | 有效零分、无法评分、独立 Cleanup、无伪造证据 | 不引入通用分数组合公式 |
| 用户上传的 `ChatGPT_Nano-Gym-P0到P1接续_20261106-1659.md` | 独立模型游标、new_episode/tool_schemas 故障、受保护字段、学习方式 | 聊天导出是历史讨论；旧 ZIP、14 项局部测试和 E8.x 不作为本次实测 |
| 本聊天 2026-11-06 的仓库审查 | 预算耗尽仍可正分、独立 HealthChecker、验证前轨迹、打包路径 | 新的实现决定写入 DECISIONS.md，而非伪装为原有实现 |
| NeMo Gym 固定 commit `1f8afc71d45fac14872d86fe300374afa2001e7a` | 本轮重读 simple_agent/app.py 的 JSON 解析与工具反馈；single_agent_turn/app.py 的会话、验证、清理边界 | 本轮是源码对照；没有重跑 NeMo E8.x，也没有复制其 HTTP 实现 |

## P1：订单执行闭环（已建立 checkpoint）

目标：独立的 ScriptedSession 与 OrderWorld，通过真实工具更新业务状态，并由独立 Verifier 评分。

四个小单元：

1. 固定行为：库存 5、数量 2；reserve 后 `(3,2,0,reserved)`；ship 后 `(3,0,2,shipped)`。重复操作幂等；顺序错误不自动回滚。
2. 实现部件：model.py、environment.py、tools.py、environments/order_fulfillment.py。先使用具体状态理解对象引用，再解释 Protocol。
3. 连接 Episode：harness.py、verifier.py、engine.py；run 返回现有 EpisodeRecord；run_detailed 提供教学检查信息。
4. 反例与交付：tests/test_p1_runtime.py、示例、学习说明和 CI。保留全部 P0 回归，检查实际 History 和边界输出。

必须验收：真实发货 1.0；只声称成功 0.0；错误 JSON 不派发且可修复；部分批次预算；预算后有效正分；模型/Schema 初始化异常；未知工具与白名单；Verifier 故障 Mask；Close 不覆盖结果；World 与游标隔离；受保护字段不能偷偷改变。

Gate：G02/G03/G04/G11、订单范围 G12。G05 的不派发、G06/G07 的基础故障语义已测试，但事件完整性、系统故障矩阵与健康组合仍留给后续阶段。G01 需要第二环境，不能在 P1 验收。

学习验收：先阅读 P1_WALKTHROUGH.md 的状态表，再独立预测错误顺序与预算截断；工程通过不代替个人理解验收。

## P2：Evidence Integrity（已合入 main）

目标：每条已知执行事实在标准轨迹中有准确表示或明确 Gap；由独立检查发现遗漏。

1. events.py：定义 Event 与 append-only Journal；使用完整 EpisodeKey 作用域；Runtime 在模型调用前分配 invocation_id；分别记录模型输出、全部请求、解析结果、实际派发/返回、Verify、Close。
2. trajectory.py：按 `(episode_id, invocation_id, tool_call_id)` 关联，保留 source_event_id；明确 not_executed 与 execution_unobserved 的差异；重复/冲突不能静默合并。
3. 生命周期：Harness 后从 Journal 前缀生成验证前轨迹；Verify/Close 后再生成最终轨迹。两个视图均为纯投影，不修改原始来源。
4. health.py：输入 Journal 快照与 Trajectory；独立检查覆盖、身份、状态、error_type。明确错误判 unhealthy；证据不足判 unobserved；充分且一致才 healthy。

反例：Journal 不动，删除投影执行记录；保持条数但交换 ID；保留事件 ID 但改写错误为成功；请求存在却无可信回执；非法 JSON 的失败事实完整保存。

验收：G05/G08/G09/G13；解析失败可以是有效零分且证据 healthy。不能用未观测推断“没有副作用”；不能证明 instrumentation 范围外的行为不存在。Projector/HealthChecker 自身失败不得回退成 healthy。

资料：Architecture §6；上传记录的 E8.1/E8.2/E8.3 研究线索；固定版本 rollout_observability.py/rollout_health.py 在开发此阶段时重新阅读。历史 E8.3 输出仍待补核。

本轮实际实施和反例见 [P2_VALIDATION.md](P2_VALIDATION.md)。NeMo Health 按设计只读 canonical trajectory；Nano 的 Journal/Trace 双输入属于本项目的额外完整性检查，详见资料审查。

## P3：Reliability（已合入 main）

目标：系统化验证失败时哪些状态、分数与证据仍可相信。

1. 为 admission、seed、Session、Schema、generate、解析、执行、verify、close 做故障注入表。
2. 每行检查真实 State、调用计数、结果通道、是否评分、是否尝试 Close。
3. 验证 completed+0+healthy、incomplete+1+healthy、completed+None+healthy、completed+1+unhealthy，以及附加 cleanup_failure 后结果保持。
4. 若加入超时，只用确定性本地协作取消的假工具；明确副作用未知，不加自动重试。取消传播与记录返回的边界单独说明。

验收：G06/G07/G11/G14；P1 的基础异常测试继续保留。调用预算限制次数，不代表单次 await 的墙钟上界。

资料：P0-C/P0-D；上传记录的 E2/清理与副作用讨论；NeMo 固定版本 episode_types.py、rollout_outcomes.py、生命周期实现。与本地控制模型不同的远程能力如实列为简化。

实际完成内容见 [P3_RELIABILITY.md](P3_RELIABILITY.md) 与 [P3_VALIDATION.md](P3_VALIDATION.md)。故障矩阵新增 69 项检查，并修复 Journal 写入失败可能跳过 Close 的两条路径。局部超时默认为 None；外部取消继续传播，不制造完整记录。

## P4：第二环境（已合入 main）

目标：固定天气表的动作型任务，与订单共用核心 Runtime。

1. 新增 nano_gym/environments/simple_tool_call.py；固定 Paris/Tokyo 数据，无真实 API。
2. Environment 仅在真实 execute 时生成按 Episode/ToolCall 关联的执行回执；Verifier 检查目标城市的实际成功查询。
3. 固定 scoring_rule：目标查询真实成功且结果匹配得 1.0；可靠确认未满足得 0.0；权威行动依据不可得则 Mask。意图分量只作精确定义的诊断。
4. 对照正确查询、非法 JSON、查询错误城市、无工具但猜对、真实成功但投影被破坏。

验收：G01/G12。新增 Environment、Verifier、Fixture 即可运行；若需业务专用 Runner 分支，先修正抽象再重新验收两个环境。

资料：Architecture §8 的动作型环境、P2 验证前证据接口、固定版本 NeMo example_single_tool_call 源码与 fixture。其他框架的按需对照留在 P5 固定来源后处理。

本轮主要核查固定 NeMo example_single_tool_call 及其 verifier fixture，并明确意图评分与本项目行动回执评分的任务定义不同。实际实现、回执关联、G01/G12 与边界见 [P4_ACTION_SCORING.md](P4_ACTION_SCORING.md) 和 [P4_VALIDATION.md](P4_VALIDATION.md)。未修改核心 Runtime，τ²-Bench 不作为本轮已执行的复现实验。

## P5：保存、运行入口与源码对照（已合入 main）

目标：另一个人可按 README 独立安装、执行、回读并审计结果。

1. storage.py：每 Episode 一条 JSONL 封套，保存 EpisodeRecord、原始 Journal、schema_version、任务/脚本/代码版本。回读时重建嵌套类型并重新验证契约。
   若承诺独立复核现场状态评分，应明确保存必要的权威快照/回执；不能仅凭超时的空工具返回重建已发生动作。
2. 保真检查：None 不变 0；IDs、error_type、Cleanup、Gap、Health 保留；损坏行/未知版本显式报错。Episode 末尾保存不承诺崩溃恢复。
3. cli.py：少量内置 fixture 的选择与执行；仓库外目录完成两个环境的安装运行与回读。无需配置平台或通用 Registry。
4. SOURCE_COMPARISON.md：对固定 NeMo 版本逐项记录机制、差异、源码位置与同场景实测。E8.3 若继续作为实测对照，发布前补齐真实输出，否则收窄声明。

验收：G10 及全部 G01–G14；最终安装验证、统一 CLI、源码对照与限制说明齐全。达到条件后冻结 v0.1，再判断下一版本。

实际实现见 [协议与学习说明](P5_PERSISTENCE_AND_AUDIT.md)、[P5 验收](P5_VALIDATION.md) 和 [固定源码对照](SOURCE_COMPARISON.md)。保存 Verifier 入口的权威快照而非 Close 后 World；公开 facade 使用显式 verifier 参数。P5 首轮 421 项是原提交的历史结果；整合修复后教学冻结为 425 项，加入两项 R1 记录器检查的 main 为 427 项。P4/P5 已合并、v0.1.0 已固定。NeMo 后续已完成真实组件的六例集成实验，范围与路径差异见 [R1](R1_ACTIONS_RESULTS.md)；这仍不是完整官方套件运行，也不补认证历史 E8.3。

## 每阶段提交时保留的三类成果

- 工程证据：源码、运行命令、真实输出、回归结果、commit。
- 理解证据：由学习者独立解释调用链、状态和错误路径，当前尚未验收。
- 研究证据：具体预测、反例、输出及结论边界；不将实现正确性自动升级成新颖研究主张。
