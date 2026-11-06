# P0–P5：完成判断、阅读顺序与独立验收

审查日期：2026-11-07；工程证据基线：`c9ab11f`。本文是整合阅读入口，不修改各阶段固定提交的原始验证结果。

## 1. 这个项目可以结束了吗

**教学 v0.1 的工程范围可以收口；个人学习尚未验收。** P0–P5 已合并，`v0.1.0` 固定在 `119674f`。冻结版本有 425 项回归；整合 R1 记录器后的 main 有 427 项。两个环境、普通 wheel 安装、JSONL 回读和离线审计均有实际证据，见[交付入口](V0_1_DELIVERY.md)。

外部研究问题也已按[六例协议](NEMO_E83_INTEGRATION_PROTOCOL.md)执行并收口：[R1](R1_ACTIONS_RESULTS.md) 支持固定版本、两条具体路径下的工具证据保留存在路径差异。它没有运行完整官方测试套件，没有验证真实模型能力，也没有找回历史 E8.3 的原始输出。这些限制不阻止本教学版本结束。

文档已经覆盖核心规则、设计原因、反例与工程验证，但不能把它称为每一行源码都从零讲解的教材。尤其是：没有学习者逐阶段的独立作答记录，也没有证据证明读者能迁移到陌生任务。下一步应使用已有系统做理解验收，无需为了宣布结束再增加 P6 或服务部署。

## 2. 逐阶段文档审查

| 阶段 | 已有讲解与判断 | 本次补齐/澄清 | 仍需学习者完成的验收 |
|---|---|---|---|
| P0 | 不变量和负例充分；P0-A 缺少单独入门，C/D 主要是英文设计记录 | 新增[中文基础](P0_FOUNDATIONS.md)，串起身份、请求、有效性、结果通道及 Python 前提 | 独立判断一组对象为何合法/非法，解释 0 与 None |
| P1 | 状态手算、同对象串行执行、错误顺序和预算区别讲得较连贯 | 区分 P1 checkpoint 与当前有 P2 证据的整合版 | 从新脚本预测状态、计数、History 与分数 |
| P2 | 非法 JSON 到 Journal、投影和破坏检出的链条具体 | 在[正式记录拆解](EPISODE_WALKTHROUGH.md)连接到 P4/P5 的真实保存字段 | 保持条数交换 ID，解释为何仍应被发现 |
| P3 | 状态副作用、超时、Mask、Cleanup 和取消边界清楚 | 更正“P4/P5 尚未实现”的旧表述；强调返回记录与取消传播不同 | 独立推理提交后超时、Close 再失败的组合 |
| P4 | 回执桥接、意图与动作评分区别、同 Runtime 复用有说明 | 连接到已实现的 P5 保存方式 | 目标城市在未执行尾请求中时，预测回执与分数 |
| P5 | 封套、评分时快照、严格读取、离线检查和退出码有说明 | 补实际记录的字段→事件→权威状态→审计映射 | 区分解析成功、分数匹配、证据健康和审计通过 |

“已有讲解”表示可以找到机制与依据，不表示每个帮助函数、类型语法、异常分支都已逐行讲透。本次做的是可连续阅读的收口，不是一次性重写所有阶段记录。

## 3. 先建立一张调用地图

```text
Task（公开输入 + 私有评分目标 + 完整身份）
  → EpisodeRunner：接纳、seed、建立独立 State
  → ScriptedModel.new_episode：建立本轮独立 Session/游标
  → AgentHarness：把 PublicTask、History、可见工具交给 generate
  → ModelDecision：工具请求批次，或最终文本
  → ToolExecutor：解析、校验、派发；产生 Observation
  → Environment：可能改变权威状态；Observation 回到 History
  → Harness 停止：形成 ExecutionSummary
  → Journal 前缀投影：形成 Verifier 实际收到的 trace
  → Verifier：根据 PrivateSpec 和权威 State 评分
  → finally Close：关闭资源，独立保留 Cleanup 故障
  → Journal 终局、最终投影、HealthChecker、EpisodeRecord
  → capture 封套、JSONL 写出与回读、离线 audit
```

这张图画的是已成功 seed 的主路径。admission/seed 失败、外部取消、关键 Journal 写入错误各有返回或传播边界，不能用它推断所有异常都一定返回完整 Episode。`capture` 内部在 **Verifier 入口**保存状态，不是在链条最后才读取 Close 后状态。

模型只收到公开面；完整 `Task` 不能直接交给模型。Journal 是运行时事实记录，Trace 是派生表示，权威 World/回执用于业务评分。它们是不同对象，即使某些字段相同也有不同用途。

## 4. 按四步学习每一个 P

每一单元都先写预测，再定位源码，运行反例，最后改变一个条件独立作答。建议先读主机制，遇到异常再展开分支；无需按文件名顺序逐页读完整仓库。

### P0：先知道每个对象允许表达什么

入口：[P0 中文基础](P0_FOUNDATIONS.md)。源码：[contracts.py](../nano_gym/contracts.py)。原设计：[B](P0B_DESIGN_NOTE.md)、[C](P0C_DESIGN_NOTE.md)、[D](P0D_DESIGN_NOTE.md)。

1. A：写两个 `capture_id` 相同而完整身份不同的 EpisodeKey，说明存储如何区分。
2. B：分别构造最终回答、两个有序请求、非法 JSON 请求；解释构造成功为何还未执行工具。
3. C：比较有效零分与不可评分；手算只在有效样本上聚合时的分母。
4. D：画出 Verification/Failure 的 XOR；把 Cleanup 与主结果放在不同位置。

出口：不用运行 Agent，也能判断对象的表达是否合法。构造器不会替你证明状态真实、证据完整或任务成功。

### P1：真实状态怎样被更新

入口：[订单状态与工具顺序](P1_WALKTHROUGH.md)。证据：[P1 验证](P1_VALIDATION.md)。

1. 手算 `5/0/0/pending → 3/2/0/reserved → 3/0/2/shipped`。
2. 在 [order_fulfillment.py](../nano_gym/environments/order_fulfillment.py) 找 `OrderWorld` 与 `OrderEnvironment.execute`；在 [model.py](../nano_gym/model.py) 找模板与 Session 游标的分离。
3. 在 [harness.py](../nano_gym/harness.py) 找串行 `await`、全部请求记录、预算检查、Observation 入 History；在 [tools.py](../nano_gym/tools.py) 找解析与派发的分界。
4. 在 [engine.py](../nano_gym/engine.py) 找 seed、Verify、Close；比较真实发货、假声称、错误顺序与部分批次。

出口：解释为何“两个请求”不等于“两次成功执行”，以及为什么执行 incomplete 仍可能有有效 1 分。

### P2：失败事实怎样成为可核对证据

入口：[非法 JSON 证据链](P2_CHAIN_WALKTHROUGH.md)。证据：[P2 验证](P2_VALIDATION.md)。

1. 在 [events.py](../nano_gym/events.py) 找完整身份、Event、写入快照；区分 `invocation_id` 与模型返回的 `model_call_id`。
2. 顺着 Harness/Executor 找 request、processing、dispatch、execution outcome、Observation 的写入边界。
3. 在 [trajectory.py](../nano_gym/trajectory.py) 找按 ID 关联与 Gap；验证前前缀与最终视图不能混为一份。
4. 在 [health.py](../nano_gym/health.py) 找双向核对；Journal 不动，只删除或交换投影中的来源引用。

出口：解释任务失败为何仍可 healthy；“没有可信执行终局”与“已知终局被投影遗漏”有什么区别。

### P3：出错后哪些结论仍然成立

入口：[可靠性规则](P3_RELIABILITY.md)。证据：[P3 验证](P3_VALIDATION.md)。

1. 对每个场景分别写 State、Execution、Reward/Mask、Cleanup、Evidence，而非只写一个“成功/失败”。
2. 在 [timeouts.py](../nano_gym/timeouts.py) 与调用点找协作超时；区别本地期限到期与被调用方自己的 TimeoutError。
3. 在 `EpisodeRunner.run_detailed/_close` 找清理保护；理解为什么写 close_started 失败不能阻止实际 Close。
4. 对照[故障矩阵示例](../examples/p3_fault_matrix.py)：21 种场景 × 两种 Close，共 42 条摘要。取消是单独的传播语义。

出口：能区分“动作提交”和“工具按时返回”；能解释 Mask、Cleanup 与异常传播，且不假定自动回滚或重试。

### P4：核心接口是否真的能复用

入口：[动作评分与回执](P4_ACTION_SCORING.md)。证据：[P4 验证](P4_VALIDATION.md)。

1. 在 [simple_tool_call.py](../nano_gym/environments/simple_tool_call.py) 看新 World、固定表、回执账本与 Verifier。
2. 跟踪返回的 `receipt_id` 如何通过原 Execution/Observation 字段关联回权威回执；无需改核心 Runtime。
3. 比较正确城市、错误城市、只猜对、非法 JSON 与完成后超时；只按固定动作评分规则判断。
4. 比较订单与天气是否使用同一 Runner/Harness/Executor，而非仅看两个示例都能输出 JSON。

出口：能解释同样 reward=1 可能来自不同任务规则，不能据此宣布框架优劣。

### P5：别人怎样回读并检查你的结论

入口：[保存与审计](P5_PERSISTENCE_AND_AUDIT.md)，接着读[实际记录拆解](EPISODE_WALKTHROUGH.md)。证据：[P5 验证](P5_VALIDATION.md)。

1. 在 [api.py](../nano_gym/api.py) 看显式 Verifier 注入，以及 `SnapshotVerifier` 在什么时刻复制状态。
2. 在 [storage.py](../nano_gym/storage.py) 看封套类型、严格解码、完整身份去重；回读重新执行 P0 不变量。
3. 在 [audit.py](../nano_gym/audit.py) 逐项找来源绑定、重投影、健康核对、验证前缀与受限重算；这里不执行工具。
4. 在 [cli.py](../nano_gym/cli.py) 比较 run、inspect、audit 及退出码；用实际文件核对，不能把 inspect 当审计。

出口：拿到一条记录，就能回答请求、实际处理、派发、评分依据、原健康与审计结论；也能指出内部一致性不能证明外部历史真实性。

## 5. Windows 上怎样核对

在按 README 安装好的仓库中运行。示例可能输出较长 JSON，应保存后逐字段阅读。P1–P4 是教学诊断，P5 才写正式封套。

```powershell
.\.venv\Scripts\python.exe -m examples.p0c_demo
.\.venv\Scripts\python.exe -m examples.p1_order_demo
.\.venv\Scripts\python.exe -m examples.p2_evidence_demo
.\.venv\Scripts\python.exe -m examples.p3_fault_matrix
.\.venv\Scripts\python.exe -m examples.p4_environment_demo
.\.venv\Scripts\python.exe -m examples.p5_persistence_demo
```

本地开发与回读使用 Windows；跨系统和固定 NeMo 集成使用 [Actions](CI_VALIDATION.md)。不需要先安装本地 WSL 或完整 NeMo 才能学习这些机制。

## 6. 最后的独立验收与停止规则

先在不看输出的情况下写三张预测表，再运行或用测试材料核对。每张都回答：状态/回执、请求与处理次数、停止原因、Reward/Mask、Cleanup、Health、离线审计，以及依据在哪一条记录。

| 题目 | 要验证的迁移能力 |
|---|---|
| A：先 ship→reserve，下一轮再 ship；模型预算 2，工具预算分别取 3 和 2 | 固定批次参数、状态顺序、两类预算 |
| B：同一批次依次请求 Tokyo、Paris；工具预算只有 1 | 请求与真实动作、目标规则、未执行尾请求 |
| C：Paris 查询已提交，返回前超时，Verifier 可读，Close 也失败；再单独改成 Verifier 超时 | 执行、测量、清理和证据的独立性 |

最后复制 C 的**正式保存对象**，分别只删 Trace 工具行、只删权威回执，保持其他来源不变。说明哪些检查应发现矛盾；修改涉及多个互相绑定字段时，不要预设只会失败一项检查。原始文件保留。

通过标准：每个关键判断能指出来源，遇到未知能明确说未知；改变条件后能说明哪几项变化、哪几项保持。不要求背诵函数名，也不按测试总数评分。若某题解释不清，只回到对应 P 的那条机制，不再从 P0 重启整个工程。

完成这次独立验收后，可以把“教学工程完成”和“个人掌握已验收”分别记录。没有发现新的合同缺口时，本版本停止扩张。真实模型、分布式部署或训练数据能力只有在有新的明确问题时另立项目范围。
