# P5：保存之后，哪些结论还能被复核

日期：2026-11-07。P5 开发时基于 P4 固定提交 6e9fe58；P4/P5 后续已通过 PR #4/#5 合入 main。本文解释机制；历史验证数字见 [P5 验收](P5_VALIDATION.md)，当前整合状态见 [交付入口](V0_1_DELIVERY.md)，具体字段与来源的对应关系见[正式记录拆解](EPISODE_WALKTHROUGH.md)。

## 1. 先区分三件事

能够解析 JSON，不等于保留了合法的 Episode；保留了合法 Episode，也不等于其证据完整、分数与权威依据一致。

P5 因而分为 storage、audit 和 cli。storage 检查格式与嵌套契约；audit 重新核对来源、派生视图和评分；cli 提供可从仓库外运行的入口。审计保留原记录，不执行工具、不修改分数。

## 2. 正式封套

每个完成的 Episode 占一行 UTF-8 JSONL，行尾 LF。当前写入的封套是 `nano-gym.episode/2`，读取支持 `/1` 和 `/2`，同一文件可同时包含两种记录。内部 Trajectory 继续单独使用版本 `0.1`。

| 字段 | 保存内容 | 用途 |
|---|---|---|
| task | 完整身份、PublicTask、PrivateSpec、environment_name、task_version | 固定任务和评分规则 |
| script | 名称、版本、全部 ScriptedStep/ModelDecision、反馈依赖 | 固定脚本，保留未执行的输入 |
| provenance | 包版本、implementation_version、源码 SHA256、可选 code_revision | 标识本次执行代码 |
| record | 原 EpisodeRecord，包括 None、Failure、Cleanup、Trace、Health | 保留原结论 |
| journal | 全部原始 Event 及关联 ID、seq、payload | 重建并核对轨迹 |
| authority | Verifier 入口的状态快照及实际输入 trace，或明确不可得状态 | 复核基于状态/动作的评分 |

PrivateSpec 会被保存到审计文件，但不进入 Agent API。该文件是含评分私有数据的审计产物，不应直接作为模型公开输入。

source_sha256 对包内 Python 文件按相对路径排序、规范化 CRLF 后计算。它能在仓库内和普通 wheel 安装后标识相同源码；它不是签名，也不证明数据来源真实。code_revision 是调用者声明的可选 Git revision，默认 null；包版本、实现版本与源码内容哈希始终存在，不从运行目录的任意 Git 仓库猜测版本。

## 3. 为什么在 Verifier 入口保存状态

`capture()` 将 SnapshotVerifier 注入原 EpisodeRunner。它在调用业务 Verifier 前复制已知环境的 State 和 trace，然后执行原 Verifier；Runner 自身和两个业务环境的实现不需要增加持久化分支。

例如：ship 已完成，Verifier 得 1，随后 Close 把内存状态改坏并报错。如果只保存 Close 后的 World，离线复核会看到另一种状态。P5 保存的订单快照仍是评分时的 shipped=2、closed=false，Cleanup 错误另存。

天气查询完成但返回前超时，则工具结果可能为 null；权威账本仍有成功回执。离线恢复 WeatherWorld 后可以验证目标查询已完成，不能据此宣称结果曾送达模型。

快照状态包括 available、unavailable、not_reached。后两者不制造空状态。v1 只为 OrderWorld 和 WeatherWorld 提供快照 codec；其他 State 可以继续通过原 Runner 运行，但不能假定已经具备离线评分支持。SnapshotVerifier 观察的是 Verifier 输入，要求 Verifier 遵循只读权威状态的契约。

## 4. 读取严格，审计单独进行

loads_episode/read_jsonl 重建 EpisodeKey、ExecutionSummary、VerificationResult、EpisodeFailure、EpisodeRecord、ScriptedStep、ModelDecision、ToolCall 与 Event。构造器重新执行 P0 不变量；没有用 bool()、float() 等强制转换来修复坏值。

未知封套版本、未知字段、重复 JSON key、NaN/Infinity、错误类型、空行和损坏行明确报错。JSON 行错误带文件路径和物理行号；无效 UTF-8 带路径与编码错误。文件读取是整体成功或抛错，不跳过坏行后返回一份看似完整的集合。

合法但互相矛盾的记录允许读入，再由 audit 报告。例如：分数合法地改为 0，原 Journal 却仍写 1；这种情况不是 JSON 语法错误，而是 record_outcome_binding 与评分复核不一致。

append_jsonl 在打开写入前验证待写封套、检查已有全部行，并按完整 EpisodeKey 拒绝重复。不同 run/task/attempt 下相同 capture_id 仍可分别保存。完整但无末尾换行的旧文件会补分隔换行；损坏文件不会被静默修复。

这是单写者、Episode 末尾保存的小规模教学实现。没有并发写锁、事务、fsync 或崩溃恢复承诺；I/O 中断可能留下坏行，下一次读取/追加必须显式报错。取消和关键 Journal 异常继续传播，不导出一个伪造完整的 Episode。

## 5. 离线审计具体检查什么

1. Task、Record、Journal 与权威快照的 Episode 身份，以及公开输入与 episode_start 的绑定。
2. Record 的执行摘要、评分、主 Failure、Cleanup 是否与 episode_end 一致。
3. 实际 model_output 是否是所保存脚本的输出前缀；requires_tool_results 是否已存在于同一 invocation 的模型输入 History。
4. 用原 Journal 重新投影，与保存的 Trace 比较；独立 HealthChecker 再检查 Journal/Trace，并与原 Health 对照。
5. 保存的 Verifier 输入 trace 是否对应 verify_started 时的 Journal 前缀。
6. 当前实现哈希匹配、原分数有效、快照可用且记录了对应内置 Verifier 的身份时，用该评分器恢复状态后重算完整 VerificationResult。

新版在权威快照记录 `verifier_id`。复算支持两种原生 World 类型和对应的内置评分器。自定义评分器、其他 World 类型以及旧格式记录保留原分数，评分复核为 `unobserved`。审计仍然检查其任务身份、执行和证据。Health 也从早期事件重建每次模型调用应收到的 History，与记录的模型输入全文核对。

离线审计不 seed、不 execute、不 close。它不重跑工具，也不以重新投影的结果覆盖保存视图。

| 情况 | 评分复核 | 总审计 |
|---|---|---|
| 完整成功、有效零分、或已提交后超时 | matched | 其他检查通过时 passed |
| 原 Verifier 失败并 Mask | unobserved，不重算替代原分数 | unobserved |
| admission Failure，无评分 | not_applicable | 其他检查通过时 passed |
| 1 分且原投影遗漏执行 | 分数可以 matched | failed，保留 unhealthy |
| 源码版本不同、快照缺失/不能恢复 | unobserved | 无明确矛盾时 unobserved |
| 分数与快照不一致 | mismatch | failed |

这里的 passed 表示当前启用检查下的内部一致性。Journal 和快照都在同一进程生成，没有外部可信签名；攻击者同时改写全部材料仍可能构造一致文件。不能把离线重算称为独立证明真实世界历史。

## 6. 运行入口

安装后，在任意目录运行：

```powershell
nano-gym run --environment order --scenario success --run-id study-001 --output episodes.jsonl
nano-gym run --environment weather --scenario repair-json --run-id study-001 --output episodes.jsonl
nano-gym inspect episodes.jsonl
nano-gym audit episodes.jsonl
```

也可用 `python -m nano_gym` 代替 nano-gym。四种内置脚本是 success、claim-only、invalid-json、repair-json；这是有限 fixture，不是通用配置平台。默认随机 run-id 避免重复写入；显式重复同一完整身份会报错。

退出码：0 表示运行/读取成功或全部审计 passed；audit 中出现 failed 或 unobserved 返回 1；文件/契约/参数错误返回 2。run 的退出码表示执行并保存了结果，不能替代查看 Reward。inspect 只读取原结论，不能代替 audit。

Python API：

```python
import nano_gym
from nano_gym.storage import append_jsonl

record = await nano_gym.run(task, agent, environment, verifier)
episode = await nano_gym.capture(task, script_spec, environment, verifier)
append_jsonl("episodes.jsonl", episode)
```

Verifier 保留为显式依赖，比早期三参数示意多一个参数。没有在 facade 内按环境名隐藏选择评分器；原 EpisodeRunner 接口仍可使用。

## 7. 学习验收

先预测：成功查询 Paris 后工具超时；Verifier 仍给 1；Close 再报错。保存文件中 reward、execution、cleanup_failures、权威回执分别是什么？离线 audit 会不会重新调用天气工具？

再做两个独立改动：只删除 Trace 的执行记录；只删除权威回执。前者应能保持评分 matched 但使证据审计 failed；后者应使评分 mismatch。最后说明为什么同时改写全部来源并让其一致，超出了本项目的真实性保证。

P5 当时的工程结果与隔离探针见 [P5 验收](P5_VALIDATION.md) 和 [源码对照](SOURCE_COMPARISON.md)；后续已执行的六例真实组件集成见 [R1 结果](R1_ACTIONS_RESULTS.md)。个人理解需要独立解释，不能由测试数量代替。
