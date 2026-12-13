# 拆解一条实际记录：非法 JSON、修正、回执与离线审计

本例于 2026-11-07 在 Windows 实际执行，使用 `c9ab11f` 的 Nano-Gym 包实现。场景为 weather/repair-json，固定任务是实际查询 Paris。它把 P0 的数据契约、P1 的执行主干、P2 的证据、P4 的回执和 P5 的文件连接起来；本例没有注入 P3 超时，超时分支在后面的对照中单独讨论。

## 1. 先运行，再从文件找依据

在已按 README 安装的仓库根目录执行。每次使用新目录，避免把同一完整身份重复追加到旧文件：

```powershell
$studyDir = Join-Path (Get-Location) ("study-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $studyDir | Out-Null
$episodeFile = Join-Path $studyDir "weather-repair.jsonl"
.\.venv\Scripts\python.exe -m nano_gym run --environment weather --scenario repair-json --run-id doc-review-20261107 --output $episodeFile
.\.venv\Scripts\python.exe -m nano_gym inspect $episodeFile
.\.venv\Scripts\python.exe -m nano_gym audit $episodeFile
```

实际结果是 `execution=completed, stop_reason=final_answer, model_calls=3, tool_calls=2, reward=1.0, measurement_valid=true, mask_sample=false, health=healthy`。audit 为 passed，score 为 matched。`inspect` 会打印完整已保存记录，篇幅较长；它不独立检查记录。

本次实际文件包含 24 条 Journal 事件，JSONL SHA256 为 `6e6d3191360c488d6fb31c3825a23d85913823b9a78cda2a23193f401b550903`；包源码身份为 `7c4f689d5186302ce623e6c1446a42f0a07b6fb844e75f8356d1edd47d00d336`。文件哈希定位本次材料，不要求其他 Python 版本或不同身份生成字节完全相同的文件。

这不是模型自主学会纠错：脚本预先规定了错误请求、修正请求和最终回答，并检查所需反馈是否进入后续模型输入。运行证明的是 Runtime 的反馈、执行和记录路径。

## 2. 封套各字段分别回答什么

本例原始记录使用 `nano-gym.episode/1` 封套。当前 CLI 运行会生成 `/2`，顶层七个字段相同，评分时快照新增 `verifier_id`。原始 `/1` 仍能读取，当前版本保留原分数并将其评分复核标为 `unobserved`。

| 字段 | 在本例查什么 | 关联源码 |
|---|---|---|
| task | 完整 Episode 身份；公开 Paris 查询任务；私有动作评分规则 | [fixtures.py](../nano_gym/fixtures.py)、[contracts.py](../nano_gym/contracts.py) |
| script | 三个决策及反馈依赖；未执行输入也应保留 | [model.py](../nano_gym/model.py)、[storage.py](../nano_gym/storage.py) |
| provenance | 包/实现版本、规范化包源码哈希，可选声明的 Git revision | `storage.current_provenance` |
| record | 停止原因、分数、Cleanup、最终 Trace、原 Health | [engine.py](../nano_gym/engine.py) |
| journal | 运行时的原始事件、顺序和关联 ID | [events.py](../nano_gym/events.py)及实际写入点 |
| authority | Verifier 入口的 WeatherWorld 和输入 trace | [api.SnapshotVerifier](../nano_gym/api.py) |
| schema_version | 封套协议版本，与内部轨迹版本分别定义 | `storage.loads_episode` |

文件包含 PrivateSpec，但模型输入只含公开任务、工具 schema 与 History。这是审计产物，不能直接把整行作为模型公开上下文。

## 3. 第一次非法请求如何留下四条事实

本例完整 episode_id 为 `episode:["doc-review-20261107","weather","weather-Paris","r0",0]`。下表 eN 是完整 event_id 的 `#eN` 后缀缩写；代码关联时不使用缩写。

| 事件 | 事实 | 为何需要单独保存 |
|---|---|---|
| e4 model_call | Runtime 的 `invocation_id=model-1`，第一次 generate 的输入 | 模型尚未返回，也能记录尝试 |
| e5 model_output | `model_call_id=bad-action`，请求 `bad-json`，参数 `{invalid` | 原始模型输出不能因参数错误消失 |
| e6 tool_requested | Harness 接受这条请求事实 | 请求仍不等于派发 |
| e7 tool_processing | Executor 开始处理 `bad-json` | 此时处理计数消耗 1 |
| e8 tool_execution | failed_invalid_arguments / JSONDecodeError；dispatch=false、execution_started=false | 这是执行器的失败终局，不是成功业务执行 |
| e9 tool_result | 错误 Observation 回到 Harness，并进入 History | 下次 generate 可以看见失败反馈 |

第一次请求没有 tool_dispatch。原始参数由 P0 ToolCall 保存，解析由 P1 Executor 执行，P2 Journal 记录各边界。一个请求对应多条事件，不能把事件条数当工具执行次数。

在 `record.trajectory.tool_calls` 中，第一行用 request_event_id、processing_event_id、execution_event_id、observation_event_id 分别指向 e6/e7/e8/e9。`invocation_id=model-1`、`model_call_id=bad-action` 和 `tool_call_id=bad-json` 各有不同作用。

## 4. 第二次调用为何可以修正

e10 的第二次 model_call 保存了实际输入 History：初始公开任务、第一次 assistant 请求，以及带 JSONDecodeError 的 tool Observation。e11 才返回 `model_call_id=repair`，请求 `tool_call_id=weather`、参数 `{"city":"Paris"}`。

后续是 e12 tool_requested → e13 tool_processing → e14 tool_dispatch → e15 tool_execution → e16 tool_result。只有这条请求真的调用 Environment，生成一个 Paris/rainy 回执。

成功执行结果中的 receipt_id，与 `authority.data._receipts[0].receipt_id` 相同；本例尾缀为 `#weather-1`。回执还包含完整 Episode 身份、工具名、城市和天气。Verifier 不靠“第一个工具对应第一个回执”的位置猜测，也不靠最终文本证明查询发生。

e17 是第三次 generate，e18 返回最终文本。由此得到：

| 数量 | 本例数值 | 含义 |
|---|---:|---|
| model_calls | 3 | 错误请求、修正请求、最终回答三次生成尝试 |
| tool_calls | 2 | 两条进入 Executor 的请求，包含解析失败 |
| tool_dispatch 事件 | 1 | 只有合法 Paris 请求越过派发边界 |
| 权威成功回执 | 1 | 实际完成了一次查询 |

最终目标已完成，所以第一轮错误不会强制最终 reward=0。错误事实仍留在 Journal 和 Trace 中。

## 5. 评分时快照为什么显示 closed=false

e19 是 Agent 停止，e20 是 verify_started。`SnapshotVerifier` 在业务 Verifier 入口复制权威状态和已生成的验证前 trace；本例快照的 trace 包含 e20 以前及 e20 的前缀，没有之后的 Verify/Close 结果。

实际 `authority.status=available`、`state_type=weather_world/1`；data 中有固定表 Paris=rainy、Tokyo=sunny，一个成功回执，以及 **closed=false**。随后 e21 写入验证结果 1 分，e22/e23 记录 Close 开始和成功，e24 封存 Episode。最终 Record 的轨迹包含完整生命周期。

因此 closed=false 并不表示忘记 Close，而是说明保存的是评分时状态。若把 Close 后状态冒充 Verifier 当时的输入，离线重算就会改变证据时间点。

本例最终结果的字段摘录如下。这里只挑选实际字段形成阅读摘要，**不是可独立回读的完整封套**：

```json
{
  "execution": {"status": "completed", "stop_reason": "final_answer", "model_calls": 3, "tool_calls": 2},
  "verification": {"reward": 1.0, "measurement_valid": true, "mask_sample": false},
  "cleanup_failures": [],
  "evidence_health": {"verdict": "healthy"},
  "authority": {"status": "available", "state_type": "weather_world/1", "data": {"closed": false}}
}
```

## 6. 离线审计到底复核了什么

`read_jsonl` 先按严格协议重建嵌套类型，重新执行 P0 不变量。`audit_episode` 再核对完整身份、公开输入、Record 与终局事件、脚本与真实模型输出、反馈与实际 History；从 Journal 重建 Trace，独立检查来源/视图与原 Health；最后在实现哈希匹配且原测量有效时，用保存的权威快照和验证前 trace 重算评分。

本例 12 个启用检查均 passed，score.status=matched。audit 没有重新发天气请求，也没有把原文件中的分数覆盖成重算结果。passed 说明当前检查下内部一致，不是对外部历史的签名认证。

复制保存对象并做两个独立破坏时，应分开看评分与证据：

| 只改动什么 | 评分重算 | 审计为什么失败 |
|---|---|---|
| 清空最终 Record 的 Trace 工具行，保留 Journal 与 authority | 可仍 matched | 已知来源缺失；重投影不一致，原 Health 也不再匹配 |
| 清空 authority.data._receipts，其他字段保留 | mismatch | 权威目标动作不再满足原分数，评分复核矛盾 |

不要把这些修改保存回原文件。本次文档审查已实际运行这两个独立破坏：第一种 score=matched、Health=unhealthy、audit=failed；第二种 score=mismatch、Health=healthy、audit=failed。第二种 healthy 只说明原 Journal/Trace 未损坏，不说明被改过的权威快照仍与分数一致。

## 7. 怎样把 P3 接入这条链

本例的合法工具按时返回且 Close 成功；不能把它当作超时实验。对照 [P3 规则](P3_RELIABILITY.md)、[P5 故障案例](P5_VALIDATION.md)，再改变条件：查询已产生回执，但返回前超时。

此时处理失败不自动撤销回执；当前天气动作规则仍可由 Verifier 给有效 1 分，Execution 则为 failed。再增加 Close 异常，只追加 Cleanup；再把 Verifier 改成不可用，原测量应 None/Mask，离线审计不能悄悄替它补成 1。具体组合应先独立预测，再核对对应测试，不能仅由本正常记录推断。

理解验收：不看上文，重画“模型请求→Executor→Environment 回执→Verifier→Close→保存→audit”，并在每个箭头写出一个可核对字段。能说明哪个事实仍未知，比只记住最终 1 分更重要。完整阶段学习入口见 [LEARNING_PATH.md](LEARNING_PATH.md)。
