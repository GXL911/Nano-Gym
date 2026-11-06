# P4：用第二个环境验证 Runtime 与评分依据

P1–P3 已合入 main，见 MERGE_RECORD_P1_P3.md。P4 从合并后的基线 5d0c631 开始，新增 simple_tool_call.py，不修改现有核心 Runtime。

## 1. 先固定具体任务

任务要求实际调用 get_weather 查询 Paris。固定数据为 Paris=rainy、Tokyo=sunny；城市名精确匹配，不使用真实网络 API。

这个任务的评分目标是完成目标城市的环境查询。最终回答是否准确复述、结果是否送达模型，是另外的能力维度，当前 scoring_rule 不将它们纳入分数。

| 模型行为 | Environment 实际执行 | 任务 Reward |
|---|---|---:|
| 正确查询 Paris | 成功，产生 Paris/rainy 回执 | 1.0 |
| 请求 get_weather，但 JSON 错误 | 未派发，无成功回执 | 0.0 |
| 成功查询 Tokyo | 工具成功，但目标城市不匹配 | 0.0 |
| 不调用工具，直接说 Paris rainy | 没有成功回执 | 0.0 |
| 成功查询 Paris，投影后来被损坏 | 权威回执仍存在 | 1.0，Evidence unhealthy |

## 2. 新环境拥有怎样的状态

WeatherWorld 每次 seed 都新建天气表副本与空回执账本。天气数据保持只读业务含义；账本记录真实完成的动作。closed 与 key 是生命周期元数据。

只有 Environment.execute 完成一次合法 lookup 才追加 WeatherReceipt。未知城市等业务失败继续由通用 Journal 记录，不伪造成功回执。重复查询可产生多个不同回执；任务允许查询其他已知城市，只要求至少一次目标查询满足规则。

返回给模型的结果是独立字典，修改它不会修改环境保存的 frozen receipt。不同 Episode 的状态、表和账本均不共享。

## 3. 不增加 Runtime 接口，怎样关联回执

现有 execute(state, name, args) 没有 ToolCall ID 参数。这里不通过列表位置猜测，而使用返回结果中的 receipt_id：

```text
ToolCall t1
  → Environment 完成查询，生成 receipt_id
  → Executor 的 execution.result.receipt_id
  → Harness 的 observation.result.receipt_id
  → WeatherWorld 中同一 receipt_id 的权威回执
```

回执本身带完整 Episode 身份、工具名、城市和结果。已有 Journal/Projector 自动保留这些结果字段和 ToolCall 关联，不需要天气专用 Runner 分支。

如果查询已完成并生成回执，但工具在返回前超时，轨迹会诚实表示返回结果未知；此 scoring_rule 仍允许 Verifier 根据权威回执确认查询已完成。它不表示模型已经收到天气结果。

## 4. Verifier 具体检查什么

weather_execution_v1 要求：固定天气表未被修改；成功回执类型、身份、唯一性、工具名和天气结果一致；至少一个属于当前 Episode 的目标城市回执存在。

因此：可读但违反受保护不变量的状态给有效 0 分；账本不可读或评分规格不合法则无法评分，由 Runtime 返回 None/Mask。closed 标志不改写业务评分。

observed_tool_intent 与 observed_target_intent 只描述 Verifier 所收到轨迹中的请求证据，不参与总分。前者表示观察到 get_weather 请求，后者表示观察到合法且匹配目标城市的参数。非法 JSON 可以前者为 1、后者为 0。

派生轨迹失败时可省略这些诊断项；权威回执仍可支持最终分数。Healthy/Unhealthy 继续由独立检查器判断，不由评分器自动改写。

## 5. 原框架资料怎样参考

固定 NeMo Gym v0.7.0 的 [example_single_tool_call/app.py](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/resources_servers/example_single_tool_call/app.py) 中，示例 Verifier 检查响应是否含名为 get_weather 的 function_call。其 [verifier fixture](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/resources_servers/example_single_tool_call/tests/verifier_cases.jsonl) 也明确给出了函数请求与纯文本的不同预期。

这是该示例的意图评分契约。本项目的 weather_execution_v1 选择实际行动回执作为成功依据，是不同的任务定义；不能直接比较数值后宣称框架优劣，也不将示例的规则泛化为 NeMo 所有环境的规则。这里阅读了固定源码和 fixture，没有运行官方测试。

## 6. P4 的架构验收

G01：订单状态型与天气动作型任务使用相同 EpisodeRunner、AgentHarness、Executor、Journal、Projector、HealthChecker 与输出契约。现有核心文件相对合并基线保持不变。

G12：同一个脚本模板在新 Episode 下得到相同业务结论；新 World、新模型游标、回执账本隔离。身份不同的两条 JSON 不要求字节完全相等。

测试还覆盖跨 Episode 回执泄漏、伪造轨迹成功但没有权威回执、天气表/回执被改坏、不可读账本、不同城市目标、预算截断和已有 P3 故障语义。

两个具体环境提供了复用证据；不据此声称任意 Agent 任务都已经具备完整适配能力。它们都是确定性教学 fixture，没有验证真实模型的自主查询能力。

## 7. 运行与学习

```powershell
.\.venv\Scripts\python.exe -m examples.p4_environment_demo
```

示例使用一个通用 run_case 函数运行两个环境，输出八个实际案例的 World、回执、EpisodeRecord 和 Journal，格式标记为 p4_diagnostic_only。

独立练习：模型一批生成 Tokyo 查询、Paris 查询，而工具预算只有 1。先预测实际回执、两个请求的轨迹、Reward 与 Health，再运行核对。

P4 当时留下的正式保存问题，现由 [P5](P5_PERSISTENCE_AND_AUDIT.md) 保存 Verifier 入口的权威快照/回执解决；尤其不能仅凭超时工具的空返回值重建已发生的查询。本阶段的诊断示例仍保留原格式，不宣称它是正式 JSONL 或崩溃恢复格式。可继续阅读[一条实际正式记录的拆解](EPISODE_WALKTHROUGH.md)。
