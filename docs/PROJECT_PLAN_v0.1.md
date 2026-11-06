# Nano-Gym — 实施计划与学习路线 v0.1

**项目性质**：nano-vLLM 式的教学型机制复现。目标不是做另一个通用框架，而是独立实现一个真正能跑通 Task→Agent→Environment→Verification→Evidence 的 Evaluation Kernel。  
**参照**：NeMo Gym v0.7.0（固定）；Inspect AI、verifiers v1、τ²-Bench（接口与评分思想参考，不要求二进制或 API 兼容）。  
**当前状态（2026-11-07）**：P0–P5 已合入 main，整合实现提交 0123620；见 [当前交付](V0_1_DELIVERY.md) 与 [P5 验证](P5_VALIDATION.md)。教学工程与外部 NeMo 实验分别验收。[具体任务卡](PHASE_TASKS.md) 保留阶段依据与出口条件；以下原路线的示意目录不是最终文件清单。

## 1. 为什么要做、怎样算成功

之前讨论了 E2–E8.3，但所供导出缺少可独立核验的 E8.3 最终执行输出，详见合同末尾的证据说明。“读懂别人写的代码”与“自己设计可运行的系统”之间仍有差距。Nano-Gym 的学习方法为：**先提出行为与不变量 → 自己编写最小实现 → 运行负例 → 对照 NeMo Gym 原始源码 → 给出设计说明**。

完成的证据不是文件数量，而是：不看源码也能画出完整调用链、能处理业务失败/基础设施失败/测量失败、能重现实验 E8.3 的证据差异并确保本项目的标准轨迹不静默遗漏。

## 2. 最终 v0.1 交付

- `nano_gym.run(task, agent, environment, verifier) -> EpisodeRecord`：完整 Async 单进程路径；P5 固定显式评分器注入。
- 两个环境：`order_fulfillment`（State-based）、`simple_tool_call`（Action / Execution-based）。
- `ScriptedModel`：可注入合法/非法工具调用、多步计划、最终回答和模型异常。
- EventJournal + TrajectoryProjector + HealthChecker：原始事实与派生记录的分离。
- 错误结果模型：`reward=0`（有效模型失败）和 `reward=None,mask_sample=true`（不可评分）分开。
- `pytest` 回归测试组：合同中 G01–G14。
- `outputs/rollouts.jsonl`：本地回放阅读、审计、可选简易汇总。
- `docs/ARCHITECTURE_CONTRACT.md`、`docs/DECISIONS.md`、`docs/SOURCE_COMPARISON.md`：说明做了什么、没做什么、为什么。

## 3. 工作包与依赖顺序

| 阶段 | 任务 | 关键代码 | 验收 Gate | 本阶段**不做** |
|---|---|---|---|---|
| P0 · Contract | 固定 Task / Identity / Result / Events 契约 | `contracts.py` | 数据结构可序列化、私有目标未暴露、样例有效 | 正式业务逻辑 |
| P1 · Vertical Slice | 在订单环境执行两个工具并返回评分 | `engine.py`, `harness.py`, `environment.py`, `model.py`, `tools.py`, `verifier.py` | G02、G03、G04、G11、订单范围 G12；G01 在 P4 最终验收 | 网络、并行、泛化插件 |
| P2 · Evidence | 记录 Model/Tool Event，投影 Trajectory | `events.py`, `trajectory.py`, `health.py` | G05、G08、G09、G13 | 训练 Token Ledger、复杂 Message DAG |
| P3 · Reliability | Verifier Mask、Cleanup、失败终止与本地协作超时 | `engine.py`, `timeouts.py`, 故障矩阵测试 | G06、G07、G11、G14 | Crash recovery、分布式事务 |
| P4 · Second Environment | 只通过 Env 实现第二类任务 | `environments/simple_tool_call.py` | G01、G12、同一 Kernel 支持两种 Verifier | LLM Judge、外部天气 API |
| P5 · Persistence & Review | JSONL、CLI、固定 E8.3 对照、审查源码 | `cli.py`, `storage.py`, tests/docs | G10 及全部 Gate | 训练数据导出、FastAPI 部署 |

建议严格按 P0→P1→P2→P3→P4→P5 推进；P1 要尽早有一次真正 `run_episode` 输出，不要先做大量类型体系。每阶段有明确文件、测试和完成证据，失败则留在该阶段，不通过“增加更多功能”绕过。

## 4. 工作目录建议

```text
nano-gym/
├── pyproject.toml
├── README.md
├── nano_gym/
│   ├── __init__.py
│   ├── contracts.py
│   ├── engine.py
│   ├── harness.py
│   ├── model.py
│   ├── tools.py
│   ├── environment.py
│   ├── verifier.py
│   ├── events.py
│   ├── trajectory.py
│   ├── health.py
│   └── storage.py
├── tests/
│   ├── test_contracts.py
│   ├── test_order_vertical_slice.py
│   ├── test_harness.py
│   ├── test_evidence.py
│   ├── test_failure_semantics.py
│   └── test_cli_output.py
├── examples/
│   ├── order_success.py
│   └── tool_json_failure.py
├── docs/
│   ├── ARCHITECTURE_CONTRACT.md
│   ├── DECISIONS.md
│   └── SOURCE_COMPARISON.md
└── outputs/  # gitignore
```

目录是最终预期形态；内置 Environment 实际放在 `nano_gym/environments/`，使 `nano_gym*` 包发现规则能够安装它们。开发时**只创建该阶段需要的文件**。P1 从少量文件跑通纵向切片，再根据职责拆分。

## 5. 确切的首轮迭代任务

### Iteration 1 — 从唯一入口出发（P0→P1）

**你写**：`EpisodeKey`, `Task(public, private)`, `ScriptedModel`, `Environment.seed/execute/close`, `EpisodeRunner.run` 的最小版本。先让订单环境能够按 `reserve → ship` 正确完成。

**先写出预期（不用代码）**：输入 Task、模型每轮返回什么、工具状态如何变化、Verifier 的输入和分数是什么、Cleanup 有没有执行。然后再写 Python 和 pytest。

**最终需要看到的输出**：一次 `run()` 返回 `reward=1.0`，订单权威状态发货成功；另一个模型只输出“已发货”，但状态仍 `pending`，得到有效 `reward=0.0`。

**反向阅读源码**：只看 NeMo Gym `base_environment_server.py::run_request()` 和 `single_agent_turn/app.py::run()`；对比我们为何在单进程中无需 HTTP Session Cookie。

### Iteration 2 — 模型意图 ≠ 工具执行（P2）

**你写**：ToolCall 的 JSON 解析、失败 Tool Observation、模型可见错误反馈、事件记录；添加 `tool_json_failure` Script。

**必须得出**：`tool requests=1`、`tool actual executes=0`、`tool failure events=1`。模型第二次调用可以读取错误。Collector 能表示该失败而不把它理解为 HTTP 500 或业务成功。

**反向阅读源码**：NeMo Gym `simple_agent/app.py::_create_episode()` 与 `rollout_observability.py::TrajectoryToolCall`，再对照 E8.3 的实际输出。

### Iteration 3 — Trace 不能偷偷丢事实（P2）

**你写**：`TrajectoryProjector` 根据 `(episode_id, invocation_id, tool_call_id)` 关联事件；`HealthChecker` 同时读取原始 Journal 快照与投影结果，独立核对；保持 Journal 不变，故意破坏轨迹中的执行记录或精确关联 ID。

**必须得出**：缺失记录产生 `unobserved` 或明确的 `projection_missing_tool_execution` Finding；冲突产生 `unhealthy`；不能自动返回“工具成功率100%”。

**反向阅读源码**：NeMo Gym `_build_trajectory_record()` 与 Rollout Health；Inspect AI Eval Logs。

### Iteration 4 — 任务失败与评估失败（P3→P4）

**你写**：Verifier 基础设施故障路径与 Cleanup 记录，第二个简单环境，统一输出合同。

**必须得出**：工具 JSON 错误可作为有效 0 分；Verifier 自身失败返回 `reward=None, mask_sample=True`，不进入 valid-score 平均值。

**反向阅读源码**：NeMo Gym `BaseVerifyResponse.mask_sample`、`EpisodeFailure`；τ²-Bench 的 Environment/Action Scoring；Inspect AI Scorer。

### Iteration 5 — 导出与工程审查（P5）

**你写**：`storage.py` 写入 JSONL 并解析回读；以固定 Fixture 做两个环境的对照，形成源代码和行为差异清单。无需写真实训练 Loop。

**必须得出**：测试一致通过、生成可读 `rollouts.jsonl`、可以从单条记录解释模型调用次数、工具状态、分数来源和证据健康。完成一篇 `SOURCE_COMPARISON.md`，注明 v0.7.0 的具体源码路径与差异。

## 6. 必须保持的异常与评分案例

| 输入 | 期望执行 | 分数语义 | 轨迹要求 |
|---|---|---|---|
| 正确 `reserve → ship` | 实际状态发货 | 1.0 有效 | 两次工具执行及状态证据 |
| 只说“已发货” | 无状态改变 | 0.0 有效 | 不能伪造 ToolCall |
| 非法 JSON | 解析失败，工具未执行 | 按目标结果给有效 0.0 | failed / JSONDecodeError 必须可见 |
| 模型返回错误顺序 | 业务操作拒绝 | 0.0 有效 | `tool_error` 与历史保留 |
| Verifier 无法读取权威状态 | 可能已执行，但测量失败 | `None`，Mask | 保留异常原因，不假装模型错 |
| Agent 过程中超模型调用预算 | 有界终止 | 如状态可靠，仍可评分 | `stop_reason=max_model_calls` |
| `close()` 失败 | 保留先前验证结果 | 不自动改写分数 | `cleanup_failure` 独立保存 |
| 模型与工具观测不匹配 | 无法确认执行证据 | 评分是否可用由 Verifier 决定 | Health `unobserved`/`unhealthy`，不猜测 |

## 7. 环境与版本控制

- Python：Nano-Gym 在 Windows 使用项目自有 `.venv`，支持 Python 3.11+；Actions 验证 Windows/Ubuntu × 3.11/3.12。固定 NeMo 实验在独立的 Ubuntu Actions runner 使用其要求的 Python 3.13.14，Windows 负责开发与证据回读；不再把本地 WSL 安装作为项目主线，见 [CI 分工](CI_VALIDATION.md)。
- 当前教学包没有运行时第三方依赖，开发检查使用 `pytest`。外部 NeMo 实验使用其独立固定依赖；不把它们引入教学环境。核心使用标准库 `dataclasses`, `typing.Protocol`, `asyncio`, `json`。
- 首次提交固定源码参考：NeMo Gym `v0.7.0` 的 Commit；nano-vLLM / Inspect AI / verifiers / τ²-Bench 的参考 Commit。当前计划对后四者的 GitHub `main` 只是阅读，不声称固定不变。
- 每次 Milestone 结束更新 `docs/DECISIONS.md`：设计决定、替代方案、事实依据、尚未覆盖的失败案例。
- 不复制 NeMo Gym 大段代码或未经标注的测试内容。我们自己实现机制，使用源码作对照。

## 8. 本版完成定义与停止规则

**宣布 v0.1 达标的必要条件**：合同全部 G01–G14 可自动验收；两种 Environment 可通过统一 Runtime 执行；固定 ScriptedModel 可重复；异常路径不把无效奖励混入平均值；标准轨迹不静默丢弃已知工具失败；JSONL 可回读；有清晰源码对照与 Limitations。

**停止扩张规则**：不因为“有时间”增加 Ray、Docker、OpenTelemetry、Token Capture、MCP、多模型 Provider。若引入新功能，必须指出当前哪个不变量或可复现实验无法被现有系统处理。v0.1 达标后先做源码对照审查，再决定 v0.2。

## 9. 未来路线（非 v0.1 验收范围）

- **v0.2 Reliable Execution**：在 v0.1 已有状态隔离基础上扩展取消、超时、有限重试、Attempt 归属、分批执行及基本 Aggregation；具体范围另行审查。
- **v0.3 Service Boundary**：FastAPI 拆分可选，真实 Model Adapter，直接 HTTP 工具访问，协议和传输错误分类。
- **后续可选 RL Study**：认识 Prompt / Generation Token IDs、Logprobs、On-policy lineage 等训练数据要求；只做示例导出，不在没有精确 token 来源时冒称支持 VERL 或 GRPO 训练。

## 10. 原始资料与阅读点

1. [NeMo Gym v0.7.0 official Architecture](https://docs.nvidia.com/nemo/gym/v0.7.0/about/architecture/) — 边界与调用模式。
2. [NeMo Gym `simple_agent`](https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.0/responses_api_agents/simple_agent/app.py) — 模型循环、异常、工具调用。
3. [NeMo Gym Environment Server](https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.0/environment_servers/single_agent_turn/app.py) — Seed/Close/Verify。
4. [NeMo Gym Rollout Evidence](https://docs.nvidia.com/nemo/gym/v0.7.0/observability/rollout-evidence/) — 原始与标准化证据。
5. [NeMo Gym Rollout Health](https://docs.nvidia.com/nemo/gym/v0.7.0/evaluation/rollout-health/) — `healthy` / `unhealthy` / `unobserved`。
6. [Inspect AI docs](https://inspect.aisi.org.uk/tasks.html) — Task/Solver/Scorer。
7. [verifiers v1 Overview](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/v1/overview.md) — Taskset/Harness/Runtime/Trace。
8. [τ²-Bench](https://github.com/sierra-research/tau2-bench/blob/main/src/tau2/evaluator/evaluator.py) — Action/Environment/Communication 评分。
9. [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py) — 保留真实核心循环，而非复制所有工业特性。
