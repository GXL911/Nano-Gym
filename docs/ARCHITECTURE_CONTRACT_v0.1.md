# Nano-Gym v0.1 — Architecture Contract

**状态（2026-11-07）**：P0–P5 已合入 main，合并实现提交 0123620；当前入口为 [V0_1_DELIVERY.md](V0_1_DELIVERY.md)。G01–G14 证据见 [P5_VALIDATION.md](P5_VALIDATION.md)，源码与实验范围见 [SOURCE_COMPARISON.md](SOURCE_COMPARISON.md)。历史阶段文档保持各自验证时刻的状态。单进程教学运行系统不提供生产级恢复。
**目标**：教学型、单进程、可审计的 Agent Evaluation Runtime；保留 NeMo Gym 的关键运行机制，不承诺与其 API/JSON 兼容。  
**对照基线**：NVIDIA-NeMo/Gym `v0.7.0`，预期 commit `1f8afc71d45fac14872d86fe300374afa2001e7a`（本地实现前执行 `git rev-parse v0.7.0^{commit}` 核对）。  
**源材料**：NVIDIA NeMo Gym 官方架构、`episode_types.py`、`base_environment_server.py`、`environment_servers/single_agent_turn/app.py`、`responses_api_agents/simple_agent/app.py`、`rollout_observability.py`、`rollout_collection.py`、`base_resources_server.py`、`rollout_outcomes.py`；Inspect AI Task/Solver/Scorer；verifiers v1 Taskset/Harness/Trace；τ²-Bench Environment/Action/Communication Scoring。

## 0. 目的、范围和不可误解之处

本合同不是大型 NeMo Gym 的简化复制，也不是订单任务脚本，而是规范一个**最小但真实的垂直运行系统**。入口为 `await nano_gym.run(task, agent, environment, verifier)`，出口为 `EpisodeRecord`。P5 将 Verifier 保留为显式依赖，修正早期三参数示意。真实的运行机制包括：任务输入、状态初始化、模型生成、工具调用/反馈、任务验证、结构化记录、证据检查、资源释放。

**必须实现（v0.1）**：确定性 ScriptedModel、异步 Agent Loop、两个可替换 Environment、每 Episode 独立 State、独立 Verifier、结构化 Event Journal、标准 Trajectory Projection、固定模型调用/工具调用预算、区分任务失败与不可评分、JSONL 导出、pytest 负例。

**明确不实现（v0.1）**：多服务 FastAPI 部署、真实在线 LLM、Ray/Slurm、GPU 推理、训练 Token IDs/logprobs、DAG Trace、沙盒任意代码执行、真实网络重试、生产级 exactly-once、进程崩溃恢复、多 Agent 并行、MCP、OpenTelemetry、复杂适配器。

### 设计原则
1. **一条实际调用链**优先于众多抽象类：先有一个完整可执行的 `run()`。
2. **执行、评分、证据健康互相独立**。完成调用不等于得到正分；正分不证明工具真正执行；记录可用不证明任务成功。
3. **模型可见数据与评分私有数据隔离**；Verifier 可以读取权威状态，但 Agent 只拿公开任务与工具返回。
4. **以明确 ID 连接证据**；不可根据文本相似度、时间戳或列表位置猜测归属。
5. **不凭空推断缺失事实**；不确定状态显式写 `unknown`、`null` 或 Gap。
6. **一个逻辑 Rollout 可以有多个物理 Attempt**；不把传输重试计入 pass@k 的独立采样。

## 1. 体系边界与所有权

```mermaid
flowchart TD
    T[Taskset / Task] --> E[EpisodeRunner]
    E -->|new state| W[Environment]
    E --> H[AgentHarness]
    H -->|generate| M[Model Adapter: ScriptedModel]
    M -->|ToolCall or Final| H
    H --> X[ToolExecutor]
    X -->|stateful action| W
    W -->|ToolObservation| H
    H -->|execution summary| E
    E --> V[Verifier]
    V -->|read authoritative state| W
    E --> J[Append-only EventJournal]
    H --> J
    X --> J
    V --> J
    J --> P[TrajectoryProjector]
    P --> Q[EvidenceHealth]
    E --> R[EpisodeRecord + JSONL]
    V --> R
    P --> R
    Q --> R
```

| 对象 | 唯一责任 | 明确禁止 |
|---|---|---|
| `Taskset` | 加载公开输入、隐藏 Oracle、版本信息 | 把 Oracle 放进模型 History |
| `EpisodeRunner` | 生命期、预算、异常边界、验证与关闭顺序 | 在自身内部写特定订单业务逻辑 |
| `AgentHarness` | 模型循环和工具反馈、终止原因 | 读取 `PrivateSpec`、直接给 Reward |
| `ModelAdapter` | 根据 History 产生结构化决策 | 自己修改 Environment State |
| `Environment` | `seed`、提供工具、管理隔离状态、`close` | 依据模型声称成功而直接标记目标达成 |
| `ToolExecutor` | JSON 参数解析、Schema 校验、派发、错误分类 | 把一次请求误报成成功工具执行 |
| `Verifier` | 用任务目标+权威状态+必要行动记录评分 | 用最终文本代替需检验的状态事实 |
| `EventJournal` | 在运行时立即记录来源明确的事实 | 对未观察到的事实自动填 `success` |
| `TrajectoryProjector` | 按 ID 构造统一轨迹、保留 Gap | 从 Conversation 猜测独立执行成功 |
| `HealthChecker` | 检查轨迹的完整性和矛盾 | 改写 Reward 或原始 Event |

同一个进程里的这些逻辑边界**不要求**是不同 HTTP 服务。v0.1 的 `Environment` 将包含类似 NeMo Gym Resources Server 的状态与工具能力；Verifier 逻辑保持独立。

## 2. 输入 Contract

### 2.1 身份

```python
@dataclass(frozen=True)
class EpisodeKey:
    run_id: str
    taskset: str
    task_id: str
    rollout_id: str
    attempt: int = 0

    @property
    def capture_id(self) -> str:
        return self.rollout_id if self.attempt == 0 else f"{self.rollout_id}-a{self.attempt}"
```

不变量：`attempt>=0`；`run_id/taskset/task_id/rollout_id` 不得为空；同一 Run 下 `(taskset,task_id,rollout_id,attempt)` 唯一；`rollout_id` 不可包含与 Attempt 后缀冲突的保留模式；所有事件带 `EpisodeKey` 或引用该 Key 的稳定 `episode_id`。

### 2.2 任务的公开与私有面

```python
@dataclass(frozen=True)
class PublicTask:
    prompt: str
    tools_allowed: tuple[str, ...]

@dataclass(frozen=True)
class PrivateSpec:
    expected_final_state: dict[str, object]
    scoring_rule: str

@dataclass(frozen=True)
class Task:
    key: EpisodeKey
    public: PublicTask
    private: PrivateSpec
    environment_name: str
    task_version: str
```

Runner 将 `task.public` 传递给 Agent；`task.private` 只交给 Verifier。为了便于教材示例，PrivateSpec 可在本地任务装载时存在同一 Task 对象，但**Agent API 不得接收 Task 对象本身**。这是 v0.1 的数据隔离约束，不是安全沙盒边界。

## 3. 交互与执行 Contract

```python
@dataclass(frozen=True)
class ToolCall:
    tool_call_id: str
    tool_name: str
    arguments_json: str

@dataclass(frozen=True)
class ModelDecision:
    model_call_id: str
    tool_calls: tuple[ToolCall, ...] = ()
    final_text: str | None = None

class ModelAdapter(Protocol):
    async def generate(self, history: list[dict], tools: list[dict]) -> ModelDecision: ...

class Environment(Protocol):
    async def seed(self, key: EpisodeKey, public: PublicTask) -> object: ...
    def tool_schemas(self, state: object) -> list[dict]: ...
    async def execute(self, state: object, name: str, args: dict) -> object: ...
    async def close(self, key: EpisodeKey, state: object) -> None: ...

class Verifier(Protocol):
    async def verify(
        self, public: PublicTask, private: PrivateSpec,
        state: object, trace: "Trajectory"
    ) -> "VerificationResult": ...
```

`ScriptedModel` 必须支持：预先给定输出序列、检测关键 History 项是否存在、每 Episode 重新初始化游标；不能跨 Episode 共享可变模型游标。

**Agent Loop**：v0.1 支持串行执行模型一次输出中的多个 ToolCall；先将每个 ToolCall 写入 History，再将对应 ToolObservation 放入 History。若 `ModelDecision.final_text` 已给出，v0.1 要求同时 `tool_calls == ()`，否则视为模型协议错误（不猜顺序）。`max_model_calls=8`、`max_tool_calls=16` 默认可配置；预算消耗和达到上限的终止原因明确记录。没有自动无限重试模型和工具。

### Tool Executor 状态机

```text
requested → parsing → validated → executing → completed
                 └──→ failed_invalid_arguments
                       validated └──→ failed_unknown_tool
                       executing └──→ failed_tool_error
                       executing └──→ failed_infrastructure / outcome_unknown
```

- ToolCall 生成不等于工具执行；首先解析 JSON，再做参数结构及工具白名单校验。
- 非法 JSON：记录 `tool_call_id`、错误类型、`execution_started=false`、`dispatch_attempted=false`；生成模型可见错误 Observation；正常情况下不使整个 Episode 变成 Infrastructure Failure。
- 业务工具失败：可作为模型可见 Observation；实际 State 是否已变化取决于权威状态，不得由异常存在推断“没有副作用”。
- v0.1 不支持真实网络工具，因此不会声称提供远端 Exactly-once 语义。

## 4. Verifier 与 Failure Contract

```python
@dataclass(frozen=True)
class VerificationResult:
    reward: float | None
    measurement_valid: bool
    mask_sample: bool
    components: dict[str, float]
    failure_kind: str | None = None
    failure_reason: str | None = None

@dataclass(frozen=True)
class EpisodeFailure:
    stage: str
    kind: str
    reason: str
    terminal: bool
```

不变量：
1. `measurement_valid=True` 时 `reward` 必须是区间 `[0,1]` 内的有限数，`mask_sample=False`。
2. `measurement_valid=False` 时 `reward=None`、`mask_sample=True`，并且必须有具体失败分类。
3. Agent 工具参数错误、错误决策、超过预算：**只要 Verifier 能可靠确认未达目标，仍可给有效 0 分**。这不是基础设施需要 Mask 的样本。
4. Verifier 依赖不可用或权威状态丢失：不得伪造 `reward=0`，应返回不可评分结果或对应 EpisodeFailure，并保留原因。
5. Episode 执行状态（`completed/incomplete/failed`）与 Reward、EvidenceHealth 三者独立。`completed + reward=0` 合法，`completed + reward=1 + unhealthy` 也可能合法。
6. `components` 由每个环境的评分器定义，**不得**仅因为全部 Component 通过就自动假定外部任务成功；总分规则需随 `scoring_rule` 固定、可复核。

## 5. Episode 生命周期及清理

```text
CREATED → SEEDED → RUNNING → VERIFYING → VERIFIED → CLOSING → FINISHED
  ↘ failure   ↘ failure   ↘ unverifiable        ↘ cleanup-warning
```

Runner 执行顺序：
1. 分配 `EpisodeKey` 与空 EventJournal；
2. `seed` 唯一的环境状态实例；
3. 调用 Harness 循环，并获得执行摘要；
4. 即使 Agent 达到步骤上限，若权威状态仍可靠可评分，仍调用 Verifier；
5. Verifier 返回分数/Mask，或保存验证失败；
6. `finally` 中 `close`，**不以清理异常静默覆盖先前分数**；记录独立的 `cleanup_failure`；
7. 从原始 Journal 投影 `Trajectory`、运行 HealthChecker、导出记录；
8. 不删除原始事件记录。

资源 Seed 失败时禁止调用 Harness。成功 Seed 后，任何退出路径都必须尝试 Close。v0.1 仅承诺**同一进程内的清理尝试**；无法保证 `SIGKILL`、宿主机故障和系统重启后的清理。v0.1 对 `close` 提供有状态幂等接口，但不实现远程重试与持久化 Close Receipt。

## 6. Evidence / Trajectory Contract

### 6.1 每条 Event 的必需字段

```python
@dataclass(frozen=True)
class Event:
    event_id: str
    episode_id: str
    seq: int                  # 单 Episode 内严格递增
    kind: str                 # model_call, model_output, tool_requested, tool_execution, tool_result, verify, ...
    source: str               # runner, harness, executor, environment, verifier
    invocation_id: str | None
    model_call_id: str | None
    tool_call_id: str | None
    payload: dict[str, object]
```

`event_id` 可由 `episode_id + seq` 确定性生成，不能凭顺序猜测 `model_call_id` 与 `tool_call_id` 的父子关系。v0.1 使用线性 Journal，不提供并发全序；时间戳/耗时为可选字段、不能用于归属匹配。

### 6.2 标准轨迹

```python
@dataclass(frozen=True)
class Trajectory:
    schema_version: str
    episode_id: str
    model_calls: tuple[dict, ...]
    tool_calls: tuple[dict, ...]
    conversation: tuple[dict, ...]
    gaps: tuple[dict, ...]
```

`TrajectoryProjector` 接受 Journal，而**不**从终局 `FinalAnswer` 猜测是否执行过工具。工具关联必须匹配 `(episode_id, invocation_id, tool_call_id)`；模型关联必须匹配 `(episode_id, model_call_id)`，重复、缺失、冲突均生成 Gap 或在 Strict Mode 下失败。

**C-EVIDENCE-01**：每条已写入 Journal 的 `tool_execution` 事件，在 Canonical `Trajectory.tool_calls` 中必须有精确对应的记录，或者出现可审计的 `projection_missing_tool_execution` Gap；不允许静默忽略。

**C-EVIDENCE-02**：`tool_requested` 但无对应执行事件时，标记为 `tool_execution_unobserved`，不把它记成工具成功；但明确标为 `not_executed` 的请求可保留原状。

**C-EVIDENCE-03**：不能通过 `function_call_output` 的文本或 HTTP 2xx 自动断言业务成功。

**C-EVIDENCE-04**：模型生成事件与执行器事件分别保留；工具 `error_type` 不被最终回答覆盖。

**C-EVIDENCE-05**：Health 不改 Reward、不修改 Journal，只返回 findings 与 `healthy/unhealthy/unobserved`。缺失但无法判定是错时判 `unobserved`，明确矛盾或遗漏判 `unhealthy`。

限制：上述完整性只针对已记录或有明确请求/回执可以核对的事件。**没有 Instrumentation 覆盖的真实世界活动不能保证已记录**。v0.1 的 JSONL 在 Episode 末尾写盘，不承诺崩溃安全的事件持久化。

## 7. 输出 Contract（示意）

```json
{
  "schema_version": "0.1",
  "identity": {
    "run_id": "demo-001", "taskset": "orders", "task_id": "O-101",
    "rollout_id": "r0", "attempt": 0
  },
  "execution": {"status": "completed", "stop_reason": "final_answer", "model_calls": 3},
  "verification": {
    "reward": 1.0, "measurement_valid": true, "mask_sample": false,
    "components": {"state": 1.0}, "failure_kind": null, "failure_reason": null
  },
  "failure": null,
  "cleanup_failures": [],
  "trajectory": {"schema_version": "0.1", "model_calls": [], "tool_calls": [], "conversation": [], "gaps": []},
  "health": {"verdict": "healthy", "findings": [], "unobserved_checks": []}
}
```

此 JSON 为字段形状示意，非已经执行成功的运行输出。真实记录中的 `model_calls/tool_calls` 应与 Journal 保持一致；`EpisodeRecord` 本身不得通过默认值制造空列表的虚假完整性。`failure` 用于无法返回通常执行结论的 Episode 级错误，不应与可评分的正常失败混用；`cleanup_failures` 永远独立记录。

## 8. Environment Fixtures

**环境 A：Order Fulfillment（状态型）**：初始 `available=5,reserved=0,shipped=0,order.status=pending,qty=2`。`reserve_order("O-101")` 转移库存；`ship_order("O-101")` 完成状态；Verifier 检查全部关键字段且没有不允许的额外变更。模型声称成功但未执行工具时 reward=0。重复发货的业务幂等行为需单独定义，并与网络 Exactly-once 区分。

**环境 B：Simple Tool Call（动作型）**：确定性的 `get_weather(city)` 只读工具，分别评分 `intent` 与 `execution`，不把请求过函数直接当成功执行。非法 JSON 产生模型可见错误，网络/真实天气服务均不参与；使用本地固定城市表。

两个环境必须共享同一 Runner/Harness/Event/Projector/Result 模型，确保系统不是两个特定脚本。

## 9. 可测试的验收不变量（Gate）

| ID | 断言 | 测试重点 |
|---|---|---|
| G01 | 两个环境不修改 Runtime 代码即可运行 | 可组合性 |
| G02 | 两个 Episode 的 State 对象不共享 | 隔离 |
| G03 | Agent 的调用历史不包含 PrivateSpec | 防止 Oracle 泄露 |
| G04 | `final_answer` 不修改 World | 文本与状态分离 |
| G05 | 非法 JSON：工具未派发、执行失败 Event 保留、可正常评分 | E8.3 回归 |
| G06 | Actor 自身错误可得到有效 0 分，Verifier 故障不可伪造 0 分 | Reward 语义 |
| G07 | 发生异常仍尝试 Close；Close 异常保留原先评估信息 | Lifecycle |
| G08 | 重复 ToolCall ID 被明确标记或拒绝，不无声合并 | Correlation |
| G09 | 故意遗漏已有执行 Event，会产生 Finding/Gap | Evidence 投影 |
| G10 | Journal → Trace → JSONL 再解析保留关键字段 | 持久化 |
| G11 | 超预算停止，明确 stop_reason，执行数量有上界 | 终止性 |
| G12 | 同一 ScriptedModel + 新 Episode State 可重复预期结果 | Determinism |
| G13 | `healthy` 只在全部启用检查有证据且无异常时给出 | Health 语义 |
| G14 | Reward、执行状态与健康状态可以出现不同组合 | 三维解耦 |

**v0.1 的完成定义**：G01–G14 全部通过（其中 G09 必须使用故意构造的损坏记录，而非只测试正常路径），同一输入可以通过 CLI 写出可解析的 JSONL；给出与 NeMo Gym v0.7.0 相同场景下的行为对照与已知差异。教学 Runtime 无需启动 HTTP Server。P5 已提供本地 Gate 与保存/安装证据；较早的 NeMo 隔离探针明确使用 DTO/HTTP 替身。后续 [R1](R1_ACTIONS_RESULTS.md) 已另行完成两条真实组件/HTTP/session/capture 路径的六例集成，按固定协议收口；其调度、模型和官方套件覆盖边界仍须保留，不宣称完整框架复现或历史 E8.3 的复现。

## 10. 关键设计取舍（Architecture Decision Records）

- **ADR-001** 单进程 + async 协议：保留未来分布式界面，但第一版不处理真实网络故障。
- **ADR-002** ScriptedModel 是必选依赖：以确定性约束让失败可以定位到 Runtime，而不是模型采样。
- **ADR-003** State-based Verifier 独立于 Agent：隐藏 Ground Truth 不流入 History。
- **ADR-004** EventJournal 是原始证据来源；Trajectory 是投影，不能反过来篡改原始来源。
- **ADR-005** `reward / measurement_valid / evidence_health` 独立：无效测量不被塞进 0 分分母。
- **ADR-006** v0.1 不声明与 NeMo Gym JSON/API 完全兼容，差异必须记录在对照表。
- **ADR-007** 训练级 Token、Logprob 和 On-policy lineage 不做伪实现；只有未来 Adapter Extension Point。
- **ADR-008** v0.1 输出 JSONL 保存后可重新读取，**不**承诺崩溃恢复；v0.2 再审查 Durable Event Log。

## 11. 官方代码对照

1. [NeMo Gym v0.7.0 Architecture](https://docs.nvidia.com/nemo/gym/v0.7.0/about/architecture/)
2. [NeMo Gym episode types](https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.0/nemo_gym/episode_types.py)
3. [NeMo Gym environment coordinator](https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.0/environment_servers/single_agent_turn/app.py)
4. [NeMo Gym agent loop](https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.0/responses_api_agents/simple_agent/app.py)
5. [NeMo Gym evidence](https://docs.nvidia.com/nemo/gym/v0.7.0/observability/rollout-evidence/)
6. [NeMo Gym health](https://docs.nvidia.com/nemo/gym/v0.7.0/evaluation/rollout-health/)
7. [Inspect AI Tasks](https://inspect.aisi.org.uk/tasks.html) / [Scoring](https://inspect.aisi.org.uk/scoring.html)
8. [verifiers v1 Overview](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/v1/overview.md)
9. [τ²-Bench evaluator](https://github.com/sierra-research/tau2-bench/blob/main/src/tau2/evaluator/evaluator.py)

**研究记录关联与证据更正（2026-11-06，P5 补记 2026-11-07）**：本合同最初将 E8.3 写为“用户实际执行”，并列出 `reward=1, model requests=2, tool HTTP attempts=0, nested failed tool calls=1, canonical tool calls=0`。所供聊天导出的后续复盘指出缺少可独立核查的最终终端输出。该输出仍未获得，不能作为当前已复现实验。G05/G09 已由 Nano-Gym 自己的反例测试独立验收；P5 新运行的固定源码函数隔离探针及其边界见 SOURCE_COMPARISON.md，不升级历史报告的证据级别。
