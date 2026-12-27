# Nano-Gym 与 NVIDIA NeMo Gym（v0.7.0）源码级架构对照与顺序导读

> **定位**：这份文档同时服务两个目的：
> 1. **顺序吃透整个 `Nano-Gym`**：用一条从输入到审计的线性执行地图，串起全部核心 `.py` 文件，彻底解决“文件多、不知道先看哪”的混乱；
> 2. **源码级对标 `NVIDIA-NeMo/Gym`（固定 commit `1f8afc71`）**：逐一拆解上游 14 个核心源码文件背后的 6 大架构思想，明确写出 `Nano-Gym` 已经忠实还原了什么、刻意裁剪了什么，以及生产级演进路线。

---

## 一、先理顺主线：1 条顺序链看懂整个 `Nano-Gym`（共 10 步）

无论读代码还是面试口述，都**严格按这条从上到下的顺序走**，每步只记 1 个文件、1 个核心对象：

| 顺序 | 阶段 | 核心文件 | 核心对象 / 职责 | 最核心的一条不变量 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **定义任务与契约** | `nano_gym/contracts.py` | `EpisodeKey`、`PublicTask`、`PrivateSpec`、`Task`、`ToolCall`、`ModelDecision`、`VerificationResult`、`EpisodeRecord` | `PublicTask`（给模型）与 `PrivateSpec`（给 Verifier）分离；`ModelDecision` 满足 `tool_calls XOR final_text`；`EpisodeRecord` 满足 `Verification XOR Failure` |
| **2** | **批量并发与重试调度** | `nano_gym/collector.py` | `RolloutCollector`、`RolloutSample`、`RolloutBatchReport` | 按 `asyncio.Semaphore` 并发收集 `group_size=K` 组 Rollout；非终局/masked 失败在**同一 `rollout_id`** 上递增 `attempt (0→1→...)` 重试，绝不污染 `pass@k`；自动排除 `mask_sample=True` 样本计算 GRPO 组优势 |
| **3** | **单局生命周期编排** | `nano_gym/engine.py` | `EpisodeRunner`（`run` / `run_detailed`） | 严格执行 `Admission → Seed → Agent Loop → Verify → finally Close → Health`；清理失败作为次要信息保存，绝不吞掉主异常或伪造完整记录 |
| **4** | **有界多轮 Agent 循环** | `nano_gym/harness.py` | `AgentHarness` | 只接收 `PublicTask`，绝不碰 `PrivateSpec`；限制 `max_model_calls` / `max_tool_calls` 与 `model_timeout_s`；按顺序逐条执行工具并把 `Observation` 写回 `history` |
| **5** | **模型推理接入** | `nano_gym/model.py`<br>`nano_gym/openai_adapter.py` | `ScriptedModel`、`OpenAICompatibleModel` | 每 Episode 调 `new_episode()` 创建独立 Session；`OpenAICompatibleModel` 用纯标准库直连 OpenAI/vLLM/SGLang/Ollama，并保持原始 `arguments_json` 字符串不提前解析 |
| **6** | **工具解析与派发边界** | `nano_gym/tools.py` | `ToolExecutor`、`ToolObservation` | **模型请求工具 ≠ 工具实际执行**：先校验白名单、JSON 解析与平铺 Schema，再派发给环境；非法 JSON 记为 `failed_invalid_arguments` 并返回模型可见错误观察，不崩溃整局 |
| **7** | **权威状态环境与评分** | `nano_gym/environments/`<br>(`sqlite_sandbox.py` / `order_fulfillment.py` / `simple_tool_call.py`) | `SQLiteEnvironment`、`OrderEnvironment`、`WeatherEnvironment` 及对应 `Verifier` | 每 Episode 独立 `:memory:` SQLite 或独立 World 状态；**权威状态/回执 ≠ 模型口头文本**（嘴上喊 `"Done!"` 拿 `0.0` 分）；区分“做错 `reward=0.0`”与“测量失效 `reward=None, mask_sample=True`” |
| **8** | **运行时事实账本** | `nano_gym/events.py` | `EventJournal`、`Event` | Append-only 不可变事件流，每条事件绑定显式 `episode_id`、`invocation_id`、`model_call_id`、`tool_call_id` |
| **9** | **纯 ID 投影与双输入质检** | `nano_gym/trajectory.py`<br>`nano_gym/health.py` | `TrajectoryProjector`、`HealthChecker` | 严格按显式 ID 拼接 `model_calls / tool_calls / conversation`，缺项标 `Gap` 绝不脑补；`HealthChecker` 双输入比对原始 `Journal` 与派生 `Trajectory`，输出 `healthy / unhealthy / unobserved` |
| **10** | **持久化与离线无工具审计** | `nano_gym/api.py`、`authority.py`、`storage.py`、`audit.py`、`cli.py` | `capture()`、`AUTHORITY_CODECS`、`audit_episode()`、`nano-gym` CLI | 在 **Verifier 入口（Close 前）** 捕获权威状态快照落盘 JSONL；`nano-gym audit` 无需重新执行工具即可重投影轨迹、校验健康并重算 SQLite / Order / Weather 分数 |

---

## 二、源码级深度对照：NVIDIA NeMo Gym（`v0.7.0 / 1f8afc71`）的 6 大核心思想

下面逐条对照我们精读过的上游真实源码，清楚区分 **“核心思想已还原”** 与 **“为保持单进程零依赖刻意裁剪”**：

### 1. 四层职责边界（尤其是被网文常漏掉的 `Environment Server`）
- **上游源码**：`nemo_gym/base_environment_server.py` + `environment_servers/single_agent_turn/app.py`
  - **`Environment Server`** 才是 Episode 协议拥有者：负责 `max_concurrent_episodes` + `queue_timeout_seconds` 准入排队、独立 `default_episode_timeout_seconds` 与 `cleanup_timeout_seconds`、**在 `/seed_session` 之前就用调用方生成的 `resources_session_id` 先注册 LIFO `CleanupContext`**（配合 `anyio.CancelScope(shield=True)` 防取消掐断清理），编排顺序为 `Seed Resources → Seed Agent → Agent /v1/responses → Close Agent（回收 observations 与 cookies） → Verify Resources → Close Resources`。
- **`Nano-Gym` 对照**：
  - **已还原**：`EpisodeRunner` 承担单进程版 `Environment Server` 的全部协议编排与超时/清理隔离；`RolloutCollector` 承担 `Semaphore` 并发控制。
  - **刻意裁剪**：单进程内不拆 4 个 FastAPI HTTP 服务（零 GPU 占用、零外部框架依赖），`seed()` 返回后再进入 `finally _close()`（单进程内无远端响应丢包问题）。

### 2. 幂等 Session、调用方 ID 与防竞态 Tombstone
- **上游源码**：`nemo_gym/base_resources_server.py`（`ResourcesSeedSessionRequest` / `close_resources_session`）+ `nemo_gym/base_responses_api_agent.py`（`_closed_session_records`、`session_close_retry_window_seconds=300`）
  - 相同 `session_id` 重复 seed 幂等返回；对未知或已关闭 ID 调 close 必须成功且阻止迟到竞态 seed 复活；关闭回执缓存 300s 防止丢包重试丢 `agent_observations`。
- **`Nano-Gym` 对照**：
  - **已还原**：每 Episode 独立 `World` / `:memory:` SQLite + `close()` 强校验 `state.key != key` + 幂等关闭；完整 `EpisodeKey` 去重防 JSONL 写重。
  - **刻意裁剪**：单进程内存态无需多 worker Cookie 路由与 300s HTTP Tombstone 缓存。

### 3. 黑盒外部 Agent 的带外 `token_id_capture` 侧录（NeMo Gym 最精妙的 RLVR 设计）
- **上游源码**：`nemo_gym/base_responses_api_agent.py` L125–129 + `nemo_gym/token_id_capture/__init__.py` + `environment_servers/single_agent_turn/app.py` L286–295
  - Native Agent 自己能拿到 `token_ids`；但 **Claude Code / Codex / OpenCode / Mini-SWE-Agent / LangGraph** 等黑盒外部 Agent Harness 根本不吐 `token_ids` 与 `logprobs`。
  - NeMo Gym 在 `Environment Server` 把路径切成 `/ng-rollout/{capture_key}/ng-token-capture/v1/responses`，由 `Model Server` 中间件透明挂载 `TokenSink` 截获每次调用的 `TokenEntry`，最后通过 `assistant_fingerprint` + `resolve_parent` + `assert_prefix_contiguity` 重建无损 TITO（Token-In-Token-Out）训练链；若丢了任意模型调用（`incomplete state`），则禁止进入训练。
- **`Nano-Gym` 对照**：
  - **已还原**：`EpisodeKey.capture_id`（`rollout_id` 或 `rollout_id-a{attempt}`）精确对齐上游 `EpisodeId.capture_key`；`OpenAICompatibleModel` 保留可选 `request_logprobs` 与 `ModelCallMetadata`。
  - **刻意裁剪**：不引入 `transformers` / Tokenizer 依赖，只保留文本级轨迹与 RL JSONL 导出（升级生产 RL 时的第一件事即在 Model Server 侧接入 TITO 侧录）。

### 4. 失败语义的 5 维彻底正交解耦
- **上游源码**：`nemo_gym/failure_kinds.py`（165 行零依赖低基数词表）+ `nemo_gym/rollout_outcomes.py`（`RolloutFailure`）+ `nemo_gym/base_resources_server.py`（`BaseVerifyResponse`）
  - 硬拆 5 个正交维度：`failure_kind`（指标分组词表）⊥ `stage`（`admission/seed/agent/verification/cleanup`）⊥ `terminal`（可否重试）⊥ `delivery`（`not_sent/possibly_delivered/delivered`）⊥ `mask_sample`（测量是否有效）。
- **`Nano-Gym` 对照**：
  - **已还原**：`EpisodeFailure(stage, kind, reason, terminal)` + `VerificationResult(reward, measurement_valid, mask_sample, components, failure_kind, failure_reason)` + `RolloutCollector` 对 `terminal=False` / masked 失败递增 `attempt` 重试而对 `terminal=True` 绝不重试。
  - **刻意裁剪**：未引入跨主机 HTTP `delivery` 三态（单进程调用不存在“网络发出后不确定是否送达”）。

### 5. 树状多 Agent 观测与进程池事后质检
- **上游源码**：`nemo_gym/rollout_observability.py`（`AgentInvocation` 支持 `parent_invocation_id` / `spawned_by_tool_call_id`，`SandboxObservation` 区分实测 `peak_memory_mib` 与配额上限）+ `nemo_gym/rollout_health.py`（`ProcessPoolExecutor` 离线检查 + `passed/failed/unobserved`）。
- **`Nano-Gym` 对照**：
  - **已还原**：`EventJournal` → `TrajectoryProjector` → `HealthChecker` + `audit.py` 严格区分 `healthy / unhealthy / unobserved`，并在 [R1 Actions 实证](R1_ACTIONS_RESULTS.md) 中反向定位到上游 `SingleAgentTurn → Collector` 链路丢失 canonical `tool_calls` 的真实边界。
  - **刻意裁剪**：聚焦单层单 Agent 循环，暂不扩展 Subagent 树与容器级内存采集。

### 6. 工具传输无关化与 MCP 归一化
- **上游源码**：`nemo_gym/base_resources_server.py`（`expose_tools_over_mcp`、`normalize_tool_name` 自动剥离 `mcp__<server>__` 前缀）。
- **`Nano-Gym` 对照**：通过统一 `Environment` / `ToolExecutor` 协议隔离业务工具与评分逻辑；单进程版不引入 MCP SDK。

---

## 三、面试高频 6 连环追问（直接背会就能讲透）

1. **Q1：为什么 RLVR/GRPO 训练里必须区分 `reward=0.0` 和 `reward=None, mask_sample=True`？**
   - **答法**：`reward=0.0` 是有效的负反馈信号（模型真的没做对，梯度应该降低该策略概率）；而沙盒 OOM、Verifier 超时或数据库异常属于**测量失效**，如果误给 `0.0` 分，GRPO 组内归一化会把本可能正确的轨迹当成负优势惩罚，直接污染策略梯度。因此在 `Nano-Gym` 的 `RolloutCollector` 里，`mask_sample=True` 会被显式赋予 `advantage=None`，并从组内 `mean/std` 计算中彻底剔除。
2. **Q2：为什么 `EpisodeKey` 要同时有 `rollout_id` 和 `attempt`，且禁止 `rollout_id` 以 `-a<N>` 结尾？**
   - **答法**：区分**逻辑采样**和**物理重试**。当遇到非终局瞬态故障（如超时/限流）时，`RolloutCollector` 在同一个 `rollout_id` 上递增 `attempt: 0 → 1` 重试，生成唯一的 `capture_id = f"{rollout_id}-a{attempt}"` 防覆盖或碰撞，同时在评估 `pass@k` 或 GRPO 组大小时仍只算 1 条逻辑样本，防止把网络重试误算成额外采样。
3. **Q3：为什么不直接用 LLM-as-a-Judge 或检查最终回复文本来打分？**
   - **答法**：防 Reward Hacking。在 `OrderEnvironment` 和 `SQLiteEnvironment` 里，Agent 可以不调任何工具直接输出 `"Transfer complete!"`，如果靠文本匹配或弱 Judge 很容易骗分；`Nano-Gym` 把 `PublicTask` 和 `PrivateSpec` 物理隔离，由 `Verifier` 直接读取权威状态（SQLite `accounts`/`transfers` 表、订单库存守恒或动作回执）打分。
4. **Q4：NeMo Gym 为什么要把 `Model Server`、`Agent Server`、`Resources Server`、`Environment Server` 拆成 4 个独立服务？**
   - **答法**：核心是**异构资源解耦 + 兼容黑盒 Agent**。Model Server 吃 GPU（vLLM/SGLang），Resources/Sandbox 吃 CPU 和容器隔离，拆开才能按需独立扩缩容；同时把协议编排放在 Environment Server、动态把 ToolAccess（HTTP/MCP）注入 Agent Server，就能无需改动训练框架直接接入 Claude Code、Codex、LangGraph 等任意黑盒 Agent。
5. **Q5：如果把 `Nano-Gym` 升级到真正接 vLLM + veRL/NeMo RL 训百亿模型，最关键要补什么？**
   - **答法**：第一是 **TITO（Token-In-Token-Out）带外侧录**：绝不能只存文本再重新 tokenize（BPE 边界与模板差异会导致 Off-policy 漂移），要在 Model Server 侧透明捕获原始 `token_ids`、`rollout_logprobs` 与 `loss_mask`（Tool Observation 全 mask 为 0），并做前缀连续性校验；第二是服务端 **先注册 Cleanup 再 Seed + Session Tombstone** 防多 worker 僵尸容器泄漏；第三是协议从 Chat Completions 升级到 **Responses API** 原生承载推理块与工具调用交错序列。
6. **Q6：你读上游 NVIDIA NeMo Gym 源码做对照时，最硬核的一次真实发现是什么？**
   - **答法**：在锁定 `v0.7.0 (1f8afc71)` 的 6 例 Actions 真实 loopback-HTTP 集成实验中，我们对比了 `legacy /run` 和 `Environment/session` 两条路径：虽然内部工具确实执行了（或触发了 `JSONDecodeError`），但在 `Environment/session` 路径下，`SimpleAgent` 的 session close 回执只向上送了 `agent_invocation` 而未附带独立工具观察记录，导致下游 `rollout_collection.py` 投影出的 canonical `ng_trajectory.tool_calls` 为空（0 条）且 `gaps` 也为空；而在 `Nano-Gym` 里，我们用双输入 `HealthChecker` 比对原始 `EventJournal` 与派生 `Trajectory`，删掉任意一条投影记录都会被立刻标为 `unhealthy`。
