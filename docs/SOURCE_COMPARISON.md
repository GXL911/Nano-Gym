# 固定来源对照与实测范围

日期：2026-11-07。主参照为 NeMo Gym v0.7.0，固定 commit `1f8afc71d45fac14872d86fe300374afa2001e7a`。本项目提供机制教学实现，不兼容其 JSON/API，也不复刻分布式服务架构。

后续状态：R1 已在 Actions 完成六例真实组件 HTTP 集成验证，并将 artifact 下载到 Windows 回读，见 [R1_ACTIONS_RESULTS.md](R1_ACTIONS_RESULTS.md)。以下第 1–4 节保留 P5 当时的源码/隔离探针证据；其中“未安装完整包、未运行真实服务”的说明只指那个早期阶段。

## 1. 本次材料与证据层次

重新读取了以下固定源码：simple_agent/app.py、example_single_tool_call/app.py、rollout_collection.py、episode_types.py、rollout_observability.py、base_resources_server.py、rollout_health.py、single_agent_turn/app.py 和 pyproject.toml。此前官方说明与测试阅读的逐项映射保留在 SOURCE_AUDIT_P1_P2.md。

Nano-Gym 本地实际运行了完整回归、13 例保存/回读/审计、普通 wheel 的仓库外 CLI。NeMo 侧实际执行的是 `experiments/nemo_source_probe.py`：校验三个固定文件的 SHA256，抽取原函数 AST，执行原函数体；DTO 和 HTTP 使用显式本地测试替身。未安装完整 NeMo、未运行官方测试套件、未启动服务或模型。

固定 NeMo pyproject 声明 Python >=3.13.14，而本项目本地验证使用 3.12.3。该隔离探针没有验证其 Pydantic/OpenAI 类型兼容性、网络层、capture middleware、run() 协调或生产部署，不能称为完整框架复现。

## 2. 机制映射

| 机制 | 固定上游来源 | Nano-Gym 选择与验证 |
|---|---|---|
| 身份与 Attempt | [episode_types.py](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/episode_types.py) | 保留逻辑 rollout 与物理 attempt；完整 EpisodeKey 作用域连接事件及 JSONL 去重 |
| Agent Loop 与非法 JSON | [simple_agent/app.py L134–358](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/responses_api_agents/simple_agent/app.py#L134) | 本地 ScriptedModel；解析失败有失败事实和反馈，不派发业务工具；保存原参数字符串 |
| 生命周期 | [single_agent_turn/app.py](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/environment_servers/single_agent_turn/app.py) | 单进程 seed→loop→verify→close；Cleanup 独立；本地协作超时，不声称远端恢复 |
| 示例天气评分 | [example_single_tool_call/app.py L51](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/resources_servers/example_single_tool_call/app.py#L51) | 上游示例按函数请求意图评分；Nano 按权威成功查询回执评分，任务定义不同 |
| Mask 与失败分类 | [base_resources_server.py](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/base_resources_server.py) | Nano 固定不可评分 reward=None，沿用诊断与 Mask 分离的思想；不声称 wire 格式相同 |
| 轨迹来源与标准化 | [rollout_collection.py L503–671](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/rollout_collection.py#L503) | Nano 从自己的 Journal 按 ID 投影；不把任意嵌套 response 自动当作接入来源 |
| 证据类型 | [rollout_observability.py](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/rollout_observability.py) | 保留模型/执行器不同来源、错误与 Gap；没有训练 token/logprob lineage |
| Health | [rollout_health.py](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/rollout_health.py) | 上游消费持久化 canonical trajectory；Nano 额外双输入核对 Journal/Trace，仅启用四类完整性检查 |
| 保存与回读 | 上述 canonical 记录机制是参照，不是文件格式模板 | 自定义 nano-gym.episode/1；重建 P0 嵌套类型，保存评分时权威快照；无 crash-safe 承诺 |

Inspect AI、verifiers v1 和 τ²-Bench 保留为原设计的任务/执行器/评分思想背景。本轮没有运行这些框架，也不将其列为本项目兼容性验证结果。

## 3. 同场景函数探针：非法 JSON

探针实际执行 `_create_episode`、天气示例 `verify`、`_build_trajectory_record` 及其所需身份/空调用辅助函数。函数体来自固定源码；不手工重写解析或评分分支。返回对象和类型验证使用宽松 DTO 替身，因此结果只约束本探针的已走分支。

| 场景 | 模型 POST | Resource POST | 原执行器工具记录 | 原示例意图分 | 以顶层 ng_trajectory 接入 | 仅嵌套 response._ng_trajectory |
|---|---:|---:|---|---:|---:|---:|
| 正确 JSON | 2 | 1 | 1 条 completed | 1 | canonical tool=1 | canonical tool=0 |
| 非法 JSON | 2 | 0 | 1 条 failed / JSONDecodeError | 1 | canonical tool=1 | canonical tool=0 |

在缺少顶层来源、observations 和 capture 的 nested-only 输入中，原投影函数同时产生 model_calls_unavailable、turns_unavailable、conversation_unavailable。这说明给函数的输入形状不同，不能从 tool=0 推断框架静默宣称完整，也不能从这个手工输入证明真实环境一定产出该形状。

Nano 对应实际运行：非法 JSON 的 tool_calls 处理请求计数为 1、业务派发为 0、失败执行事实保留，任务有效 0 分、Evidence healthy；修正后可实际执行并得 1。将执行记录从 Nano 派生 Trace 删除，会被双输入 HealthChecker 发现。两种分数分别遵守各自固定任务定义，不构成框架优劣比较。

历史 E8.3 的原始终端输出仍未恢复。此探针是新执行的、范围更窄的源码函数证据，不能将历史结果升级为完整 NeMo E8.3 复现。完整服务/capture 路径若成为研究主张，应另设环境和冻结协议验收。

P5 后整合复核进一步定位了探针没有覆盖的关键边界：SimpleAgent.run L449–499 在有 rollout 身份等条件时，会将内部 _ng_trajectory 提升为顶层 ng_trajectory；SingleAgentTurn.run L225–295 则经过 session close、verify 并附加 ng_agent_observations。手工 nested-only 输入没有测试这两种真实路径。后续已按 [六例协议](NEMO_E83_INTEGRATION_PROTOCOL.md) 执行真实组件集成，结果与逐段边界见 [R1 报告](R1_ACTIONS_RESULTS.md)。本节保留较早隔离探针的输入与结论，不把它追认为完整框架复现。

## 4. 复核探针

从上述固定 commit 下载以下三个原始文件，保持相对路径：

```text
responses_api_agents/simple_agent/app.py
resources_servers/example_single_tool_call/app.py
nemo_gym/rollout_collection.py
```

```powershell
python experiments/nemo_source_probe.py PATH_TO_DOWNLOADED_SOURCES
```

脚本规范化 LF 与末尾换行，校验固定 SHA256，再抽取函数运行。所需依赖只有 Python 标准库，报告明确记录 official_suite_executed=false、framework_installed=false、使用的源码哈希和替身边界。真实运行输出随阶段材料交付，不能把报告中的 false 改写为官方套件已通过。
