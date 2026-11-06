# R1：Windows 开发、Actions 执行与原始证据回读

日期：2026-11-07。结论来自 GitHub Actions，不以本地 WSL 安装或未完成尝试替代。

## 运行身份与完成标准

- 教学 v0.1.0 已固定于 main 的 119674fd80834271e9f92526b054c3fae51c90c0，P4/P5/交付记录分别经 PR #4/#5/#6 合并。
- R1 实验源码提交：42564a93c5b408f0eb9f3d3beee818c0129fce47。
- [六例 Actions run 42294578842](https://github.com/GXL911/Nano-Gym/actions/runs/42294578842) 成功；[原始 artifact](https://github.com/GXL911/Nano-Gym/actions/runs/42294578842/artifacts/13541496169)。
- 上游 NeMo Gym v0.7.0：1f8afc71d45fac14872d86fe300374afa2001e7a；Actions Ubuntu、Python 3.13.14；tracked git status 为空，原源码/lock 未修改。
- 原 lock SHA256：b6ffef4af67f0adf3435fbdb265864f48b66eaa78804ad8d8293a98618dfbd41。
- Artifact ZIP SHA256：90e0d05b0f769c31befa4ed40e038800bb375f71b42bb26b9d9d4c545486781e。
- 下载到 Windows 后，标准库校验器实际通过：6 例、112 个纳入清单的文件。ZIP、哈希清单、上下游中间材料均保留。

R1 绿色代表六例有效执行及控制/证据完整性断言通过，未要求 canonical 工具数或 Health 必须健康。Windows 本地与教学 Actions 当前为 427 项：原 425 项加两项记录器检查，不把六例重复计进 pytest 数量。

## 六例实际输出

| 路径 | 脚本 | 模型 POST | get_weather POST | 内部执行工具记录 | canonical 工具记录 | canonical Gap |
|---|---|---:|---:|---|---|---|
| legacy /run | 合法查询 | 2 | 1 | completed ×1 | completed ×1 | resolution_unavailable |
| legacy /run | 非法 JSON | 2 | 0 | failed/JSONDecodeError ×1 | 同一失败 ×1 | resolution_unavailable |
| legacy /run | 非法后修正 | 3 | 1 | failed + completed | 两条均保留 | resolution_unavailable |
| Environment/session | 合法查询 | 2 | 1 | completed ×1 | 0 | 空 |
| Environment/session | 非法 JSON | 2 | 0 | failed/JSONDecodeError ×1 | 0 | 空 |
| Environment/session | 非法后修正 | 3 | 1 | failed + completed | 0 | 空 |

所有 Reward 为 1.0，遵守原天气示例的请求意图评分；没有用 Nano 的动作回执评分替换它。get_weather POST 只统计业务工具端点，不把 seed、verify、close 请求算进去。14 次模型调用、4 次天气工具请求均有端点侧原始日志。

## 定位到哪个传递边界

以 r1-environment-invalid 为例：

1. Agent 的真实 /responses 返回包含内部 _ng_trajectory，tool_calls 有一条 failed/JSONDecodeError；业务 get_weather 请求确为 0。
2. 真实 agent close 响应为 200，但 agent_observations.records 只有 agent_invocation，没有独立的工具观察记录。固定 SimpleAgent.responses 为 session observations 追加的是 trajectory.invocations。
3. Environment 的 verify/result 仍保留 response._ng_trajectory；并向 Collector 提供 close observations。
4. 真实 Collector 规范化、capture 合并和投影后，ng_trajectory.tool_calls 为空，gaps 也为空。

第一处缺少标准化工具观察的边界是 Agent session/close 回执的构造；后续 Collector 按其正式来源投影，不自动搜索任意嵌套内部轨迹。它不是本探针预先手工删掉工具记录导致的结果。

legacy /run 构成有效否定对照：它会把内部轨迹提升为顶层 ng_trajectory，三例的成功与失败记录都保留。正常查询也在 Environment 路径缺少 canonical 工具记录，所以此现象不只针对非法 JSON。

不能说全部错误证据消失：原内部轨迹仍在，canonical 的对话/函数反馈中也仍能找到 JSONDecodeError 文本。这里观察到的是标准工具执行记录、结构化错误字段及对应 Gap 的缺口。

固定来源：[SimpleAgent responses/run](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/responses_api_agents/simple_agent/app.py#L398)、[Environment 的 close/verify/result](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/environment_servers/single_agent_turn/app.py#L247)、[Collector 正式来源](https://github.com/NVIDIA-NeMo/Gym/blob/1f8afc71d45fac14872d86fe300374afa2001e7a/nemo_gym/rollout_collection.py#L503)。这些原文件也在 artifact 的 upstream-sources 中。

## Health 与 CI 不能混淆

原 NeMo Health 的实际 verdict 为 6 unhealthy。主要 finding 是 14 条 model_call_missing_token_counts：脚本模型不提供真实 token usage。本实验保留原 Health 检查，没有伪造 token 数或忽略该规则来把它改绿。

因此不能说“Health 全通过”，也不能把全局 unhealthy 自动解释为检测出了工具投影缺口。本例的具体缺口由原始执行→close observations→Collector 输入→canonical 的逐段对照确认。Nano 的四类证据检查与 NeMo 的更广 Health 目录不是同一套判据。

## 失败与修复记录

- 首个 R1 工作流在作业创建前因 runner context 使用位置不合适而失败；改为 job 可用的 github.workspace。
- 首次安装门禁把普通 uv pip check 当通用完整性标准，未考虑原 pyproject 的 exclude-dependencies。保留了原始非零结果；按上游明示策略复核后，有 9 项 intentional_missing，unexpected_problems 为空。没有改原 lock。
- 原本在 ASGI 清理结束才统计 HTTP 响应，可能在调用者已读到终帧时少算。Windows 的两项测试固定了终帧前记账、尾部异常保留与传播；Actions 六例重新核对端点计数。
- 本地前置配置/计数尝试不计为六例通过，历史 E8.3 终端输出仍未恢复。

## 证据等级与停止结论

本次已从宽松 DTO/AST 函数探针推进到真实导入组件、真实 schema、loopback HTTP、session/capture 与真实 Collector/Health 函数的六例集成验证。实验负责单进程 uvicorn 启动和六例调度，模型输出可控；未测试分布式 launcher、采集调度/cache CLI、生产并发或真实模型能力，也没有运行完整官方测试套件。

可以支持的结论是：在本固定版本、配置和两条具体路径中，标准工具执行证据的保留具有路径依赖。legacy 对照保留记录；Environment/session 回执链存在上述标准字段缺口。不能泛化为整个 NeMo 的缺陷、框架优劣或所有 Harness 的结论。

六例已有效执行，逐段证据齐全，本问题按冻结协议收口。后续以 Windows 开发/回读与 Actions 执行为主；不继续增加模块或本地安装来追求另一种结果。个人理解验收仍由学习者独立解释，工程通过不代替作答。
