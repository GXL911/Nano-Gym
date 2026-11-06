# NeMo E8.3 新集成实验冻结协议

日期：2026-11-07。状态：计划，尚未执行；暂记 R1。不得把以下预期写成实测结果。

执行回执：本协议已由 Actions run 42294578842 的六例验证，结果见 R1_ACTIONS_RESULTS.md。以下预期与判决规则保留，不能以实际结果倒改预期；新实验不认证历史 E8.3。

## 固定问题

固定 NeMo commit 1f8afc71d45fac14872d86fe300374afa2001e7a：非法 JSON 的失败事实能否从真实 SimpleAgent 执行器，经指定 /run 路径和正式 collector，进入 canonical trajectory 或留下可对应的 Gap？若没有，第一个缺失边界是什么？

目标为有限范围的真实组件集成复现；不需要覆盖 NeMo 所有功能和官方全套测试。报告列清实际路径和聚焦测试。

## 环境与替身边界

- GitHub Actions Ubuntu runner，满足固定 pyproject 的 Python >=3.13.14。Windows 负责开发与产物回读；不再要求本地 WSL 安装。安装原包/真实依赖，保存 lock、实际版本和 commit；不删除版本约束后宣称受支持安装。
- 真实导入 NeMo schema、Agent、Resources、Environment（对应路径）、session/capture middleware、collector/projector。不抽取 AST，不以宽松 DTO 代替类型。
- 唯一主动可控的业务替身是模型端，在 loopback 返回固定且通过原 schema 的响应。非法 arguments 保持字符串，不由 stub 预解析。
- 原天气 Resources 路由和原意图评分器实际运行；端点侧独立统计模型请求和 get_weather 请求，不从 Agent 日志推断 HTTP 次数。
- 若基础设施必须打桩，列清并收窄结论；依赖/部署失败记录环境失败，不用更多替身填成通过。

## 六例矩阵

路径 A：legacy SimpleAgent /run。
路径 B：SingleAgentTurnEnvironmentServer /run，经 agent session/close。
两者均经过真实 collector，启用正确 rollout 身份与 evidence/capture 配置。

| 每条路径的固定脚本 | 预期模型调用 | 预期 get_weather 请求 | 测量目标 |
|---|---:|---:|---|
| 合法查询→最终回答 | 2 | 1 | 成功事实逐段传递 |
| 非法 JSON→最终回答 | 2 | 0 | JSONDecodeError 失败事实传递 |
| 非法 JSON→合法修正→最终回答 | 3 | 1 | 两请求、两种执行结果分别保留 |

计数是冻结脚本的预期，不是已观察结果。原天气示例按意图评分；其 Reward 不证明实际执行，也不能直接与 Nano 行动回执分数比较优劣。

## 必须保留的原始材料

1. commit、Python/依赖、有效配置/哈希、路径、capture 开关、任务/rollout/attempt 身份。
2. 模型端原始请求/响应、arguments、第二轮 History、资源端 get_weather 实际计数。
3. Agent 执行记录、/responses 返回、agent close observations（适用时）、/run 原始结果。
4. collector 原始输入与 canonical 输出，全部 Gap、实际 Health 及启用范围。
5. 命令、退出码、stdout/stderr、断言结果、文件哈希。

用 invocation/tool ID 关联，不靠位置或相似文本。先保存来源，再做摘要。

## 对照与判决

- canonical 保留 failed/JSONDecodeError：该路径/配置未观察到所假设的遗漏，保留否定结果。
- 缺记录但有对应 Gap：报告有标记的不完整。泛化 model_calls_unavailable 不自动等于已保留具体工具错误。
- 源头有事实，生产输入确有该来源，输出无记录且无对应 Gap：定位缺失边界，再根据原 contract 判断信息损失，结论限于路径/配置。
- 手工 nested-only 投影另作输入形状对照，不能代替真实路由结果。
- 原 schema 拒绝输入或环境未启动：无效实验/环境失败，不能计为遗漏复现。

六例有效执行、逐段输出齐全即可停止；不改问题追求阳性。若路径间不同，报告路径依赖。

## 历史记录关系

R1 为新实验。结果相同可以写“本次在固定版本/路径重新观察到”；结果不同则保留差异。两者都不证明历史 E8.3 那次已经运行。只有找回旧原始输出并核验身份/版本后，才更新旧证据条目。
