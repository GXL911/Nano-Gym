# P5 验收记录

**历史验证快照**：421/425 项分别对应首轮与整合修复时的固定提交。P4/P5 后续已合并，当前 main 的 427 项与六例 R1 证据见 [交付入口](V0_1_DELIVERY.md)；以下不覆盖原运行记录。

日期：2026-11-07。基线：P4 commit 6e9fe582a0611b980c10ce0a673aab9285db9fde。P5 基于未合并的 P4 分支实施，P1–P3 已在 main；本文件不将 P4/P5 写成已经合入 main。

## 实际本地验证

Windows、Python 3.12.3、pytest 9.2.0：完整回归 **421 passed = 173 P0 + 56 P1 + 38 P2 + 69 P3 + 36 P4 + 49 P5**。

新增 49 项覆盖：两个环境×四脚本的类型回读与评分重算、run facade、Mask/零分保真、Close 修改后的评分前快照、返回前超时回执、预算截断、Gap、admission Failure、损坏投影、六类结构合法但证据冲突的文件、实现版本不匹配、快照缺失、不重复执行工具、不改写保存事实、九类嵌套契约错误、重复 key/非有限 JSON/坏 JSON、写前失败不改文件、坏行及行号、UTF-8、完整身份去重、无末尾换行、取消传播、两个仓库外子进程 CLI 和退出码。

P0 契约、全部原测试、engine/harness/executor/events/projector/health/timeouts 和两个环境的源码保持不变。只在包 __init__.py 增加公开 API 导出，新增 storage/api/audit/fixtures/cli/__main__；pyproject 增加 console script。compileall 和 Git diff 检查通过。

## 保存后实际运行的 13 例

由 `python -m examples.p5_persistence_demo --output PATH` 产生正式 JSONL，再从文件回读并独立 audit。

| 案例 | Reward | Evidence | 离线审计 |
|---|---:|---|---|
| order-success | 1 | healthy | passed |
| order-claim-only | 0 | healthy | passed |
| order-invalid-json | 0 | healthy | passed |
| order-repair-json | 1 | healthy | passed |
| weather-success | 1 | healthy | passed |
| weather-claim-only | 0 | healthy | passed |
| weather-invalid-json | 0 | healthy | passed |
| weather-repair-json | 1 | healthy | passed |
| verifier-error | null / Mask | healthy | unobserved |
| close-error | 1，附 Cleanup | healthy | passed |
| late-timeout | 1，Execution failed | healthy | passed |
| projection-loss | 1 | unhealthy | failed，评分仍 matched |
| admission-error | 无 Verification，主 Failure | healthy | passed，评分 not_applicable |

failed/unobserved 是预期的故障诊断，不被为了“全绿”而消除。审计不修改原 Reward；通过审计的 admission Failure 仍然是执行失败。

## 普通安装包验证

使用 `python -m pip wheel --no-deps . --wheel-dir ../p5-wheels` 构建普通 wheel，并运行 `tools/installed_smoke.py --wheel PATH`。脚本实际创建全新的临时 venv，非 editable 安装，在仓库外目录调用 console script 和 python -m nano_gym，完成两个环境的 run→inspect→audit；模块路径在该环境的 site-packages。两个环境均使用 repair-json，得到 1 分且 audit passed。

本地 wheel 35,658 bytes，SHA256 `6cb0e5784ae2d99c6a6bfb3a7defdd101cdeb621986692be8ad4d2b03dc080a6`。Wheel ZIP 的时间戳可能影响重新构建的整包哈希；跨安装实现身份由规范化 Python 源码哈希另行记录。

CI 增加 P5 13 例和全新 wheel 安装检查，沿用 Ubuntu/Windows × Python 3.11/3.12。当前提交的远程结果在交付回执中单独记录，本地结果不预先宣称远程成功。

## G01–G14 对照

| Gate | 当前行为证据 |
|---|---|
| G01 | P4 同一 Runner/模板复用测试；P5 两环境普通 wheel CLI |
| G02 | P1 独立 World/模型游标；P4 天气表和账本隔离 |
| G03 | P1 private_spec_never_reaches；P4 合法工具输出前后可见性 |
| G04 | P1 false_claim 与 P4 correct_weather_in_final_text |
| G05 | P2 invalid_json_preserves_failed_processing；P5 JSONL 保真 |
| G06 | P1 Verifier Mask 与有效零分；P5 Mask 不被离线重算替换 |
| G07 | P3 故障矩阵/清理日志失败；P5 Close 异常及评分前快照 |
| G08 | P0 决策内重复 ID；P1 跨决策重复 ID；P2 冲突证据 Gap |
| G09 | P2 删除/交换/伪造投影；P5 损坏投影回读后再检出 |
| G10 | P5 两环境×四脚本重建嵌套类型、关键字段保真、13 例实际文件 |
| G11 | P1 批次和零预算；P3 超时；P5 保存未执行尾请求 |
| G12 | P1/P4 模板新 Episode 确定性，P5 保存固定脚本和源码身份 |
| G13 | P2 三态、失败投影/检查器反例；P5 原 Health 与重算 Health 对照 |
| G14 | P3 分数/执行/健康组合；P5 完整保留并独立审计 |

这些是本地教学合同的工程证据。没有由 pytest 数量推出个人已经理解或项目具备研究新颖性。

## 源码对照及范围

固定 NeMo 的两个场景源码函数隔离探针实际执行成功，细节、来源链接、输入形状与 DTO/HTTP 替身限制见 SOURCE_COMPARISON.md。不是完整 NeMo 安装、官方测试或历史 E8.3 的复现。其他三个框架未运行。

P5 提供了教学 v0.1 所需的保存、回读、离线审计和 CLI。本地 Gate 检查已有证据；PR 合并、发布/tag 和完整外部框架集成复现实验是不同事项，本阶段不自动宣称完成它们。

## P5 后整合复核：2026-11-07

以上 421 项是 9a9752b 的固定验证快照。整合审查新复现并修复两处 audit 缺口：Masked/版本不同时仍应发现权威快照身份矛盾；脚本反馈依赖应与模型实际收到的 History 一致。新增四项回归，含查询提交后超时、Close 也失败的保存/审计组合。当前本地完整结果为 **425 passed，P5 检查 53 项**。修复前后探针、当前提交 CI 与安装验证在整合交付回执中保存。

详见 INTEGRATION_REVIEW_v0.1.md。旧样本及 wheel 保持原样；指纹改变后使用对应旧包复核旧评分，新整合样本另存。
