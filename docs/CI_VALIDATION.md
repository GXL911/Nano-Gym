# Windows 开发与 GitHub Actions 验证

日期：2026-11-07。当前工作方式以 Windows 源码开发、GitHub 审查、Actions 执行为主。本地 WSL 的前置尝试不算六例验证完成；原日志保留，后续依据固定提交的 Actions 结果。

## 两条工作流

| 工作流 | 环境 | 验证对象 | 可下载产物 |
|---|---|---|---|
| Tests | Windows/Ubuntu × Python 3.11/3.12 | 教学 Runtime 回归、全部示例、普通 wheel 全新安装 | JUnit、13 行正式 JSONL、审计摘要、仓库外安装记录 |
| NeMo R1 real-component evidence | Actions Ubuntu、Python 3.13.14、固定 NeMo commit/uv.lock | 两条真实路径×三个固定脚本，真实 schema/session/capture/Collector | 原 HTTP 请求/响应、Close 回执、capture、每级 Collector 输入/输出、Gap、Health、依赖与文件哈希 |

Nano-Gym 的 Windows 支持与 NeMo 的原依赖约束分别验收。无需在 Windows 本机安装完整 NeMo；Ubuntu runner 满足上游的 Python 和 Linux 依赖要求。

## Windows 本地工作

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m py_compile experiments\nemo_r1_integration.py experiments\r1_wire.py tools\validate_r1_evidence.py
```

v0.1.0 标签固定 425 项原回归。本分支新增两项纯标准库 HTTP 记录器检查，合计 427；没有增加 Nano-Gym 运行时依赖。记录器在转发终帧前保存响应，避免调用者已读取结果、ASGI 清理尚未结束时出现少算；尾部异常仍保留且传播。

## Actions 触发与证据

Tests 随 push/PR 运行。R1 在相关脚本或工作流的 PR/main push 时运行，也提供 workflow_dispatch 手工入口；一次运行包含六例，不随机抽样、不增加模型重试。

R1 checkout 固定 upstream SHA，安装原 frozen lock，检查实际依赖，再运行原类型与真实应用，使用本地 loopback HTTP。模型端为确定性脚本；单进程 uvicorn 启动和六例调度由实验负责。调用真实 Collector 规范化、capture 合并、投影和 Health 函数；不测试分布式 launcher、批量调度/cache CLI 或在线模型能力。

artifact 同时保存原 uv.lock、pyproject 和本实验涉及的关键上游源码，保留原许可证头，并纳入逐文件 SHA256 清单；后续梳理不依赖重新安装本地实验环境。

固定上游 pyproject 明示 exclude-dependencies，主动裁剪 mlflow 的部分依赖。工作流保留普通 uv pip check 的原始非零结果，再按原声明核对：明确排除项另列 intentional_missing，任何未声明的缺依赖或版本冲突仍失败。不会修改上游 lock 或把这些警告隐去。

所有 action 固定 commit。工作流仅 contents:read，不需要模型密钥。无论安装、实验或断言在哪一步失败，都尝试上传日志和已产生的原始文件。失败样本不删改为成功；下一次运行有独立 run-id/attempt。

## Windows 回读 Actions 产物

下载 nemo-r1-RUN_ID-ATTEMPT artifact，解压到新目录：

```powershell
Expand-Archive -LiteralPath .\nemo-r1.zip -DestinationPath .\outputs\r1-ci-run
python tools\validate_r1_evidence.py .\outputs\r1-ci-run\r1-results --report .\outputs\r1-ci-validation.json
```

校验器只用标准库。它检查 SHA256 清单完整性、上游身份/依赖、六例覆盖、实际模型/工具请求计数、必须的中间文件和 Health 报告。它不预设 canonical 工具数或 Health 必须 healthy；这些是研究结果，必须按实际证据解释。

GitHub artifact 保留 30 天。阶段交付应另存原 ZIP、run URL、commit、校验结果与哈希，避免临时下载链接成为唯一历史证据。

## 状态解释

绿色 Tests 支持教学实现通过当前回归/安装检查。绿色 R1 支持六例有效执行、控制和证据完整性，不自动证明 NeMo 没有投影差异。若真实调用链保留失败事实，接受该路径的否定结果；若遗漏，定位具体来源边界。两者都不会补造历史 E8.3 的运行记录。
