# 教学 v0.1 当前交付入口

日期：2026-11-07。P0–P5 的实现已整合；阶段旧报告是各自固定提交的验证快照，当前状态以本文件与 README 为准。

## 合并链

| 阶段 | PR | main 合并提交 |
|---|---|---|
| P1 | #1 | 77cb927c70a9f863e31e5adce6ee99841fe78006 |
| P2 | #2 | 439791a671eaddd705cecbe0cbeeaa2229051ed0 |
| P3 | #3 | 5d0c63134400d88f90f80c4bf390a67296050786 |
| P4 | #4 | ee7af8b59e5be80acb2a382bde03e09d30bad1d5 |
| P5 | #5 | 0123620fbb1b8596df7d44adce35d9fabd9c7569 |

P5 在 P4 合并后转向 main，再以固定 Head bc5a634 合并，保留原提交历史。合并实现与该 Head 文件树相同。

## 当前工程证据

- 在合并提交实际运行完整回归：425 passed；P0 原契约及早期测试保持不变。
- 普通 wheel 在全新临时 venv 非 editable 安装，仓库外运行订单/天气 repair-json，再 inspect/audit，均为 1 分且审计 passed。
- [合并提交 CI](https://github.com/GXL911/Nano-Gym/actions/runs/42260584569) 成功；Ubuntu/Windows × Python 3.11/3.12，包含全部示例与全新 wheel 检查。
- 13 例正式记录：11 passed、1 Verifier Mask 的 unobserved、1 投影损坏的 failed，预期故障不删除。
- 源码身份 SHA256：7c4f689d5186302ce623e6c1446a42f0a07b6fb844e75f8356d1edd47d00d336。源码、wheel、样本哈希清单随最终交付附上；文档/实验脚本不改变包内实现身份。

G01–G14 逐项测试映射见 P5_VALIDATION.md；保存和审计规则见 P5_PERSISTENCE_AND_AUDIT.md；核心决策见 DECISIONS.md。

## 独立运行

```powershell
python -m pip install PATH_TO_WHEEL
nano-gym run --environment order --scenario success --output episodes.jsonl
nano-gym run --environment weather --scenario repair-json --output episodes.jsonl
nano-gym inspect episodes.jsonl
nano-gym audit episodes.jsonl
```

audit 不执行工具，不覆盖分数。完整身份重复、损坏行、未知版本显式报错。不同代码版本的评分重算保守标记 unobserved；旧记录用其配套 wheel/源码复核，历史产物不覆盖。

## 外部实验与理解验收

NeMo 固定来源比较见 SOURCE_COMPARISON.md，六例协议见 NEMO_E83_INTEGRATION_PROTOCOL.md；真实执行结果另立 R1 报告，不回填历史 E8.3。

个人独立作答：工具已完成查询，返回前超时，随后 Close 也报错。先解释 Execution、Reward/Mask、Cleanup、回执和离线审计，再删除 Trace 执行记录/权威回执分别预测变化。工程测试通过不替代个人作答。
