# P1–P3 主分支整合记录

日期：2026-11-06。按用户要求合并 P3 及其尚未合并的 P1/P2 依赖，保留原阶段提交历史。

| 阶段 | PR | 原阶段 Head | main 合并提交 |
|---|---|---|---|
| P1 | [#1](https://github.com/GXL911/Nano-Gym/pull/1) | cd085d1e4234d1bf73478f767422a92c3756602a | 77cb927c70a9f863e31e5adce6ee99841fe78006 |
| P2 | [#2](https://github.com/GXL911/Nano-Gym/pull/2) | 4168f914c778852a59a0e3b6db71986dbbdcc6ca | 439791a671eaddd705cecbe0cbeeaa2229051ed0 |
| P3 | [#3](https://github.com/GXL911/Nano-Gym/pull/3) | 0cae646a5bd058bc800e7655c0105c9fa77c9ad2 | 5d0c63134400d88f90f80c4bf390a67296050786 |

合并前核对了每个固定 Head 的成功 CI、PR 差异和 review 状态；没有待处理的 review。依次取消 draft、合并父阶段，再把下一阶段 retarget 到 main，以 expected_head_sha 防止误合入移动后的代码。使用 merge commits 保留堆叠提交祖先关系。

最终 main 与 P3 Head 的文件树没有差异。main 完整回归 336 passed；[合并提交 CI](https://github.com/GXL911/Nano-Gym/actions/runs/42218638342) 成功，覆盖 Ubuntu/Windows × Python 3.11/3.12。三个 PR 的说明已更新合并信息。

P4 从 main 的 5d0c631 新建 feat/p4-weather-environment。阶段文档中的旧测试数量、分支与当时的未合并状态是历史验证快照；当前阶段状态以 README 和本记录为准。
