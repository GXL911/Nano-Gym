# P0 中文基础：对象能表达什么，不能证明什么

P0 为后续 Runtime 定义数据契约。先读本文，再查 [contracts.py](../nano_gym/contracts.py) 的具体检查；原始 [B](P0B_DESIGN_NOTE.md)、[C](P0C_DESIGN_NOTE.md)、[D](P0D_DESIGN_NOTE.md) 记录保留设计依据与当时的测试结果。

源码开头仍保留早期 starter 的“Complete the TODO invariants before starting P1”提示，这是历史模板注释，不表示当前实现仍有待完成的 P0 TODO。当前代码与回归已经实现对应不变量；本文不改动冻结的 P0 源码或原测试。

## 1. 先补几个 Python 前提

`@dataclass` 帮你根据字段生成初始化、比较等方法；类型注解描述预期，但不会自动拒绝所有错误输入。本项目用 `__post_init__` 在生成的初始化结束后检查不变量，所以某些构造会立刻抛 ValueError。它不会顺便运行工具。

`frozen=True` 阻止常规字段重新赋值，但不递归冻结字段里的字典。`field(default_factory=dict)` 表示每个实例新建自己的默认字典；不是多个结果共享同一个可变默认值。项目还对某些传入字典做快照，防止调用者之后修改原字典影响已构造结果。快照与完全不可变仍是两件事。

`tuple` 是有序、不能原地增删元素的容器。两个 ToolCall 放入 tuple 只表达模型给出的顺序，没有执行效果。后续 Harness 的顺序 `await` 才使工具依次处理；同一个 State 对象作为参数传入，前一次动作的修改才会被后一次读取。`await` 是等待异步调用，不表示自动并行。

后续 `Protocol` 用来描述部件应提供的方法形状，方便替换实现；它不代替业务不变量检查。先理解对象、字段与真实调用，再阅读这些接口。

## 2. P0-A：身份为什么不只需要一个 ID

完整身份是 `(run_id, taskset, task_id, rollout_id, attempt)`。run 区分一次运行，taskset/task 区分任务，rollout 区分逻辑样本，attempt 区分该样本的物理尝试。当前 Runtime 不因此自动提供重试策略。

`capture_id` 只由 rollout 与 attempt 生成，因此不能独自作为全局唯一身份：

```python
from nano_gym.contracts import EpisodeKey

a = EpisodeKey("run-A", "orders", "O-101", "r0")
b = EpisodeKey("run-B", "orders", "O-101", "r0")
retry = EpisodeKey("run-A", "orders", "O-101", "r0", attempt=1)
assert a.capture_id == b.capture_id == "r0"
assert a != b
assert retry.capture_id == "r0-a1"
```

字段不能是空白身份；attempt 必须是非负的实际 int，不能用 True 冒充 1。rollout_id 使用安全字符，不能用 `r0-a1` 这类保留尾缀充当逻辑 rollout，否则容易与 `r0` 的 attempt=1 混淆。Journal 关联与 P5 去重使用完整身份。

预测题：若两个记录只改变 run_id，它们是否是重复 Episode？若只用 capture_id 连接证据，会错配什么？先回答，再看 [events.py](../nano_gym/events.py) 的 `episode_identity` 与 [storage.py](../nano_gym/storage.py) 的去重。

## 3. P0-B：请求不是执行回执

ToolCall 保存工具请求 ID、工具名和原始参数字符串。`arguments_json="{invalid"` 也合法，因为这是模型实际输出过的请求。若在 P0 丢弃，后续就无法把解析失败反馈和原请求对上。

ModelDecision 是一次模型调用返回的决策，v0.1 允许两种形式：非空工具批次，或者非空最终文本。两种必须恰好有一种（XOR）。

| 非空工具批次 | final_text 存在 | 是否合法 |
|---|---|---|
| 是 | 否 | 是，工具请求 |
| 否 | 是 | 是，最终回答；还需检查不是空白 |
| 是 | 是 | 否，本版不接受这种混合输出 |
| 否 | 否 | 否，没有动作 |

```python
from nano_gym.contracts import ModelDecision, ToolCall

request = ToolCall("t1", "reserve_order", "{invalid")
decision = ModelDecision("m1", tool_calls=(request,))
answer = ModelDecision("m2", final_text="Shipped!")
assert decision.tool_calls[0].arguments_json == "{invalid"
assert answer.tool_calls == ()
```

这段代码既没有解析参数，也没有修改库存。最终文本 Shipped! 同样不能自动发货。JSON、工具白名单、参数结构、真实派发是 [ToolExecutor](../nano_gym/tools.py) 的职责。

同一决策内工具 ID 不能重复；跨轮及 Episode 的关联还依赖 Runtime 的作用域检查。不能以“P0 构造成功”为依据声称整个运行的 ID 一定无冲突。

## 4. P0-C：有效零分与无法评分为什么必须分开

问题有两个：任务有没有完成？测量是否可靠？下面三类不能合并。

| 情况 | reward | measurement_valid | mask_sample |
|---|---:|---|---|
| 能可靠确认已完成 | 1.0 | True | False |
| 能可靠确认未完成 | 0.0 | True | False |
| Verifier 不可用，无法可靠测量 | None | False | True |

有效分数可以在 `[0,1]` 内取值，不只限 0/1；本项目两个确定性任务采用二值结果。不可评分必须有非空 failure_kind，不能拿 0 代替 None。failure_kind 作为诊断存在，也不自动意味着应 Mask。

```python
from nano_gym.contracts import VerificationResult

scored_zero = VerificationResult(0.0, True, False)
unavailable = VerificationResult(
    None, False, True,
    failure_kind="verifier_unavailable",
    failure_reason="authority could not be read",
)
assert scored_zero.reward == 0.0 and not scored_zero.mask_sample
assert unavailable.reward is None and unavailable.mask_sample
```

例如三个样本的结果为 `1、0、None/Mask`：有效分数均值是 `(1+0)/2=0.5`，同时必须报告有效 2 个、不可评分 1 个。若强行把 None 变成 0，会得到 1/3，混入测量系统失败。只给均值而隐瞒 Mask 数量也会误导。这个例子说明语义，P0 并没有实现通用聚合器。

components 是诊断分量，本契约不规定它们必须相加或相乘得到 reward。P4 的请求意图分量可以是 1，实际动作目标仍可能是 0。具体公式由任务的 scoring_rule 决定。

## 5. P0-D：一次 Episode 可以同时留下哪些结果

EpisodeRecord 恰好包含 `verification` 或 `failure` 中的一种。Verifier 已运行却无法测量，仍可通过一个无效 VerificationResult 表达，不必强制改成另一个 EpisodeFailure 通道。

| 层次 | 回答的问题 | 不能代替什么 |
|---|---|---|
| ExecutionSummary | 执行怎样停止、模型尝试/工具处理次数多少 | 不证明任务目标完成 |
| VerificationResult | 本次测量是否有效、分数是什么 | 不证明投影记录完整 |
| EpisodeFailure | 哪个阶段无法按结果通道完成 | 不自动产生一条 0 分 |
| cleanup_failures | Close 的附加失败有哪些 | 不覆盖先前主结果 |
| trajectory / evidence_health | 有哪些派生证据及检查结果 | 不由 P0 自动制造 |

admission/seed 等失败可能没有发生评分，应保留 Failure，而非伪造 Verification。Close 出错可作为附加 Cleanup 留在已有分数旁边。`trajectory=None` 表示没有提供轨迹，不能悄悄换成“空轨迹且 healthy”。

到了 P2，Runtime 会实际记录并投影；到了 P5，读取 JSONL 会重新调用这些构造器检查形状。P0 不能仅凭字典结构证明其中每条动作真实发生，这正是后续来源绑定和独立证据检查存在的原因。

## 6. 怎么确认自己掌握了 P0

先独立回答，再查源码与测试：

1. 为什么 `attempt=True` 应拒绝，而 `attempt=1` 允许？
2. 为什么两个 ToolCall 可以先后排列，却不能靠构造 tuple 改变 World？
3. 为什么非法 JSON 请求能被保存，而 reward=NaN 不能成为有效测量？
4. 为什么 Masked Verification 仍占据 verification 通道？
5. 为什么 frozen 对象里的字典仍需要引用/快照分析？

在已安装的仓库中运行原有契约检查与小示例：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_p0_contracts.py tests/test_p0b_boundaries.py tests/test_p0c_verification.py tests/test_p0d_episode_record.py
.\.venv\Scripts\python.exe -m examples.p0c_demo
```

测试是工程证据，自己的解释与迁移作答是理解证据。后续阅读顺序见 [P0–P5 总入口](LEARNING_PATH.md)。
