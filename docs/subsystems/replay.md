# Generation 的可选内部优化

启用[内部优化](runtime.md#运行配置)时，[每轮验证](../../src/dreamskill/verification/round.py)先审阅候选文字，通过后用一道新请求检查行为。每次模型调用使用独立上下文，结构化结果以 [JSON 对象](../../src/dreamskill/contracts/evolution.py)交付。

## 审阅和出题

审阅模型对照[起草时的学习材料](optimization.md#生成与修订)检查完整候选，包括核对本批会话和决定引用的旧片段。编辑还提供旧版、历史和 diff，检查是否遗漏条件、增加无依据的要求或误改其他规则。若 `no_learning_reason` 有值，说明没有用户证据支持的变化，停止采用。否则 `issues` 中的具体问题交给 Generation 修订，空数组才进入出题。

对于[用户接受的做法](decision.md)，审阅和出题都关注用户能否继续达到原本的目的。多种实现都能满足时，允许等效处理。仅在用户有明确要求时，才把具体实现写成必须满足的条件。

[出题模型](../../src/dreamskill/verification/tasks.py)读取原始学习材料，隐藏候选、diff 和审阅意见。换题时可见上次请求，程序拒绝忽略大小写和多余空白后相同的请求。题目 `request` 使用新材料，省略偏好提示。`selection_expected` 为 `true` 或 `false` 时检查是否应选中目标，为 `null` 时两种选择均可。`untested` 记录未覆盖的变化。无法形成有效试题时，模型返回 `request=null`，在 `limitation` 中说明原因，暂停采用。

## 同题独立试用

默认并行试用三次。每次从同一临时库和同一条请求开始，独立执行[召回、选择、回答](usage.md)和评分，仅观察首次回答。程序单独记录选择是否符合预期。重复次数和并发上限见[运行配置](runtime.md#运行配置)。

[评分模型](../../src/dreamskill/judge.py)每次只看请求、检查项和其中一份回答。结果对象的 `criterion_results` 按编号返回每项得分和理由。满足记 1，未满足记 0，材料不足记 `null`。

- 通用任务项 `task_checks` 编为 `T1`、`T2` 等，只记录表现，不影响采用或改稿。
- 个性化项 `preference_checks` 编为 `P1`、`P2` 等。全部为 1 时通过，任一项为 0 即未通过。没有 0 且存在 `null` 时记为 `unscorable`。
- 任一次选择、回答或评分调用失败，程序保留各次记录并报告失败。调用完成但有试用无法评分时，暂停采用，保留原因和可用证据。

## 偏差诊断

所有试用均完成且能评分时，程序检查个性化表现和选择结果。各次均通过且选择符合预期时，候选通过。出现偏差时，[诊断模型](../../src/dreamskill/verification/verdict.py)结合原始证据、候选和各次的实际目录、加载内容、回答与逐项评分，在 `TrialDiagnosis.diagnosis` 中解释偏差。

| `candidate_sound` | `revision_feedback` | 本轮处理 |
| --- | --- | --- |
| `true` | `null` | 证据确认指导正确，例如回答遗漏了一条明确指令。候选通过，原始失分保留 |
| `false` | 有具体意见 | 候选有明确缺陷，按[修订规则](optimization.md#生成与修订)处理 |
| `false` | `null` | 试题无效、冲突无法归因或证据不足，暂停采用 |
