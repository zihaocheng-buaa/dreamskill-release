# DreamSkill 架构

DreamSkill 的主流程是 **Decision → Generation → Use**。`learn` 从公开会话中决定学什么，生成技能并在批末统一发布。`use` 读取正式快照，按当前请求选择技能并回答。调用方将后续交互和反馈交给下一次 `learn`，由此产生的持续学习称为 Evolution。

```mermaid
flowchart LR
    Entry["CLI / Python / 评测适配器"] --> Learn["learn 持有写锁并读取初始快照"]
    Learn --> Decision["Decision（编辑时检查撤回与替换）"]
    Decision -->|新增或编辑| Generation["Generation（起草，可选内部优化）"]
    Generation --> Publication["批末统一发布变动"]
    Decision -->|仅更新历史、经历或停用技能| Publication
    Publication --> Library["正式技能库"]
    Library --> Use["use 读取正式快照"]
    Entry --> Use
    Use --> Answer["选择与回答"]
    Answer -.->|调用方提交后续交互和反馈| Learn
    Learn --> Archive["运行与调用归档"]
    Use --> Archive
```

## 模块分工

| 模块 | 职责 |
| --- | --- |
| [CLI](../src/dreamskill/cli.py) 与 [公开 Python 包](../src/dreamskill/__init__.py) | 接收文件或类型化输入，选择命名库，交付运行结果 |
| [pipeline](../src/dreamskill/pipeline.py) | 持有写锁并按顺序传递批次、决定、候选及结算结果 |
| [Decision](subsystems/decision.md) | 结合会话、当时的选择记录和技能历史决定新增、编辑或跳过。`joint_history`、`joint_history_compare` 和 `workflow` 还从初始快照检索公开经历。前两者按主题返回决定，`workflow` 按工作流提出修改，再按操作和目标合并 |
| [Generation](subsystems/optimization.md) | 沿用确定的名称，写出完整候选并计算它相对正式版的差异。可选的[内部优化](subsystems/replay.md)包括审阅、试用、诊断和修订 |
| [Use](subsystems/usage.md) | 每轮按任务选择技能，读取选中版本的完整指导并回答 |
| [运行与存储](subsystems/runtime.md) | 按角色交付模型结果、归档、提供持锁的原子发布与历史快照读取 |

## 候选采用和发布

程序先完成整批首稿，再按独立项或关联的撤回组决定是否采用。[关闭内部优化](development.md#运行配置与凭据)时，结构有效的首稿可直接采用。默认启用时，程序审阅候选，在临时库上复用 Use 的选择和回答流程试用，有具体改稿意见时才修订。

每批至多切换一次正式指针。只变更[公开经历](subsystems/runtime.md#哪些经历会保留)、补充技能历史或停用已撤回的技能也会产生新快照。Use 的选择模型看到候选目录，回答模型看到选中技能，两者都不接收技能历史和公开经历。关联撤回未能全部完成时，受影响的技能在新快照中停用，其他独立项可以照常发布。具体条件见[采用与保留](subsystems/optimization.md#采用与保留)。`read_run` 可读取当时的决定、候选和试用结果。

## 外部评测

[消融实验](subsystems/eval-methods.md#dreamskill-ablations)通过同一适配器切换写作方式、编辑权限、建库时机和选择方式。只有取消 Selection 的 Test 复用 Full 的学习结果。其他条件各自经历完整交互，后续反馈可能随前面的回答变化。

[Benchmark](../benchmark/README.md) 包含静态数据、D/U/G 时序和历史评测入口。统一评测随同一个 wheel 分发，`eval` 提供交互环境，`dreamskill_eval` 编排实验和方法，`dreamskill` 提供个人技能库的原生学习与使用。

```mermaid
flowchart LR
    Config["实验 YAML"] --> Runner["dreamskill_eval：检查、调度和版本核对"]
    Runner --> Env["eval：会话、模拟用户、工具沙箱与评分"]
    Runner --> Method["方法：作答、学习和冻结"]
    Env -->|公开事件与当轮工具| Runner
    Method -->|答复、学习回执| Runner
    Method --> State["独立个人工作目录"]
    Env --> Evidence["环境归档与分数"]
    Runner --> Report["实验清单、调用及决策记录"]
    Evidence --> Read["离线 Report / show"]
    Report --> Read
```

- [`eval`](../src/eval/) 读取公开题面、私有用户卡、rubric 与工具初态，控制对话和评分，可由外部调用者独立驱动。在线 Judge 查看对话、判据和 L3 的业务与授权证据，环境用逐项判断决定反馈、批准、结束和默认评分。发言模型根据允许表达的目标生成用户原话。环境生成的确定性批准直接进入公开对话。
- [`dreamskill_eval`](../src/dreamskill_eval/) 为每个方法、人物和重复次序创建独立轨迹，将同一实验轮次上限交给各轨迹的环境。学习与终测共用作答与逐轮反馈规则。学习场结束时提交个人状态，全部学习结束后冻结，再分别打开终测。逐轮接口只交付可见事件、真实轮次上限与当轮可用工具。方法端与环境端各用自身模型设置，调用记录包括角色、阶段、重试和可取得的用量。
- [内置与第三方方法](subsystems/eval-methods.md) 通过同一接口提供作答、学习和冻结行为。Runner 按配置加载方法，`eval` 的环境和评分代码与此加载过程无依赖。DreamSkill 方法通过原生 `learn` 和 `use` 使用它的专属技能库。

新运行把真实交付轮数、实际轮次上限和私有验收证据保存在 v4 环境归档。Q7 的一次计罚只进入评分。离线读取和独立评分都沿用归档的轮次上限，v3 继续采用当时的交互与评分语义。独立评分从封存的轨迹重读对应 rubric。公开入口见[评测指南](eval.md)。
