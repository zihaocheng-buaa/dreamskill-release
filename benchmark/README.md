# 数据构造与评测

## R3 定稿数据

使用 [DreamSkill-150-r3](../HANDOFF.md) 核验和安装定稿包。仓库包含构造程序、校验规则和小型程序测试。人物原始语料、审核记录、定稿包和评测报告独立保存。只复核主表时无需重新合成数据。

| 目录 | 检查内容 |
| --- | --- |
| [L1](l1_synthesis/blueprint/) | 从用户直接表达的做法构造工作流、学习会话与终测任务 |
| [L2](l2_synthesis/blueprint/) | 检查跨场的局部纠正如何支撑隐含偏好 |
| [L3](l3_synthesis/blueprint/) | 检查工具环境、任务初态、业务动作及授权要求 |
| [程序测试](tests/) | 检查来源、生成、发布与回放约束 |

实际交互由 [eval](../src/eval/) 管理。个人助理只能看到公开交互，用户卡、判据和隐藏环境状态由评测侧管理。模型调用与方法生命周期见 [dreamskill_eval](../src/dreamskill_eval/)。

## 历史评测

[静态实验](evaluate.py)和[旧版多轮实验](interactive_evaluate.py)保留早期评测接口，便于解读旧归档。[旧配置](archive/configs/flash-15.yaml.archived)仅用于检查数据版本不匹配时的拒绝行为。论文的配对实验使用[主表复核说明](../docs/reproduction.md)所列的 R3 配置。
