# 子系统

[架构说明](../dreamskill-framework.md)描述模块间的关系。本目录说明各模块的输入、返回与状态。

| 页面 | 负责内容 |
| --- | --- |
| [文本会话](data.md) | 消息、当轮选择记录和反馈引用 |
| [Decision](decision.md) | 技能历史、主题归属、学习决定和[撤回检查](optimization.md#撤回检查) |
| [Generation 与候选采用](optimization.md) | 生成首稿、可选修订和正式发布 |
| [Generation 的可选内部优化](replay.md) | 候选审阅、独立试用、逐项评分和偏差诊断 |
| [Use](usage.md) | 按 ID 选择、加载所选技能和执行当前请求 |
| [运行与存储](runtime.md) | 角色、SDK、写锁、版本与运行归档 |
| [内置评测方法](eval-methods.md) | 方法配置、上游版本、适配范围与证据位置 |

提示词位于 [prompts](../../src/dreamskill/prompts/)。使用方法见[开发说明](../development.md)，检查入口见[测试说明](../testing.md)。
