# 文本会话输入

`learn` 接受 [TextConversation](../../src/dreamskill/contracts/conversation.py) 或相同字段的映射，也可以提交有序数组。CLI 从 UTF-8 JSON 文件读取。会话应保留完整消息及原文，Decision 按批处理。

| 字段 | 结构与约定 |
| --- | --- |
| `messages` | 非空数组，按原始顺序提供 `role`（`user` 或 `assistant`）与字符串 `content`。保留空白。可提供 `message_id`，省略时按位置分配 `m0`、`m1` 等 |
| `messages[].candidate_skills` | 当轮提供给选择模型的候选技能，每项包含 `skill_id`、`version` 和 `name`，ID 不重复 |
| `messages[].selected_skills` | 当轮实际加载的技能，字段同候选。提供候选列表时，加载项的 ID、版本和名称须与候选一致 |
| `messages[].tool_activity` | 按执行顺序列出公开工具调用及其结果。每项含 `call_id`、`name`、`arguments`（对象或原始字符串）、`output` 和布尔值 `is_error`。可附 `call_ref` 和 `result_ref` |
| `source_name`、`source_version` | 分别默认 `personal-text` 与 `1` |
| `conversation_id` | 可显式指定来源记录标识。省略时由批次标识和位置确定 |
| `feedback` | 可选用户反馈数组，每项含 `feedback_id` 和 `content` |
| `task_results` | 可选任务结果数组，每项含 `content` |

只有助手消息可以附候选、加载和工具记录。候选和加载分别记录，`[]` 表示明确为空，缺省或 `null` 表示未知。技能已加载只说明正文进入了回答上下文，是否照做需核对实际回答和工具结果。

反馈和任务结果归属于当前会话。缺省表示未提供，空数组表示已提供且无条目。只有用户消息或反馈可以作为学习依据。提交入口复制可变数据，拒绝空批次、重复来源、同一会话内重复的消息 ID 或反馈 ID，以及未知字段。每次提交建立独立运行，`input.json` 保存原始输入和规范化消息。

## 公开事件的顺序

[`workflow`](decision.md#按工作流决定修改) 按消息顺序构建[时间线](../../src/dreamskill/timeline.py)。每条助手回答前先列当轮选择记录，再依次列出每次工具调用及其结果。会话级 `task_results` 和 `feedback` 依次放在全部消息之后。

`joint`、`joint_history`、`joint_history_compare` 和 `split` 的会话中，选择记录只列当轮加载的技能名。要让模型看到本批工具结果，请通过会话级 `task_results` 提供。单独附在助手消息上的 `tool_activity` 不会进入这些模式的学习材料。

遇到跨会话或消息与反馈之间的 ID 重名，程序为引用补充会话与角色信息。工具调用或结果的引用缺失或冲突时，程序另行分配。筛选会话后仍沿用本批引用。选择记录没有独立引用。
