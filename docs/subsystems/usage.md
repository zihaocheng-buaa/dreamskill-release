# Use 如何选择和使用技能

[use](../../src/dreamskill/usage.py) 每次读取指定库的一个正式快照。调用方提供非空 `request`，可选的 `context` 按原顺序包含 user 和 assistant 消息。本轮请求接在最后，每轮重新选择。

## 选择

库中至多 30 份技能时使用完整目录。更大的库用全部可见消息查询名称、描述和正文，按 [BM25](../../src/dreamskill/retrieval.py) 取前 30 份，同分按原顺序排列。[选择模型](../../src/dreamskill/selection.py)只看到消息和每份候选的 `skill_id`、`name`、`description`、正文中的 `##` 标题。标题可提示某个相关步骤，明确的适用范围仍然有效。

选择模型在 `Conversation` 下按顺序读取各轮发言，在 `Skill catalog` 下逐份查看目录。比如一封改期邮件可以同时用到面试排期和邮件写作两份技能，模型用 `SelectionReview` 返回 `{"skill_ids": ["interview-scheduling", "email-writing"]}`。程序去除 ID 首尾空白并合并相同 ID。剩下的每个 ID 都须唯一对应本轮召回的一份技能。程序按正式库顺序加载所选版本。即使旧库中有同名技能或名称带首尾空格，也能通过 ID 区分。空库省略选择调用，合法的 `{"skill_ids": []}` 也会继续回答。

## 回答和记录

[回答模型](../../src/dreamskill/execution.py)和[评测中的个人助理](../../src/dreamskill_eval/prompts.py)共用[基础回答指令](../../src/dreamskill/prompts/execution.py)。纯文本任务要求根据本场对话回答，遵循用户要求的语言和格式。选中至少一份技能时，DreamSkill 另加一条使用指导，要求模型结合各份技能中适用的部分，忽略无关内容。用户当前的要求只覆盖与其冲突的部分。除非任务需要，回复中不展示技能名称、检查过程或私人细节。无论学习时采用哪种模式，选择和回答模型都不接收快照中的[技能历史和公开经历](runtime.md#正式技能库)。

Python 调用方可以通过 `tools` 和 `tool_executor` 提供工具。工具指令要求遵守用户授权和确认条件，每次请求都提示本轮剩余的工具调用次数。次数耗尽时，模型应报告尚未完成的操作。[内部试用](replay.md)复用选择与回答函数，在临时库上完成文本任务。

`UseRun` 记录快照、召回、所选版本、回答和用量。成功交付回答时状态为 `completed`。用 `selection.status` 区分三种情况。

| 选择结果 | 送给回答模型的技能 | `to_conversation()` 中的 `selected_skills` |
| --- | --- | --- |
| `selected` | 已选技能 | 对应的 ID、名称和版本 |
| `no_applicable` | 无 | 空列表 |
| `failed` 且选择输出在[修复](runtime.md#运行配置)后仍然无效或被截断 | 无，保留 `selection.error` | `null`，防止后续学习将故障理解为主动空选 |

选择遇到连接、鉴权等错误时，状态为 `selection_failed` 并停止回答。内部试用遇到选择失败时也会停止该次试用。回答失败返回 `execution_failed`，归档错误抛出 `UseRunError`。使用本身不更新技能。

## 消融实验中的 Use

[消融配置](eval-methods.md#dreamskill-ablations)让 Selection 根据目录中的主题、描述和小节标题挑选相关记录。回答模型用同一段简短指令结合当前请求理解这些记录。没有命中时只提供基础指令、可用工具和本场对话。学习经历、历史说明和 Decision 理由都不进入回答。

取消 Selection 时只替换 Test 的选择步骤。程序按 BM25 得分从高到低取正分且达到下限的记录，同分时保持原顺序。没有达到下限的记录就不加载。小库也按分数筛选，选中后仍按库内顺序交给回答模型。

## 排查首答遗漏

先在 `run.json` 核对 `candidate_skills` 和 `selection.skills`，分别确认目标技能是否进入候选、实际加载了哪个版本。再看 `calls/respond.json` 的 `attempts[0].request_messages`。第一条 system 消息是基础回答指令。有技能时，第二条 system 消息是使用指导，随后按库中顺序为每份技能各发一条 system 消息，包含 `SKILL.md` 的名称、描述和完整正文。没有选中技能时，基础指令后直接接原对话。使用工具时，后续请求还包含工具调用和返回值。

如果适用规则已完整送达，直接检查成品里哪些条目应该出现、哪些应当省略、哪些条件会改变结果。回答中解释了规则，也可能在成品中违反它。比较回答方式时，固定原请求、所选版本和加载顺序，重复生成首答，单独记录每次结果。
