# 运行与存储

[运行层](../../src/dreamskill/runtime/)通过 PydanticAI 与 OpenAI SDK 提供文本和结构化调用。结构化结果在本地验证领域约束，失败可在同一次交付的截止时间内修复。网络重试与修复分别计数。用量统计实际 HTTP 尝试，报告无调用、完整、部分缺失或全部缺失。

## 运行配置

[配置定义](../../src/dreamskill/config.py)使用 `workspace`、`defaults`、`roles`、[`decision_mode`](decision.md) 和 `verification`。相对 workspace 以 YAML 所在目录解析。角色逐字段继承 defaults，温度与推理强度可用 null 清除继承。发请求时解析对应角色的地址、模型和凭据环境变量。

`learner` 负责决定、撤回检查、生成、审阅、出题和诊断。`skill_selector` 从目录选择技能，`responder` 生成回答，`response_judge` 对每份试用回答独立评分。结构化角色用 `native` 或 `tool` 交付 JSON 对象，`responder` 返回文本。调用截止时间默认 600 秒，默认最多重试 2 次、输出修复 3 次。

`verification.enabled` 默认是 `true`。设为 `false` 时，[Generation 直接采用结构有效的首稿](optimization.md#生成与修订)，学习只使用 `learner`。其他验证参数仍须符合配置格式，但只在启用内部优化时生效。

`verification.repeats` 指定同题独立试用次数，`concurrency` 限制同时进行的试用数，每次从选择到评分占一个名额。`VerificationConfig` 两项均默认 3。[根配置](../../config.yaml)和[评测适配器](eval-methods.md)默认试用 3 次，并发上限为 6。`max_candidate_rounds` 默认为 2，允许一次修订。设为 1 时只评首稿。

`native` 在首轮和每次修复中都通过 `response_format` 请求严格的 JSON Schema，并在 system 消息中提供同一份 Schema 和单个 JSON 对象的输出要求。排查网关返回的结构问题时，可在调用记录的 `attempts[].request_messages` 查看实际发送的 system 消息。

每次调用单独使用 `max_repair_attempts`。默认在初次输出后至多修复 3 次，受同一次调用的截止时间限制。原生配置写在 `defaults` 或对应角色下，统一评测写在 `methods.dreamskill` 下，显式值优先生效。网络重试另按 `max_retries` 计数。

结构化输出只有一层完整 JSON 代码围栏时，程序去掉围栏后继续检查重复键、字段、引用和业务规则。仍有错误时反馈给当前模型。空白回答和服务明确标记长度截断的回答会重新生成。返回拒答或传输结果未知时，输出修复不会重发请求。已经执行工具后修复最终文本时保留工具结果，禁止再调用工具。

用 `dreamskill.read_repair_stats(run_dir)` 读取一次学习或使用的分项统计。每个阶段和动作分别列出首次有效、修复成功、输出失败、其他失败和进行中的调用数。一次正常的工具调用及后续作答算一次交付。核对实际用量时仍看每次 HTTP 请求。

## 正式技能库

[存储层](../../src/dreamskill/storage/library.py)维持 `<workspace>/libraries/<library_id>/`。快照固定每份技能的版本，读取正文时核对 SHA-256。`init` 可以建立空库或从种子建立版本 v1。只有 `learn` 或 `use` 可自动初始化缺失的 `personal`。

快照保存两类历史，都独立于 `SKILL.md`。

- `snapshot.history` 按技能 ID 保存有序的 Skill History。每条包含来源运行 `run_id`、决定理由或工作流与步骤摘要 `reason` 和 `evidence_refs`，可结合该次运行的输入和决定回查。停用技能会从新快照移除该技能及对应历史。
- `snapshot.episodes` 按会话来源保存供 [Decision 检索](decision.md#检索公开经历)的公开经历。恢复评测检查点后，可检索的经历由恢复的快照决定。运行目录中的其他会话不会自动加入。

学习持有本库的 POSIX 非阻塞写锁。竞争调用立即失败。写者先写入不可变版本和快照并核查可读性，再原子替换 `current.json`。只改变任一类历史也会发布新快照，技能版本保持不变。技能和两类历史均无变化时复用初始快照。

取消或归档失败发生在尝试切换之后时，学习在释放锁前核对当前快照与来源运行。核对失败时返回未知发布状态。指针和归档分别记录，失败状态本身不能推断是否已发布。

## 哪些经历会保留

[保存范围](../../src/dreamskill/episodes.py)取决于学习模式和各项的处理结果。旧快照缺少 `episodes` 时按空列表读取，已有技能和技能历史仍可用。

| 模式 | 本批没有 `failed` 项时新增的经历 | 本批有 `failed` 项时新增的经历 |
| --- | --- | --- |
| `joint`（默认）、`split` | 不追加 | 不追加 |
| `joint_history`、`joint_history_compare` | 每场含用户消息或显式反馈的会话，包括整批 `skip` 或候选为 `kept` 时尚未形成技能的观察 | 只保存 `adopted`、`kept` 或 `skipped` 项的 `evidence_refs` 指向的本批会话 |
| `workflow` | 只保存各步 `evidence_refs` 引用到的会话，包括 `kept` 或没有归属的 `skip`。决定数组为空时不追加 | 不追加 |

例如，在 `joint_history` 和 `joint_history_compare` 下，带名称的 `skip` 和失败的 `edit` 分别引用两场新会话时，只保存前一场。若两项引用同一场，会保留该场的所有用户消息和反馈。失败项不会给新旧片段添加主题或技能关联，但明确标记的撤回仍会在发布时生效。

同一来源只保存一次。跨批重复提交同一会话时，沿用相同的 `source_name`、`source_version` 和显式指定的 `conversation_id`，并保留原来的 `message_id` 和 `feedback_id`。省略 `conversation_id` 时，更换批次标识会产生新来源。

在检索公开经历的模式下，重复提交快照中已有的会话也会影响 Skill History。`joint_history` 和 `joint_history_compare` 中，只要一条决定引用了重复提交的用户证据，整条决定就不追加技能历史。`workflow` 按步骤排除依赖重复会话的部分，保留独立的新步骤。本批的完整决定仍可在运行记录中查到。

入选会话中，每条用户消息或显式反馈都形成一个片段，附上从上次用户发言或反馈到此刻的助手回答和任务结果。`workflow` 还保留逐轮公开工具活动。最后一条用户消息或反馈之后的内容、当轮候选和加载列表不写入片段。用户原话和所附上下文各限 1,500 个字符，过长时保留首尾。对于撤回或替换所依据的用户消息或反馈，只保留用户原话。

发布时，带 `withdraw:` 标记的旧片段及依赖它的旧技能历史从新快照中移除。对于[撤回检查](optimization.md#撤回检查)确认受影响的技能，若该技能停用，或没有被标记的片段指向它，程序会移除与它关联的全部旧片段和该技能的旧历史。未关联技能的旧观察需要先被检索到并明确标记才能撤回。旧快照与运行归档仍保留当时的记录。

移除片段后，`turns` 在原位置保留 `null`。`workflow`、`joint_history` 和 `joint_history_compare` 都为新经历写入[可选字段 `turn_digests`](../../src/dreamskill/contracts/library.py)，逐条保存角色与原始消息或反馈 ID 的摘要。即使同一会话换批提交或追加了消息，`joint_history` 和 `joint_history_compare` 的 Decision 也能[拒绝引用已撤回的证据](decision.md#按主题引用旧片段)。

这两种模式从缺少 `turn_digests` 的旧经历中移除片段时，会用已有的证据引用生成摘要。若旧记录只保留了为区分同批重名 ID 而添加前缀的引用，换批后可能无法识别原始 ID。对于此前已移除且没有摘要的片段，程序只能按原位置识别，调整顺序可能导致误判。

## 运行记录

[归档层](../../src/dreamskill/storage/runs.py)将输入、运行状态和调用记录分别保存在 `<workspace>/runs/<run_id>/` 下。

- `input.json` 记录实际提交的输入。
- `run.json` 以单个原子替换文件保存业务状态、类型化结果、用量和生效的非秘密配置。
- `calls/<call_id>.json` 记录实际请求、可见内容和服务提供的思考字段、HTTP 尝试、修复及错误。认证头和实际密钥排除。

`read_run` 只解析并校验指定目录的 `run.json`，允许完整目录移动，主文件的未知版本或数据错误会报告路径。强制终止时可能只留下最后保存的运行中状态。学习归档中的阶段名为 `decision`、`drafting`、可选的 `verification` 和 `publication`。

查看 `effective_config.verification.enabled` 可确认是否启用内部优化。旧记录的验证配置缺少 `enabled` 时按 `true` 读取。启用时，`items[].rounds` 逐轮记录候选、审阅、试题、试用和诊断。关闭时，有起草的项只记录首轮，`passed` 为 `null`。有效首稿保留 `candidate` 和跳过内部优化的原因，失败则保留错误。最终是否采用以该项的 `status` 为准。
