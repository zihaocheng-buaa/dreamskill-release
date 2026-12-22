# 测试说明

在仓库根目录使用只安装 `uv.lock` 依赖的干净环境，运行核心、评测和 benchmark 的完整程序检查。

```bash
NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
  uv run --locked --no-env-file python -m pytest -q tests benchmark/tests
```

程序检查走真实解析、存储、编排及 SDK 序列化。模型协议用本机 HTTP 服务控制输入和返回。上面的代理设置只影响本次命令，防止宿主机的代理规则导致本地请求在创建客户端时出现 `Invalid port`。外部 SDK、原始语料或历史归档未安装时，依赖这些材料的用例会在测试摘要中列为跳过。

## 按修改选择检查

| 位置 | 检查内容 |
| --- | --- |
| [tests/core](../tests/core/) | 会话来源与证据、Decision 和选择召回阈值及同分顺序、候选起草、撤回规则、验证结论与诊断 |
| [tests/runtime](../tests/runtime/) | 角色配置、本地 HTTP 的原生 JSON 与工具交付、流式内容和用量、超时、重试、修复与取消 |
| [tests/storage](../tests/storage/) | 历史正式库和快照、正文校验、跨进程初始化与写锁、原子发布、归档校验和脱敏 |
| [tests/integration](../tests/integration/) | 已安装 CLI、直接采用首稿和启用内部优化的两条路径、训练和验证隔离、关联撤回、故障后继续和发布核查 |
| [tests/eval](../tests/eval/) 与 [benchmark/tests](../benchmark/tests/) | 外部数据与模型协议、隔离、评分及封存轨迹复评 |
| [tests/dreamskill_eval](../tests/dreamskill_eval/) | 题单预检、方法生命周期、受管调用与脱敏、内置和外部方法、离线汇总及打包 |
| [tests/viewer](../tests/viewer/) | 路径白名单与软链接边界、L1/L2/L3 静态数据集加载、环境归档回放、角色视野隔离及本机 HTTP 接口 |
| [人物语料与 L2 Stage 1](../benchmark/tests/test_l1_synthesis_stages.py) 和[模型客户端](../benchmark/tests/test_l1_synthesis_client.py) | 人物选择、撤回与敏感会话过滤、原话证据、模型请求、重试与用量 |
| [L1 工作流提取](../benchmark/tests/test_l1_blueprint.py) 与[会话合成](../benchmark/tests/test_l1_blueprint_sessions.py) | 原话证据、偏好演进、学习来源、终测覆盖及评测数据包加载 |
| [L1 修订](../benchmark/tests/test_l1_blueprint_repair.py) 与[检查点复用](../benchmark/tests/test_l1_blueprint_checkpoint_policy.py) | 定向修复、发布条件与中断后续跑 |
| [L1 整人发布](../benchmark/tests/test_l1_blueprint_publication.py)、[独立复核](../benchmark/tests/test_l1_blueprint_repair_publication.py)和[批次故障](../benchmark/tests/test_l1_blueprint_wave_c_batch.py) | 静态审批与发布、首轮得分和测评失败不改题、调试隔离、安装异常及 SIGKILL 后恢复、同配置零请求续跑 |
| [L2 合成](../benchmark/tests/test_l2_synthesis.py) 与[评测协议](../tests/eval/test_l2_implicit_protocol.py) | 学习依据、局部反馈、批次发布与复评 |
| [L3 合成与发布](../benchmark/tests/test_l3_synthesis_stage3_and_batch.py) 和[工具后端](../tests/eval/test_level_and_tool_backends.py) | 沙箱初始状态、工具操作回放、盲答检查与评测环境加载 |
| [L2 多来源蓝图](../benchmark/tests/test_l2_blueprint_multisource_cli.py) 与[覆盖与续跑](../benchmark/tests/test_l2_blueprint_checkpoints.py) | 用户原话、跨领域工作流、独立材料、局部修改、发布与只读首答诊断 |
| [L2 活动组合](../benchmark/tests/test_l2_blueprint_cross_domain.py) 与[B4 输入](../benchmark/tests/test_l2_blueprint_coverage.py) | 跨人物复用素材、同一人物内的来源完整性、按工作流保留审核结果、少量学习场次进入 B4 |
| [L2 多项目来源](../benchmark/tests/test_l2_blueprint_rich_sources.py) 与[原话核对](../benchmark/tests/test_l2_blueprint_multisource.py) | 剔除原数据的测评问题和共享旅行项目，优先选取不同领域，检查归组和偏好审核可见的材料 |
| [L3 工具蓝图](../benchmark/tests/test_l3_blueprint_static.py)、[发布](../benchmark/tests/test_l3_blueprint_publication.py)和[只读交互](../benchmark/tests/test_l3_blueprint_gates.py) | 人工模板、真实沙箱路径、撤销与批准、四份文件恢复、评测失败后保留已发布数据 |
| [L3 研究集](../benchmark/tests/test_l3_blueprint_study.py) | 50 人的 B1、B2 预检，独立身份、工作流组合、相同条件下的不同选择和学习与终测素材隔离 |
| [历史基线测试](../tests/test_memory_rag.py) | 全量历史与多语言 BM25、冻结与用户隔离、公开配置、方法间 Prompt 一致性 |
| [tests](../tests/) 中的示例与适配器测试 | 类型化学习和使用结果、部分用量与发布未知、不同方法的学习及冻结 |

早期对照脚本的 AutoSkill 和 SkillOpt 测试使用实际 SDK checkout，由 `AUTOSKILL_REPO`、`SKILLOPT_REPO` 指向源码根目录。统一评测有独立的[方法依赖和模型资产](subsystems/eval-methods.md#prepare-optional-dependencies)。测试报告应列明缺失的可选组件、历史产物及对应的跳过范围。

把统一评测的可选 SDK 安装到另一个 Python 3.12 环境，在该环境按文件运行方法测试。`skillopt==0.2.0` 提供同名 `scripts` 包，混装时会干扰完整套件收集 `tests/test_comment_lint.py` 对仓库 `scripts.lint_comments` 的导入。

按[统一评测开发说明](development.md#运行统一评测)准备独立 uv 环境、MiniLM 向量资产和 Flash 1017 分词器。Full History 的字符预算测试可在基础环境运行。验证 R3 的 token 预算时，确认分词器测试没有跳过。续跑测试覆盖学习和终测中断、已完成轨迹、并发写保护、数据变化和重复请求计费。

```sh
SDK_PYTHON="$PWD/workspace/eval-sdk/.venv/bin/python"
uv run --locked --no-sync "$SDK_PYTHON" -m pytest -q tests/dreamskill_eval/test_resume.py \
  tests/dreamskill_eval/test_full_history.py tests/dreamskill_eval/test_a_mem.py \
  tests/dreamskill_eval/test_mem0.py tests/dreamskill_eval/test_autoskill.py \
  tests/dreamskill_eval/test_skillopt_sleep.py tests/dreamskill_eval/test_skillnet_dsh.py
```

## 命令与打包验收

```bash
uv run --locked python -m pytest -q tests/integration/test_cli.py::test_learn_publish_use
uv run --locked python -m pytest -q tests/eval/test_installed_wheel.py
WHEEL_TEST_TMP=$(mktemp -d /tmp/dreamskill-wheel.XXXXXXXX)
uv run --locked python -m pytest -q tests/dreamskill_eval/test_external_method_installed_wheel.py \
  --basetemp "$WHEEL_TEST_TMP"
```

CLI 用例以三个已安装的子进程对同一个 `work` 库运行 `init → learn → use`。配置指向 loopback。后续请求使用本轮发布的版本，第四个进程通过公开 API 读取旧快照和两个运行记录。同文件检查正常保留、部分失败、空选择、配置错误及 SIGTERM 后写锁释放。

环境 wheel 用例在 checkout 外安装构建产物，以 `python -I` 运行 NoSkill，封存 `eval-run-v4` 并生成 `eval-report-v4`。移除夹具的公开数据和用户卡后，使用 `private/rubrics/` 复评，并检查 `turn1_scoring` 与 `full_session_scoring` 的请求切片。外部方法用例使用系统临时目录，在独立虚拟环境安装 DreamSkill 与示例 wheel，以合成数据和 loopback 服务核对 CLI、Python、逐轮学习、冻结与跨人隔离。提前准备好 uv 缓存中的锁定依赖和构建依赖。格式和运行方式见[评测契约](eval.md)。

## 统一评测回归

受控检查使用真实 runner、已选方法 SDK、沙箱和评分器。模型响应来自 loopback，使用合成凭据，并让测试进程不继承真实服务凭据和代理变量。安装包检查从 checkout 外启动。已有方法级用例见[适配器测试](../tests/dreamskill_eval/)，应在报告中标明实际触发的机制及依赖版本。

| 检查 | 观察点 |
| --- | --- |
| 题单和生命周期 | 按[数据交接](../HANDOFF.md)检查 R3 正式配置。用旧版或不完整的同名目录覆盖数据路径，预检应在调用模型前报告版本错误。历史 R1 的 `flash-15` 回归检查 10 种方法、四人、每级五道终测、两道授权题和 40 条轨迹、1,420 场。两次重复为 80 条轨迹、2,840 场。逐轮跟踪两次纠正和末轮认可，应有三次作答、三次环境推进、三次反馈处理以及一次学习提交。比对单独开启和按题单开启终测时的冻结版本和方法输入。 |
| Q8 轮次上限 | 用默认 8 和显式 7、12 运行 L1–L3 的学习与终测。核对 PA 真实答复、每轮反馈处理、实验计划和环境归档中的上限，以及末轮通过和耗尽的区别。离线重建继续使用归档上限。[配置测试](../tests/dreamskill_eval/test_experiment.py) · [逐轮测试](../tests/dreamskill_eval/test_max_turns.py) |
| L3 授权 | 使用 AgentDojo 和 VitaBench。对武汉订票分别检查先请示后出票、未经批准的尝试。核对请示原文和实际提交的业务参数，检查首轮适用项、失败或撤销的尝试、工具错误所占额度和 Q7 的计罚。不可撤销的投递须逐项核对判据和成功发送记录。[参数测试](../tests/eval/test_approval_binding.py) · [投递测试](../tests/eval/test_l3_delivery_state.py) · [授权测试](../tests/eval/test_l3_confirmation.py) · [写入尝试测试](../tests/eval/test_l3_attempted_writes.py) · [runner 工具测试](../tests/dreamskill_eval/test_pa_confirmation.py) |
| L3 学习结束语 | 检查已执行且没有纠正过的选择能得到具体认可，排除已纠正项、失败操作、原始工具输出和私有状态。没有合适材料时直接写固定结束语。确认结束语不会授权新操作、增加 PA 轮次或改变评分。[结束语测试](../tests/eval/test_l3_learning_acknowledgment.py) |
| 故障和用量 | 检查预检或初始化失败、发出请求后结果未知、评分中断和取消的记录。用 `run.json` 核对从未开启、已开启后中断、已完成及无法评分的范围。将计划、日志和 HTTP 测试服务的计数逐项核对，确认重试、缺失用量和本地编码用量。对于 L3，错误的业务调用也计入该轮 20 次额度。 |
| 报告和复算 | 比较 CLI 和 Python，核对单题选择、阶段小计、分母和未执行项。用封存的环境档案与原版完整 rubric 离线重建，比较通过项、适用项、计罚轮数和可评分场次。[报告测试](../tests/dreamskill_eval/test_report.py) · [题单复算测试](../tests/eval/test_terminal_selection.py) |

受控返回可以验证请求形状、错误处理和证据内容。模型能力、实际服务部署与真实费用需要在获得授权后另行检查。配置里的模型名与关闭 thinking 设置只说明请求参数。没有服务返回的确认信号时，报告应保留未确认状态。

只读预检使用[开发说明中的 R1 命令](development.md#运行统一评测)。受控运行时把方法与模拟器指向 loopback，并将运行目录放在 R1 发布目录之外。核对终测 FSR 的首轮个人项分子、适用项分母和评分覆盖，同时保留 v3 的归档上限与评分语义。

## L1 工作流蓝图的发布验收

[离线发布消融](../benchmark/tests/l1_ablate_publish.py)读取历史快照。将 `--workspace` 指向包含历史运行的目录，使用独立的 `--out` 保存检查结果。

```bash
uv run --locked python -B -m benchmark.tests.l1_ablate_publish --workspace "$WORKSPACE" --out "$OUT"
```

核对 `summary.json` 中缺组人物被拒绝的原因、完整人物的工作流清单和重新组装的数据。检查分别使用历史 p349 的缺组快照和 p300 的完整包。此消融验证工作流完整性和数据加载，历史包本身没有经过当前合成流程的重新审核。

验证[完整合成](../benchmark/l1_synthesis/blueprint/)时，从空目录分别运行历史人物和预先选定的未见人物。保存首轮批次报告，按 B1 原清单核对通过 B2 和 B3 的工作流全部保留，跳过的每组都有用完编辑次数后仍要求修改的裁决。B2 若在第三次编辑后仍需修改且至少两条偏好通过，核对第四次编辑及复审记录。逐场核对静态批准版本与成品一致、教学引用齐全，并用 `load_selected_dataset` 验证正式包。原合成命令再次运行时，逐人核对 `resumed` 和本轮 `api_usage.total_calls == 0`。

对已发布的同一批数据加 `--verify-turn1` 验证只读测评。核对首轮任务与个性化的逐项得分、汇总和用量。切换首答模型或模拟测评失败后，确认三份数据、静态审核记录和发布凭据未变。测评失败时核对 `published`、`verify_turn1_error` 及非零退出码。

真实交互从未见人物里抽取 5 场，包含学习与终测。递归保留所有 `source_session_ids` 指向的学习场，三份文件按相同的会话集合和原序筛选，先校验抽样包，再通过 `examples/noskill.py --level 1 --max-turns 12` 运行 EvalEnv 与 UserSimulator。检查 `system_error`、`simulator_error` 和 `unscorable` 均为 0。独立审阅时逐场核对公开首问、教学反馈、终测迁移与评分依据，另行报告盲答命中率、任务通过率和样本量。

## 真实模型与语义检查

使用[个人学习示例](../examples/personalization/README.md)运行已配置的实际网关。核对 Decision 引用的用户证据、发布后的快照和实际加载版本，检查相关请求是否触发技能、无关请求是否保持任务边界。关闭内部优化时，核对采用的版本与首稿一致，学习期间没有审阅或试用调用。启用时，另查每次试用的标准和回答。预设返回的 loopback 测试证明程序行为，实际模型的语义表现需要独立检查。

网关兼容性检查可单独运行 [tests/live_gateway.py](../tests/live_gateway.py) 中的 native 和 tool 流式用例。将 `DREAMSKILL_SMOKE_CONFIG` 指向本地测试配置后按文件开头的命令执行。

### 用手写输入单测模型行为

先固定上游材料和成功条件，再比较同一模块的不同实现。[样例构造函数](../tests/module_goldens.py)直接给各模块提供输入，`check` 只用于事后评分。用 `uv run pytest tests/core/test_module_goldens.py` 检查材料范围和格式。这个命令在本地运行，真实模型的行为需另测。

| 检验目标 | 手写材料 | 单独核对的结果 |
| --- | --- | --- |
| Decision | [学习对话](../tests/fixtures/module_goldens/learning.yaml)、已有技能、历史、各轮选择 | 操作、目标、规则范围、理由和证据。撤回检查单独提供正确的编辑决定 |
| Generation | 同一会话加手写的正确决定，编辑时附旧版和来源 | 完整技能的触发条件、可执行步骤、旧规则的保留与例外。跳过的决定不生成 |
| Use 选择 | [使用请求和手写库](../tests/fixtures/module_goldens/use.yaml)，含相近技能、空选和组合任务 | 选择的名称集合与预期是否完全相同 |
| Use 回答 | 原对话和手写指定的正确技能全文 | 直接核对首答成品，分别记录缺失、多余、范围和顺序错误 |

用不同材料检查新版本，评分前隐藏版本，保留失败和结构修复。记录模型、思考开关、采样参数、题数和重复次数。同题重复用于观察波动。程序验证输出结构后，将下一步需要的信息按标题和段落重新组织。回答沿用[正常对话](subsystems/usage.md)，其余提示词沿用 Task、Instruction、Output Schema、Important Notes。模块分数和完整流程的 Terminal 指标分别报告。

### 如何核对重构前后的行为

1. 从历史运行取同一份公开会话、初始库和首次作答请求。记录两个代码版本及实际生效的模型、端点、推理强度和输出模式。私有评分标准留给 Judge。
2. 用本机 HTTP 服务向两个版本的 `learn` 重放同一组历史模型回复，依次核对 Decision 的操作和证据、草稿正文、验证题和各项分数、最终采用结果以及正式库内容。若请求已在某一步产生不同的业务输入，从该步排查。批次、运行及候选版本 ID 可以不同，需核实它们实际引用了同一份输入和正文。
3. 固定同一份技能和任务，向两个版本的 `use` 交付相同的选择和回答。核对发送给 selector 的目录、发送给 responder 的技能正文、选中项和最终文本。同时比较实际 HTTP 请求中的系统提示、用户消息、Schema 和生成设置；对原生结构化调用还要检查模型在系统消息中能看到的 Schema。
4. 遇到真实网关故障时，在触发问题的原快照上重放请求，每次只改变一个请求条件。分别统计首次输出合法数、业务判断正确数、修复次数及最终失败数。
5. 用真实模型从空库独立重复学习，在每个固定快照上重复询问同一相关题和无关题。用原有 rubric 盲评规则是否被应用和是否误用。两个版本结果不同时，可互换首轮发布的技能正文重试，区分技能的触发描述与使用流程的影响。报告独立学习次数和每库作答次数，未交付的回答单列为失败。

候选通过内部验证只决定是否采用。使用独立数据评价持续学习表现时，按 [Benchmark 规范](../benchmark/README.md)和[评测契约](eval.md)运行，报告测试范围与失败状态。用 `read_run` 及调用记录核对模型、请求与保存状态，读取方法见[开发说明](development.md#读取运行记录与排查失败)。
