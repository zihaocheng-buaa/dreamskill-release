# 开发说明

本页说明环境准备、个人学习与使用、交互评测示例，以及运行结果的读取。模块行为见[子系统目录](subsystems/README.md)，检查方法见[测试说明](testing.md)。

## 环境准备

应用支持 macOS 和 Linux 本地文件系统，使用 Python 3.12 与 uv。运行时范围由 [pyproject.toml](../pyproject.toml) 和 [.python-version](../.python-version) 声明，依赖版本由 [uv.lock](../uv.lock) 固定。

在仓库根目录运行：

```bash
uv sync --locked
uv run --locked dreamskill --help
```

命令帮助列出可用操作；每个子命令的参数可通过 `uv run --locked dreamskill <command> --help` 查询。应用入口位于 [cli.py](../src/dreamskill/cli.py)。

## 在服务器上开发

服务器已配置项目 `.env` 时，可使用 [`scripts/dev`](../scripts/dev) 从仓库根目录运行命令。脚本加载 `.env`，使用锁定的 uv 环境，并在本次调用中移除 `ALL_PROXY` 和 `all_proxy`。HTTP 和 HTTPS 代理仍按环境配置生效。

```bash
./scripts/dev dreamskill --help
./scripts/dev python -m benchmark.evaluate --help
./scripts/dev python -m pytest -q tests benchmark/tests
```

跨机器开发时，用 Git 同步代码，再用 `uv sync --locked` 创建环境。按需单独迁移 `benchmark/data/`、`benchmark/runs/`、`workspace/` 和本地凭据。使用临时 Git worktree 并行开发时，将数据集、评测输出与运行记录（如 `--dataset`、`--output` 及配置中的存储目录）指向 worktree 之外的固定目录（例如 `~/.local/share/dreamskill/`），使临时 worktree 只保留代码改动与轻量测试产物，合并后可直接通过 `git worktree remove` 清理。

## 运行配置与凭据

`init`、`learn` 和 `use` 都需要 `--config PATH`，并可用 `--library-id ID` 选择技能库，默认 `personal`。`workspace` 相对于 YAML 所在目录，`--input` 与 `--skill` 中的相对路径以当前目录为准。单独配置 `workspace` 即可初始化或读取正式库。

[config.yaml](../config.yaml) 提供连接与验证配置。`defaults` 设置共享模型选项，`roles` 分别覆盖 `learner`、`skill_selector`、`responder` 与 `response_judge`。`base_url` 填写 OpenAI 兼容 API 根地址，例如包含 `/v1` 的 URL。将 `api_key_env` 指定的环境变量保存在本地未提交的 `.env`，模型命令使用 `uv run --locked --env-file .env ...` 加载。角色继承、超时和验证调度见[运行配置](subsystems/runtime.md#运行配置)。

原生 YAML 在顶层设置 `decision_mode`，统一评测在 `methods.dreamskill` 下设置。默认的 `joint` 一次识别偏好并组织主题，`split` 分两次完成。要沿用 `joint` 的输出格式并检索此前的公开经历，选 `joint_history`。要同时提示模型比较不同场景中的共同选择和各自条件，选 `joint_history_compare`。按工作流逐步引用依据时选 `workflow`。各模式的输入和输出见 [Decision](subsystems/decision.md)。

要检索公开经历并直接采用结构有效的首稿，保留已有模型设置，将以下字段写入原生 YAML 顶层，或写入统一评测 YAML 的 `methods.dreamskill` 下。

```yaml
decision_mode: joint_history
verification:
  enabled: false
```

`verification.enabled` 使用布尔值。关闭后，`learn` 只需 `learner`，编辑仍会检查撤回与替换。后续 `use` 照常选择技能并回答。省略开关或设为 `true` 时，[Generation](subsystems/optimization.md) 启用[内部优化](subsystems/replay.md)，通过审阅和试用决定是否修订或采用候选。

切换到能检索公开经历的模式时可以沿用原库。旧快照没有 `episodes` 时，已有技能和技能历史仍可用，程序从本批开始[保存公开经历](subsystems/runtime.md#哪些经历会保留)，不会从过去的运行记录补录。多位用户共用一个 workspace 时，为每人指定独立的 `library_id`，以免共享技能和经历。

## 完成一批学习并发布

在[个人学习示例](../examples/personalization/README.md)中依次运行 `init`、`learn` 和 `use`。初始化可重复传入 `--skill ID=PATH`，每个文件为带 `name` 和 `description` 的 `SKILL.md`。`init` 拒绝覆盖已有目录。对于缺失的库，只有 `learn` 和 `use` 可自动创建 `personal`。其他命名库需先初始化。

`learn --input FILE` 接受一段会话对象或有序数组，字段见[文本会话](subsystems/data.md)。可用 `--batch-id ID` 指定批次标识。每次提交创建独立运行。Python 使用同一库及输入：

```python
import asyncio
import json
from pathlib import Path

from dreamskill import learn, load_config

config = load_config("config.yaml")
conversations = json.loads(Path("examples/personalization/conversation.json").read_text(encoding="utf-8"))
result = asyncio.run(learn(config, conversations=conversations, library_id="work"))
print(result.status, result.run_dir, result.final_snapshot_id)
```

`use --input FILE` 接受包含非空 `request` 和可选 `context` 的 JSON 对象。Python 入口为 `await dreamskill.use(config, request=..., context=..., library_id="work")`。成功结果的 `to_conversation()` 会在本次回答上分别保留候选和已加载技能的名称、ID、版本，以及本轮公开工具调用与结果。可连同后续反馈提交给 `learn`。选择、空选集和回答失败见[技能使用](subsystems/usage.md)。

### 退出码与 JSON

| 情况 | 退出码 | 输出 |
| --- | --- | --- |
| 初始化成功、学习完成（含正常保留或跳过）、回答成功（含空选集和选择输出无效后的无技能回答） | 0 | stdout JSON |
| 学习部分失败、选择阶段终止、回答失败、`learn` 受 SIGTERM 取消 | 1 | stdout JSON，带状态及已分配的运行目录 |
| 配置、输入、库错误或运行异常 | 1 | stderr JSON，带原因和已知的运行信息 |
| 命令或参数用法错误 | 2 | argparse 的 stderr 文本 |

学习摘要中的 `decision_count` 按处理项计数，包含追加清理项。`workflow` 先合并操作与目标相同的决定。仅变更公开经历、补充技能历史或停用关联技能时，`adopted_count` 可以为 0，同时 `published` 为 `true`。用 `read_run` 查看整批的 `episodes_changed` 和各项的 `history_added`、`deactivated`、`final_version`，具体含义见[采用与保留](subsystems/optimization.md#采用与保留)。

整批错误或取消时，`published` 为 `true`、`false` 或 `null`，表示已核实发布、已核实未发布或结果未知。读取输入期间收到 SIGTERM 时，`run_id` 和 `run_dir` 均为 `null`，`published` 为 `false`。核对已运行批次的发布结果时，读取本次归档与正式快照。

## 运行统一评测

基础环境用 `uv sync --locked`。L1、L2 正式实验的数据和配置见[数据交接](../HANDOFF.md)。已有独立 SDK 环境时直接执行下方预检。首次安装 9 个 baseline 时，在项目根目录配置本地源码、向量模型和 Flash 1017 分词器的实际路径，版本和下载位置见[方法依赖](subsystems/eval-methods.md#prepare-optional-dependencies)。分词器位于 `workspace/eval-sdk/flash-1017/tokenizer.json` 时，可省略下方的 `DREAMSKILL_FLASH_TOKENIZER`。

```bash
export AUTOSKILL_REPO="$PWD/references/AutoSkill"
export SKILLOPT_REPO=/path/to/SkillOpt
export SKILLNET_DSH_REPO=/path/to/SkillNet-dsh
export DREAMSKILL_MINILM_DIR=/path/to/all-MiniLM-L6-v2
export DREAMSKILL_FLASH_TOKENIZER=/path/to/flash-1017/tokenizer.json
bash experiments/env/setup.sh
```

[安装脚本](../experiments/env/setup.sh) 用 uv 同步独立的 `workspace/eval-sdk/.venv`，按固定 Git 提交构建 AutoSkill 和 SkillOpt，并以可编辑方式安装当前项目。这个目录专供评测，重新同步会移除清单外的包。macOS arm64 使用仓库中的[带哈希依赖清单](../experiments/env/requirements.txt)。其他平台按 `uv.lock` 导出的项目依赖和 [SDK 版本](../experiments/env/sdk.in) 在本地生成清单。构建时需要本地 Git 库包含指定提交，工作区中的未提交修改不会进入 SDK。

仓库内用 `uv run --locked dreamskill eval --help`。在仓库外使用 Python 3.12 和 wheel。先从仓库构建，再从独立工作目录安装，用实际 wheel 的绝对路径替换下例中的 `/path/to/dist/…`。

```sh
uv build --wheel --out-dir dist
```

```sh
cd /path/to/working-directory
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python /path/to/dist/dreamskill-0.1.0-py3-none-any.whl
.venv/bin/dreamskill eval --help
```

跑 L3 时，将安装命令中的 wheel 参数换成带 extra 的 `"/path/to/dist/dreamskill-0.1.0-py3-none-any.whl[l3]"`，并准备两个工具后端源码。仅为所选方法安装对应的可选依赖。数据发布包、实验 YAML 与第三方方法包独立于 wheel。安装和配置见[内置方法表](subsystems/eval-methods.md)和[仓库外合成示例](../examples/external_method/README.md)。

运行时先用 `check` 查看展开配置和预定场次，再用 `run` 产生新目录，用 `show` 查询单题证据。有权限使用真实服务时，为 `models.method` 和 `models.simulator` 配置各自的端点与凭据。仓库内可通过 `uv run --locked --env-file .env dreamskill eval run …` 加载本地变量。模型协议、数据路径、费用和离线复评操作见[评测指南](eval.md)。

确认方法资产和 L3 工具后端路径已在当前 Shell 中设置。本机若保存了这些路径，可以加载 `workspace/eval-sdk/env.sh`。从仓库根目录检查正式配置，无需模型凭据。下方示例覆盖三个等级，仅跑部分等级时按[数据交接](../HANDOFF.md)更换配置。

```bash
if [ -f workspace/eval-sdk/env.sh ]; then source workspace/eval-sdk/env.sh; fi
export PYTHONPATH="$PWD/src"
EVAL="$PWD/workspace/eval-sdk/.venv/bin/dreamskill"
CONFIG=experiments/l123-r3-baselines.yaml
uv run --offline --locked --no-sync --no-env-file "$EVAL" eval check "$CONFIG"
```

核对数据版本、方法可用状态、场次和轮次上限。获得运行授权并在本地凭据文件中配置好模型端点后，选择新建或续跑其中一条命令。将 `.env` 替换为实际凭据文件，续跑时将 `RUN_DIR` 设为本次运行中含有 `run.json` 的目录。

```bash
uv run --locked --no-sync --env-file .env "$EVAL" eval run "$CONFIG" --progress bar
uv run --locked --no-sync --env-file .env "$EVAL" eval run "$CONFIG" --resume "$RUN_DIR"
```

已有归档可以用 `show` 只读查看，也可以用 `score_run` 将复算结果写到新的目录。

## 通过 `eval` 环境运行官方对照示例

复现早期对照实验时，可继续使用顶层 [`examples/run_dreamskill.py`](../examples/run_dreamskill.py)、[`examples/run_memory_rag.py`](../examples/run_memory_rag.py)、[`examples/run_autoskill.py`](../examples/run_autoskill.py)、[`examples/run_skillopt.py`](../examples/run_skillopt.py) 与共用循环 [`examples/method_runner.py`](../examples/method_runner.py)。它们直接使用根项目安装的 `dreamskill` 和 `eval` 包。独立无状态或全量历史基线使用 [`examples/noskill.py`](../examples/noskill.py)，传 `--include-prior-sessions` 启用 `noskill_full_history`。先在仓库根目录完成 `uv sync --locked`，或在外部虚拟环境安装 wheel。

```bash
uv run --locked --env-file .env python examples/run_dreamskill.py \
  --dataset /path/to/dataset \
  --output /path/to/eval-runs/dreamskill-590 \
  --system-config config.yaml \
  --user 590
```

也可在仓库外任意目录通过已安装环境的 `python -I` 与绝对路径启动 CLI（需已设置配置指定的凭据环境变量，`--output` 必须是 `--dataset` 之外的新目录）：

```bash
cd /tmp
/path/to/venv/bin/python -I /path/to/DreamSkill/examples/run_dreamskill.py \
  --dataset /path/to/dataset \
  --output /path/to/eval-runs/dreamskill-590 \
  --system-config /path/to/DreamSkill/config.yaml \
  --user 590
```

示例从 YAML 的 `defaults` 和 `roles` 解析方法配置。显式提供的 `--model`、`--base-url`、`--api-key-env` 会覆盖本次运行的各方法角色对应字段。模拟用户按 `--user-model`、`--model`、`defaults.model` 的顺序选择模型。默认报告复用在线 Rubric check。传入 `--judge-model` 才启用独立评分。方法内部的 `roles.response_judge` 用于验证学习结果，可单独配置。

示例默认使用 `--level 1`。传入 `--level 2` 运行隐式交互，或传入 `--level 3` 运行工具沙箱。公开轨迹、私有用户卡和私有 rubric 文件可声明整数 `level`，加载时按请求层级核对。

`run_memory_rag.py` 使用 `responder` 角色作答，可通过 `--top-k` 指定每轮最多检索的历史学习会话数，默认为 5。AutoSkill 通过 `AUTOSKILL_REPO` 或 `--autoskill-repo` 读取 SDK checkout，SkillOpt 使用 `SKILLOPT_REPO` 或 `--skillopt-repo`。独立的 `noskill.py` 通过自己的 CLI 参数配置模型与连接，使用 `--model` 指定模型。

运行工具增强数据集时传 `--level 3`。L3 合成器和评测器默认从 `~/codebase/agentdojo` 和 `~/codebase/VitaBench` 读取上游源码，同一用户的各个 worktree 可以共用。源码放在其他位置时，设置 `AGENTDOJO_REPO` 或 `VITABENCH_REPO` 指向对应仓库根目录。开发环境使用 `uv sync --locked`，独立安装可使用项目的 `l3` extra。上游版本及准备步骤见[参考源码](sources.md#l3-工具环境)。

运行完成后，可按以下路径从评测报告回查方法状态与原生学习/使用记录：

- `<output>/method/summary.json`：汇总 `level`、`method_status`、`run_status`、`score_status`、方法与环境用量、`report_path`（指向 `<output>/report/report.json`）及各 user 的 `trajectory_path`。
- `<output>/method/users/<user_id>/trajectory.json`：记录学习、冻结、终测事件顺序、各场工具调用数 `tool_call_count`，以及 `learning_records[*].native_run_dir` 与各场的 `native_run_dirs`。
- `<output>/method/users/<user_id>/state/runs/learn-*` 与 `use-*`：原生 DreamSkill 学习与使用记录目录。
- `<output>/method/users/<user_id>/state/runs/memory-rag-respond-*/respond.json`：每次 MemoryRAG 作答的检索词、命中会话、用量与状态。

DreamSkill 按 user 初始化独立技能库。学习结果的最终快照必须与重新读取的正式库一致。整批学习失败后，只有原生结果确认未发布且正式库与学习前相同，才能继续。已发布、发布未知或正式快照无法核实的失败会停止该 user，保留已知用量，并封存当前评测为 `partial`。

完整的 `eval` 公开 API、双切片评分与独立复评约定见 [`docs/eval.md`](eval.md)。

## 读取运行记录与排查失败

用 `dreamskill.read_run(run_dir)` 从 CLI 报告的目录读取类型化 `LearnRun` 或 `UseRun`。该入口只解析本次的 `run.json`。用 `dreamskill.read_library(config, library_id="work", snapshot_id=...)` 读取指定历史快照，省略 `snapshot_id` 时读取当前版本。

先检查运行状态、出错阶段和对应 `call_id`，再查看 `input.json` 与 `calls/<call_id>.json`。记录格式、写锁竞争及取消时的发布核查见[运行与存储](subsystems/runtime.md)。历史评测的复评入口见[评测文档](eval.md)，静态 D/U/G 运行方法见 [benchmark 运行说明](../benchmark/README.md#历史评测)。

## 启动本地网页查看器（数据集与交互框架）

仓库内置零新增第三方依赖的只读本地网页查看器 [`src/viewer/`](../src/viewer/)（仅复用 Python 3.12 标准库与仓库既有 Pydantic 契约），用于浏览 L1/L2/L3 静态数据集，以及按事件游标三栏同步回放 `eval-run-v3` 和 `eval-run-v4` 交互轨迹（旧版 `eval-run-v1`/`eval-run-v2` 会在入口拒绝）。服务默认只监听本机回环地址 `127.0.0.1:8765`，路径浏览默认限制在仓库 `workspace/` 与 `benchmark/` 目录下。

在仓库根目录启动服务：

```bash
uv run --locked python -m viewer
```

常用启动参数：

- `--port PORT`：指定监听端口（默认 `8765`，`--host` 仅接受本机回环地址 `127.0.0.1` / `localhost` / `::1`，默认 `127.0.0.1`）。
- `--dataset PATH`：覆盖默认加载的静态数据集目录（默认 `workspace/l1-main-pipeline-verify3-20261202/dataset`）。
- `--allow-root DIR`：追加允许浏览的外部根目录，可重复传入（例如存放 worktree 外部运行产物的 `~/.local/share/dreamskill`）。
- `--check-dataset PATH`：只校验数据集目录并打印摘要 JSON，不启动 HTTP 服务（若数据集未声明 `level` 且存在多解，可附带 `--level 1|2|3`）。

```bash
uv run --locked python -m viewer \
  --port 8765 \
  --dataset /path/to/dataset \
  --allow-root ~/.local/share/dreamskill

uv run --locked python -m viewer --check-dataset workspace/l1-main-pipeline-verify3-20261202/dataset
```

### 通过 SSH 端口转发访问远程服务器上的查看器

在远程服务器启动查看器后，保持监听在 `127.0.0.1:8765`，从本机终端建立 SSH 本地转发：

```bash
ssh -L 8765:127.0.0.1:8765 <user>@<host>
```

随后在本机浏览器打开 `http://127.0.0.1:8765`，即可在「数据集」与「交互框架」视图间切换、单步或按轮回放，并浏览远程服务器上允许根目录内的数据集与 v3/v4 运行目录。
