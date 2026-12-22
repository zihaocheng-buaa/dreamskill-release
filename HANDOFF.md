# DreamSkill 定稿数据与实验入口

**全量实验使用 `DreamSkill-150-r3`。** 2026-12-19 定稿，共 150 人。L1、L2 与 2026-12-18 的 `DreamSkill-100-r3` 逐文件一致。L3 使用通过复核的 50 人版本，包含 AgentDojo 和 VitaBench 的工具环境。后续实验共用这些数据，修订另建版本。

| 等级 | 人物 | 学习场次 | 终测场次 | 生效偏好 | 终测个人项 |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1 | 50 | 1,541 | 372 | 675 | 1,247 |
| L2 | 50 | 1,534 | 360 | 693 | 1,260 |
| L3 | 50 | 1,540 | 344 | 563 | 1,067 |
| 合计 | 150 | 4,615 | 1,076 | 1,931 | 3,574 |

## 选择配置

三份配置使用相同的 9 个 baseline、模型参数和每场 8 轮上限。按需要选择一行。全量配置已经覆盖两个分组，重复运行会重复计费。

| 范围 | 数据目录 | 实验配置与版本 | 新结果目录 |
| --- | --- | --- | --- |
| 三个等级 | `benchmark/data/DreamSkill-150-r3/` | [全量 YAML](experiments/l123-r3-baselines.yaml) · [清单](experiments/l123-r3-baselines.lock.json) | `workspace/l123-r3-baselines/runs/` |
| 只跑 L3 | `benchmark/data/DreamSkill-150-r3/` | [L3 YAML](experiments/l3-r3-baselines.yaml) · [清单](experiments/l3-r3-baselines.lock.json) | `workspace/l3-r3-baselines/runs/` |
| 只跑 L1、L2 | `benchmark/data/DreamSkill-100-r3/` | [L1、L2 YAML](experiments/l12-r3-baselines.yaml) · [清单](experiments/l12-r3-baselines.lock.json) | `workspace/l12-r3-baselines/runs/` |

全量 YAML 使用 `cases: all`。L3 YAML 显式列出 50 人，保留每人的全部学习和终测场次。L1、L2 专用包保留原路径，便于已有工作继续。若只安装了 150 人包，可为 L1、L2 专用配置显式指定对应的人物列表并使用 150 人数据集名，另设输出目录。小样本验证与 DreamSkill 调参同样使用单独配置和结果目录。

## 安装与核验

Git 保存评测代码、YAML 和版本清单。数据、压缩包及历史记录单独保管。跨机器使用时，把 `benchmark/releases/DreamSkill-150-r3.zip` 和同名的 `.zip.sha256` 文件复制到目标仓库的 `benchmark/releases/`。仅安装 L1、L2 专用包时，把以下命令中的 `NAME` 改为 `DreamSkill-100-r3`。

从仓库根目录执行。已有目录保留原内容并直接检查，若校验失败请核对压缩包与目录来源。

```bash
NAME=DreamSkill-150-r3
(
  set -e
  (cd benchmark/releases && shasum -a 256 -c "$NAME.zip.sha256")
  if [ ! -e "benchmark/data/$NAME" ]; then
    unzip -q "benchmark/releases/$NAME.zip" -d benchmark/data
  fi
  (cd "benchmark/data/$NAME" && shasum -a 256 -c SHA256SUMS)
)
```

全量包有 1,150 份数据文件，L1、L2 专用包有 700 份。版本清单的 `zip_sha256`、`sha256sums_sha256` 和 `release_sha256` 分别对应压缩包、文件校验清单和发布说明。评测环境按所选等级校验公开题目、用户卡、判据及 L3 工具初态。PA 只通过环境接口接收允许公开的信息，`private/` 与 `records/` 仅供环境和内部审查使用。

## 启动前离线预检

按[开发说明](docs/development.md#运行统一评测)准备独立 SDK 环境和[方法资产](docs/subsystems/eval-methods.md#prepare-optional-dependencies)。Full History 使用最近 32,768 个 token 的学习历史，需要 Flash 1017 分词器。包含 L3 时还要准备 L3 依赖和两个工具后端，源码路径由 `AGENTDOJO_REPO` 和 `VITABENCH_REPO` 指定。

```bash
if [ -f workspace/eval-sdk/env.sh ]; then source workspace/eval-sdk/env.sh; fi
export PYTHONPATH="$PWD/src"
EVAL="$PWD/workspace/eval-sdk/.venv/bin/dreamskill"
CONFIG=experiments/l123-r3-baselines.yaml
uv run --offline --locked --no-sync --no-env-file "$EVAL" eval check "$CONFIG"
```

核对 `ok`、`dataset_dir`、`output_dir`、9 个方法的可用性及以下计划数。预检无需凭据，不请求模型。

| 9 个方法各运行一次 | 人物轨迹 | 学习场次 | 终测场次 |
| --- | ---: | ---: | ---: |
| 三个等级 | 1,350 | 41,535 | 9,684 |
| 只跑 L3 | 450 | 13,860 | 3,096 |
| 只跑 L1、L2 | 900 | 27,675 | 6,588 |

出现 `release mismatch` 时检查定稿包和所选等级的完整性。保留正式 YAML 中的数据集名称，全量运行必须包含三个等级。获得运行授权后，按[评测指南](docs/eval.md#plan-and-run-an-experiment)启动或续跑。断点续跑使用原运行的代码、方法、配置、数据与结果目录，源码摘要改变时需使用原提交。
