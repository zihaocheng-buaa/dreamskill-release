# DreamSkill 实验复现

**复算主表和 RQ1–RQ5 只需本仓库代码、Python 3.12 和两个 ZIP。** [快速复现](#快速复现)使用已保存的计数和报告，不调用模型。查看逐轮交互、原始请求、技能或记忆快照时，再按[实验与日志导航](#实验与日志导航)选取对应分卷。

## 材料与目录

以下材料对应 2026-12-22 的复核版本。评测数据和轨迹由研究团队单独提供。收到材料后，将两个 ZIP 放在代码仓库旁的 `DreamSkill-review/` 下，保留原文件名。仅检查代码可直接运行[仓库自检](../README.md#仅用代码检查)。

| 材料 | 文件或目录 | 本地位置与用途 |
| --- | --- | --- |
| 代码 | [dreamskill-release](https://github.com/zihaocheng-buaa/dreamskill-release) | 在仓库根目录执行命令 |
| 数据 | `DreamSkill-02-data-20261222.zip` | 解压得到 `02-data/`，包含评测数据、抽样和主表选择清单 |
| 轻量轨迹包 | `DreamSkill-03-traces-light-20261222.zip` | 解压得到 `03-traces/`，包含复核脚本、主实验与 RQ 索引及 862 份计分报告 |
| 主实验 Traces | `main/` | 将所需的 `.tar.zst` 文件放入 `03-traces/main/`，共 6 卷 |
| 分析实验 Traces | `analysis/` | 将所需的 `.tar.zst` 文件放入 `03-traces/analysis/`，共 7 卷 |

首次获取代码时，在准备存放仓库的目录执行。已有代码时，直接进入仓库根目录。

```bash
git clone https://github.com/zihaocheng-buaa/dreamskill-release.git
cd dreamskill-release
mkdir -p ../DreamSkill-review
```

先解压两个 ZIP，再按需添加原始分卷。保留轻量包中的 `03-traces/main/reports.zip`，核验脚本会直接读取它。**RQ3 复用主实验的 `main/deepseek.tar.zst`**，分析目录没有独立的 RQ3 分卷。

## 实验与日志导航

点第一列跳到复现命令。表内路径均相对 `03-traces/`。日志单独交付，GitHub 只存放代码和说明。完成[快速复现](#快速复现)后，打开输出目录里的 **`README.md`**，可直接点击结果、日志索引、卷内清单和已下载的日志卷。

| 实验与命令 | 从哪份索引开始 | 原始日志卷 | 如何定位 |
| --- | --- | --- | --- |
| [主实验](#主实验) | `index/main.csv` | `main/` 下的 6 卷及 `main/reports.zip` | 按模型、方法、人物查 `volume` 和 `path` |
| [RQ1 消融](#rq1-消融) | `index/rq1.csv` | `analysis/rq1.tar.zst` | `path` 指向变体轨迹。Full 复用主实验 DeepSeek |
| [RQ2 混合学习](#rq2-混合学习) | `index/rq2.csv` | `analysis/rq2-1.tar.zst`、`rq2-2.tar.zst`、`rq2-3.tar.zst` | 按 `volume` 和 `path` 找组目录。独立组复用主实验 DeepSeek |
| [RQ3 用量与表现](#rq3-用量与表现) | `index/rq3.csv` | `main/deepseek.tar.zst` | 读取 `<path>/calls.jsonl` |
| [RQ4 PERMA Clean](#rq4-perma-clean) | `index/rq4.csv` | `analysis/rq4.tar.zst` | `path` 指向每个任务的结果和逐轮反馈 |
| [RQ5 学习曲线](#rq5-学习曲线) | `index/rq5.csv` | `analysis/rq5.tar.zst`、`analysis/rq5-seeds.tar.zst` | 用 `report` 找报告、`seed` 找状态。端点来源见主实验 DeepSeek |

## 快速复现

请使用本仓库的[复算入口](recompute.py)和[两个 ZIP 的校验清单](SHA256SUMS)。以下命令在同一终端执行。如果材料放在其他位置，只需把 `REVIEW` 改为该目录的绝对路径。

```bash
CODE="$PWD"
REVIEW="$CODE/../DreamSkill-review"
DATA="$REVIEW/02-data"
TRACES="$REVIEW/03-traces"
OUT="$REVIEW/reproduced"
```

首次下载后，在 `DreamSkill-review/` 中校验并解压两份 ZIP。每份 ZIP 自带顶层目录。两份材料均已完整解压时可跳过这一步。

```bash
(
  set -e
  cd "$REVIEW"
  shasum -a 256 -c "$CODE/reproduction/SHA256SUMS"
  unzip -q DreamSkill-02-data-20261222.zip
  unzip -q DreamSkill-03-traces-light-20261222.zip
)
```

先核验 862 份主表报告和历史选择记录，再生成六份 CSV。输出目录须尚未创建，重复运行时给 `OUT` 换一个新目录名。

```bash
python3.12 -B "$TRACES/verify.py" --light --code "$CODE" --data "$DATA" &&
python3.12 -B -S -m reproduction.recompute "$REVIEW" --output "$OUT"
```

成功后 `$OUT/main.csv` 与 `$TRACES/index/results.csv` 逐字节一致。`main.csv` 和 `rq1.csv` 至 `rq5.csv` 依次有 **120、20、40、10、7、24** 行结果，不含表头。只看一项时，在下面选一条 `--only` 命令，CSV 直接输出到终端，可用 `>` 保存。

## 主实验

```bash
python3.12 -B -S -m reproduction.recompute "$REVIEW" --only main
```

[主表计算](../scripts/recompute_main.py)读取 `02-data/workspace/review/sources.csv`。三个模型各有十种方法，每种方法在三个等级各计划十人。DeepSeek 和 Qwen4 各计入 300 条，Muse 计入 262 条。另有 15 条失败、23 条取消，见 `index/incomplete.csv`。Overall 先合并计数再计算 FSR 与 Turns，详见[计分规则和运行版本](../docs/reproduction.md)。

- `main/deepseek.tar.zst`、`main/qwen.tar.zst`、`main/qwen-amem-server.tar.zst`、`main/muse-server.tar.zst` 保存计分轨迹。部分工作区附件在 `main/continuations.tar.zst` 和 `main/muse-mem0.tar.zst`。按 `index/coverage.csv` 的 `workspace_volumes` 补齐所需卷。
- `index/sessions.csv.gz` 查逐场交互与评分，`index/history.csv.gz` 查各场保存的状态。`index/review/selection.csv` 解释续跑时采用了哪一次结果，`index/review/source.csv` 将 43 个计分运行对应到 8 个源码版本。

例如，准备好 DeepSeek 卷和命令行 `zstd` 后，可单独提取一位用户的 DreamSkill 轨迹。目标目录须尚未创建。

```bash
python3.12 -B "$TRACES/extract_case.py" deepseek dreamskill p116 "$OUT/case-deepseek-p116"
```

打开提取目录的 `trajectory/environment/trajectories/p116/sessions/` 看交互，`trajectory/environment/report/scores/` 看同名评分。用 `call_id`、`attempt` 和 `session_id` 关联 `trajectory/calls.jsonl` 与 `trajectory/model_io.jsonl`。技能和记忆可从 `workspace/`、`trajectory/checkpoint.json` 及已保存的 `history/` 查阅。

## RQ1 消融

```bash
python3.12 -B -S -m reproduction.recompute "$REVIEW" --only rq1
```

[消融比较](../analysis/ablation/compare.py)使用 `02-data/workspace/review/show.json` 和主表选择清单。复算命令逐组核对 120 条变体轨迹，输出 Overall 与各等级的绝对值和相对变化。Full 取主表 DreamSkill 的 DeepSeek 行。`without_selection` 复用同批的 30 份冻结状态，见 `03-traces/index/review/rq1-reuse.csv`。每条轨迹可查 `<path>/frozen.json` 和 `<path>/environment/report/`。

## RQ2 混合学习

```bash
python3.12 -B -S -m reproduction.recompute "$REVIEW" --only rq2
```

`02-data/index/mixed/` 中的 `roster.csv` 和 `sessions.csv` 给出分组与时序。`independent.csv` 提供独立组计数，混合组从 2,130 场终测汇总。相对变化用未舍入的混合 FSR 除以独立 FSR，减 1 后乘 100。

三卷依次覆盖首批五种方法的 A–B、同五种方法的 C–J、其余五种方法的 A–J。`<path>/` 下查学习调用和检查点，`<path>/terminal/L<等级>/<序号>/` 下查终测。重建抽样与顺序见[历史驱动](../analysis/review/README.md#rq2)。

## RQ3 用量与表现

```bash
python3.12 -B -S -m reproduction.recompute "$REVIEW" --only rq3
```

[用量统计](../analysis/cost_performance/collect.py)对应 300 条 DeepSeek 主实验轨迹。只计已发送且 `bucket` 不为 `environment` 的个人助理请求，含重试，共 112,422 次。按学习作答、学习更新、终测拆分，每人用量以百万 token 表示。原始调用复查见[完整日志核验](#完整日志核验)。

重绘 [RQ3 图](../analysis/cost_performance/plot_pair.py)时，将绘图脚本和输入复制到单独目录。绘图使用 uv 和 Matplotlib，首次可能需要下载依赖。

```bash
mkdir -p "$OUT/rq3-plot"
cp analysis/cost_performance/plot.py analysis/cost_performance/plot_pair.py "$OUT/rq3-plot/"
cp "$DATA/analysis/cost_performance/metrics.csv" "$OUT/rq3-plot/"
uv run --no-project --no-env-file --python 3.12 --with matplotlib==3.10.9 \
  python -B "$OUT/rq3-plot/plot_pair.py"
```

输出为 `$OUT/rq3-plot/cost_performance_pair.pdf`，另有 SVG 和 PNG。

## RQ4 PERMA Clean

```bash
python3.12 -B -S -m reproduction.recompute "$REVIEW" --only rq4
```

[时间线构造](../analysis/cross_benchmark/perma/timeline.py)对应 `02-data/perma/checks/` 的 `sample.json`、`jobs.csv` 和 `counts.csv`。7 种方法各有 180 项，使用 DeepSeek 非思考模式作答、Qwen4 high 评分。分别计算 end1、end2 和 success2 的百分比，Overall 取三个未舍入比例的均值。success2 要求 completion 和 turn2 同时成立。

`<path>/result.json` 保存结果，逐轮目录中可核对反馈与 `verdict.json`。方法目录下的 `learning/` 保存学习状态，`meter.jsonl` 保存调用计量。七份运行设置见 `03-traces/index/review/rq4-settings.csv`。

## RQ5 学习曲线

```bash
python3.12 -B -S -m reproduction.recompute "$REVIEW" --only rq5
```

从 4 种方法、9 位用户、6 个进度的 216 条记录中取 215 条已完成记录。AutoSkill 在 80% 的一条失败，故该点计 8 人，见 `03-traces/index/review/rq5-excluded.json`。0% 共用 Current Session，100% 取各方法的主表来源。所有 FSR 由 Qwen4 high 评分，Turns 在两端用 DeepSeek high，中间用 Qwen4 high。

`02-data/index/paired9.csv` 索引 179 份状态。AutoSkill 的状态在 `rq5.tar.zst`，其余三种在 `rq5-seeds.tar.zst`。首尾点见 `03-traces/index/review/rq5-anchors.csv` 和卷内 `regrade.json`。历史重评保留了请求摘要、分类计数和计量，无法还原 Qwen4 的逐项判词。

重绘 [RQ5 图](../analysis/evolving_dynamics/paired9/plot_fsr.py)并生成 `$OUT/rq5-plot/evolving_dynamics.csv`、PDF 和本地预览 `index.html`。

```bash
uv run --no-project --no-env-file --python 3.12 --with matplotlib==3.10.9 \
  python -B analysis/evolving_dynamics/paired9/plot_fsr.py \
  --source "$DATA/analysis/evolving_dynamics/runs/deepseek/evo9-1221/progress.csv" \
  --output "$OUT/rq5-plot"
```

## 完整日志核验

在 `03-traces/` 下保持 `main/` 和 `analysis/` 的相对路径。每个卷名都列在 `index/volumes.csv`，给 `volume` 加 `.tar.zst` 即文件名。`index/files/<卷名>.csv.gz` 可直接查看卷内路径与文件摘要。完整核验需要 13 卷和命令行 `zstd`，可流式处理。逐场核验会在 `$OUT` 下新建 `sessions.csv`。

```bash
python3.12 -B "$TRACES/verify.py" --code "$CODE" --data "$DATA"
python3.12 -B "$TRACES/check_sessions.py" --data "$DATA" --export "$OUT/sessions.csv"
```

第一条覆盖分卷摘要、主表、RQ3 实际调用用量和 Qwen4 请求上限。第二条核对主实验 25,321 场学习与 6,118 场终测。仅核查用量和请求上限时，准备 `main/` 中的 deepseek、qwen、qwen-amem-server 三卷，运行以下命令。

```bash
python3.12 -B "$TRACES/check_provenance.py" --calls --code "$CODE" --data "$DATA"
```

## 还原实验输入和重新运行

用[独立 SDK 环境](../docs/development.md#运行统一评测)重建 RQ2 抽样和时序、RQ4 题单及提示词、RQ5 首尾评分请求。最后一条需要 `main/deepseek.tar.zst` 与 `analysis/rq5.tar.zst`。仅检查 RQ2、RQ4 时去掉 `--traces "$TRACES"`。

```bash
SDK="$CODE/workspace/eval-sdk/.venv/bin/python"
python3.12 -B scripts/restore_source.py all
python3.12 -B scripts/restore_review.py --output "$OUT/drivers"
uv run --offline --locked --no-sync --no-env-file "$SDK" -B \
  scripts/check_review_inputs.py --data "$DATA" --traces "$TRACES"
```

## 生成新的主实验轨迹（可选）

复核已有结果到上一步即可。需要新采样时，按[定稿数据说明](../HANDOFF.md)准备数据、分词器和工具环境，按[评测运行说明](../docs/development.md#运行统一评测)配置模型服务。使用[主实验的五份配置](../docs/reproduction.md#检查主实验配置)分别执行。以 DeepSeek 为例，先预检。

```bash
export PYTHONPATH="$CODE/src"
EVAL="$CODE/workspace/eval-sdk/.venv/bin/dreamskill"
CONFIG=experiments/main/deepseek.yaml
uv run --offline --locked --no-sync --no-env-file "$EVAL" eval check "$CONFIG"
```

**下面的命令会请求模型并可能计费。** 预检通过后再执行，结果写入配置指定的新运行目录。新的采样结果可能与历史记录不同。

```bash
uv run --locked --no-sync --env-file .env "$EVAL" eval run "$CONFIG" --progress bar
```

分析实验的[原始实现](../analysis/README.md)及[各批历史脚本](../analysis/review/README.md)用于核对当时的设计与执行过程。历史脚本含原机器上的路径和服务配置，复算表格无需启动这些脚本。
