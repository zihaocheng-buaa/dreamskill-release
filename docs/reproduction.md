# 主实验复核

[复现 README](../reproduction/README.md)汇总主实验与 RQ1–RQ5 的日志、数据和命令。本页说明主表的计分规则、运行版本和配置。

## 复算主表

先把单独收到的选择清单放在 `workspace/review/sources.csv`。每行对应一个模型、方法、等级和人物组合。清单保留失败和取消状态。用论文快照复核时，`--snapshot` 检查清单 SHA-256 及每次运行入选的轨迹数。

```bash
uv run --locked --no-env-file python scripts/recompute_main.py \
  workspace/review/sources.csv --snapshot > workspace/review/results.csv
```

这一步只复算清单中的计数。要逐份核验，再加 `--reports workspace/review/reports`。把报告按清单 `report` 列的相对路径放在该目录下。脚本会核对报告摘要、运行目录、人物、等级、完成状态和原始计数。缺失或不一致会中止。无需调用模型。后续同规模实验可以去掉 `--snapshot`，单独计算新清单。

| 清单列 | 含义 |
| --- | --- |
| `engine, m, l, u` | 模型、方法、等级、人物，四项联合唯一 |
| `st, nl, nt` | 状态、学习场数、计划终测场数 |
| `ps, pn` | 首答通过的个性化判据数、首答适用的个性化判据数 |
| `turns, scored` | 含失败计罚的轮次总和、已评分终测场数 |
| `run, report, sha256` | 运行编号、报告相对路径、原始报告字节的 SHA-256 |

每个模型和方法共 30 个计划位置。只汇总 `completed`，用 `people` 和 `planned` 检查覆盖率。已被接续任务替代的父记录不能再作为另一条样本。若某组没有有效分母，显示 `--`。

- **FSR (%)** 把首答通过的个性化判据数相加，再除以首答适用的个性化判据总数，乘 100。
- **Turns** 把计罚后的总轮次除以已评分的终测场数。通过按实际回答轮次计，通常失败按上限 8 加 1 计。仅涉及 Q7 的特定失败按实际轮次加 1 计，见[逐场评分](../src/eval/_score_session.py)。
- **Overall** 跨三个等级合并原始分子和分母，最后保留两位小数。查看方法差异时同时检查样本覆盖，部分完成的行可能使用不同的用户子集。

## 还原运行时源码

[版本索引](../experiments/source_versions/index.json)将运行编号映射到三个 Python 包的摘要。`runs` 中的数值只统计主表采用的已完成轨迹。按 `sources.csv` 的 `run` 查找版本。以下命令将源码写入一个全新目录，保留当前检出目录不变。

```bash
uv run --locked --no-env-file python scripts/restore_source.py e8e89590a1e1 \
  --output workspace/source/e8e89590a1e1
```

可以把示例中的版本号换成完整的 `run-…` 编号。使用 `all` 且不传 `--output` 可一次验证全部版本。还原程序校验当前源码、补丁和生成源码。包摘要与[运行清单生成逻辑](../src/dreamskill_eval/evidence.py)一致，覆盖 `dreamskill`、`dreamskill_eval`、`eval` 的 Python 文件。查看器、外部 SDK、部署和数据由各自的材料记录。

`portable` 对应可移植版本。历史工具库的服务器路径由 `DREAMSKILL_SERVER_CODEBASE` 指定，Qwen4 分词器目录由 `DREAMSKILL_QWEN4_TOKENIZER_DIR` 指定。`packages` 保留实验原始摘要。具备原环境记录的复核者可在本地设置 `ORIGINAL_SERVER_CODEBASE`，并为涉及 Qwen4 旧分词器的版本设置 `ORIGINAL_QWEN4_WEIGHTS`，再加 `--original` 验证原始字节。历史版本用于审查，当前版包含普通日志省略空 `ablation` 字段时的读取修复。

## 检查主实验配置

定稿包的准备方法见[数据交接](../HANDOFF.md)，外部 SDK、工具环境及模型资产见[依赖说明](subsystems/eval-methods.md#prepare-optional-dependencies)。准备好独立 SDK 环境后，在仓库根目录执行以下命令，仅检查数据、方法和计划场数。

```bash
export PYTHONPATH="$PWD/src"
for config in experiments/main/*.yaml; do
  workspace/eval-sdk/.venv/bin/dreamskill eval check "$config" || break
done
```

| 配置 | 覆盖范围 | 每次方法请求的最大生成 token |
| --- | --- | ---: |
| [DeepSeek](../experiments/main/deepseek.yaml) | 10 种方法 | 12,000 |
| [Qwen4](../experiments/main/qwen.yaml) | 其余 8 种方法 | 16,384 |
| [Qwen4 SkillNet-DSH](../experiments/main/qwen-skillnet.yaml) | 独立 32K 重跑 | 32,768 |
| [Qwen4 A-MEM](../experiments/main/qwen-amem.yaml) | 包含上下文预算检查 | 32,768 |
| [Muse](../experiments/main/muse.yaml) | 10 种方法 | 32,768 |

五份配置覆盖同一批人物，每个模型、方法组合计划 882 场学习和 213 场终测。DeepSeek 方法模型关闭思考，Qwen4 和 Muse 使用 high。用户模拟器统一用 DeepSeek 关闭思考，Judge 统一用 DeepSeek high。DreamSkill 使用 `joint_history`，关闭内部优化。终测读取冻结的技能或记忆。

这些配置供新环境预检和重新运行。DeepSeek 的历史分批结果合并为一个计划，Qwen4 分开列出两项长输出方法。Qwen4 A-MEM 采用补跑阶段的上下文设置。实际各次重试、预算变化、检查点和服务参数以原始运行记录为准。精确恢复已有任务需要原运行目录及对应源码，不能把新计划直接当成旧任务的断点。

可移植配置把并发设为 1，未声明推理请求可安全重发。模型服务地址和凭据留在本地。运行前按实际服务修改本地配置副本，DeepSeek 使用 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`，另外两种方法模型使用各自的本地地址与 `QWEN_API_KEY`、`MUSE_API_KEY`。`eval run` 会发起模型请求，复算与预检均无需执行该命令。

## 核对历史选择和参数

[复核命令](../analysis/review/README.md)配合第二批数据和第三批轨迹使用。第三批的 `REVIEW.md` 说明如何从运行与尝试记录重算 900 个计划位置、从逐文件摘要核对 43 个计分运行的版本，以及从原始调用查找 Qwen4 续跑时调整输出上限的请求。主实验 YAML 描述重新运行的配置，历史请求以相应记录为准。
