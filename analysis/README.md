# 分析实验复核

要从归档复算论文结果，请先看[复现 README](../reproduction/README.md)。本页按研究问题列出实现和运行依赖。

下列目录按研究问题组织。复核统计只需对应的原始计数、选择记录或归档。涉及外部 benchmark 的适配器还需要各自的上游代码和数据。每个实验使用独立的选样和运行版本，不能用新主表中的行直接替换较早分析的输入。

| 分析 | 代码入口 | 外部输入与解释 |
| --- | --- | --- |
| RQ1 消融 | [实验配置](../experiments/l123-r3-ablations.yaml)、[compare.py](ablation/compare.py) | 主表清单和消融实验的 `eval show --json` 导出。Full 的成绩取自主表。 |
| RQ2 混合学习 | [设计](cross_level/design.json)、[编排](cross_level/mixed.py)、[汇总](cross_level/results.py) | 依赖原主实验配置、题单、冻结版本和独立学习结果。每组来自三个不同人物，衡量交错学习下的干扰。 |
| RQ3 用量与表现 | [collect.py](cost_performance/collect.py)、[response_costs.py](cost_performance/response_costs.py)、[plot_pair.py](cost_performance/plot_pair.py) | 保留该次实验的历史目录相对路径。方法回答、学习更新和终测单列，环境费用另计。绘图另需 Matplotlib。 |
| RQ4 PERMA Clean | [时间线](cross_benchmark/perma/timeline.py)、[预检](cross_benchmark/perma/preflight.py) | 用固定的 10 人、180 项题单复核 7 种方法的评分。 |
| RQ5 学习过程 | [检查点](evolving_dynamics/paired9/launch.py)、[汇总与绘图](evolving_dynamics/paired9/plot_fsr.py) | 使用该实验的 `progress.csv`。分开检查中间检查点和首尾点的 Judge 与有效人数，尤其是缺失检查点的情形。 |

## 消融表

将单独交付的两个文件置于 `workspace/review/`，从仓库根目录运行。

```bash
uv run --locked --no-env-file python -m analysis.ablation.compare \
  workspace/review/sources.csv workspace/review/show.json \
  > workspace/review/ablation.csv
```

表中的 Full 来自主表 DeepSeek 的 DreamSkill，使用技能专用提示。其他四组使用消融实验的中性提示。`without_editing` 对应 w/o Skill Evolution，允许新建，禁止改写。`without_selection` 复用同批学习的冻结技能库。配置里的 `full` 为该变体提供学习状态。比较成绩时，提示词差异也可能影响结果。脚本检查分母和场次，人物与会话身份需在两份原始计划中核对。

## 离线测试

[独立 SDK 环境](../docs/development.md#运行统一评测)与方法资产准备好后，在仓库根目录运行。还原命令仅在首次使用时运行，目标目录必须尚未创建。

```bash
uv run --locked --no-env-file python scripts/restore_source.py e8e89590a1e1 --output workspace/source/e8e89590a1e1
uv run --locked --no-env-file python scripts/restore_source.py 57d2fc8e0cee --output workspace/source/57d2fc8e0cee
bash analysis/cross_level/cross-level.sh test
PYTHONPATH="$PWD/workspace/source/57d2fc8e0cee:$PWD/analysis/evolving_dynamics:$PWD" workspace/eval-sdk/.venv/bin/python -m pytest -q analysis/evolving_dynamics/test_study.py
```

混合学习依赖早期的检查点接口，脚本指定 `e8e89590a1e1`。学习过程的离线测试可使用 `57d2fc8e0cee`。用上游环境复核其他分析时，优先按各自归档中的 `source_sha256` 确认版本。完整轨迹、远端部署脚本与凭据不随代码分发。

## 随包历史证据

[复核说明](review/README.md)列出三批混合学习的原始脚本、PERMA 提示词校验和学习曲线首尾请求重建方法。按记录还原已有输入，无需重新发起模型调用。
