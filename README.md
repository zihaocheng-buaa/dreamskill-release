# DreamSkill

DreamSkill 从用户与个人助理的多轮交互中学习可复用的工作流程。Decision 根据新会话和已有技能决定学什么，Generation 写出完整技能，Use 选择技能并作答。后续会话可以更新或撤回先前的做法。

## 从这里开始

**[复现 README · 主实验与 RQ1–RQ5](reproduction/README.md)** 提供[数据和轨迹目录](reproduction/README.md#材料与目录)、离线复算命令和原始记录核查方法。评测数据和轨迹由研究团队单独提供。

| 想核查的内容 | 入口 | 还需要的材料 |
| --- | --- | --- |
| 方法如何学习、调用和更新技能 | [架构](docs/dreamskill-framework.md) · [子系统](docs/subsystems/README.md) · [提示词](src/dreamskill/prompts/) | 仅代码 |
| 主实验各批次使用的源码 | [版本索引](experiments/source_versions/index.json) · [还原说明](docs/reproduction.md#还原运行时源码) | 仅代码即可还原可移植版本 |
| 主表的 FSR、Turns 和完成数 | [复算步骤](docs/reproduction.md#复算主表) | 单独交付的 `sources.csv`，逐份验算另需报告 |
| 重新检查实验设计 | [五份主实验配置](experiments/main/) · [十种方法](docs/subsystems/eval-methods.md) | [R3 定稿数据](HANDOFF.md)及相应方法依赖 |
| 消融、混合学习、跨数据集等分析 | [分析实验](analysis/README.md) | 各实验相应的归档或外部数据 |
| 核查任务构造和评分过程 | [数据构造](benchmark/README.md) · [评测环境](docs/eval.md) · [交互记录查看器](src/viewer/) | 回放时需要对应记录 |

## 仅用代码检查

在仓库根目录使用 Python 3.12、uv 和 Git。首次安装需要获取锁定的依赖。以下检查无需模型密钥。

```bash
uv sync --locked
uv run --locked --no-env-file dreamskill --help
uv run --locked --no-env-file python scripts/restore_source.py all
uv run --locked --no-env-file python -m pytest -q tests/test_release_review.py
```

要跟随一条完整的学习和终测流程，可运行[本地模拟示例](examples/external_method/README.md)。它使用合成会话和本机 HTTP 服务。完整程序检查见[测试说明](docs/testing.md)，个人使用与接入方法见[开发说明](docs/development.md)。

## 材料边界

拿到数据包和轻量轨迹包后，按[复现 README](reproduction/README.md#材料与目录)校验并解压，即可离线复算六张表。查看逐轮交互、模型调用或技能与记忆快照时，再按实验选取原始轨迹分卷。

[主实验](reproduction/README.md#主实验) · [RQ1 消融](reproduction/README.md#rq1-消融) · [RQ2 混合学习](reproduction/README.md#rq2-混合学习) · [RQ3 用量与表现](reproduction/README.md#rq3-用量与表现) · [RQ4 PERMA Clean](reproduction/README.md#rq4-perma-clean) · [RQ5 学习曲线](reproduction/README.md#rq5-学习曲线)

本仓库包含源码、配置、依赖清单、测试和合成样例。定稿数据、交互轨迹、模型调用、技能与记忆快照、评分和凭据分别保管。`tests/eval/fixtures/personamem/` 下的 `public` 与 `private` 用于测试角色隔离，均为重新编写的合成样例。外部项目按[版本说明](docs/sources.md)单独准备。

[主表复核](docs/reproduction.md)使用每个等级 10 人的配对样本。[全量 baseline 配置](experiments/l123-r3-baselines.yaml)使用 150 人和 9 个 baseline。两者的样本数和方法范围不同。
