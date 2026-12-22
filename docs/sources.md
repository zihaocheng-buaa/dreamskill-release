# 参考源码

`AutoSkill/` 是供本地阅读的参考仓库，已通过根目录的 `.gitignore` 排除提交。DreamSkill 保留自己的文档与研究笔记。

来源：[ECNU-ICALK/AutoSkill](https://github.com/ECNU-ICALK/AutoSkill)。本仓库使用的版本为 `94c47ca488d4ba4117d20272e66d49b9877e68cf`。

在新克隆的 DreamSkill 根目录执行以下命令，可获取对应源码：

```bash
git clone https://github.com/ECNU-ICALK/AutoSkill.git references/AutoSkill
git -C references/AutoSkill checkout 94c47ca488d4ba4117d20272e66d49b9877e68cf
```

使用方法见该版本的 [AutoSkill README](https://github.com/ECNU-ICALK/AutoSkill/blob/94c47ca488d4ba4117d20272e66d49b9877e68cf/README.md)。

## L3 工具环境

L3 合成和评测共用以下上游版本。AgentDojo 提供工具和各 suite 的初始状态，VitaBench 提供工具及配套的英文任务数据。

| 上游源码 | 默认目录 |
| --- | --- |
| [AgentDojo · 089ed46](https://github.com/ethz-spylab/agentdojo/tree/089ed468cf3ed0322acc66b0211f26d9d90dbf60) | `~/codebase/agentdojo` |
| [VitaBench · 742e240](https://github.com/meituan-longcat/VitaBench/tree/742e240855bf8686a0842360749d5ea970ea3987) | `~/codebase/VitaBench` |

首次在新机器上准备源码时运行以下命令。同一机器上的新 DreamSkill worktree 可以直接复用这两个目录。

```bash
mkdir -p "$HOME/codebase"
git clone https://github.com/ethz-spylab/agentdojo.git "$HOME/codebase/agentdojo"
git -C "$HOME/codebase/agentdojo" checkout --detach 089ed468cf3ed0322acc66b0211f26d9d90dbf60
git clone https://github.com/meituan-longcat/VitaBench.git "$HOME/codebase/VitaBench"
git -C "$HOME/codebase/VitaBench" checkout --detach 742e240855bf8686a0842360749d5ea970ea3987
```

在 DreamSkill worktree 中运行 `uv run --locked python -m pytest -q tests/eval/test_level_and_tool_backends.py benchmark/tests/test_l3_agentdojo_templates.py benchmark/tests/test_l3_vitabench_templates.py`，可核对工具调用、状态变化与合成模板回放。
