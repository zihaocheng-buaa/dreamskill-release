# 历史运行与离线复核

从第一批代码根目录运行下面的命令。将 DATA 和 TRACES 分别设为第二批和第三批的解压目录。主表和选择过程仅用 Python 3.12 标准库。分析脚本还需要项目的统一评测 SDK 环境和 zstd。

```bash
CODE="$PWD"
DATA=/absolute/path/to/02-data
TRACES=/absolute/path/to/03-traces
python3 -B "$TRACES/verify.py" --light --code "$CODE" --data "$DATA"
python3 -B scripts/restore_source.py all
python3 -B scripts/restore_review.py
uv run --offline --locked --no-sync --no-env-file workspace/eval-sdk/.venv/bin/python -B \
  scripts/check_review_inputs.py --data "$DATA" --traces "$TRACES"
```

前三条 Python 命令核对运行版本、保留与排除的依据、主表、消融状态和失败记录，并检查 8 套可移植源码。最后一条命令从数据与轨迹重新构建输入，运行时禁止 Python 网络连接，临时文件用完即删除。只复核 RQ2 和 RQ4 时，去掉第三条命令的 `--traces "$TRACES"`。检查 RQ5 需 `main/deepseek.tar.zst` 和 `analysis/rq5.tar.zst`。另可执行第三批的 `check_provenance.py --calls`，从调用记录复算 RQ3 与 Qwen4 参数，见第三批的 `REVIEW.md`。

## 查看原脚本

[还原工具](../../scripts/restore_review.py)基于已有的 [cross_level](../cross_level/) 和本目录五个补丁还原 28 份文件。最初一批和补充八组以 cross_level 为基础，补充五种方法以补充八组为基础。恢复脚本和 RQ5 适配器为独立文件。使用 [文件摘要表](files.json) 逐一校验后，可写入一个尚未存在的目录。

```bash
python3 -B scripts/restore_review.py --output workspace/review-drivers
```

## RQ2

还原后的 `rq2/` 下三份历史目录分别对应最初 A–B、补充 C–J、补充另外五种方法。每批均保留 design.json 和计划登记的 study.py、mixed.py、terminals.py、results.py、cross-level.sh 五份原始文件。后两批附预检和汇总代码。[恢复脚本](recovery.patch)来自第三批运行的 recovery 目录。上述辅助脚本未计入每批五份驱动的摘要。

用 [check_review_inputs.py](../../scripts/check_review_inputs.py) 在临时目录恢复历史目录层级，载入原抽样函数与排序函数，逐一核对计划的文件摘要、三批抽样结果、组内学习顺序和终测顺序。历史 shell 保留了原工作目录、启动条件和付费入口，仅供阅读。复核不运行这些 shell，也无需模型凭据。

## RQ4

第二批的 `perma/src/PERMA/code/src/prompt.py` 是固定上游版本中实际用于构造输入的提示词。脚本先检查摘要，再调用 [timeline.sample](../cross_benchmark/perma/timeline.py)，核对 210 份输入、808 场历史和 180 个任务的提示词格式。没有在上游环境重新生成回答或评分。

## RQ5

[还原后的 rq5/inputs.py](rq5.patch) 是历史评分适配器。脚本把它复制到原相对路径，并在临时目录还原 45 份已完成来源。导入 [anchors.py](../evolving_dynamics/paired9/anchors.py) 后只调用 `prepare()`。复核覆盖原始 DeepSeek 判据请求、转换后的 Qwen4 请求摘要和两端计数。历史评分器只持久化了分类计数和计量，无法凭这些记录恢复 Qwen4 对每个条目的判词。
