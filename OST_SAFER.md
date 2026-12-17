# 在 PyCharm 中复现 SAFER 四组实验

[GCN-TCN 与 GCN-LSTM 时间建模对照](SAFER_TEMPORAL.md) 同时报告正常分类、随机缺失、连续中断与分类器延迟。

[连续遮挡与多路特征缺失实验](SAFER_OCCLUSION.md) 在相同验证窗口上比较四种处理策略，涵盖 30 种输入中断条件。

后续的 [骨架与人物框特征贡献实验](SAFER_MODALITIES.md) 使用同一版本的 Open-ScientistTwo，通过单独训练和冻结权重两种方法评估各路输入。

入口为 [replay_ost_safer.py](replay_ost_safer.py)。使用项目的 Python 3.10 虚拟环境，在 PyCharm 右键运行入口文件，或在仓库根目录执行以下 PowerShell 命令。

```powershell
.\.venv\Scripts\python.exe -B -u .\replay_ost_safer.py --device cuda
```

## 2026-12-17 复核结果

在 RTX 4050 Laptop GPU 上，1,070 个验证窗口的重新推理生成了 104 条逐次记录和 24 条汇总记录。两份 CSV 的 SHA-256 均与历史文件一致。四份快照通过第二次分数核验。

| 组别 | 配置 | 原始 Macro-F1 | 再删除 50% 可见关节 | 六档等权平均 |
|---|---|---:|---:|---:|
| A | GCN-TCN | 92.78% | 57.06% | 78.26% |
| B | Masked GCN-TCN | 90.96% | 38.08% | 63.45% |
| C | GCN-TCN 加随机缺失增强 | 93.93% | 92.91% | 93.58% |
| D | Masked GCN-TCN 加随机缺失增强 | 86.05% | 84.29% | 85.80% |

这些数值说明已保存模型在指定验证条件下的评测可重复。运动输入完整，连续遮挡与跨域泛化仍需单独验证。

## 本地依赖

本次使用第三方 [Open-ScientistTwo 0.1.1](https://github.com/lmxxf/open-scientisttwo/tree/a557155315c6c364a5b163fafa68bcf30494b7b9) 的源码。入口直接导入同级目录下的 `../tools/open-scientisttwo`。不改动现有 PyTorch 环境。只有新机器上缺少此仓库时才需要执行以下命令。

```powershell
git clone https://github.com/lmxxf/open-scientisttwo.git ..\tools\open-scientisttwo
git -C ..\tools\open-scientisttwo switch --detach a557155315c6c364a5b163fafa68bcf30494b7b9
```

可用 `--ost` 指向同一版本的干净仓库。默认数据目录为 `D:\HAR_Research`，可用 `--root` 修改。该任务专门复核 2026-12-16 的[训练与消融记录](SAFER_TRAINING.md)，依赖以下本地文件。

- `processed/safer_cuda/497ada303735dea1/` 下的窗口清单与验证集。
- `results/safer_training_v1/` 和 `results/safer_training_v2/` 下两次正式训练的配置、校验清单、指标与四份最佳权重。
- `results/safer_abcd_v2/20261216_170454_626623/` 下的配置、逐次结果和分组汇总。

Windows 本地快照使用文件字节哈希。模型源文件或换行符改变会触发校验失败。应使用生成权重时的版本复核，保留历史记录。公开代码仓库不分发数据与权重。

## 如何核对

每次运行新建 `results/ost_safer/时间戳/`，也可以通过 `--output` 指定输出父目录。以 `verification.json` 中的 PASS 为完成标志。未完成的目录可能只包含部分快照。

1. 驱动程序为每组复制模型、指标代码与 [任务定义](ost_safer/task_spec.json)。Open-ScientistTwo 的 `audits.evaluate` 在 Python 子进程中调用 `eval.py`。子进程根据校验后的验证集和权重重新预测，不加载历史结果表。
2. 各组先跑原始验证窗口，再按 2026 至 2030 五个种子分别删除 10%、20%、30%、40%、50% 的可见关节。相同种子按同一顺序逐步增加删除量。以掩码哈希检查四组配对，保留所有运动特征。
3. 驱动程序按组、缺失率和种子比对 `runs.csv`，另按组和缺失率比对 `summary.csv` 的样本数、均值和标准差。任意缺项、重复、非有限值或绝对误差超过 1e-12 均会失败。
4. `audits.verify_claims` 按 `claims.json` 复核各快照的文件哈希，并再次运行推理核对 `report.md`。报告对每档先取平均，再对六档等权平均。这一汇总数只用于复核，不参与历史模型选择。

此入口只执行本地验证，不发起模型服务请求、上传、自动改写代码、重训或独立测试。合成数据测试可单独执行。

```powershell
.\.venv\Scripts\python.exe -B -m unittest test_ost_safer test_safer_training test_real_data -q
```
