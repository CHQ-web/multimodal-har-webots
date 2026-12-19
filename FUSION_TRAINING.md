# SAFER 与 UP-Fall 第二轮 GCN-TCN 训练

本页记录无额外缺失增强的 A、B 组。C、D 组训练与四组对照见[骨架缺失消融实验](FUSION_ABCD.md)。

2026-12-18，RTX 4050 Laptop GPU，PyTorch 2.7.1+cu128。结果位于 `D:\HAR_Research\results\fusion_training_v2\20261218_140812_579127`。本轮只训练骨架和运动特征分类器。检测、跟踪、姿态估计沿用已有输出。未加入 LiDAR，未使用独立测试样本。

## 结果

| 模型 | 最佳轮次 / 总轮次 | 准确率 | Macro-F1 | 受试者平均准确率 | 训练循环耗时 |
|---|---:|---:|---:|---:|---:|
| GCN-TCN | 29 / 44 | 98.10% | 98.10% | 94.21% | 95.7 s |
| Masked GCN-TCN | 18 / 33 | 96.06% | 95.81% | 91.20% | 78.2 s |

| 模型 | Walking F1 | Standing F1 | Sitting F1 | SAFER Macro-F1 | UP-Fall Macro-F1 |
|---|---:|---:|---:|---:|---:|
| GCN-TCN | 97.99% | 97.76% | 98.56% | 93.92% | 99.23% |
| Masked GCN-TCN | 93.10% | 95.56% | 98.76% | 85.44% | 98.62% |

标准模型在融合验证集上多判对 105 个窗口。Masked 模型在 SAFER 的 151 个误判中，有 65 个站立窗口被判为行走，42 个行走窗口被判为站立。两类互相混淆占 70.86%。标准模型对应的误判分别为 22 和 16 个。

复核第一轮 `safer_training_v1/development_20261216_053246_106311` 后，确认两轮 SAFER 验证集的 1,070 个窗口在受试者、场景、轨迹、末帧、骨架、运动特征和标签上完全一致。GCN-TCN 的 SAFER Macro-F1 从 92.78% 变为 93.92%，Masked 模型从 90.96% 变为 85.44%。第二轮按融合验证集选轮次，训练数据、类别权重和每轮优化步数也发生变化，不能将差异单独归因于扩充数据。

验证集由 SAFER 6 名和 UP-Fall 3 名受试者的窗口构成，UP-Fall 占 4,087 / 5,157。相邻窗口有重叠。当前结果仅反映单个随机种子下的开发集表现。建议后续固定验证划分，对比来源与类别联合加权，并另做缺失鲁棒性评估。

## 训练与复核

- [融合数据集](FUSION_V2.md) 共 40,003 个训练窗口、5,157 个验证窗口。两模型从头训练，输入为 25 Hz 下的 32 帧窗口、17 个关节及运动特征。标准模型读取前 4 个运动通道，Masked 模型还使用观测标记。参数量分别为 64,995 和 68,451。
- Open-ScientistTwo 本地版本 `a557155315c6c364a5b163fafa68bcf30494b7b9` 的 runner.execute 启动 PyTorch 任务。AdamW，学习率 0.001，权重衰减 0.0001，批量 32，种子 2026。训练集类别权重依次为 1.2169、0.9432、0.8944。无额外骨架缺失增强和来源加权。
- 启用 CUDA Graph 和可捕获的 AdamW。每轮 1,251 次更新，末批 3 个窗口也参与训练。各轮都检查优化器步数。保留相同批次顺序，cuDNN 未强制确定性，重新训练时可能有差异。
- 最多 100 轮。优先选择融合验证 Macro-F1 最高的轮次，同分选择加权验证损失较低的轮次。连续 15 轮未改善后停止。两个模型分别进行了 55,044 和 41,283 次更新。
- Open-ScientistTwo 的 audits.evaluate 分别重新加载两份最佳权重，复核逐窗口预测类别、混淆矩阵、各动作和各来源指标及受试者平均准确率。verify_claims 再次复算两项 Macro-F1 声明，均通过。复核只重放推理。
- 目录内 `reference` 和 `masked` 均含 best.pth、history.csv、metrics.json、per_subject.csv、validation_predictions.csv、学习曲线及混淆矩阵。根目录包含 comparison.csv、validation_by_source.csv、validation_comparison.png 和 verification.json。

## PyCharm 终端

在 experiments 目录运行。以下命令仅复核已有权重和生成报告。

```powershell
$run = 'D:\HAR_Research\results\fusion_training_v2\20261218_140812_579127'
.\.venv\Scripts\python.exe -B .\verify_fusion_training.py $run
.\.venv\Scripts\python.exe -B .\report_fusion_training.py $run
```

重新训练会创建新目录并自动复核。另开终端用 Get-Content 查看程序打印的 progress.log 路径。

```powershell
.\.venv\Scripts\python.exe -B -u .\train_fusion_v2.py
.\.venv\Scripts\python.exe -B -m unittest test_fusion_training test_fusion_v2 test_safer_training test_ost_safer -q
```
