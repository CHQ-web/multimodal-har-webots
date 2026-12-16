# SAFER 真人动作数据检查与 GCN-TCN 双模型训练

本轮只使用 SAFER 室内非轮椅开发集的 Walking、Standing 和 Sitting。按人物划分训练与验证，未读取独立测试集视频或动作标注。MOT 和 Semantic2D 的跟踪结果不参与本次训练。

## PyCharm Terminal

在 PowerShell 中切到项目目录。无需手动激活环境。第一轮正式训练使用以下命令。

```powershell
# 在仓库根目录（含 .venv 的目录）运行
.\.venv\Scripts\python.exe -B -u .\train_safer_gcn_tcn.py --model both --device cuda --batch-size 32 --epochs 100 --patience 15 --seed 2026
```

程序会核对窗口、原始 CSV、官方人物列表和视频大小。完整视频哈希核验已单独运行，不必在每次训练前重做。训练依次运行 reference 和 masked，两者从头初始化。每轮打印训练损失、验证损失、准确率、Macro-F1 和当前最佳轮次。每次启动都创建新目录，不续训、不覆盖已有权重。

如需复查，下面的命令分别用于全量文件核验、原图抽查及空视频重放、两轮训练测试和单元测试。

```powershell
.\.venv\Scripts\python.exe -B -u .\safer_quality.py --verify-videos
.\.venv\Scripts\python.exe -B -u .\review_safer_quality.py --recheck-empty
.\.venv\Scripts\python.exe -B -u .\train_safer_gcn_tcn.py --smoke
.\.venv\Scripts\python.exe -B -m unittest test_safer_training test_real_data -v
```

`--smoke` 使用完整开发集各训练两轮，保存到 `smoke_时间戳`。正式训练目录为 `development_时间戳`。只需单个模型时使用 `--model reference` 或 `--model masked`。默认数据根目录为 `D:\HAR_Research`。

完成训练后核验最近一次有完整校验清单的正式运行。

```powershell
$runs = "D:\HAR_Research\results\safer_training_v1"
$last = Get-ChildItem -LiteralPath $runs -Directory -Filter "development_*" |
    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName "receipt.json") } |
    Sort-Object Name -Descending | Select-Object -First 1
if ($last) {
    .\.venv\Scripts\python.exe -B .\train_safer_gcn_tcn.py --verify $last.FullName
    Import-Csv -LiteralPath (Join-Path $last.FullName "comparison.csv") | Format-Table
}
```

默认固定种子与样本顺序，允许 cuDNN 选择速度更快的实现，重复训练的数值可能略有差异。两种模型共用同一设置。若需要限制 cuDNN 只用确定性算法，在训练命令末尾加 `--deterministic`，本机实测该设置明显更慢。此选项无法保证跨环境完全一致。

每次训练后，运行根目录的 `validation_curves.png` 对照两种模型的验证准确率和 Macro-F1，圆点代表选中的轮次。两轮短跑只检查训练、保存和权重重新加载流程。正式模型比较请使用 `development_*` 目录。

## 验证集随机关节缺失实验

在 experiments 目录运行以下命令。使用已保存的最佳权重，固定运动输入，不重新训练。

```powershell
.\.venv\Scripts\python.exe -B -u .\safer_missing_ablation.py --run "D:\HAR_Research\results\safer_training_v1\development_20261216_053246_106311" --device cuda --repeats 5 --seed 2026
```

每个随机种子将验证集中所有可见的窗口、帧、关节组合随机排序，按比例取前若干项，四个通道同时置零。两模型共用缺失位置。重叠窗口中的同一视频帧可能有不同掩码。0% 仅评估一次，各额外缺失档重复五次。图中误差棒为掩码变化带来的样本标准差。该实验不模拟连续遮挡。

结果目录 `D:\HAR_Research\results\safer_missing_v1\20261216_165406_858282` 内有 runs.csv、summary.csv、robustness.png 和 config.json。额外去掉 30% 可见关节时，两模型的平均 Macro-F1 分别为 77.15% 和 56.23%。仅适用于本次训练权重及开发验证集。

## 第二轮增强训练与四组对照

A 为原始 GCN-TCN，B 为原始 Masked GCN-TCN。C、D 分别用同一架构从头训练。每轮每个训练窗口独立抽取均匀分布的删除概率 p（0 到 0.4），以概率 p 独立清零可见关节的四个通道。每轮使用相同的样本顺序及独立于模型的随机数流配对 C、D。保留运动输入，按未额外删除关节的验证集 Macro-F1 早停。

在 experiments 下运行第一条命令会重新训练 C、D。第二条命令使用本轮已指定目录评估 A/B/C/D。复训后请替换 --augmented 的路径为新输出目录。

```powershell
.\.venv\Scripts\python.exe -B -u .\train_safer_gcn_tcn.py --model both --joint-dropout 0.4 --device cuda --output D:\HAR_Research\results\safer_training_v2
.\.venv\Scripts\python.exe -B -u .\safer_missing_ablation.py --run D:\HAR_Research\results\safer_training_v1\development_20261216_053246_106311 --augmented D:\HAR_Research\results\safer_training_v2\development_20261216_165644_108948 --device cuda --repeats 5 --seed 2026 --output D:\HAR_Research\results\safer_abcd_v2
```

比较 C 与 A、D 与 B 可观察增强效果，D 与 C 可比较增强训练后的两种架构。每档的五次重复只改变验证掩码，没有重复训练模型。不得将掩码标准差解释为跨受试者或跨训练种子的置信区间。

### 两轮验证结果

下表为 1,070 个验证窗口的 Macro-F1。0% 保留原有自然缺失。50% 表示额外删除一半可见关节，表中该列取五次掩码实验的均值。

| 组别 | 训练配置 | 0% | 50% |
|---|---|---:|---:|
| A | GCN-TCN | 92.78% | 57.06% |
| B | Masked GCN-TCN | 90.96% | 38.08% |
| C | GCN-TCN 加随机缺失增强 | 93.93% | 92.91% |
| D | Masked GCN-TCN 加随机缺失增强 | 86.05% | 84.29% |

增强后 D 组的原始验证成绩低于 B 组。由于人物框运动特征保持完整，这些成绩不能直接预测连续遮挡或跟踪中断时的表现。

## 质量核验

批次 `497ada303735dea1`。检查了 48 个开发视频和相应 CSV 的文件哈希。重新计算按受试者分组的开发划分，逐个窗口核对来源、稳定动作时间区间和步长。25 Hz，每个窗口 32 帧，训练步长 8、验证步长 16。相邻窗口有重叠，样本数不能等同于独立动作次数。

| 集合 | 受试者 | 有窗口的视频 | Walking | Standing | Sitting | 总计 |
|---|---:|---:|---:|---:|---:|---:|
| 训练 | 24 | 32 / 34 | 1,508 | 2,253 | 2,102 | 5,863 |
| 验证 | 6 | 13 / 14 | 289 | 427 | 354 | 1,070 |

8,161 个候选窗口中保留 6,933 个。提取日志显示 990 个因轨迹历史不足被过滤，204 个无法确定唯一人物，34 个因骨架覆盖不足被过滤。对未产出窗口的三段视频单独重放后，第一段的 2 个候选均存在身份歧义，第二段的 11 个候选中有 10 个身份歧义、1 个轨迹历史不足，第三段的 5 个候选均为轨迹历史不足。这些记录已经包含在过滤总数中。

| 检查项 | 训练 | 验证 |
|---|---:|---:|
| 所有关节位置中掩码为缺失的比例 | 10.97% | 8.25% |
| 存在缺框的窗口 | 9 | 0 |
| 存在至少一帧不足 6 个有效关节的窗口 | 63 | 0 |
| 存在归一化坐标绝对值超过 1 的窗口 | 28 | 2 |
| 完全相同的骨架及运动特征重复窗口 | 0 | 0 |

两组无受试者交叉或完全相同的特征窗口。关节坐标以人体框中心为原点并除以框高。大幅度坐标只作复核提示，没有自动截断、删除或改标。抽看训练和验证每类各一个窗口的首、中、末画面，未见明显错标。另抽看两个极值窗口，训练索引 3082 的人物靠近画面边缘，验证索引 790 的人物在桌椅旁持清洁工具移动。抽查不能确认每个关节都正确。验证集中约 49.13% 的行走窗口来自同一人。验证集没有缺框且每帧至少 6 个有效关节，对缺失鲁棒性的结论需另做受控缺失实验。

在 `D:\HAR_Research\results\safer_quality_v1\497ada303735dea1` 查看 `quality.json`、`subjects.csv`、`videos.csv`、`review.csv`、`actions.jpg`、`review.jpg` 和 `empty_replay.json`。含真人的图像仅供本地复核。

## 模型与指标

- `reference` 复用项目的 GCN-TCN。它已有基础关节掩码和可见关节池化，使用前 4 个运动特征。
- `masked` 使用可见邻居重新归一化，将 17 个关节掩码和第 5 个运动特征（是否观测到人物框）显式送入时间卷积。两模型参数量和输入通道有差异，不能把模型间差异全部归因于一个掩码。
- 两组共用窗口、逐轮样本打乱顺序和类别权重。仅按训练类别计数计算交叉熵权重。AdamW 初始学习率 0.001，权重衰减 0.0001。默认最多 100 轮，连续 15 轮未改进则停止，以验证集三类 Macro-F1 选择最佳检查点，同分时选择验证损失更低者。
- 在 `D:\HAR_Research\results\safer_training_v1` 的对应目录查阅 `comparison.csv`。平均受试者准确率先对每人计算，再对人等权平均。逐人表中无支持样本的类别 F1 留空，逐人 Macro-F1 只取该受试者实际出现的类别。整体 Macro-F1 始终统计三类。
- 每个模型保留 `best.pth`、`history.csv`、`metrics.json`、`per_subject.csv`、`validation_predictions.csv`、损失和 Macro-F1 曲线以及混淆矩阵。检查点需使用相应模型类载入 `state_dict`。验证结果只用于开发选择，不能作为独立测试成绩。
