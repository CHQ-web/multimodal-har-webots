# SAFER 与 UP-Fall 第二轮带标签数据

2026-12-18 在 PyCharm 项目中构建。输出目录为 `D:\HAR_Research\processed\safer_upfall_v2\20261218_120925_053245`。训练和验证分开保存，保留第一轮文件。两个模型的训练和复核见[第二轮训练报告](FUSION_TRAINING.md)。未读取独立测试样本。

## 数据量与偏差

| 划分 | 来源 | 有窗口的受试者编号数 | Walking 0 | Standing 1 | Sitting 2 | 窗口总数 |
|---|---|---:|---:|---:|---:|---:|
| 训练 | SAFER | 24 | 1,508 | 2,253 | 2,102 | 5,863 |
| 训练 | UP-Fall | 12 | 9,450 | 11,884 | 12,806 | 34,140 |
| 训练 | 合计 | 36 | 10,958 | 14,137 | 14,908 | 40,003 |
| 验证 | SAFER | 6 | 289 | 427 | 354 | 1,070 |
| 验证 | UP-Fall | 3 | 1,000 | 1,635 | 1,452 | 4,087 |
| 验证 | 合计 | 9 | 1,289 | 2,062 | 1,806 | 5,157 |

训练最大类与最小类之比为 1.36，验证为 1.60。训练中 UP-Fall 占 85.34%，且只来自 12 个编号。按窗口统计，Walking、Standing、Sitting 的关节缺失率分别为 21.13%、9.07%、6.11%。SAFER 验证集 Walking 窗口中，单名受试者的最大占比为 49.14%。建议同时报告两个来源各自的 Macro-F1、各类召回率和受试者平均表现，避免总体分数掩盖小来源的退化。

训练时可比较以下两种方案。验证集维持原分布，两个模型使用相同窗口和随机种子。

- 用现有 `criterion_for` 按训练样本数计算交叉熵权重 N/(3 × 类别样本数)，依次为 1.2169、0.9432、0.8944。
- 单独做来源平衡对照时，`domain_class_weights(arrays)` 返回与训练行对齐的逐样本权重 N/(6 × 组内样本数)。将权重随样本一起打乱，对未加权的逐样本交叉熵加权后取平均。两来源各占一半总权重，六个来源与动作组合总权重相同。不要再叠加类别权重或重复采样。该选项未经训练验证。

## 时间与标签

两个数据集按样本合并，分别保留原受试者划分。没有将不同人物按时间配对，也没有添加 LiDAR 数据。SAFER 的 48 段开发视频按原有 25 Hz 网格复用，核对标注区间和原窗口。UP-Fall 来自 [251 条经过身份筛选的序列](UPFALL_IDENTITY.md)，Activity6、7、8 对应行走、站立、坐姿，标签仅用于目标候选。保留两机位，将同一受试者、动作、试次视为同一场录制。

UP-Fall 镜像缺少逐帧时间戳。根据[原论文的实验协议](https://www.mdpi.com/1424-8220/19/9/1988)，三类动作每次试验标称 60 秒。对含 n 张图的序列按 n/60 估算帧率，实际估计范围为 14.30 至 19.08 Hz。第 j 个 40 毫秒采样点取从 0 开始的 floor(j × n / 1500) 号图，截止到最后一张图的估计时刻。重复使用前一帧，没有合成新姿态。无法校正采集抖动和原始掉帧。重采样只使用当前及历史观测，但上游身份筛选使用了前后帧，不能由此宣称系统可全程在线运行。

窗口长 32 个采样点，按采样周期计 1.28 秒，首尾时间差 1.24 秒。训练步长 8 个点，验证步长 16 个点。相邻候选窗口分别重叠 75% 和 50%。UP-Fall 训练和验证窗口平均仅含 22.98 和 23.02 张不同原图。窗口数不能当作独立事件数。按人划分后再建窗，不可合并后随机切分。

UP-Fall 在新网格上复查身份歧义、轨迹分段、关节突跳、首尾帧、骨架覆盖和连续缺失。训练候选 36,984 个，剔除 2,844 个。验证候选 4,600 个，剔除 513 个。每帧至少 6 个有效关节才计作有效骨架帧。SAFER 沿用至少 16 帧，UP-Fall 要求至少 26 帧。用同一严格条件复核两边，首尾均有效、有效帧至少 26 个且连续缺失不超过 3 个，训练保留 39,963 个，验证保留全部 5,157 个。此条件已保存为 `common_pose_qc`，默认不删样本。

## 文件与复核范围

- `train.npz`、`validation.npz` 内含 X[N,32,17,4]、motion[N,32,5] 和 y[N]。X 为相对框中心且按框高归一化的关节坐标、置信度和可见标记。motion 为按图像宽高归一化的框中心位移、宽高及框观测标记。重复采样仍沿用原始观测状态。
- domain、subject、recording、camera、scene、track、segment、end 可追溯来源。end 是 25 Hz 网格上从 0 开始的末帧。UP-Fall 的 upfall_jpeg_index 为从 1 开始的原图编号，连续相同即重复采样。SAFER 的该字段和 segment 为 -1。
- `balance.csv` 按来源和类别列出样本、受试者、录制场次和关节缺失率。`alignment.csv` 给出逐序列时间换算和剔除原因。`windows.json`、`sources.json` 记录哈希及数据来源。
- 本地 Open-ScientistTwo 的 audits.evaluate 和 verify_claims 在固定快照上重放两遍。逐数组核对 SAFER 已核验窗口和 UP-Fall 过滤骨架生成的结果，并检查时间、标签、标记和类别权重。没有重新执行视频检测。见 `verification.json` 和 `audit` 子目录。
- 训练与验证的源受试者、源录制、SAFER 视频哈希、UP-Fall JPEG 索引哈希集合、输出受试者、录制场次、场景、窗口、骨架及骨架加运动特征这十项交集均为零。特征哈希不含标签。两组内部也没有完全相同的骨架加运动窗口。JPEG 校验使用提取时已核对的逐图 SHA-256 清单。结果无法排除重新编码的近重复内容、跨库匿名身份重合或目标筛选错误。

## PyCharm 终端

从 experiments 目录执行。仅验证已有文件时运行以下两条命令。

```powershell
$run = 'D:\HAR_Research\processed\safer_upfall_v2\20261218_120925_053245'
.\.venv\Scripts\python.exe -B .\load_fusion_v2.py $run
```

加载器先检查复核记录和数据哈希。两个模型分别从训练和验证的六个来源与类别组合各取一个样本，输出均为 [6,3] 且数值有限。批量为 32 时，训练 1,251 批、验证 162 批。原 SAFER 训练入口仍只加载 SAFER。接入新训练时使用 `arrays = load_fusion(run)`，再传给现有 `loaders(arrays, batch, seed)`。

完整重建会生成新目录。下列命令逐行执行，上一步成功后再继续。将构建输出的实际路径传入复核程序。

```powershell
.\.venv\Scripts\python.exe -B .\prepare_fusion_v2.py
.\.venv\Scripts\python.exe -B .\build_fusion_v2.py
$run = Read-Host 'Enter the new Output directory'
.\.venv\Scripts\python.exe -B .\evaluate_ost_fusion.py $run
.\.venv\Scripts\python.exe -B .\load_fusion_v2.py $run
.\.venv\Scripts\python.exe -B -m unittest test_fusion_v2 test_ost_upfall test_safer_training -q
```
