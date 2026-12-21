# XRF55 清晰坐姿的跨数据集验证

2026-12-21 · 外部开发验证 · 冻结推理 · 18 名受试者，112 个非重叠窗口

**GCN-TCN 在 112 个坐姿窗口中识别正确 109 个，J3 识别正确 46 个。** 两个模型的所有错误均为误判成站立。主对比固定采用两组原有种子 2026 的权重，同一份数据逐窗口配对。没有用本轮结果调整门槛、更换权重或重新训练。

## 主结果

| 冻结模型 | Sitting 正确数 | Sitting 召回率 | 误判 Standing | 误判 Walking | 受试者等权 Sitting 召回率 |
|---|---:|---:|---:|---:|---:|
| GCN-TCN A | 109/112 | 97.32% | 3/112（2.68%） | 0/112 | 97.97% |
| J3 | 46/112 | 41.07% | 66/112（58.93%） | 0/112 | 47.22% |

每行三种预测的分母都是全部 112 个坐姿窗口。Standing 列表示真实坐姿被预测成站立的比例。全体样本只有一个真实类别，因此窗口准确率等于 Sitting 召回率。无法估计 Standing 召回率、Sitting 在混合人群中的精确率或整体三分类准确率。

- 两组共同正确 46 个，均误判 Standing 3 个。其余 63 个由 GCN-TCN 判对、J3 判错。没有出现相反的情况。
- 按受试者分别计算，GCN-TCN 在 14 人上更高，其余 4 人持平。每人有 1–9 个窗口。先求各人的识别率再等权平均，差距为 50.75 个百分点。对应的受试者等权站立误判率为 2.03% 和 52.78%。
- 按窗口汇总，J3 减 GCN-TCN 的坐姿召回率差为 −56.25 个百分点，配对受试者 bootstrap 的 95% 区间为 [−73.28, −37.61] 个百分点。站立误判率差为 +56.25 个百分点，区间为 [+37.61, +73.28]。以受试者为重采样单位，每次有放回抽取 18 人，保留每人全部窗口及两组配对预测，重新计算按窗口汇总的差值。使用 NumPy default_rng，种子 2026，重复 20,000 次，取 2.5 和 97.5 百分位。区间仅反映当前筛选样本的受试者变异，不包含场景变化与选样偏差。

## 稳定性与解释边界

五个现有 J3 检查点使用相同的 F 骨干和 I 初始化。额外四个种子只检查对训练随机性的敏感程度，不改变主结果。GCN-TCN 只有本次使用的一个原始基线种子，不能进行两模型的五种子配对推断。

| J3 训练种子 | 最佳轮次 | 识别为 Sitting | 误判为 Standing |
|---|---:|---:|---:|
| 2026 | 6 | 46（41.07%） | 66（58.93%） |
| 3026 | 12 | 49（43.75%） | 63（56.25%） |
| 4026 | 4 | 48（42.86%） | 64（57.14%） |
| 5026 | 1 | 32（28.57%） | 80（71.43%） |
| 6026 | 7 | 39（34.82%） | 73（65.18%） |

根据关节观测掩码，只有 6 个窗口出现过“当前关节缺失，但同一窗口之前有可用观测”的情况。114 个可保持的关节时间步均来自 COCO 左眼。另有 106 个窗口没有使用过历史关节补全，GCN-TCN 识别正确 103 个（97.17%），J3 识别正确 43 个（40.57%）。J3 的 66 次站立误判中有 63 次发生在这 106 个窗口内。两种时间尺度的重采样与模型的关节补全是不同操作。

主对比同时改变了骨干训练方式、门控和历史记忆策略。上述观察不能单独证明哪一模块造成差距。进一步定位时，可对相同输入依次评估冻结的 F 骨干、I 门控和 J3。还应检查跟踪框与骨架外接框的差异。当前结果只适用于筛选过的单场景稳定坐姿，不能推出遮挡条件、动作转换或 LiDAR 融合表现。

## 数据与复核

- 使用[第三批开发窗口](SITTING_ROUND3.md)中的 `sitting_visual.npz`。源数据为 XRF55 场景 1 的动作 37 前段，使用公开训练录次 01–14。Sitting 是本项目对起身前稳定片段的标签。逐帧检查骨架并抽查原图，未进行逐像素无遮挡真值标注。
- 每个窗口以 25 Hz 采样 32 步，由 19 张不同的原图按过去最近一帧保持生成。只使用这一个版本。输入张量为 X[112,32,17,4] 与 motion[112,32,5]。使用骨架外接框计算相对位置及运动特征，与训练时检测跟踪框的分布可能有差异。未重新运行视觉前端、添加随机遮挡或使用雷达。
- [GCN-TCN A](FUSION_TRAINING.md)使用第 29 轮的原始模型。[J3](FUSION_J_SEEDS.md)使用 F 第 10 轮骨干、I 门控及相应的 J3 门控与衰减权重。两组训练数据清单哈希相同。仅将 X 和 motion 写入推理输入，沿用原始三类输出，直接取最高分。未访问原项目保留测试集。
- 本地 Open-ScientistTwo 版本 `a557155315c6c364a5b163fafa68bcf30494b7b9`。两次 full / validation 在 RTX 4050 上重放，输出文件 SHA-256 完全相同。CPU 单独用项目训练模型类加载六份权重，全部 672 个预测类别与 GPU 一致。17 项单元测试通过。

## PyCharm 复现

本次输出在 `D:\HAR_Research\results\xrf_sitting_generalization\run_20261221_132048_721591`。统计表和图形使用本地文件。原始窗口、权重、截图和逐人数据不提交到公开仓库。

- `metrics.csv` 为各模型的识别和误判比例，`per_subject.csv` 为逐人主比较，`predictions.csv` 为逐窗预测。
- `paired.json` 记录配对统计与补全情况，`sitting_comparison.png` 和 `sitting_comparison.pdf` 为阶段报告图。
- `plan.json`、`snapshot`、`verification.json`、`report_receipt.json` 记录配置和校验结果，`pass1.json`、`pass2.json` 保留两次输出。

在 experiments 目录使用以下命令。第一条只进行冻结推理，每次创建新目录。其余命令根据最新目录进行 CPU 复核和绘图。

```powershell
.\.venv\Scripts\python.exe -B -u evaluate_xrf_sitting.py
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
$run = (Get-ChildItem D:\HAR_Research\results\xrf_sitting_generalization -Directory -Filter 'run_*' | Sort-Object Name -Descending | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe -B report_xrf_sitting.py $run
.\.venv\Scripts\python.exe -B plot_xrf_sitting.py $run
.\.venv\Scripts\python.exe -B -m unittest -q test_xrf_sitting test_fusion_j test_fusion_j_seeds test_fusion_training
```
