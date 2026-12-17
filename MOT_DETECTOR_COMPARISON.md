# 选择行人检测器时，RF-DETR Nano 和 YOLO 各有什么优势？

2026-12-17 · MOT 开发集 · RTX 4050 Laptop GPU · Open-ScientistTwo 离线复核

**研究主线保留 RF-DETR Nano，实时部署对照优先用 YOLO11n 640。** 同为 384 输入时，RF-DETR 检出更多行人。将 YOLO11n 提到 640 后，两者检测 F1 接近，YOLO11n 的延迟更低，沿用项目 ByteTrack 设置时误检更少。RF-DETR 的低分候选较丰富，适合检验 LiDAR 能否筛掉误检并保留遮挡行人。这个假设仍需同步视频和雷达验证。

## 同一批画面上的结果

原参考项目未指明 YOLO 权重，选用 YOLO11n 和 YOLO26n 两款公开预训练模型。沿用项目 RF-DETR Nano 的 384 输入，YOLO 各跑 384 和 640。全程没有微调，也没有访问独立测试集。

| 检测器 | 输入边长 | 精确率 | 召回率 | 检测 F1 | 跟踪框 F1 | 检测中位耗时 | P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF-DETR Nano | 384 | 93.17% | 26.43% | **41.18%** | 44.44% | 58.35 ms | 73.23 ms |
| YOLO11n | 640 | 95.88% | 25.88% | 40.76% | **45.71%** | 32.31 ms | 39.26 ms |
| YOLO26n | 640 | 96.19% | 23.50% | 37.77% | 41.63% | 36.98 ms | 44.22 ms |
| YOLO11n | 384 | 96.37% | 17.51% | 29.64% | 34.17% | 31.76 ms | 37.76 ms |
| YOLO26n | 384 | 95.83% | 15.11% | 26.10% | 28.60% | 34.27 ms | 45.10 ms |

检测列仅统计置信度 ≥ 0.50 的人物框。跟踪列将 ≥ 0.10 的框交给 ByteTrack，再匹配有有效 ID 的输出框。两列都用 IoU ≥ 0.50。跟踪框 F1 只反映逐帧定位，无法判断人物交叉后 ID 是否正确。

三段视频分别为 MOT17-02、MOT17-11 和 MOT20-01，共 1,929 帧、47,887 个有效行人标注框。同一个人可跨帧重复计数。按上述顺序，RF-DETR 的检测 F1 为 30.81%、72.49%、30.05%，YOLO11n 640 为 30.98%、70.58%、30.66%。两者在不同片段交替领先，合并后的微小差距不足以证明普遍优势。

## 为什么低分框会改变结论

| 检测器 | 最低分 0.10 的精确率 | 召回率 | 框高 < 100 像素的召回率 | 可见度 < 50% 的召回率 | 扫描范围内最高检测 F1 | 对应最低分 |
|---|---:|---:|---:|---:|---:|---:|
| RF-DETR Nano 384 | 23.85% | 57.01% | 35.38% | 36.10% | 52.00% | 0.25 |
| YOLO11n 640 | 66.00% | 47.52% | 13.08% | 22.95% | 55.26% | 0.10 |
| YOLO26n 640 | 67.56% | 43.96% | 13.25% | 18.87% | 53.26% | 0.10 |

小框按原图高度分组，共 10,547 个。低可见度组共 25,412 个，两组可以重叠。最低分 0.10 时，RF-DETR 比 YOLO11n 640 多匹配 4,547 个标注框，同时多出 75,464 个误检框。小框优势依赖于阈值。提高到 0.50 后，两者小框召回率分别只有 1.41% 和 1.93%。

各模型分数标尺不同。开发集阈值从 0.10 扫至 0.95，步长 0.05。在精确率至少 90% 的扫描点中，RF-DETR 最高召回率 28.73%，YOLO11n 640 为 34.29%。YOLO 的检测 F1 峰值落在扫描下界，不能断言已找到最优阈值。

![置信度扫描和固定 ByteTrack 的逐帧匹配结果](results/ost_detectors/20261217_023925_403814/detectors.png)

## 只改变传给 ByteTrack 的最低分

下面是补充开发集回放，三组 0.10 的 TP、FP、FN 均已与原始回放对齐。固定高分阈值 0.50、轨迹激活阈值 0.60、丢失缓冲参数 30、最少连续帧 1，每段重置跟踪器。未更改项目的正式配置。

| 检测器 | 最低分 | 匹配框 | 误检框 | 精确率 | 召回率 | 跟踪框 F1 |
|---|---:|---:|---:|---:|---:|---:|
| RF-DETR Nano 384 | 0.10 | 14,924 | 4,352 | 77.42% | 31.17% | 44.44% |
| RF-DETR Nano 384 | 0.20 | 14,951 | 2,517 | 85.59% | 31.22% | 45.75% |
| RF-DETR Nano 384 | 0.25 | 14,803 | 2,017 | 88.01% | 30.91% | 45.75% |
| YOLO11n 640 | 0.10 | 14,662 | 1,597 | 90.18% | 30.62% | 45.71% |
| YOLO11n 640 | 0.20 | 13,967 | 930 | 93.76% | 29.17% | 44.49% |
| YOLO11n 640 | 0.25 | 13,864 | 855 | 94.19% | 28.95% | 44.29% |

RF-DETR 从 0.10 调到 0.20 后，误检减少 42.2%，总匹配框增加 27 个，但低可见度召回率从 10.32% 降至 9.94%。移除低分框也会改变后续关联。建议把 0.20 作为额外对照，保留 0.10 基线。下一轮可只对 0.10–0.20 的候选引入 LiDAR 一致性检查，对比直接丢弃和全部保留，评估 IDF1、ID 切换、动作联合正确率和覆盖率。MOT 数据本身无法验证这个融合假设。

## 复核与复现

- 正例为未标记忽略的 pedestrian。按检测分数降序与空闲真值框一对一匹配。只与忽略标注重叠且达到 IoU 门槛的框不计误检，重复命中同一正例的多余框计误检。合并 TP、FP、FN 后计算 F1。此自定义指标不能代替官方 mAP、HOTA 或站立、坐姿等动作分类指标。
- Open-ScientistTwo 固定版本 a557155315c6c364a5b163fafa68bcf30494b7b9。离线评估器读取已校验的预测与标注，重放 ByteTrack。独立声明复核覆盖五组 0.50 检测 F1。三段 RF-DETR 预测 CSV 的 SHA-256 与原项目完全一致。补充阈值回放和测速单独执行。
- PyTorch 2.7.1+cu128、rfdetr 1.12.0、Ultralytics 8.4.242、trackers 2.7.0、supervision 0.31.5。YOLO 使用方形输入、默认外部 NMS、IoU 0.70、最多 300 框。RF-DETR 用项目原有 predict 路径，未启用推理优化。各模型沿用各自预处理，不能把差异单独归因于网络结构。
- FP32、batch 1、CUDA 同步。每段均匀抽取 10 帧，各模型预热 12 次，同帧轮换顺序重复 3 轮。450 次调用的人物框数量都与缓存一致。用独立配对计时的中位数和 P95，计入预处理、推理、后处理与人物框回传 CPU。排除视频解码、ByteTrack、RTMO、动作分类和 LiDAR。主表耗时来自 latency.json，scores.csv 中的串行采集耗时仅供排查。
- 项目使用本地 MOT 开发数据与原 RF 权重。YOLO 依赖隔离到 `.venv-detector-compare`，官方 [YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt) 和 [YOLO26n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) 放在 `results/detector_weights`，脚本校验三份权重哈希。

在 PyCharm 的 experiments 目录运行下列 PowerShell 命令。已有预测时可跳过第一行。

```powershell
.\.venv\Scripts\python.exe -B .\collect_mot_detectors.py
.\.venv\Scripts\python.exe -B .\evaluate_ost_detectors.py
$run = (Get-ChildItem .\results\ost_detectors -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe -B .\replay_detector_floors.py $run
.\.venv\Scripts\python.exe -B .\plot_mot_detectors.py $run
.\.venv\Scripts\python.exe -B .\benchmark_mot_detectors.py
```

本机保存了[复核记录](results/ost_detectors/20261217_023925_403814/verification.json)、[分场景指标](results/ost_detectors/20261217_023925_403814/scores.csv)、[阈值扫描](results/ost_detectors/20261217_023925_403814/thresholds.csv)、[跟踪回放](results/ost_detectors/20261217_023925_403814/tracker_floors.csv)与[配对测速](results/detector_timing/20261217_024635_807138/latency.json)。结果目录由 Git 忽略。
