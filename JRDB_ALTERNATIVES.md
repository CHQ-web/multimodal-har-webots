# 六类场景的真实数据开发集

2026-12-16 已将三段 MOT 和一段 Semantic2D 整理到 `D:\HAR_Research\processed\jrdb_alternative_pilot_v1`。从 `manifest.json` 读取各来源的位置。原始下载共 1,131,862,459 字节，另需预留解包和索引空间。已有 SAFER 窗口通过哈希核验后直接引用。原 Webots 冻结结果保持独立。

## 六种场景如何使用

| 场景 | 来源和样本 | 评估边界 |
| --- | --- | --- |
| Walking | SAFER 训练 1,508，验证 289 | 按受试者分组，报告各类召回率、F1 和整体 Macro-F1 |
| Standing | SAFER 训练 2,253，验证 427 | MOT 中被忽略的静止人物不能直接用作站立标签 |
| Sitting | SAFER 训练 2,102，验证 354 | 单位为 25 Hz、32 帧窗口，存在重叠 |
| 多人交叉 | MOT17-02、MOT17-11、MOT20-01 | 视觉跟踪 IDF1、HOTA、ID 切换数，交叉需要复核 |
| 部分遮挡 | 同三段 MOT 的可见比例及轨迹 | 分层报告断轨和恢复情况，检查是否为画面边界截断 |
| 雷达缺失回波 | Semantic2D 工程楼大厅 | 原始观测、丢束与丢扫描分别回放，先检查可用率与回退率 |

所有新增序列均按开发用途管理。各库分别统计，禁止拼接不同来源的同步观测。Webots 继续用于有身份、动作和标定真值的 A/B/C/D 对照。真实联合正确率、错误归属率和动作覆盖率需要同一序列的身份和动作真值。保留其他整段场景供未来冻结后测试。

## 视觉跟踪

| 序列 | 帧率 | 帧数 | 有效行人 ID | 交叉候选 | 部分遮挡候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOT17-02 广场 | 30 | 600 | 62 | 296 | 187 |
| MOT17-11 商场，移动相机 | 30 | 900 | 75 | 33 | 139 |
| MOT20-01 拥挤车站 | 25 | 429 | 74 | 539 | 238 |

各目录的 `frames.csv` 按 0 起始帧号排序，用 offset 和 size 直接从 manifest 指定的 TAR 读取 JPEG。已逐帧核对 1,929 项偏移、大小和 JPEG 文件头。压缩包内部顺序不代表播放顺序。使用原帧率跟踪，切换序列重置跟踪器，身份用序列名和局部 ID 共同标识。若后续接入动作模型，按原时间轴将骨架采样到 25 Hz。

`gt_only.csv` 保留包括 ignore 在内的完整标注。候选只取未忽略的 pedestrian。两人框连续重叠至少 3 帧且中心左右关系发生交换，写入 `crossing_review.csv`。可见比例在 [0.2, 0.8) 连续至少 5 帧，写入 `partial_review.csv`。起止帧均包含在内。这些是本轮筛选条件，候选可重叠，需人工排除误报。模型推理只读图像，评分时按 MOT 规则处理忽略区域。禁止将候选、框或真实 ID 输入跟踪器。

### 在 PyCharm 中提取 MOT 视觉基线

在项目 `experiments` 的 PowerShell 终端运行。首次命令检查三段索引和进度，第二条执行提取或续跑，第三条在结束后验证文件和内容。

```powershell
.\.venv\Scripts\python.exe .\extract_mot.py --status
.\.venv\Scripts\python.exe -u .\extract_mot.py
.\.venv\Scripts\python.exe .\check_mot_extraction.py
```

两份脚本均支持 `--sequences MOT17-02` 限定单段，支持 `--limit 4` 在单独的 smoke_4 子目录试跑。模型调用使用项目 .venv 和独立的 .venv-rtmo-cuda。进度每 25 帧打印一次。窗口中断后重新运行同一条提取命令，工具会跳过校验通过的完整序列，并使用逐帧缓存重放未完成序列，重建跟踪器状态。若代码或数据变动，使用 `--output` 选择新的结果目录，检查时传入相同路径。

默认输出位于 `D:\HAR_Research\processed\mot_visual_v1\<序列名>`。输入图像采用原始坐标系，帧号从 0 开始，时间戳为帧号除以该序列帧率。三个序列分别初始化 ByteTrack，不能跨序列复用人物编号。推理只读帧索引与 JPEG，不读取人工身份框或事件候选。

| 文件 | 内容 |
| --- | --- |
| `detections.csv` | RF-DETR Nano 的人物框及置信度，最低分 0.1 |
| `trajectories.csv` | 每帧 ByteTrack 分配的非负局部 ID 与原图像素框 |
| `poses.jsonl` | 逐帧轨迹列表，含 17 个 COCO 关节、分数、有效性掩码及来源 |
| `observations/*.npz` | 逐帧检测与未关联的全图 RTMO 预测，供重放及后续消融 |
| `config.json`、`summary.json` | 输入和代码校验值、配置、行数统计、输出文件校验值 |

RTMO-s 每张全图推理一次，人体分数阈值 0.7，关节阈值 0.3。保留至少 4 个有效关节的骨架，使用现有骨架外接框和匈牙利匹配，IoU 门槛 0.15。缺失时记为 missing、分数与掩码全零。该基线不执行局部裁剪恢复、动作分类或 LiDAR 融合。覆盖率为至少 6 个有效关节的轨迹行数除以轨迹总行数，不能据此判断身份正确率或真实行人召回率。

#### 首次全图提取结果

2026-12-16 在 RTX 4050 Laptop GPU 上完成，三段均通过 `check_mot_extraction.py`。各行按帧和局部轨迹 ID 计数，同一人可出现多次。

| 序列 | 图像帧 | 轨迹记录 | 已匹配骨架 | 至少 6 个有效关节 | 覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOT17-02 | 600 | 6,792 | 2,762 | 2,758 | 40.6% |
| MOT17-11 | 900 | 7,170 | 5,222 | 5,170 | 72.1% |
| MOT20-01 | 429 | 5,828 | 1,069 | 1,069 | 18.3% |
| 合计 | 1,929 | 19,790 | 9,053 | 8,997 | 45.5% |

按原图轨迹框高度探索性分组，低于 200 像素的 7,094 条记录中仅 84 条达到关节数量要求，至少 200 像素的 12,696 条中有 8,913 条达到要求。该观察不能单独确定漏检原因。下一步可在相同轨迹上比较全图与局部裁剪恢复，人工复核密集人群中骨架是否错配。

后续已完成 [MOT 局部裁剪与骨架恢复消融实验](MOT_CROP_ABLATION.md)。独立目录保留 B、C 的逐帧输出和复核表，以下视频继续展示原始 MOT 全图基线。

## 在 PyCharm 中生成跟踪与骨架视频

从 `experiments` 的 PowerShell 终端运行。工具使用项目的 Python 环境、PyAV 和 OpenCV，直接在本地写入 H.264 MP4。默认目录为 `D:\HAR_Research\results\tracking_visuals`，也可以用 `--output` 指定其他目录。

```powershell
.\.venv\Scripts\python.exe -u .\visualize_tracking.py
.\.venv\Scripts\python.exe .\visualize_tracking.py --status
.\.venv\Scripts\python.exe .\visualize_tracking.py --verify
Invoke-Item -LiteralPath 'D:\HAR_Research\results\tracking_visuals\index.html'
```

| 参数 | 作用 |
| --- | --- |
| `--dataset mot` | 导出三个完整的 MOT 序列 |
| `--dataset safer` | 导出 12 段开发集示例 |
| `--clip SAFER_Transition_01` | 仅处理指定片段 |
| `--prepare-only --dataset safer` | 仅为 SAFER 示例生成逐帧坐标缓存 |
| `--redraw` | 使用现有逐帧骨架重新绘制，即使输出已通过校验 |
| `--gallery` | 只更新离线播放页 |
| `--verify` | 核对 MP4、PNG 哈希并逐帧检查视频尺寸、时间戳、帧数和帧率 |

每段有同名视频、PNG 预览帧和 JSON 记录。视频保留原始宽高比，统一输出 1920 × 1080，无音轨。底部 FRAME 是从 1 开始的片段序号，SOURCE TIME 是相对于原视频首帧的源时间。每段独立跟踪，ID 不能用于跨视频识别。彩色短线记录检测框底部中心近 1 秒的运动，断开后清空。关节分数达到 0.50 显示绿色，达到 0.30 且低于 0.50 显示黄色，其他关节留空。ID 旁粉色标记表示少于 6 个有效关节。

MOT 使用 `mot_visual_v1` 中的原始视觉基线轨迹和全图 RTMO 结果。右侧最多列出 7 个轨迹的有效关节数量，画面保留全部已跟踪目标。SAFER 使用锁定的开发清单，选择骨架覆盖较好的行走、站立、坐姿和行走与站立互换片段各 3 段，共 2,902 帧。训练用归一化窗口没有连续的原图坐标，因此按片段重新执行 RF-DETR Nano、ByteTrack 与 RTMO-s，保留 SAFER 原有局部裁剪恢复逻辑。原始坐标缓存位于 `processed/safer_visual_v1`。侧栏显示有效关节最多的轨迹及其左右关节分数。Ground Truth 是源动作标注，未运行 GCN-TCN 分类器。裁剪策略和样本选择不同，不能直接比较两个来源的覆盖率。

视频和图片仅用于本地检查。公开展示前请核对数据集授权与人物隐私要求。项目代码仓库不包含原始视频、骨架缓存或渲染成品。

## RGB 和真实 2D LiDAR

原始 RGB 的检测、跟踪和骨架提取流程见 [Semantic2D 视觉基线](SEMANTIC2D_VISUAL.md)。视觉结果保留完整帧序号，可按帧关联扫描索引。

后续投影实验请读[空间标定验证记录](SEMANTIC2D_CALIBRATION.md)。原始索引按首束时间配对。新增的 `pairs_scan_end.csv` 按末束名义时间再次筛选，共匹配 13,521 帧，第 0 帧缺失。候选投影仅用于诊断。

在 `semantic2d` 下读取原始 `2024-04-04-12-16-41.bag`。图像话题为 `/zed_node/rgb_raw/image_raw_color/compressed`，雷达为 `/scan`。保留 CameraInfo、TF 和里程计以供空间投影检查。按 bag 消息顺序从 0 计数。每张图像选取在其到达时已收到、消息时间戳不晚于图像且相差不超过 50 ms 的最新扫描。

`pairs.csv` 有 13,522 行，匹配 13,522 张图像，时间差中位数 12.50 ms，P95 为 23.86 ms，最大 37.76 ms。时间差基于消息头，不能推断每条激光束的实际曝光时刻。RGB 时间轴约 960.06 秒，帧间隔有变化，不能直接按 25 Hz 解读。原始 `scans.npz` 包含 38,406 次扫描，每次 1,081 束。索引 -1 表示缺失，禁止索引最后一条扫描。

`dropout_masks.npz` 使用种子 20261216。三个扰动分别与原始对照比较。丢束只作用于原有效点，10% 掩码是 30% 的子集，实际比例为 10.003% 与 30.004%。丢扫描在每个完整的 100 次扫描块内随机设置连续 3 次缺失，共 1,152 次。以下示例从该目录运行。

```python
import numpy as np

scans = np.load("scans.npz")
masks = np.load("dropout_masks.npz")
valid = scans["valid"]
drop = np.unpackbits(masks["drop_beam_10"], axis=1, count=valid.shape[1]).astype(bool)
valid_10 = valid & ~drop
keep_scan = ~masks["drop_scan_gap3"]
```

丢扫描实验先剔除被屏蔽的扫描，再按相同时间规则重新配对并映射回原索引。无合格观测时回退到视觉分支。不可直接沿用原配对。下一步检查 `rear_laser` 到 `zed2_left_camera_optical_frame` 的变换、镜头畸变、视场重叠和平台自运动。选取有共同可见行人的片段，补标身份框、动作及遮挡。记录弱检测框数量、二次关联次数、合格雷达候选数和实际改变匹配的次数。若无有效候选，不能从该序列估计融合收益。

## 来源和复现

- [SAFER-Activities](https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities) 使用本机已有授权数据。
- [TrackBench MOT17](https://huggingface.co/datasets/trackbench/mot17) 和 [TrackBench MOT20](https://huggingface.co/datasets/trackbench/mot20) 是重打包版本。场景说明见 [MOT17](https://motchallenge.net/data/MOT17/) 和 [MOT20](https://motchallenge.net/data/MOT20/)。数据卡标记 CC BY-NC-SA 3.0。
- [TempleRAIL Semantic2D](https://huggingface.co/datasets/TempleRAIL/semantic2d/blob/main/dataset/README.md) 的 ROS 包按固定版本分段读取。可选点级标注包约 1.45 GB，未下载。Person 点标签不能直接提供连续身份或动作。遵循原始数据使用条款，代码仓库仅保留脚本和汇总。

从 PyCharm 项目 experiments 的 PowerShell 运行。默认 plan 只列出下载清单，probe 仅读文件头，fetch 校验并跳过本地已有文件。DuckDB 1.5.6 单独位于 D 盘工具目录。构建脚本读取本机指定版本的 SAFER 开发集，仅用于首次构建，遇到同名目录会停止以保护已有结果。

```powershell
.\.venv\Scripts\python.exe jrdb_alternatives.py plan
.\.venv\Scripts\python.exe jrdb_alternatives.py probe
.\.venv\Scripts\python.exe jrdb_alternatives.py fetch
$env:PYTHONPATH = 'D:\HAR_Research\tools\mot_parquet'
& 'D:\HAR_Research\tools\ros\Scripts\python.exe' -B prepare_alternative_pilot.py
```
