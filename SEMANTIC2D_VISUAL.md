# Semantic2D 人物跟踪与骨架提取

对工程楼大厅 `2024-04-04-12-16-41.bag` 的 RGB 流运行 RF-DETR Nano、ByteTrack 和 RTMO-s，保留所有图像。扫描索引只用于以后对齐数据。本轮没有将雷达点、地标或动作标签用于检测、跟踪或骨架生成。

## 2026-12-16 全量结果

RTX 4050 Laptop GPU 共处理 13,522 帧，检测、跟踪、骨架提取及写入阶段用时 539.33 秒，未计入初次导出 JPEG、加载模型、核验和预览。检测使用批处理，不能把平均吞吐量当作在线响应延迟。

- RF-DETR Nano 输出 145,581 条候选框，其中 122,612 条低于 0.5。候选框数不代表场景人数。
- ByteTrack 在 9,761 帧中输出 33,165 条轨迹观测，共 456 个 ID。其中 266 个 ID 累计出现至少 32 帧，尚未检查是否能组成连续且身份稳定的动作窗口。
- RTMO-s 给出 8,218 条至少有 4 个有效关节的候选骨架，其中 8,168 条与轨迹匹配。8,113 条达到 6 关节统计标准，分布在 5,004 帧。
- 核验通过。配对扫描索引覆盖 13,521 帧，首帧保留缺失标记。每条已分配骨架都能在该帧原始预测中找到，未重复使用同一个预测。这项检查无法判定跨帧身份是否正确。

| 原图人物框高度 | 轨迹观测 | 至少 6 个有效关节 | 覆盖率 |
|---|---:|---:|---:|
| < 64 px | 18,497 | 66 | 0.36% |
| 64 至不足 128 px | 8,310 | 3,008 | 36.20% |
| ≥ 128 px | 6,358 | 5,039 | 79.25% |
| 全部 | 33,165 | 8,113 | 24.46% |

后续实验见[人物框局部裁剪与骨架恢复消融](SEMANTIC2D_CROP_ABLATION.md)。建议复核预览第 5,134 帧的重叠与截断行人。预览包含原始帧 0–115、5,030–5,138 和 7,506–7,605，共 325 帧。

## PyCharm Terminal

使用 PowerShell，默认数据根目录为 `D:\HAR_Research`。使用项目的 Python 解释器即可，无需手动激活。首次运行会调用单独的 ROS 环境，从本地 ROS 包提取 JPEG 原始字节。

```powershell
# 在仓库根目录（含 .venv 的目录）运行
.\.venv\Scripts\python.exe -B -u .\extract_semantic2d.py
```

另开一个 Terminal 标签页查看最近一次写入的进度。

```powershell
.\.venv\Scripts\python.exe -B .\extract_semantic2d.py --status
```

中断后重新运行第一条提取命令。程序读取已有批次的原始预测，按帧重放以恢复 ByteTrack 状态，缺少缓存的批次才做 GPU 推理。进度文件每 128 帧刷新，不能单凭文件判断进程是否存活。重放期间 ETA 可能偏低。完成后再次运行会核对输入配置和输出哈希，不重复执行模型。需要小规模试跑可给提取、检查和预览命令分别加上 `--limit 32`，结果在独立的 `smoke_32` 目录。

完成后验证并生成预览。

```powershell
.\.venv\Scripts\python.exe -B .\check_semantic2d_extraction.py --save
.\.venv\Scripts\python.exe -B .\preview_semantic2d.py
Invoke-Item "D:\HAR_Research\results\semantic2d_visual_v1\preview.mp4"
```

## 关键设置

1. 读取原始 640 × 360 JPEG，保留图像和到达的整数纳秒时间戳。序列共 13,522 帧，时长约 960.06 秒。相邻图像的中位间隔约 66.65 ms，最长间隔约 334 ms。ByteTrack 按 15 Hz 配置，每个实际图像更新一次，未针对长间隔改变运动模型。下游时序窗口应读取真实时间。
2. RF-DETR Nano 每批最多处理 8 帧，RGB 输入，只保留 person，阈值 0.1。沿用 MOT 的 ByteTrack 配置，高置信阈值 0.5，新轨迹激活阈值 0.6。跨批次使用同一个跟踪器，ID 从 0 起有效。独立 ID 数不能当作真实人数。
3. RTMO-s 使用 GPU 版 ONNX Runtime 处理全帧 BGR，姿态阈值 0.7。关键点得分至少 0.3 视为有效。至少 4 个有效关节的骨架进入匹配，使用骨架包围框与轨迹框的 IoU 和匈牙利算法一对一匹配，IoU 门槛 0.15。未做人物裁剪恢复或插值。至少 6 个有效关节作为可用骨架的统计口径。
4. 时钟与 [空间投影验证](SEMANTIC2D_CALIBRATION.md) 的 `pairs_scan_end.csv` 对齐。第 0 帧 `scan_index=-1`，禁止将它当成数组最后一行。已配对的扫描也不能直接当作已匹配到某个人。

## 结果文件

原图索引存放在 `processed\semantic2d_rgb_v1`。使用 `extract_semantic2d.index` 和 `decode` 可按 `frames.csv` 的偏移量读取 `images.bin`，无需二次编码。主要输出在 `processed\semantic2d_visual_v1`。

| 文件 | 内容 |
|---|---|
| `detections.csv` | 每个候选人物框的帧号、置信度和 xyxy 像素坐标 |
| `trajectories.csv` | 每个轨迹观测的帧号、track_id 和 xyxy |
| `poses.jsonl` | 每帧一行，含实际时间、scan_index 和 tracks。每条轨迹包含 17×2 关键点、得分、有效掩码和姿态来源 |
| `observations\` | 每个批次一个 NPZ，含未匹配前的检测框和原始 RTMO 输出，可供后续对照 |
| `config.json`、`progress.json`、`summary.json` | 输入与模型哈希、进度、设备及全量统计 |
| `audit.json` | 全量复核及按原图中框高统计的覆盖情况 |

匹配失败时 `source="missing"`，掩码、关键点和得分均为零。请用掩码区分缺失值与真实坐标。覆盖率的分母是跟踪器输出的逐帧人物框条数，不能据此评价真实人体检出率、关键点准确率或 IDF1。

预览保存在 `results\semantic2d_visual_v1`。按原始时间每 8 秒划分窗口，选择开头、其余窗口中平均可用骨架数最高的一段、剩余窗口中平均不完整骨架数最高的一段。片段内部保留实际时间间隔，片段之间有跳转。帧号和时间见画面下方及 `timeline.csv`。预览为定向抽查，不能代替全量统计。
