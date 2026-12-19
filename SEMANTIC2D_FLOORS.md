# Semantic2D 工程楼四层与八层数据核验

2026-12-19。两段都是开发场景。原始数据来自 [TempleRAIL/semantic2d](https://huggingface.co/datasets/TempleRAIL/semantic2d/tree/d46530bc9090a65f31a9724fa170c8429824f932/dataset) 的 rosbags.zip。按压缩成员的字节范围下载，分别验证内层 ZIP 和 BAG 的长度及 CRC32。未改写大厅数据、模型或独立测试集。

## 数据位置

以 `D:\HAR_Research` 为根目录。将下列路径中的 `<序列>` 替换为表中的完整编号。

- `datasets\TempleRAIL\semantic2d\rosbags\<序列>.zip` 是原始序列压缩包。
- `processed\semantic2d_floors_v1\<序列>\semantic2d` 保存 BAG、rgb 中原始 JPEG、scans.npz 及仅按扫描头时间配对的旧格式 pairs.csv。scans.npz 包含 raw 原始距离、intensities、valid、stamp_ns 和 arrival_ns。无效值和最大量程不参与空间验证。
- 同级 manifest.json 记录 ZIP 与 BAG 的 SHA-256。calibration 目录保存相机内参、静态 TF、雷达几何、里程计和每 10 帧一次的抽样图。
- `results\semantic2d_floors_v1\<序列>` 保存完整结果。后续首选 sync.csv 的 scan_index 列。索引从 0 开始，负值表示无配对，读取数组前必须过滤。offline_scan 只作离线比较。member 相对该序列的 semantic2d 目录。floor_validation.json 汇总结果，control_errors.csv 提供逐点误差，controls.jpg 的白十字为标注，橙圈为原始 TF 针孔，绿圈为固定大厅修正。

| 楼层 | 序列 | 时长 s | RGB | 1081 束扫描 | 在线整扫 | 离线最近中点 |
|---|---|---:|---:|---:|---:|---:|
| 四层 | 2024-04-11-14-37-14 | 497.56 | 6918 | 19904 | 6916 | 6917 |
| 八层 | 2024-04-04-14-50-01 | 565.83 | 7998 | 22639 | 7998 | 7998 |

全部 JPEG 解码为 640 × 360，RGB 消息头时间无重复。四层仅末帧 6917 无完全同时间的 CameraInfo，最近一条相差 66.616 ms。每段各只有一种相机模型，内参与静态相对位姿均和大厅一致。

## 时间同步

按 [大厅配对规则](SEMANTIC2D_ASSOCIATION.md) 使用 ROS 消息头时间和录制到达时间。在线要求首束不早于图像前 50 ms，末束和到达时间分别不晚于图像时间和图像到达时间。扫描持续 18.75 ms。离线按中点绝对差最小且不超过 25 ms 选取，可用未来数据。两个模式均逐行复核。没有人为调整时钟或填充空配对。

| 楼层 | 在线中点 P50 / P95 ms | 在线末束 P50 / P95 ms | 离线中点绝对差 P50 / P95 ms | RGB 间隔超过 100 ms | 最大间隔 ms |
|---|---|---|---|---:|---:|
| 四层 | 22.05 / 33.13 | 12.68 / 23.75 | 6.46 / 11.88 | 432 | 399.99 |
| 八层 | 21.71 / 33.16 | 12.33 / 23.79 | 6.51 / 11.90 | 360 | 333.50 |

四层首帧没有历史扫描，最近中点也超过 25 ms。第 2515 帧合时的整扫晚到约 23.10 ms，更早的已到扫描距图像 60.82 ms，故只配离线。按消息头推算，四层 3231 次和八层 3604 次扫描在理论末束之前已被记录。未独立测定硬件时钟偏差或漂移。后续构建 25 Hz 的 32 点窗口时按实际时间核对每个观测的新鲜度，沿用 100 ms 限制。

## 空间标定验证

我在未显示预测点的原始 RGB 和扫描平面图上选取墙角、柜体、门边等位置，先固定本地对应点表 `semantic2d_floors_controls.csv` 再评分。该表需另行准备，字段为 `floor,frame,beam,u,v,landmark`。控制帧均属低运动且未参与按 10 帧间隔进行的竖线拟合。按名义雷达高度 0.3475 m 将竖直结构的扫描交点移到地面，对比图像标注的接地点。欧氏误差单位为原图像素。主比较沿用大厅拟合的镜头和姿态参数并固定纵向补偿 −6.435438 px。没有用这两层控制点重新拟合或剔除异常点。

| 楼层 | 帧 / 点 | 原始 TF 针孔中位数 | 固定大厅修正中位数 | RMSE | ≤10 px | 最大误差 |
|---|---:|---:|---:|---:|---:|---:|
| 四层 | 7 / 13 | 73.13 | 2.95 | 6.73 | 12/13 | 21.16 |
| 八层 | 9 / 16 | 74.32 | 4.46 | 7.78 | 13/16 | 19.11 |

四层最大误差来自第 6419 帧墙边，八层为第 6455 帧沙发角。八层按命名特征仅取首次出现时中位数为 4.00 px，10 个点中 8 个在 10 px 内。静态接地点由助手单次判读，存在重复视角、家具轮廓和标注误差。10 px 仅用于描述分布。未验证人体点簇归属，保留 verified_for_fusion=false。

另以每段前半程的竖线拟合姿态和镜头模型，后半程低运动帧的雷达深度跳变到图像边缘的距离中位数为四层 2.20 px、八层 1.40 px。该项与接地点误差分开解释。每层 summary.json 和 projection_comparison.png 记录的是分层拟合诊断。原始声明畸变在 2304 个网格方向中有 688 个局部雅可比行列式非正，不建议直接套用。建议主实验继续固定大厅修正，将分层拟合作为对照。

## 本地复现

在 PyCharm 的 experiments 目录执行。重新运行会刷新这两层的派生文件，已有 ZIP 和 BAG 会先校验。

```powershell
.\.venv\Scripts\python.exe -B -u download_semantic2d_floors.py
& D:\HAR_Research\tools\ros\Scripts\python.exe -B -u extract_semantic2d_floors.py 2024-04-11-14-37-14 2024-04-04-14-50-01
.\.venv\Scripts\python.exe -B -u validate_semantic2d_floors.py
.\.venv\Scripts\python.exe -B -m unittest test_semantic2d_calibration test_semantic2d_controls
```

仅复核现有标定时给验证脚本加 `--reuse-calibration`。依赖本地大厅标定结果 `results\semantic2d_calibration_v1\summary.json`。本轮未运行人物跟踪、骨架推理或动作分类。
