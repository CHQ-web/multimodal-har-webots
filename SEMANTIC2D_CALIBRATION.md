# Semantic2D 大厅序列的相机与 2D LiDAR 投影验证

后续已完成[独立选帧的接地点对照实验](SEMANTIC2D_CONTROLS.md)。下文的最近边缘距离与接地点欧氏距离定义不同，请分开报告。

2026-12-16 · 开发序列 `2024-04-04-12-16-41.bag` · 图像 640 × 360

**结论**　时间配对和输出文件已复核。竖线拟合得到的候选投影改善了图像边缘贴合度。由于缺少独立的激光点与像素对应标注，仍保留 `verified_for_fusion=false`。本次没有改写原始数据、跟踪器配置或已冻结的模型。

## 在 PyCharm Terminal 复现

使用 PowerShell 运行。已有结果只要执行第一、三、四行。第二行会重新分析并更新同名输出。

```powershell
# 在仓库根目录（含 .venv 的目录）运行
.\.venv\Scripts\python.exe -B -u .\semantic2d_calibration.py
.\.venv\Scripts\python.exe -B .\semantic2d_calibration.py --verify
Invoke-Item -LiteralPath "D:\HAR_Research\results\semantic2d_calibration_v1\projection_comparison.png"
```

输入位于 `D:\HAR_Research\processed\jrdb_alternative_pilot_v1\semantic2d`。初次运行会调用独立的 `D:\HAR_Research\tools\ros\Scripts\python.exe` 读取 ROS 包，在 `processed\semantic2d_calibration_v1` 下缓存传感器信息、里程计和每 10 帧抽取的原始 JPEG。可以用 `--root` 指定数据根目录，用 `--ros-python` 指定装有 rosbags 的解释器。合成单元测试只需要项目环境。

```powershell
.\.venv\Scripts\python.exe -B -m unittest test_semantic2d_calibration -v
```

## 时间与几何检查

- 13,522 张图像均能按时间戳找到 CameraInfo。共有 38,406 次扫描，每次 1,081 束。按 [ROS LaserScan 消息定义](https://raw.githubusercontent.com/ros/common_msgs/noetic-devel/sensor_msgs/msg/LaserScan.msg)，以首束时间加 1,080 倍束间隔估算末束时间，扫描跨度为 18.750004 ms。
- 在扫描到达时间不晚于图像到达时间、末束名义时间不晚于图像时间、首束距图像不超过 50 ms 的记录中选最新一次。对比原始配对，10,263 行的扫描索引发生变化，含首帧。13,521 帧可配对，图像与末束的时间差中位数 12.94 ms，P95 为 23.88 ms。第 0 帧的 `scan_index=-1`，读取时必须跳过，避免误取最后一条扫描。
- 6,304 次扫描的包记录时间早于推算的末束时间。上述规则只能验证记录中的先后关系，硬件时钟同步和实际曝光时刻仍有不确定性。里程计只用于离线筛选低运动片段，未经运动补偿。
- 通过共同父坐标系 `base_link`，计算 `inv(T_base_camera) @ T_base_laser`，把 `rear_laser` 点投影到 `zed2_left_camera_optical_frame`。保守排除 1,323,436 个等于量程上限 60 m 的返回值。每 10 帧抽样共得到 1,352 个有效图像与扫描对。

## 如何读对比图

三列使用相同的图像和扫描。绿色表示小于 2.5 m，黄色为 2.5 至不足 5 m，粉色为 5 至 12 m，白圈标出有邻点支持的距离突变前景端点。点的颜色只编码距离。这里的 A/B/C 只代表投影方式，与 MOT 骨架恢复分组无关。

| 列 | 模型 | 画面内点数中位数 |
|---|---|---:|
| A | 原始 TF 和 [CameraInfo](https://raw.githubusercontent.com/ros/common_msgs/noetic-devel/sensor_msgs/msg/CameraInfo.msg) 声明的五参数畸变 | 154 |
| B | 原始 TF 和无畸变针孔模型 | 324 |
| C | 保持相机中心不变，用前半段竖线估计姿态和径向映射 | 333 |

A 的 2,304 条测试射线中有 688 条出现非正的局部雅可比行列式，提示直接应用记录的畸变模型存在折叠风险。点数多少本身不能判断投影准确度。假设底盘水平且场景长竖线接近重力方向，原始 TF 对应的光轴仰角为 −2.86°，前半段 4,307 条线段拟合得到 +12.95°。后半段另拟合 5,025 条线段得到 +13.14°，只用于复核。C 使用前半段参数，逆径向系数不能直接填入 OpenCV 的畸变数组。

## 后半段边缘贴合度

从第 6,761 帧起，在里程计时间差不超过 30 ms、平台平移速度小于 0.05 m/s 且偏航角速度绝对值小于 0.05 rad/s 的抽样帧中，选取 0.5 至 12 m 内距离跳变大于 0.5 m 的前景点。B 和 C 均距画面边界至少 26 像素，得到 168 帧的 1,300 个共同端点。对每个端点计算到最近近竖直图像边缘的像素距离，按点汇总。

| 投影 | 距离中位数（像素） | 距离 ≤ 5 像素的比例 |
|---|---:|---:|
| B 原始针孔对照 | 5.79 | 46.46% |
| C 候选修正 | 2.00 | 82.69% |
| C 向左偏移 24 像素 | 4.20 | 55.31% |
| C 向右偏移 24 像素 | 5.00 | 52.23% |

最近边缘可能来自其他物体，竖直边缘对上下偏移也不敏感。这个指标无法给出真实重投影误差、行人配对准确率或跨场景泛化性能。后续应在未参与拟合的片段中独立标注能在两种传感器中辨认的对应点，覆盖不同距离、左右视野及水平和垂直结构。分别计算水平和垂直偏差、像素误差中位数及 P95，再考虑移动时的逐束补偿和多人关联。

## 输出目录

`D:\HAR_Research\results\semantic2d_calibration_v1`

| 文件 | 用途 |
|---|---|
| `projection_comparison.png`、`overlays\` | 三帧总览和八张单帧对比图 |
| `pairs_scan_end.csv` | 逐帧记录原扫描、新扫描及时间差 |
| `sample_audit.csv` | 每个有效抽样帧的投影点数和边缘命中数 |
| `summary.json` | 原始内外参、候选参数和分时段统计 |
| `receipt.json` | 输出文件哈希。运行 `--verify` 时还会检查源文件哈希并用整数纳秒独立重算配对 |
