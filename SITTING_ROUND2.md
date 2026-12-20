# Semantic2D 第二批真实坐姿数据

本次仅扩充数据。沿用现有 RTMO-s 和短轨迹筛查，未修改 L14 或其他关联规则，未训练或改变训练、验证、测试划分。

## 结果

在香港大学百周年校园大厅录像 2025-11-11-21-27-17 的末段，选取面向相机、坐在沙发右侧的人物。对原图做分段抽查，逐帧核验骨架和轨迹。目标膝踝可见，无桌椅、其他人物挡腿或画面边缘截断。手、衣物与身体的自然重叠仍可能存在。未进行逐像素遮挡标注。左侧人物的电脑挡住髋部，未收录。侧面交叉腿及座椅遮挡的观测未收录。

- 7 个非重叠窗口，每窗 32 步，25 Hz。共 224 张不同原图，关节最低可见数 15/17，六个下肢关节全部有效，最低 RTMO 分数 0.955。两段短轨迹 290、293 按同一个人物分组，仅用于开发。不得把这些窗口分配到不同划分。
- 视觉标签为 Sitting，类别索引 2。第一窗的原始相机序号为 82320–82357，后六窗在 82478–82707。按时间网格因果采样，具体源帧见 source_seq。原生帧时间距网格点最多 33.26 ms。
- 同期 WLR-716 有 134 次独立扫描，114 次有一致参考，79 次在场景内含有效人体标注点。RPLIDAR 对应 90、38、29 次。第 2 至第 7 窗两路均有场景人体标注，第一窗均无。这个计数未确认人体回波归属，无法用于声明人物级融合准确率。
- 香港大学设备不同于 Temple，未使用 Temple 标定参数。仅保存扫描结束时间与接收时间均符合要求的原始扫描。按各自的扫描周期计算，未应用 Temple 的 50 ms 上限。扫描间隙造成同一条扫描可能重复使用。不得将雷达语义标注或参考序号输入模型。

## 数据来源与筛查范围

数据取自 [TempleRAIL Semantic2D](https://huggingface.co/datasets/TempleRAIL/semantic2d)。下载固定版本的 Temple 工程楼走廊，以及香港大学大厅红色长椅和末段沙发两个区间。后者是 HTTP 字节范围内的完整 ROS 数据块，没有下载整个大厅录像。解包检查两份不同 DEFLATE 初始字典对保留字节的一致性、ROS 块和消息边界、图像解码及时间顺序。缺少全录像 CRC，分块哈希保存在 source.json。

| 区间 | 已解包 RGB 帧 | 运行 RTMO 的帧 | 自动清晰候选人次 | 选用窗口 |
|---|---:|---:|---:|---:|
| Temple 走廊 | 14850 | 7778 | 2 | 0 |
| 香港大学长椅 | 2423 | 2423 | 389 | 0 |
| 香港大学沙发 | 2305 | 2305 | 1785 | 7 |

走廊先每三帧检查一次，对可能坐姿的前后各 24 帧补提。大厅两段全帧推理。自动计数是逐帧人物观测，含误检、局部遮挡和同一人物重复观测。未将自动清单直接并入训练集。

## 本地文件

目录为 `D:\HAR_Research\results\semantic2d_sitting_round2_v1`。

- `review.html` 可逐帧或播放查看全部 224 个样本，支持开关骨架。
- `sitting_visual.npz` 提供 X[7,32,17,4]，motion[7,32,5]，native_xy、confidence、grid_ns、rgb_ns、source_seq、window_id、track_id、group、action、y。X 为相对骨架框的关节坐标、置信度及掩码。运动来自骨架外接框并使用项目的 640×360 坐标规范，原始 640×480 图像等比例缩放为 480×360，横向偏移 80。未运行 RF-DETR 和 ByteTrack，不能视为检测框基线。
- `lidar_context_only.npz` 以 window_id 对齐，分别保存 wj716 和 rplidar 的 811、1972 束原始量测、有效掩码、时间和参考标签。为核对官方 .npy，仅在比较副本将非有限值统一成 0，有效距离仍需逐束字节相同。完全一致的重复标签保留一份，冲突标签和无效光束记为未知。原始扫描未改写。
- `screen.csv`、`candidates.csv`、`windows.csv` 分别记录总体覆盖、筛查人次和选用清单。`summary.json` 含结果哈希。原始材料在 `D:\HAR_Research\processed\semantic2d_sitting_round2`。复核页含真实图像，保留在本地。

## PyCharm 复现

在 experiments 目录运行。已下载及已提取的缓存可以继续使用。

```powershell
.\.venv\Scripts\python.exe -B fetch_sitting_round2.py
.\.venv\Scripts\python.exe -B fetch_sitting_round2.py --tail
D:\HAR_Research\tools\ros\Scripts\python.exe -B -c "from unpack_sitting_batch import export,BASE; export(BASE/'processed/semantic2d_sitting_round2/2024-04-11-15-24-29')"
.\.venv\Scripts\python.exe -B extract_hku_sitting.py
.\.venv\Scripts\python.exe -B extract_hku_sitting.py --tail
.\.venv\Scripts\python.exe -B fetch_hku_sitting_labels.py
.\.venv\Scripts\python.exe -B index_hku_references.py
.\.venv\Scripts\python.exe -B pose_sitting_round2.py
.\.venv\Scripts\python.exe -B pose_sitting_round2.py --tail
.\.venv\Scripts\python.exe -B build_sitting_round2.py
```
