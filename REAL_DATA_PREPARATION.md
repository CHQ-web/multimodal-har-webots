# SAFER-Activities 与 JRDB 训练前准备

当前 CUDA 批次已生成真人动作窗口。请使用 [SAFER 质量核验和双模型训练](SAFER_TRAINING.md) 的入口，原 Webots 训练入口保持独立。

2026-12-16 更新：JRDB 原始开发数据暂不可用。当前采用 [SAFER、MOT 与 Semantic2D 组合开发集](JRDB_ALTERNATIVES.md)。以下 JRDB 步骤保留作日后接入参考。

## 两套数据各自承担的任务

用 SAFER 的室内非轮椅视频训练动作分类器。用 JRDB 同一场景的相机与 2D LiDAR 做多人跟踪和融合验证。两套数据没有共享的时钟、人物或标定，不能跨库拼接传感器。备选的 Webots 受控实验继续使用原有目录。原有冻结模型、测试场景和评估脚本保持不变。

| 计划书场景 | 优先数据 | 使用边界 |
|---|---|---|
| 行走、站立、坐姿 | SAFER normal | 第一轮仅保留 walk / stand / sit 等稳定段，坐下和起身过程另计 |
| 多人交叉 | JRDB + JRDB-Act | 筛选有连续身份、动作和同步观测的室内静止片段，人工核对交叉事件 |
| 部分遮挡 | JRDB、SAFER 家庭留出集 | JRDB 用人物遮挡属性，家庭视频还需补标遮挡程度 |
| 缺失回波 | Webots 或 JRDB 派生实验 | 区分原始无效点、时间失配、人工丢束和丢帧，保留未经改动的对照 |

## 当前清单

2026-12-13 读取 [SAFER 官方目录](https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities) 的固定版本 `5361b20152e822509aadc74d6151240c690197ba`。目录含 467 条室内视频与 60 份 CSV，30 条家庭视频与 5 份 CSV。视频总量分别约 81.56 和 7.98 GiB。这一步核对的是文件名与公开元数据。具体动作和窗口数要以授权后读取的标注及视频为准。部分视频存在未标注黑帧，保留原始时间轴，禁止压缩掉中间空段。

[JRDB 官网](https://jrdb.erc.monash.edu/) 单独公开的测试标签包保存在 `datasets/JRDB/heldout/test_labels.zip`，未解压至开发目录。归档大小 498600976 字节，本地 SHA-256 为 `a6247ef79a5d37033accf0c96128943fb4116ebad9fc10663a8464440646b10d`，ZIP CRC 检查通过。它不提供开发用视频或雷达输入。

### SAFER 首批开发视频与下载进度

2026-12-14 已核对两份官方人物划分列表和 48 份开发标注。10 GiB 预算选出 48 段视频，共 9,206,501,409 字节（8.57 GiB）。下表按标注中的稳定动作段计数。同一段可以产生多个 32 帧窗口，也可能因缺框或骨架质量不足而被舍弃。

| 集合 | 视频 | 行走段 | 站立段 | 坐姿段 |
|---|---:|---:|---:|---:|
| 训练 | 34 | 383 | 201 | 167 |
| 验证 | 14 | 157 | 96 | 45 |
| 合计 | 48 | 540 | 297 | 212 |

下载时在数据根目录的 `manifests/safer_transfer.json` 查看当前文件名和已校验数量。进度按 `verified_bytes / total_bytes` 计算，未完成的文件不计入。下载按文件名排序，与 `safer_pilot.json` 的选取顺序不同，核对大小时请按文件名匹配。进程意外停止后可重新运行下面的 `videos` 命令，已存在的文件会重新校验。完成后在 `manifests/data_status.json` 核对 `pilot_verified` 和 `pilot_videos` 是否均为 48。

Windows 上双击 `view_safer_pose.cmd` 可查看 CPU 版骨架提取进度。在 PyCharm 的 PowerShell 终端运行 `.\view_safer_pose.cmd --pose-device cuda --once` 可查看 GPU 版一次。新启动的 GPU 任务每隔约 5 秒在临时目录更新 `progress.json`，记录已处理的标注帧数、平均速度和耗时。一分钟后开始估算剩余时间，实际总耗时还受视频间隔和恢复次数影响。进度文件不能用于断点恢复。旧版和 CPU 版仍通过打开的视频文件和临时帧估计进度。关闭查看器不会影响提取任务。

## PyCharm 终端操作

从本项目根目录运行 PowerShell。数据根目录默认为 `D:\HAR_Research`，可用环境变量 `HAR_DATA_ROOT` 覆盖。脚本仅在当前进程中配置 Hugging Face 下载缓存，登录信息使用本机客户端管理。脚本不自动接受许可。原始文件、标注、下载凭据和派生数据都保留在本机。

无需账号即可检查目录及接口。没有真实可训练数据时最后一条命令返回退出码 2。

```powershell
.\.venv\Scripts\python.exe real_data.py audit
.\.venv\Scripts\python.exe -m unittest test_real_data -v
.\.venv\Scripts\python.exe prepare_safer_windows.py --smoke
.\.venv\Scripts\python.exe check_real_training.py
```

`--smoke` 仅使用本地未标注的 data/test.mp4 做前向检查，结果写入 results/visual_smoke.json，不写训练样本和权重。现有 Webots 训练入口依然读取旧实验目录，请勿用它启动真人训练。

### 获得 SAFER 访问权后

登录本人获批账号，使用最小只读权限。第一步取得官方按人物划分的两个列表，并仅下载开发人物所需的 CSV。检查 manifests/safer_pilot.json，确认人物、类别、大小再取视频。

```powershell
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe real_data.py annotations
.\.venv\Scripts\python.exe real_data.py videos --budget-gib 10
.\.venv\Scripts\python.exe prepare_safer_windows.py --budget-gib 10
.\.venv\Scripts\python.exe check_real_training.py
```

- 10 GiB 是首批原视频预算，未计派生文件。每个录制优先取一个机位。调整预算后，提取阶段传入同一预算。再次运行 audit 也用同一预算以复现相同清单。
- 按官方训练人物集合内固定哈希顺序选约 20% 人物作验证。同一人物的所有录制和机位只进入一个集合。官方 test 和家庭 OOD 不参与训练、选模、调参。若文件命名、时间格式、列名或官方划分无法核对，先检查导入规则。
- 检查首批视频中 CSV 时间边界、人物是否唯一、遮挡和动作类别。时间窗内出现竞争轨迹、跨标签或缺失严重时舍弃。单一轨迹仍可能跟错对象，正式训练前需抽查。
- 按解码时间戳取过去最近一帧映射到 25 Hz。32 帧窗口，训练步长 8，验证步长 16。最长连续缺框 3 帧，总缺框不超过 6 帧，至少 16 帧包含 6 个有效关节。特征为 X[N,32,17,4] 和 motion[N,32,5]。标签顺序 0 行走、1 站立、2 坐姿。
- 输出在 processed/safer/清单哈希前缀/。训练前检查核对两个集合的来源、人物、三类数量、掩码和文件哈希，并做一次不更新参数的前向检查。它不衡量精度。

### 浏览提取完成的骨架

在 PyCharm 中运行 `browse_safer.py`，或在项目终端执行 `.\.venv\Scripts\python.exe browse_safer.py`。默认读取 CUDA 版输出。要查看已完成的 CPU 批次，添加 `--pose-device cpu`。浏览器只读取本地开发集，会先核对清单和两个 NPZ 文件的哈希。

选择训练集或验证集，再按动作筛选。样本索引从 0 开始，对应所选 NPZ 中的原始行号。跳转会清除动作筛选。拖动滑块逐帧查看 17 个关节的有效情况。坐标以人物框中心为原点，用框高归一化。动作名来自数据标注。窗口内的相对姿态无法单独还原人物在原视频里的绝对位置。

### 在 RTX 4050 上启用 RTMO GPU 推理

默认仍为 CPU 姿态估计。仅在新的 SAFER 进程中指定 `--pose-device cuda`。运行中的进程无法切换设备。当前实现到整批结束才写出窗口，中途停止会丢失尚未保存的样本。不要为切换设备中断当前批次。

本机已完成下列安装。在新的 Windows 环境中，仅需在项目根目录向空的独立目录安装一次。主环境需有与本项目兼容的 CUDA 版 PyTorch、rtmlib 和 ONNX Runtime 的通用依赖。独立目录仅在 GPU 模式导入 onnxruntime 时使用，不卸载 CPU 版。

```powershell
.\.venv\Scripts\python.exe -m pip install --target .venv-rtmo-cuda --no-deps --only-binary=:all: onnxruntime-gpu==1.23.2
```

先用本地 test.mp4 检查 40 帧。脚本按 [ONNX Runtime 官方 CUDA 说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#compatibility-with-pytorch) 先加载 PyTorch。确认输出包含 RTMO 的 `CUDAExecutionProvider`。若会话退回仅 CPU，脚本会报错退出。少数图节点仍可由 CPU 处理。

```powershell
.\.venv\Scripts\python.exe prepare_safer_windows.py --smoke --pose-device cuda
```

下一批正式提取时运行第一行。在另一个终端运行第二行查看进度。提取成功后运行第三行检查训练输入。

```powershell
.\.venv\Scripts\python.exe -u prepare_safer_windows.py --budget-gib 10 --pose-device cuda
.\view_safer_pose.cmd --pose-device cuda
.\.venv\Scripts\python.exe check_real_training.py --pose-device cuda
```

GPU 版仍使用 RTMO-s 和原有骨架恢复策略，结果写在 `processed/safer_cuda/<清单哈希前缀>/`，CPU 版写在 `processed/safer/<清单哈希前缀>/`。用 `windows.json` 核实设备。切换推理后端可能引起小数值差异，同一对照实验请统一使用同一套窗口。

### 视频解码与图像传递

下次启动 GPU 提取时会自动使用内存传帧。已启动的任务沿用启动时加载的代码。无需改动原视频或重新下载数据。

- 顺序读取视频时间戳，保留 25 Hz 采样和 80 ms 的历史帧时限。对不可能用于标注采样的帧省去 BGR 图像转换。压缩视频仍可能需要解码参考帧。
- GPU 模式最多提前准备一个采样帧，按原顺序运行检测与跟踪。RTMO 直接读取 1280 × 720 BGR 图像，取消中间 PNG 的压缩、写盘、读取和解压。CPU 进程保留原 PNG 接口。
- 本地短片与 SAFER 首段抽查共 77 个采样点，采样时刻、来源时间戳和缩放后像素均一致。用 CPU 版 RTMO 在 bus.jpg 上核对 4 个框，整帧匹配、裁剪恢复和缺失结果均与原流程一致。尚未评估新版完整 GPU 批次的耗时。

### 复测 H.264 解码与 720p 输入准备速度

在主环境运行以下命令。测试使用 PyAV 17.1.0、OpenCV 5.1.0、CUDA 版 PyTorch 和支持 NVDEC 的 NVIDIA 显卡。默认只读取本地 SAFER 开发清单中第 3 和第 21 段训练视频。若本地清单不同，可用 `--clips` 指定训练片段序号。程序禁止软件回退并检查实际帧格式。

```powershell
.\.venv\Scripts\python.exe -B benchmark_safer_nvdec.py
.\.venv\Scripts\python.exe -B benchmark_safer_nvdec.py --cached
```

第一轮分开测量 CPU 多线程解码、NVDEC 显存输出、NVDEC 回传内存，以及转换为 1280 × 720 BGR 的输入准备速度。第二轮复用单线程颜色转换器，并重新测量 OpenCV 作为同轮对照。两轮都跳过初始预热，每段连续测 120 帧，取 3 次耗时的中位数。核对时间戳后，在计时之外对整段 BGR 输出计算 SHA-256。结果分别写入 `results/safer_nvdec.json` 和 `results/safer_nvdec_cached.json`。

以上测试不运行 RF-DETR、ByteTrack 或 RTMO，也没有测量长视频跳过无标注区间、预取与推理重叠时的耗时。不能直接用这些帧率推算全部 48 段的骨架提取时间。

2026-12-15 在 Ryzen 7 7435H 和 RTX 4050 Laptop GPU（驱动 591.91）上的实测结果如下，单位均为 FPS。前三列性能数据来自第一轮，后三列来自第二轮。纯解码的 CPU 输出在系统内存，NVDEC 显存输出仍需后续转换才能交给现有检测器。

| 输入分辨率 | CPU 纯解码 | NVDEC 显存输出 | NVDEC 回传内存 | OpenCV 720p | CPU 复用转换器 720p | NVDEC 复用转换器 720p |
|---|---:|---:|---:|---:|---:|---:|
| 3072 × 2048 | 432.87 | 293.05 | 135.45 | 40.39 | 88.09 | 47.22 |
| 2688 × 1520 | 498.95 | 259.29 | 163.92 | 63.61 | 127.90 | 65.84 |

所有 720p 输出通过了对应片段的哈希核对。第二轮中，NVDEC 相对同轮 OpenCV 的中位吞吐量分别增加 16.9% 和 3.5%，但三次测量范围存在重叠。CPU 多线程解码搭配复用单线程颜色转换器在两段中均最快。此处仅记录两段短片的性能，未更改提取程序的默认后端。

### 获得 JRDB 访问权后

在 [JRDB 官网](https://jrdb.erc.monash.edu/register/) 登录，先选择一条属于开发集且有相应模态的室内静止序列。按 manifests/jrdb_intake.csv 的本地约定整理，实际下载包若有版本差异先核对目录。只导入配套的原始 bag 与时间表。可在不同机位检查 2D 框与动作标注的映射，勿将全景框直接套用在单个机位。

```text
datasets/JRDB/development/
  rosbags/<sequence>.bag
  timestamps/<sequence>/frames_img.json
  images/<camera>/<sequence>/
  calibration/
  labels/labels_2d/
  labels/labels_2d_social/
```

使用独立的 rosbags 0.11.11 环境。安装清单存于 manifests/ros-requirements.txt。以下命令会从已放入开发目录的首个包读取序列名。

```powershell
$bag = Get-ChildItem -LiteralPath 'D:\HAR_Research\datasets\JRDB\development\rosbags' -Filter '*.bag' -File | Sort-Object Name | Select-Object -First 1
if ($bag) { & 'D:\HAR_Research\tools\ros\Scripts\python.exe' prepare_jrdb.py $bag.BaseName --max-age-ms 50 }
```

[原始激光提取参考](https://github.com/RWTHVision/2D_lidar_person_detection/blob/master/dr_spaam/bin/setup_jrdb_dataset.py) 使用 segway/scan_multi。此处以 ROS bag 时间和图像时间表做因果匹配，只取不晚于图像的最近一次扫描。50 ms 是待用开发集核验的初始上限。scan_idx=-1 表示时间无匹配，不得直接以 -1 索引数组。valid 标示束级有效性。时间匹配成功之后仍须核对时钟、内外参、坐标方向、可见范围和标签覆盖率，再做投影与融合。双 SICK 合并扫描不同于 Webots 单平面单传感器设置，需分开报告。

## 授权与研究记录

SAFER 使用 CC BY-NC-SA 4.0，按[数据卡](https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities)和访问条款执行。JRDB 按下载协议使用。计划书第 3.2.3、4.3 节及最终报告应注明二次使用公开真人数据、受试者划分、访问控制、保留方式和校方伦理要求。真人离线验证为补充证据，不能替代实体设备部署验证。
