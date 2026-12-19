# 第二轮真人动作数据

[SAFER 与 UP-Fall 第二轮带标签窗口](FUSION_V2.md) 包含 25 Hz 对齐方法、训练与验证集分布、泄漏复核、双模型输入测试及复现命令。

[UP-Fall 目标人物筛选和骨架质量复核](UPFALL_IDENTITY.md) 包含 Open-ScientistTwo 复算、抽查结果和原始帧序窗口索引的使用限制。

原始数据位于 `D:\HAR_Research\datasets`。两个仓库的训练、验证和测试按各自发布的划分保留。第一轮 SAFER 窗口与检查点不变。

## DarkAct

[仓库](https://huggingface.co/datasets/SheFeelsLonely/DarkAct)的完整压缩包和解压内容保存在 `DarkAct`。脚本 `fetch_darkact_v2.py` 校验归档 SHA-256 和 ZIP CRC，按 RGB 标注筛选 walk、stand、sit。训练入口清单为 `DarkAct\rgb_train.csv`，路径相对于 DarkAct 目录。共 1,358 段，按 25 FPS、32 帧窗口和步长 8 估计 30,042 个候选窗口。尚未筛选稳定动作、有效轨迹及骨架覆盖。586 条测试记录单独保留。

### 在 PyCharm 中检查和提取 DarkAct

在 experiments 目录运行。已启动提取时只需查看状态，后台运行时可跟踪日志。

```powershell
.\.venv\Scripts\python.exe -B .\extract_darkact.py --status
Get-Content D:\HAR_Research\processed\darkact_visual_v1\worker.log -Tail 5 -Wait
```

从头运行时依次检查和提取。已完成检查时可直接执行第二行续跑。互斥锁会阻止重复写入。只有完整视频可以跳过，中断时正在处理的视频会从第一帧重算。

```powershell
.\.venv\Scripts\python.exe -B -u .\darkact_quality.py
.\.venv\Scripts\python.exe -B -u .\extract_darkact.py
```

质量报告保存在 `processed/darkact_visual_v1/quality.csv`。检查训练视频的哈希重复、完整解码、帧数、亮度、分辨率和时间戳。检查标注文件中各划分的名称、类别与重复，不解码测试集。按实际末帧时间戳在 40 ms 网格上取样，合计 278,963 帧，32 帧、步长 8 的候选窗口数为 30,055。之前的 30,042 根据时长向下取整估算，正式提取使用时间戳。极暗帧单独标记，保留原始亮度。仍需核对 sit、stand 的转换动作边界及人物归属。

每个训练视频单独初始化 ByteTrack。RF-DETR Nano 置信度下限 0.10，ByteTrack 高分阈值 0.50、激活阈值 0.60，RTMO-s 全帧 CUDA 推理，关节分数下限 0.30。每段在 `train/<clip>/` 写出 detections.csv、trajectories.csv、poses.jsonl 和 summary.json。跟踪 ID 仅在当前视频内有效，未匹配骨架的轨迹有显式缺失标记。每 10 段更新 coverage.csv，with_6_joints_frames 表示至少一条轨迹有至少 6 个有效关节的帧数。它不能保证整段属于同一个人。候选窗口数也不能直接当成可训练样本数。

## UP-Fall

[仓库](https://huggingface.co/datasets/hanhutdev/UP_fall_dataset)固定版本为 `840cc48eed1503982f64f77ffb023853a06d9058`。图像位于 `UP-Fall` 目录，使用 `manifests\round2_upfall\train_inventory.csv` 中的 relative_dir 定位文件。原始 metadata.csv 中的绝对路径来自发布者电脑。不要按 25 FPS 直接解释原始 JPG 序列，需另核对真实时间尺度。

训练清单的 201 条序列共 214,162 帧，含一条只有单机位的 Standing 记录。清单只描述预期文件。校验进度达到 214,162 帧后，三类训练图像才全部就绪。全库 564,782 帧下载完成时 state 变为 completed。Git LFS 缓存和 JPG 各占一份磁盘空间。

在 experiments 目录的 PowerShell 终端查看进度。

```powershell
Get-Content D:\HAR_Research\manifests\round2_upfall\worker.log -Tail 5 -Wait
```

Ctrl+C 只退出日志查看。关机或任务中断后，可在原项目中运行以下命令续传。脚本验证现有文件并锁定单实例，使用已初始化的本机 Git LFS 仓库。

```powershell
.\.venv\Scripts\python.exe -B -u .\fetch_upfall_v2.py
```

### UP-Fall 骨架提取（2026-12-18）

在 experiments 目录使用项目虚拟环境。下载完成并运行过 `index_upfall_v2.py` 后，先用 `upfall_pose.py` 抽查训练数据。正式提取使用 `extract_upfall.py`。两个入口共用一个写锁。

```powershell
.\.venv\Scripts\python.exe -B -u .\upfall_pose.py
.\.venv\Scripts\python.exe -B -u .\extract_upfall.py
```

运行中只需查看进度。若任务中断，重新运行正式命令即可。脚本验证已完成序列的结果哈希，未完成的序列从第一帧重算。

```powershell
.\.venv\Scripts\python.exe -B .\extract_upfall.py --status
Get-Content D:\HAR_Research\processed\upfall_visual_v1\worker.log -Tail 5 -Wait
```

处理范围为三类动作的训练集 201 条和验证集 50 条，共 267,344 帧。逐张校验 JPG 的 SHA-256 后解码。每条序列重置 ByteTrack，帧号从 0 开始，对应 JPG 编号从 1 开始。该镜像没有逐帧时间戳，保留每个原始帧。按标称 60 秒时长估算每条序列的平均帧率，用于跟踪缓冲和显示时间。禁止把估算时间当作测量值或直接假设 25 FPS。

输出位于 `processed/upfall_visual_v1`。试跑目录 pilot 与 train、val 分离。每条序列包含原始 RTMO 输出 raw_poses.jsonl、检测框 detections.csv、轨迹 trajectories.csv、带局部轨迹 ID 的 poses.jsonl 和 summary.json。coverage.csv 每完成一条序列更新一次。原始与已关联的骨架分开保存，便于区分姿态缺失和关联失败。

试跑覆盖首名训练受试者三个动作的第一次试验、每个机位中间 96 帧。576 帧中有 567 帧的至少一条轨迹匹配到 6 个及以上有效关节。第二机位存在旁人，后续构建窗口前应确认目标人物。不得将片段标签自动分配给所有轨迹。试跑覆盖率不能解释为目标人物识别准确率。
