# Simulation-Based Identity-Consistent Human Activity Recognition

[AA0–AA5 gait continuity](SEMANTIC_AA.md) compares a relaxed sampling gap, segmented gait estimation, and three ways to retain prior gait evidence. The paired evaluation separates known recovery errors from complete rises and genuine walking onsets.

[Z0–Z5 joint memory](SEMANTIC_Z.md) tracks the raw classifier and later decisions through pose recovery. Resetting J3 history did not consistently reduce relapses. A paired diagnostic isolated lost gait evidence at the 240 ms gap limit. The baseline remains unchanged.

[Y0–Y5 pose recovery](SEMANTIC_Y.md) measures the cost of protecting Standing for two steps after pose recovery. Y1 reduced relapses on two external development sets but delayed genuine departures. W4 remains the baseline.

[Cross-person and cross-scene replay](CROSS_RISE.md) checks W4, X3, X5 and torso-constrained X5+ on SAFER, XRF55 and MSR Daily Activity 3D. It separates the design case from new rises and pairs every seed with the same input and follow-up.

[X0–X5 post-confirmation stability](SEMANTIC_X.md) compares fixed and motion-adaptive standing holds. X3 and X5 prevented six false Walking steps after confirmation on the diagnostic rise. Four continuous recordings exposed a small walking recall loss.

[W0–W5 box motion reliability](SEMANTIC_W.md) compares jump suppression, torso evidence, history decay and standing confirmation. W4 reduced early Walking errors on event 15 without delaying direct departures. Post-confirmation reversals remain.

[Event 15 diagnostic](EVENT15_DIAGNOSIS.md) traces the remaining V5 Walking errors through the tracker, RTMO, K3 and downstream votes. The local frame viewer is generated from the original validation data.

[V0–V5 rise completion](SEMANTIC_V.md) tests whether a rise is confirmed within 300 ms without an earlier Standing prediction. V5 reached 25/30 on both clean and interrupted replays. The gain over U2 on clean data comes from two of six events.

[U0–U5 sit-to-stand response](SEMANTIC_U.md) compares five causal release policies against T4, with event-level 300 ms checks, premature predictions, stable controls and short pose outages.

[T0–T5 hierarchical recognition and gait reliability](SEMANTIC_T.md) separates Sitting protection, a learned posture split, and adaptive gait and radar weights. T4 has the best development Macro-F1. T2 preserves the baseline rise confirmation time.

[S0–S5 gait and motion reliability](SEMANTIC_S.md) compares causal joint smoothing, background compensation, bilateral gait evidence and world-frame LiDAR displacement. A separate exploratory check limits gait corrections to Walking and Standing.

[R0–R5 predictive visual reliability](SEMANTIC_R.md) replays six policies on 151 Semantic2D development windows. The existing M10 baseline retains higher Sitting recall with the same Walking–Standing confusion rate. Separate controls measure post-extraction latency and SAFER transition timing.

[Semantic2D gait and dropout warning](SEMANTIC_Q.md) compares raw and compensated tracks, paired leg candidates and LiDAR motion history images. It also measures how early pose quality predicts missing joints on a different floor.

[RTMO visual sensitivity](SEMANTIC_VISUAL_DEPENDENCY.md) compares eight image inputs on 121 reviewed floor windows with fixed tracking and LiDAR evidence. The original images tied for the highest M10 Macro-F1 at 80.89%. None of the transformations corrected the 22 standing-to-walking errors.

[Standing error diagnosis](SEMANTIC_STANDING_DIAGNOSIS.md) compares body sway, keypoint smoothing, box smoothing and camera motion compensation in six standing windows. The full floor replay also measures the cost in walking recall.

[Walking error diagnosis](SEMANTIC_WALK_DIAGNOSIS.md) reviews all ten affected windows with original frames, track continuity, lower-body movement, platform odometry and projected laser returns. Labels remain unchanged.

[Walking protection and adaptive boundaries](SEMANTIC_WALK.md) compares M11–M14 against M9 and M10. Sustained image motion rescued some walking windows but introduced more standing errors. The gate controls quantify which errors a bounded LiDAR weight can correct.

[Three-class Semantic2D comparison](SEMANTIC_THREE_WAY.md) tests posture geometry and LiDAR in M7–M10 against M1, M3 and M4. The joint model improved floor-level Macro-F1 but confused more walking windows with standing in the lobby.

[Semantic2D P4 and LiDAR fusion](SEMANTIC_P4_FUSION.md) compares six decision-level variants. Equal-weight L8 improved Standing recall most, with more Walking false positives. Weighted L8 preserved the reverse error rate.

[P1–P4 identity continuity and coverage](P_CONTINUITY.md) compares target selection and short-gap recovery on four complete recordings. P4 restored 1,324 labelled frames. Standing recall on the added frames was 60.58%.

[Continuous SAFER validation](CONTINUOUS_SAFER.md) compares M4, N4 and N5 across four complete videos. Includes coverage, action changes, sustained errors and shared pipeline throughput.

[N3–N5 rise stability](RISE_STABILITY.md) compares hysteresis, adaptive confirmation and a learned getting-up state against M4, N1 and N2.

[Real rise training and M4 comparison](RISE_COMPARISON.md) adds 40 real transitions. N2 reduced Walking predictions after the Standing label but frequently reverted to Walking after confirmation.

[M0–M4 transition features](M_TRANSITIONS.md) compares four Walking versus Standing corrections on frozen K3 models. M4 shortened confirmation by 52 ms under simulated outages. First-step Walking errors remained at 90%.

[K0, K1 and K3 transition timing](K_TRANSITIONS.md) compares confirmation and recovery on annotated changes. K3 took longer to confirm Standing than K0 and K1. Blocking joint carryover increased its average delay.

[SAFER-Activities and JRDB preparation](REAL_DATA_PREPARATION.md) covers the separate real-data workflow, access requirements and readiness checks. All real-data files stay outside the repository.

RF-DETR Nano + ByteTrack + RTMO + lightweight GCN-TCN, with reliability-aware video and virtual 2D LiDAR association in Webots. This repository contains the experiment code, reproducible world/scenario definitions and research documentation; generated datasets, model checkpoints, large videos and runtime environments are retained locally.

## Seated activity and LiDAR coverage (2026-12-20 and 2026-12-21)

- [K0, K1 and K3 over five paired seeds](K_STABILITY.md) shows K3's advantage under simultaneous skeleton and box loss. K0 leads three-class validation on clean and contiguous skeleton-only inputs.
- [K0–K3 memory and feature experiment](FUSION_K.md) compares the 2026-seed models against their own F backbones. K3 improved mean contiguous-outage Macro-F1 over F3, while the original J3 retained the highest score among K models for skeleton-only outages.
- [Five training seeds for F0, F2 and F3](F_STABILITY.md) showed consistent F3 gains over F0 on tracked seated windows under contiguous joint loss. Combined three-class validation favored F0 for skeleton loss and F3 for simultaneous skeleton and box loss.
- [F0–F3 feature ablation](F_DEBIAS.md) compares box size removal and horizontal reflection. On 112 XRF55 seated windows F2 recognized 107 with skeleton boxes and F3 recognized 111 with tracked boxes. F0 retained the highest clean three-class validation Macro-F1.
- [F training and input diagnostics](XRF55_F_DIAGNOSIS.md) reproduced all 25 mask schedules. Changing only the box-height feature by −10% raised F's seated count from 57 to 111 of 112, but raised false Sitting predictions on 2,062 validation Standing windows from 5 to 280.
- The [four-model follow-up](XRF55_SITTING_GENERALIZATION.md) found the largest recall drop between A and F. Before introducing the learned gate, F already misclassified 55 seated windows as standing. All 55 remained misclassified by J3.
- [Frozen GCN-TCN and J3 on XRF55](XRF55_SITTING_GENERALIZATION.md) compares 112 seated windows across 18 participants. GCN-TCN correctly classified 109 and J3 correctly classified 46. Both models labelled all their errors as standing. These figures measure Sitting recall on a single-class development subset.
- The [reviewed floor recordings](SEMANTIC2D_JOINT.md) yielded 121 usable windows. Of 25 seated windows, only two passed both LiDAR coverage thresholds. The [raw scan audit](SITTING_OBSERVABILITY.md), [L12 candidate comparison](SEMANTIC2D_FLOOR_L12.md) and [L13 beam comparison](SEMANTIC2D_FLOOR_L13.md) explain why counting accepted scans can overstate human returns.
- The [five-scene screen](SEMANTIC2D_SITTING_BATCH1.md) led to a [review of 86 observations](SERC86_AUDIT.md) and a [timing and projection comparison](SERC_L14_REPORT.md). The [Hong Kong development subset](SITTING_ROUND2.md) contains seven non-overlapping visual windows from one participant group. The accompanying scans lack verified person-level assignments.
- The additional Semantic2D scripts are `fetch_sitting_round3.py`, `unpack_sitting_round3.py` and `screen_round3.py`. For [XRF55](https://aiotgroup.github.io/XRF55/), run `fetch_xrf_sitting.py 14 --rise`, `pose_xrf_sitting.py` and `check_xrf_sitting.py` in order. The [third sitting subset](SITTING_ROUND3.md) retains 112 seated prefixes from 18 participants. These RGB clips have no paired 2D LiDAR. Both new Semantic2D recordings yielded zero accepted windows under the visibility checks.

## Real-data development (2026-12-18 and 2026-12-19)

- [SAFER and UP-Fall windows](FUSION_V2.md) combine 40,003 training and 5,157 validation windows for [skeleton and motion training](FUSION_TRAINING.md). The [five-seed comparison](FUSION_J_SEEDS.md) found similar average scores for J2 and J3 during simulated outages. The [transition analysis](FUSION_TRANSITIONS.md) checks whether keeping past poses delays a change of action.
- [Engineering floor recordings](SEMANTIC2D_FLOORS.md) extend the [pose recovery comparison](SEMANTIC2D_FLOOR_CROP.md) and [LiDAR association studies](SEMANTIC2D_FLOOR_LIDAR.md) to two more scenes. The [L11 evaluation](SEMANTIC2D_FLOOR_L11.md) explains the remaining furniture errors. Floor-contact checks require local annotation CSVs.
- [Paired L8 and L11-D windows](SEMANTIC2D_JOINT.md) cover 892 candidate windows across three scenes. Only 10 validation windows meet both LiDAR coverage thresholds and none of those show sitting. Three-class fusion performance remains open. The offline annotation template requires locally generated clips.

## Second-round data preparation (2026-12-17)

[DarkAct and UP-Fall preparation](ROUND2_DATA.md) explains how to check the local training manifests and follow extraction progress. DarkAct passed video checks for 1,358 RGB training clips. The 30,055 candidate windows still need action-boundary and skeleton quality checks. Generated reports and plots linked under `results/` are local artifacts and are excluded from Git.

## MOT detector comparison with Open-ScientistTwo

[RF-DETR Nano, YOLO11n and YOLO26n](MOT_DETECTOR_COMPARISON.md) covers frame-level person detection, fixed ByteTrack replay and paired RTX 4050 latency on three development sequences.

## SAFER validation replay with Open-ScientistTwo

[Run the offline A/B/C/D verification](OST_SAFER.md) with the PyCharm project interpreter. The adapter snapshots the original model definitions, checks the four local checkpoints and compares fresh predictions with the archived validation metrics. It uses the third-party Open-ScientistTwo evaluator and claim verifier without invoking research agents.

The [input comparison](SAFER_MODALITIES.md) covers retrained single-input classifiers and frozen branch removal. [Continuous outages](SAFER_OCCLUSION.md) tests missing feature intervals. The [temporal comparison](SAFER_TEMPORAL.md) evaluates GCN-TCN and GCN-LSTM on the same validation windows.

## Real-data development experiments (2026-12-16)

- [SAFER training and joint dropout](SAFER_TRAINING.md) covers quality checks, two classifiers and paired validation at six missingness levels. The augmented GCN-TCN achieved 93.93% validation Macro-F1 at natural missingness and 92.91% after removing half of the visible joints. Box motion remained available.
- [Pilot preparation](JRDB_ALTERNATIVES.md) describes three MOT sequences and one Semantic2D recording. See [MOT pose recovery](MOT_CROP_ABLATION.md) and [Semantic2D pose recovery](SEMANTIC2D_CROP_ABLATION.md) for same-frame comparisons and local video export.
- [Semantic2D projection checks](SEMANTIC2D_CALIBRATION.md) and [floor contacts](SEMANTIC2D_CONTROLS.md) cover exploratory geometry. The contact check requires separate local annotations. The [RGB tracking baseline](SEMANTIC2D_VISUAL.md) does not use LiDAR for inference.
- [Semantic2D scan association](SEMANTIC2D_ASSOCIATION.md) compares timestamp pairing, vertical projection correction and one-to-one cluster assignments. Coverage measures accepted proposals. Person-to-scan ground truth is unavailable.
- [Semantic2D L1–L5 ablations](SEMANTIC2D_LIDAR_L1_L5.md) compare distance history, pose filtering and adaptive gates. The local blind review page exports human annotations separately from assistant visual references.
- [Semantic2D 32-step windows and action review](SEMANTIC2D_WINDOWS.md) covers sampling, continuity flags, per-gate LiDAR masks and the offline action annotation page.
- [Semantic2D sitting ablation](SEMANTIC2D_SITTING.md) compares context crops and lower-leg scan proposals with the original L5 decisions on the corrected action labels.

These studies use separate datasets and local group names. The [protocol](RESEARCH_PROTOCOL.md) distinguishes them from the frozen Webots comparison.

## SAFER development data (2026-12-15)

The first verified batch contains 34 training videos and 14 validation videos, with subjects separated across the two groups. The [preparation guide](REAL_DATA_PREPARATION.md) explains how to download this subset with authorized access and check the resulting windows. Only the code and documentation are published here.

RTMO runs on CPU by default. Use `--pose-device cuda` for both extraction and readiness checks to select the separate GPU output directory. New GPU runs pass frames directly to RTMO in memory. Run `.\view_safer_pose.cmd --pose-device cuda` in a second Windows terminal to see progress. The progress record cannot restore an interrupted run.

The first CUDA batch yielded 5,863 training windows and 1,070 validation windows. Run `.\.venv\Scripts\python.exe browse_safer.py` to inspect the normalized poses, action labels and missing joints in each 32-frame window. The browser reads completed CUDA outputs by default and accepts `--pose-device cpu` for CPU outputs.

The [H.264 benchmark](REAL_DATA_PREPARATION.md#复测-h264-解码与-720p-输入准备速度) compares OpenCV, PyAV software decoding and NVIDIA NVDEC on two training clips. It measures video input preparation only. The default extractor still uses OpenCV.

## Webots status (2026-12-07)

- Implemented detection, tracking, pose extraction/association, Webots synchronized RGB/2D LiDAR capture, structural QA, labeled windows and GCN-TCN training.
- A/B/C/D association variants implemented; frozen first held-out comparison completed. All four have HOTA 85.24%, IDF1 87.63%, IDSW 2 and matched-prediction macro-F1 24.84%. This is a null result, not evidence of fusion improvement.
- Development-set diagnosis completed: 1,800 frames, 299 low-confidence boxes, 42 with remaining tracks, 15 eligible LiDAR associations, and 4 matched detections with a nonzero LiDAR cost. None of the 11 active second-pass frames had multiple remaining tracks.
- Challenge extension captured and structurally validated: 12 independent families, 36 paired resolution-specific captures, 1,200 distinct RGB frames, 5,200 distinct actor-frame labels, and 2,592,000 scan beam slots (360/720/1080 native beams). Development-only nearby-cluster coverage improves from 48.38% to 68.58% and 73.64%; this is a geometry proxy, not tracking accuracy.
- Second-round development replay completed (nine independent families, eight configurations): A triggers second-pass association in 502/900 frames, including 248 with multiple remaining tracks; D3 has 419 eligible LiDAR detections, 66 selected low matches with nonzero LiDAR cost and 4 changed-assignment frames. D3 IDF1 63.48% and IDSW 67 vs B 63.48% and 65. Fusion activation is verified; an identity advantage beyond B has not been established.
- D-v2 spatial association adds causal track history, anisotropic ground uncertainty, and exclusive track-to-cluster matching. Train-selected history/LiDAR weights 0.60/0.30; validation IDF1 69.37%, IDSW 25 vs old D3 69.21% and 27. The H history-only control matches all D-v2 validation metrics, so additional LiDAR benefit is not established.
- Expanded GCN-TCN training completed: 133 training / 44 validation windows, best epoch 18. On identical filtered validation windows, old/new macro-F1 is 64.74%/92.93%. Challenge rolling A coverage-aware F1 is 4.13%/13.14%, with unchanged ~20% action coverage and zero difficult standing/sitting recall. New and old checkpoints remain separate.
- Occlusion recovery development completed: ROI RTMO increases adequate validation poses from 530 to 754 of 1,130. Conservative causal short-gap windows increase validation action coverage 19.84% to 35.06%, coverage-aware F1 13.06% to 17.13%; exploratory gap16 reaches 42.62% coverage and 21.85% F1 but increases wrong-person rate. No conservative identity merges were accepted; tracking metrics are unchanged.
- Seven partial-sitting sequences passed visibility QA (four train, three validation). The recovered-pose dataset has 247 training and 87 validation windows. On the new rolling validation scenes D-v2 plus the mask-aware GCN–TCN reaches 89.35% coverage, 84.01% coverage-aware macro-F1 and 67.70% Sitting recall. Correct identity and action together reach 33.33% of eligible person-frames under the frozen owner rule. The matched-data original architecture scores 84.77% macro-F1 and 76.29% Sitting recall. H with the same mask-aware model scores 84.12% macro-F1. The previous heavily occluded validation domain still has zero Sitting recall. The independent challenge test is reserved.
- PyCharm entry point: `run_masked_recovery.py`. Local outputs: `results/masked_recovery/`. See `WEBOTS_DATASET.md` for inputs and stage-specific commands.
- D-v3 dual-stage ablation completed on 16 development scenes (six validation). D-v3 validation IDF1 72.54% vs D-v2 70.35%, with 33 ID switches in both. Joint identity/action correctness 47.05% vs 35.34%; coverage-aware action macro-F1 71.40% vs 73.33%. First-pass history without first-pass LiDAR yields 29 switches and 40.62% joint correctness. D-v3 changes two same-state first-pass associations relative to history alone. Results remain development-only; inspect the adverse switches before freezing a final method.
- Fresh reference GCN-TCN training via `retrain_final_gcn.py` reproduced the selected epoch-37 checkpoint byte-for-byte and the 98.85% filtered validation accuracy / 98.89% macro-F1.
- Final independent evaluation completed after freezing the protocol (commit `4aa2a5a`). Six scenes (684 frames, 1,756 eligible action person-frames), six groups. D-v3 and D-v3-history have identical trajectories, HOTA 61.30%, IDF1 69.97%, 29 switches, coverage-aware macro-F1 70.50%, and joint identity/action correctness 43.22%. A achieves 45.79% joint correctness and 65.62% IDF1. First-stage LiDAR adds no independent test benefit; the primary endpoint does not improve over A. Partial Sitting recall is 74.91% versus A's 67.01%; severe-occlusion recall remains zero. Final outputs: `results/final_heldout/`.
- End-to-end benchmark completed on RTX 4050 Laptop GPU and Ryzen 7 7435H. A/D-v3 measured 2.70/2.61 FPS, 370.96/383.20 ms mean and 650.04/689.49 ms P95 latency, with 149.78 MiB peak PyTorch allocation for both. D-v3 peak whole-device memory was 1942.66 MiB including background allocation. All 12 scene replays exactly reproduced frozen outputs. CPU RTMO/ROI dominates runtime; the current sequential pipeline is below real-time 25 FPS. Results: `results/hardware_benchmark/`.
- Prediction visualization: `visualize_predictions.py` renders frozen A and D-v3 track IDs, recovered RTMO joints, action labels/abstentions and pose provenance, including synchronized side-by-side videos and frame snapshots for all six test scenes. Run with `.\.venv\Scripts\python.exe visualize_predictions.py` from this directory. No new inference or test score changes; videos are offline playback, not a throughput measurement.

## Documentation

- [Research protocol](RESEARCH_PROTOCOL.md): experimental conditions, hypotheses, metrics and controls.
- [Webots dataset and run instructions](WEBOTS_DATASET.md): capture, preprocessing, training, evaluation, and association diagnosis.
- [Webots 仿真优化计划](WEBOTS_OPTIMIZATION_PLAN.md)：身份归属错误、行为转换、LiDAR 消融和推理性能的后续实验设计。
- [Development log](CHANGELOG.md): dated changes and experiment outcomes, including limitations.
- [Python environment versions](requirements-lock.txt): the original detector environment's installed versions; RTMO and TrackEval use separate local environments as described in the dataset guide.

## 第一阶段：RF-DETR Nano 人物检测基线

目标是在 RTX 4050 Laptop GPU 上验证预训练人物检测器可以运行。此阶段不训练模型，也不评价跟踪或行为识别准确率。

## 输入和输出

- 输入：`data/bus.jpg`，公开演示图片，来源 https://ultralytics.com/images/bus.jpg 。仅用于功能检查，不作为评估数据集。
- 脚本：`baseline_detector.py`，默认置信度阈值 0.3，记录人物框及 GPU 测试信息。
- 输出：`results/smoke_test/bus_detected.jpg` 和 `results/smoke_test/results.json`。
- 测时范围：模型 `predict` 调用（含其内部前后处理），不含图片读取、画框或写文件；不是完整系统帧率。预热 3 次，测试 10 次。

## 运行

在本目录的 PowerShell 执行：

```powershell
.\.venv\Scripts\python.exe baseline_detector.py
```

后续实验需要单独设计并标注模拟或公开多人物视频，完成按场景/序列划分的验证集和测试集；然后先固定检测器，比较原始 ByteTrack 和 LiDAR 门控关联。当前公开单图只能说明流程能否运行。

## 首次运行记录 2026-11-06

- 设备：NVIDIA GeForce RTX 4050 Laptop GPU，驱动 591.91。
- Python 3.10.11；PyTorch 2.7.1+cu128；RF-DETR 1.12.0。完整包版本见 `requirements-lock.txt`。
- 权重：官方 `rf-detr-nano.pth`，SHA-256 `d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d`。
- 样例图片 810 × 1080；阈值 0.3；检出 4 个人物框。
- 预热 3 次、测量 10 次，`predict()` 耗时中位数 76.3 ms；这不是完整系统视频帧率，也不是准确率评估。
- 测量循环内 PyTorch 报告的峰值已分配显存约 148.9 MiB；该数仅统计 PyTorch 记录的已分配显存，不包括全部 CUDA 上下文、缓存和其他 GPU 进程占用，不能当作运行模型所需的总显存。
- 此次使用默认 PyTorch 推理路径，官方库提示尚未启用优化推理；不要将结果与不同设备或后端的官方速度直接比较。
