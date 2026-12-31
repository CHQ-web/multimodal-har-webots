# Research development log

## 2026-12-31 — Gait evidence after interrupted observations

Added [AA0–AA5](SEMANTIC_AA.md) with frozen upstream predictions and paired walking checks. All five interventions corrected the 47 previously selected errors. Relaxing the gap limit to 480 ms reduced eight-step outage relapses on both external cohorts, but delayed 23 of 120 SAFER departure replays. The baseline remains unchanged.

## 2026-12-31 — Temporal reliability at pose recovery

Added [Z0–Z5](SEMANTIC_Z.md), five-seed interventions on frozen joint memory, stage-level scores and an outcome-selected diagnostic. The original branch reproduced 1,610 event traces and 280 control rows. Resetting history did not consistently preserve both standing stability and walking response. No deployment change.

## 2026-12-31 — Recovery reliability and true walking

Added [Y0–Y5](SEMANTIC_Y.md) with frozen W4 replay, joint confidence and pose change checks, a motion override and separate walking controls. After eight missing pose steps, Y1 reduced relapse counts from 32 to 13 on XRF55 and from 19 to 14 on MSR. It delayed 13 of 120 SAFER departure replays. No deployment change.

## 2026-12-30 — Standing holds across people and rooms

Added [cross-person and cross-scene validation](CROSS_RISE.md) with five frozen seeds, separate design and review subjects, 39 external RGB clips, paired missing-pose trials and genuine walking controls. None of the three holds changed a prediction on external rises. The stricter torso condition avoided six lost Walking votes on a previously reviewed SAFER recording. Retained W4.

## 2026-12-30 — Standing stability after confirmation

Added [X0–X5](SEMANTIC_X.md) with paired W4 replay, four continuous P4 recordings and a separate exploratory check of torso ascent. X3 and X5 had identical decisions on labelled frames. The deployed model remains unchanged.

## 2026-12-30 — Motion reliability and displacement history

Added [W0–W5](SEMANTIC_W.md) with two verified replays of the frozen V5 cohort. W4 reduced early Walking decisions on the diagnostic rise from 33 to 15 of 40 clean steps. W5 preceded the standing annotation in every seed. The report includes both annotation and first-sample clocks.

## 2026-12-30 — Event 15 attribution

Replayed the [remaining V5 error](EVENT15_DIAGNOSIS.md) under 65 conditions. Four pre-rise vertical box jumps contributed to the error. Bilateral gait was unavailable, and N5 suppressed a short Standing correction. No change to the model or annotations.

## 2026-12-30 — Rise completion and stability

Added [V0–V5](SEMANTIC_V.md) with paired event checks, hysteresis, bilateral motion and adaptive pose recovery. V5 reduced early Walking predictions from 58 to 33 of 240 post-boundary steps. Direct departures into walking took 40 ms longer on average in clean video. All 755 Semantic2D outputs matched T4. No deployment change.

## 2026-12-30 — Sit-to-stand response

Added [U0–U5](SEMANTIC_U.md) using 40 training rises and 5863 stable SAFER windows. The knee-extension policy kept all 755 Semantic2D decisions and reduced mean rise confirmation to 180 ms. Only 16 of 30 clean replays met the 300 ms deadline without an observed early Standing prediction. The deployment remains unchanged.

## 2026-12-30 — Hierarchical action decisions and gait reliability

Added [T0–T5](SEMANTIC_T.md), a constant-weight control, paired track resampling and a post-rise audit. The learned posture split recovered Sitting decisions but delayed stand-up confirmation. Gait gating improved over the fixed hierarchical rule on only one window. The original deployment is unchanged.

## 2026-12-30 — Gait and motion reliability

Added [S0–S5](SEMANTIC_S.md) with verified RGB flow, motion-compensated laser observations, 151 development windows, five frozen seeds and 57 SAFER switches. S3 reduced Walking–Standing swaps from 64 to 54 but lost ten correct Sitting decisions. Reported the subsequent restricted decision check separately. Kept M10 unchanged.

## 2026-12-30 — Predictive visual reliability

Added [R0–R5](SEMANTIC_R.md) with frozen P4 routing, cross-floor dropout scores, short joint memory and Q1/Q2 radar substitution. Two runs matched across all output hashes. None of the five variants corrected a Walking–Standing swap. Retained M10. Added a paired change audit, 57 SAFER transitions, RTX 4050 timing and a local report.

## 2026-12-30 — LiDAR motion histories and pose dropout

- [Ran Q0–Q3](SEMANTIC_Q.md) on 269 development windows. Added same-window and fallback comparisons, point reference checks and a local MHI viewer. Evaluated one- and three-frame dropout warning across floors on 8,704 tracked observations.

## 2026-12-30 — RTMO visual sensitivity

- [Compared V0–V7](SEMANTIC_VISUAL_DEPENDENCY.md) on 1,817 distinct camera frames with frozen tracks and five M10 seeds. Added per-joint coverage, matched three-frame residuals, action confusion and a local HTML report. Two evaluations of the same pose caches produced identical files.

## 2026-12-27 — Standing error diagnosis

- [Replayed 121 floor windows](SEMANTIC_STANDING_DIAGNOSIS.md) with frozen M10 and ten input controls. Checked 114 native frames, exact RF-DETR box matches, repeatability and per-seed transitions.

## 2026-12-27 — Walking error diagnosis

- [Audited ten Semantic2D windows](SEMANTIC_WALK_DIAGNOSIS.md) with two identical runs, per-seed contribution checks, cluster-width sensitivity and a local frame viewer.

## 2026-12-27 — Walking protection

- [Compared M11–M14 with M9 and M10](SEMANTIC_WALK.md) across two verified runs. Added fixed and shuffled gate controls, paired error counts and a bound on recoverable walking errors.

## 2026-12-27 — Three-class fusion

- [Evaluated M7–M10](SEMANTIC_THREE_WAY.md) with training-track exclusion, five frozen seeds and repeated inference. Separated geometry, LiDAR and gate contributions.

## 2026-12-27 — Semantic2D fusion

- [Evaluated M1–M6 on the P4 baseline](SEMANTIC_P4_FUSION.md) with real laser scans and odometry, verified duplicate runs, and compared within-scene shuffled scores.

## 2026-12-27 — Target selection and window recovery

- [Reproduced all 258,190 baseline outputs](P_CONTINUITY.md) and evaluated four paired policies. Added local visual checks and an interactive timeline. Recorded the accuracy trade-off on newly covered frames.

## 2026-12-26 — Continuous video validation

- [Processed 51,638 frames](CONTINUOUS_SAFER.md) across four SAFER development videos. Matched all 154,914 online decisions during replay, compared five seeds and added an offline timeline viewer.

## 2026-12-22 — Confirmation stability

- [Replayed six policies](RISE_STABILITY.md) on shared causal windows. Verified 284,130 archived decisions and measured early Standing predictions, Walking relapses and sustained confirmation.

## 2026-12-22 — Real rise transitions

- [Compared M4, N1 and N2](RISE_COMPARISON.md) with 16 real rises into Standing and 24 into Walking for training. Separated movement onset, Standing confirmation and subsequent relapses.

## 2026-12-22 — Walking and Standing confusion

- [Verified 1,538,670 K3 decisions and evaluated M0–M4](M_TRANSITIONS.md) on paired development inputs. Reported first-step confusion separately from sustained confirmation and three-class robustness.

## 2026-12-22 — Transition timing

- [Replayed 15 frozen K models](K_TRANSITIONS.md) twice on 57 transitions and 25 stable controls. Logged post-gap Sitting runs and relapses separately from time to first Standing confirmation.

This log records implemented changes and observed results, not projected improvements. Keep the first held-out experiment immutable. Record substantive new work by date, including negative results and limitations; do not add an empty entry merely to make a daily commit.

## 2026-12-21 — Seated window export and external evaluation

- [Repeated K0, K1 and K3](K_STABILITY.md) with seed-specific backbones and adapters. Verified 175 matching conditions per seed and added paired comparisons with each F backbone.
- [Evaluated K0–K3](FUSION_K.md) with paired F inputs. Verified 175 input conditions and independently replayed 1,792 external predictions on CPU.
- [Repeated F0/F2/F3 across five seeds](F_STABILITY.md), reusing 2026 and training 12 additional models. Verified 175 matched inputs per seed and reported paired wins, ties and losses.
- [Trained F1–F3 and replayed F0](F_DEBIAS.md) under matched masks. F2 led random joint loss on combined validation. F3 led the tracked XRF55 sitting comparison and the simultaneous 16-step feature outage on validation. Added epoch-10 checks, participant-level comparisons and a figure generator.
- [Audited F](XRF55_F_DIAGNOSIS.md) with frozen A, C, E and F, re-extracted tracked boxes and replayed 32 conditions twice. Replacing both box-dependent inputs reduced F to 39 correct seated predictions. The original checkpoints remain unchanged.
- Replayed A, F, I and J3 on identical XRF55 inputs and verified all 448 predictions on CPU. The first drop in Sitting recall occurred at F, from 97.32% to 50.89%. I reached 37.50% and J3 reached 41.07%.
- [Replayed frozen GCN-TCN and J3](XRF55_SITTING_GENERALIZATION.md) twice with Open-ScientistTwo and checked all predictions independently on CPU. Sitting recall reached 97.32% and 41.07% respectively. Added per-participant metrics, paired intervals, a seed sensitivity check and a figure generator.
- The [XRF55 screen](SITTING_ROUND3.md) retained 112 of 266 training clips across 18 of 19 participants. Added an offline viewer and verified 3,584 distinct frames. The 15 fps and 25 Hz exports represent the same takes.
- Reviewed the sampled poses from two additional Semantic2D scenes. The single candidate track was behind a table. No additional paired windows qualified.

## 2026-12-20 — Seated activity and LiDAR reliability

- Reviewed 218 floor annotations and retained 121 windows in a separate development set. Added raw scan diagnostics and L12–L13 comparisons for candidate clusters and individual beams.
- Added offline review templates, repeated SERC replays and L14 timing checks. On the same 86 observations, L14-D accepted 17 labelled nonhuman matches versus 23 for L14-A. Neither had a confirmed human match. The reference label for frame 1960 was unavailable.
- Added Semantic2D scene screening, Hong Kong scan indexing and RGB screening tools. Seven visual windows from one group passed the second Hong Kong review. The new XRF55 screen covers 266 training clips across 19 participant IDs before final selection.

## 2026-12-19 — Semantic2D association and paired windows

- Added scan synchronization, visual recovery, L1–L11 association studies and offline review tools. The floor analyses use per-beam semantics for scoring after association. The person label cannot identify an individual.
- Built 892 candidate windows. The lobby contributed 118 training and 30 validation windows after filtering. Another 526 lobby windows remain isolated and 218 floor windows await review. Both LiDAR methods met the coverage threshold on 49 training and 10 validation windows, with only one sitting example in training and none in validation.

## 2026-12-18 — Joint dropout and temporal memory

- Added UP-Fall target selection, SAFER and UP-Fall alignment, classifier training, missing-feature ablations and transition timing checks.
- Across five paired training seeds and 30 simulated outage conditions, validation Macro-F1 averaged 93.9095% for I+, 94.0798% for J2 and 94.0822% for J3. J3 did not consistently outperform J2 across seeds.

## 2026-12-17 — Validation replay, detector comparisons and second-round preparation

- Replayed the four SAFER joint-dropout classifiers using the offline Open-ScientistTwo evaluator. All 104 run rows and 24 summary rows matched the archived numeric results. Added input ablations, consecutive feature outages and a temporal comparison. On the same 1,070 unmodified validation windows, GCN-TCN reached 93.93% Macro-F1 and GCN-LSTM reached 81.93% with the specified training settings.
- Compared five detector and resolution combinations on 1,929 MOT development frames. At confidence and IoU thresholds of 0.50, RF-DETR Nano at 384 reached 41.18% person F1 and YOLO11n at 640 reached 40.76%. Added separate tracking replay and paired detector timing.
- Added DarkAct clip checks, resumable pose extraction and UP-Fall download and indexing tools. All 1,358 selected DarkAct RGB training clips passed the technical checks. Pose coverage and final training counts remain open.

## 2026-12-16 — SAFER dropout training and real-video pose recovery

- Added SAFER quality checks, paired classifier training and replay of six random joint removal levels. At 50% additional removal, augmentation increased validation Macro-F1 from 57.06% to 92.91% for GCN-TCN and from 38.08% to 84.29% for Masked GCN-TCN. With no added removal, the masked model fell from 90.96% to 86.05% after augmentation.
- Added MOT and Semantic2D extraction, crop caches and synchronized comparison videos. With spatial filtering, the share of observations with at least six valid joints rose from 45.46% to 77.97% across 19,790 MOT observations and from 24.46% to 41.37% across 33,165 Semantic2D observations. Coverage alone cannot establish correct identity assignment.
- Added Semantic2D scan timing and projection diagnostics. The floor-contact check covers 23 local annotations in 13 frames. Geometry remains unverified for fusion.

## 2026-12-15 — SAFER window inspection and H.264 decoding

- Verified 6,933 windows from the initial CUDA extraction. Training contains 1,508 walking, 2,253 standing and 2,102 sitting windows. Validation contains 289, 427 and 354 respectively. Added an offline browser for inspecting labels, poses and missing joints.
- Added a [two-clip decoding benchmark](REAL_DATA_PREPARATION.md#复测-h264-解码与-720p-输入准备速度). With reusable color converters, CPU decoding delivered 88.09 and 127.90 FPS for 720p inputs. NVDEC delivered 47.22 and 65.84 FPS. All prepared image hashes matched within each clip. These timings exclude inference and do not establish an end-to-end speedup.

## 2026-12-14 — SAFER data verification and GPU pose extraction

- Added optional CUDA RTMO inference for SAFER with separate outputs and device-aware readiness checks. A 40-frame local video smoke test using the initial CUDA path produced 11 windows and both models returned 11 × 3 logits. The frozen benchmark and default CPU worker remain unchanged.
- Added selective BGR retrieval, one-frame prefetch, in-memory RTMO input and progress reporting for subsequent SAFER GPU jobs. Verified identical timestamps and pixels on 77 samples and identical RTMO outputs for four boxes on one image using CPU inference. Full-batch performance of the new path remains unmeasured.
- Verified the official subject lists, 48 annotation files and all 48 selected videos (8.57 GiB). The development split contains 34 training and 14 validation videos. See the [annotation counts and progress guide](REAL_DATA_PREPARATION.md#safer-首批开发视频与下载进度).
- Added per-file verification progress and a regression test for numbered empty rows in the published annotations. No test videos were included.

## 2026-12-13 — Public dataset preparation

- Added a SAFER catalog and subject split checks, a development window extractor, a training readiness check and a separate JRDB scan alignment tool. No real-data training or benchmark scoring was run.
- Verified the local unlabelled video interface on 40 frames with 11 windows, plus a synthetic ROS1 bag round trip. See [setup and data boundaries](REAL_DATA_PREPARATION.md).

## 2026-12-12 — Development-only pose window reset

- Added a three-frame persistent pose-change trigger and 32-frame window reconstruction on shared D-v3 inputs. The trigger missed all 15 annotated switches and reproduced A's metrics. In a separate annotation-triggered diagnostic, six outputs resumed after 31 frames, six had the correct class, and one also had the correct track identity. See [window reset ablation](WEBOTS_OPTIMIZATION_PLAN.md#开发集窗口重建消融2026-12-12).

## 2026-12-11 — Development-only action output hold

- Compared normal and causal three-frame hold outputs on three crowded crossing development scenes with shared D-v3 tracks, RTMO poses and fixed classifier. Pooled joint correctness was 42.27% / 35.99%, wrong-owner rate 43.20% / 44.53%, and coverage 74.64% / 65.10% for normal / held outputs. See [development output ablation](WEBOTS_OPTIMIZATION_PLAN.md#开发集动作暂缓消融2026-12-11).

## 2026-12-09 — Crowded crossing identity audit

- Recorded the frame-level A/D-v3 identity timeline, mixed-identity skeleton window evidence, and scene-level coverage and attribution metrics from frozen predictions. See [crowded crossing identity audit](CROWDED_CROSSING_IDENTITY_AUDIT.md).

## 2026-12-08 — Webots optimization plan

- Documented the challenge-scene identity-attribution audit and the proposed follow-up experiments for activity transitions, stage-specific LiDAR contribution, and inference performance. See [Webots optimization plan](WEBOTS_OPTIMIZATION_PLAN.md).

## 2026-12-07 — Frozen prediction visualization

- Added an offline OpenCV renderer for the six final test scenes, using receipt-checked A/D-v3 trajectories, recovered RTMO skeletons and action decisions. It labels missing predictions, distinguishes full-frame/ROI/missing pose sources, verifies input RGB and scoring checksums, and checks decoded video lengths and dimensions. It writes timestamped local videos, snapshots and a provenance manifest, without changing frozen results or running inference.

## 2026-12-06 — Partial Sitting and mask-aware recovery

- Benchmarked A and D-v3 end to end (684 frames per group) with uncached visual inference, per-frame LiDAR clustering, persistent CPU pose worker and per-frame GCN-TCN predictions on CUDA. All 12 scene outputs matched the frozen evaluation. A/D-v3 FPS 2.70/2.61, mean processing latency 370.96/383.20 ms, peak PyTorch allocated 149.78 MiB each; D-v3 sampled whole-device peak 1942.66 MiB. CPU pose recovery dominates latency. Performance does not meet 25 FPS with this sequential implementation.

- Froze the final six-group protocol before test inference (commit `4aa2a5a`), acquired three prespecified additional partial-Sitting test scenes, and evaluated all six independent families. All 36 prediction receipts and final scoring checksums verified. D-v3 reached IDF1 69.97% and macro-F1 70.50%, but its joint identity/action correctness of 43.22% was below A's 45.79%. D-v3-history tied all D-v3 metrics and trajectories; first-stage LiDAR changed no same-state assignment. Low-stage LiDAR improved the dual-history control. Retain these mixed outcomes and the frozen settings.

- Added the fresh reference classifier training entry point for PyCharm. Ran 47 epochs on RTX 4050, selected epoch 37, and reproduced the reference checkpoint hash, model tensors and all filtered validation metrics exactly (accuracy 98.85%, macro-F1 98.89%). Saved new outputs in a separate timestamped run; no held-out inference.

- Added a dual-stage spatial association candidate and six-group ablation. D-v3 with the shared original-architecture recovered-window classifier achieved 72.54% IDF1 and 47.05% joint identity/action correctness on six validation scenes. D-v2 scored 70.35% and 35.34%; both had 33 switches. First-pass history control D-v3-history scored 71.49% IDF1 and 40.62% joint correctness with 29 switches. Ordinary coverage-aware macro-F1 declined from 73.33% to 71.40%. No held-out inference or weight retuning.

- Captured seven independent Webots scenes with shin- or hip-side blockers. All 896 seated person-frames retained visible shoulder and hip or knee anchors. The new scenes supply 22 seated training windows and 14 seated validation windows.
- Integrated recovered RTMO poses and explicit joint and box observation masks with H and D-v2. Trained both classifier architectures on the same 247 windows and selected checkpoints on 87 validation windows.
- In the three new validation scenes, D-v2 with the mask-aware classifier achieved 84.01% coverage-aware macro-F1, compared with 84.12% for H and 84.77% for D-v2 with the retrained original classifier. The three previous challenge scenes retained zero Sitting recall. See the dataset guide for the attribution and coverage metrics.

## 2026-12-05 — Second-pass diagnostic

- Added `diagnose_second_pass.py`; verified instrumented D has the same tracks as uninstrumented D and cached inputs reproduce A on all 18 development sequences.
- Observed 299 low-confidence detections in 1,800 development frames: 257 had no remaining track, 42 had a remaining track, 15 received an eligible LiDAR cluster, 14 had a nonzero candidate cost, and 4 had a selected match with nonzero cost. This does not imply a changed association.
- 11 active second-pass frames, all in three crossing scenes; none had multiple remaining tracks. Of 27 geometry failures, 11 had nearby single-point segments filtered, 9 had one-to-one cluster conflicts, 6 had no scan return within the gate and 1 had no eligible cluster centre.
- Median footprint-to-actor-centre error: 0.163 m (GT-overlapping high detections), 0.562 m (GT-overlapping active low detections). GT centres are proxies, not exact feet.
- Added repository version control, scope exclusions and updated experiment documentation. Generated data and results remain local.
- Next: expand independently split challenge scenes and evaluate scan resolution/placement on development data only.

### 2026-12-05 — Challenge dataset and resolution pairing

- Implemented independent scenario generator, capture/QA runner and paired-resolution summarizer. Added 36 scene configurations (12 families × 3 resolutions) and 12 simultaneous-sensor worlds; verified identical visual observations within families and separate split seeds. The controller captures three native LiDAR resolutions simultaneously after the first verified standalone triplet, avoiding repeated RGB rendering.
- Captured and structurally validated all 36 new samples: 18 train, 9 validation, 9 held-out; 1,200 distinct RGB frames, 5,200 distinct actor-frame labels, 2,592,000 scan beam slots. No original manifest changes; new test scenes reserved for future inference.
- Development-only nearby-cluster coverage: 48.38%, 68.58%, 73.64% at 360/720/1080 beams. Degraded coverage: 29.01%, 50.88%, 57.95%; matched cluster support averaged 2.71, 4.20 and 5.80 points overall. These are geometry proxies rather than final tracker metrics.
- Added design unit tests, updated research protocol, dataset and README docs. Next: run shared visual extraction on independent development families and compare second-pass activation/identity metrics by resolution without retraining or using new held-out results for parameter selection.

### 2026-12-05 — Second-round challenge development comparison

- Added shared detector/RTMO extraction, instrumented replay and TrackEval/action evaluator. Nine development families, 900 distinct frames, eight configurations, 72 replays; frozen visual and GCN-TCN weights and frozen association costs. Test untouched.
- Observed 6,377 detections, 3,204 low-confidence detections, and 1,783 poses. A had 502 active second-pass frames (248 with multiple remaining tracks) compared with 11 active frames and no multi-track frame in the prior development diagnosis. D3 received 419 eligible LiDAR detections, 66 selected low matches with a nonzero cost, and changed four same-state visual-only assignments.
- Pooled development A/B/D3 HOTA: 54.37/54.95/54.91%; IDF1: 62.90/63.48/63.48%; IDSW: 71/65/67. D does not outperform B on identity metrics; C2 reduces IDF1 relative to B. Matched action coverage remains about 22%; A misses 2,080 of 2,664 eligible person-frames, and standing/sitting recall is zero. Retain negative results; refine on development data and separately address training coverage prior to final held-out evaluation.

### D-v2 — Causal history and visual spatial uncertainty

- Added history-assisted ground prediction, projected anisotropic covariance, one-to-one track-to-LiDAR cluster assignment and reliability-gated signed corrections. High-confidence first pass and original raw-IoU eligibility stay unchanged. Added H (history/uncertainty only), three D-v2 resolutions, unit tests and independent receipt-checked TrackEval evaluation.
- Train-only weight selection: history 0.60, LiDAR 0.30. Zero weights exactly reproduce B on nine development families. Validation H and all D-v2 resolutions: HOTA 57.44%, IDF1 69.37%, IDSW 25; old D3 57.35%, 69.21%, 27. Pooled D-v2 1080 IDF1 64.36%, IDSW 66. One training-frame LiDAR-specific decision change, zero validation changes relative to H. Incremental LiDAR effect remains limited; no new test inference.

### Expanded GCN-TCN training

- Built a new 133-train/44-validation window dataset from original and challenge A outputs, with original pose/label quality thresholds and 8/16 train/val stride. Challenge adds 32 training and 10 validation walking windows, no standing/sitting window; audit rejects occluded, discontinuous or mixed-identity windows. No duplicate resolution siblings, pilot or test data.
- Trained same 64,995-parameter GCN-TCN on CUDA, selected epoch 18 (early stop epoch 28). Old/new on the identical 44 validation windows: accuracy 63.64/95.45%, macro-F1 64.74/92.93%; challenge walking-only accuracy 20/80%. New checkpoint remains separate from the frozen original.
- Replayed fixed A/B/D3 challenge validation with the new classifier: coverage-aware macro-F1 from 4.13/4.03/3.93% to 13.14/13.06/13.04%, respectively. Coverage unchanged (~20%); difficult standing/sitting recall remains zero. Preserve this observation bottleneck and new held-out split.

### Occlusion recovery — ROI RTMO and causal missing-mask windows

- Conservative new-ID relinking and a train-only gap grid (0/4/8/12) produced zero safe links; preserve observed track boxes and IDs. Found 49 internal same-ID gaps, 28 of length 1–3. Added causal feature-only bbox extrapolation with explicit missing skeleton masks.
- ROI RTMO fallback (score 0.5, geometry and duplicate rejection) recovered 748 adequate pose records across development, including 224 validation; validation adequate poses 530 to 754 of 1,130. Proxy anchor recall increased 67.85 to 77.42%, conditional proxy accuracy decreased 97.09 to 93.86%. Standing proxy coverage improved, sitting body anchors fully hidden.
- Same expanded epoch-18 checkpoint on D-v2 1080 validation: raw strict coverage/F1 19.84/13.06%; ROI strict 29.76/14.50%; gap24 35.06/17.13%, and exploratory gap16 42.62/21.85%. Gap16 wrong-person attribution 16.40% vs raw 14.77%; no unsupported final performance claim. Audited potential new challenge windows including 7 training + 2 validation Standing at gap16, no Sitting. No new test inference or model retraining in this experiment.

## 2026-12-02 — Frozen classifier and association comparison

- Trained the 64,995-parameter GCN-TCN: 59 training and 34 validation windows; best epoch 17, validation macro-F1 78.52% (quality-filtered windows).
- Froze the classifier and six independent test scenes under Baseline A. Tracking: HOTA 85.24%, IDF1 87.63%, IDSW 2, fragmentation 1. Action: matched macro-F1 24.84%, coverage-aware macro-F1 23.55%, coverage 86.34%, wrong-person attribution 19.66%.
- Implemented B (visual confidence penalty), C (fixed-weight LiDAR) and D (reliability-gated LiDAR). All four groups produced the same test trajectories and scores. No eligible LiDAR match among the four second-pass test candidate pairs; the result does not establish a fusion improvement.

## 2026-12-01 — Webots data and visual pipeline

- Generated 30 scene definitions (6 pilot, 12 training, 6 validation, 6 test), synchronized video, 2D scans, and simulator identity/activity annotations. Added structural QA, source checksums, and split-aware batch processing.
- Switched RTMO to the lossless synchronized RGB frames to address missing standing skeletons, without changing pose thresholds. Added track-to-skeleton association and labeled 32-frame windows.

## 2026-11 — Initial prototypes

- Verified RF-DETR Nano on RTX 4050 Laptop GPU; integrated ByteTrack, RTMO, motion features, GCN-TCN and Webots sensor capture. Initial results were functional checks rather than accuracy evaluations.
