# Webots synchronized dataset

## Reproducible workflow

The dataset generator, capture controller, and QA script implement the six scenario types planned in the research proposal. `pilot` sequences are for functional testing and parameter exploration only. They must not be included in the formal held-out reported test set.

From `experiments`:

```powershell
.\.venv\Scripts\python.exe generate_webots_dataset.py --split pilot
.\.venv\Scripts\python.exe run_webots_dataset.py --split pilot
.\.venv\Scripts\python.exe validate_webots_dataset.py --split pilot
```

The launcher uses the existing Python environment, `--no-rendering`, and a separate simulation port to avoid the observed main-viewport crash. Camera sensor rendering remains enabled. Existing completed sequences are skipped, and incomplete captures are preserved rather than overwritten.

## Data organization

Each sequence has a world and scenario JSON under `webots/worlds` and `webots/scenarios`. The capture directory is `data/simulation/<scene>`:

| File | Meaning |
| --- | --- |
| `rgb/`, `video.mp4` | Raw RGB and 25-FPS MP4; 1280 x 720. |
| `lidar.csv` | 360 beam slots per frame; valid returns are in LiDAR-local coordinates, in metres. Missing returns have blank measurements and valid=0. |
| `metadata.json` | Exact sensor poses, field of view, frame count, seed, motion family, scenario conditions, actors and class mapping. |
| `ground_truth.csv` | Persistent simulator actor ID, activity, label, world position, and visible bounding box from the instance mask. |
| `masks/` | Actor instance ID image; 0 is background; 1 and 2 identify actors. |
| `joints_gt.csv` | 17 COCO-order slots: 12 body hinge-anchor landmark projections and five explicitly unsupported facial slots. |
| `capture_summary.json` | Counts and checksums for core observations and annotations. |
| `qa_report.json` | Structural checks on frame numbers, synchronization, masks, boxes, joint proxies and missing scan records. |

The body landmark annotations use Webots model hinge geometry. Their visibility indicator measures whether the projected location is near its own instance silhouette, not exact self-occlusion or manually labelled COCO joint ground truth. Do not evaluate full COCO pose AP against these proxy labels. Use them for structural checks and limited model-anchor comparisons. RTMO should continue to estimate pose independently.

The actor ID, mask, labels and world position are evaluation-only data. They must not be used as the inputs to ByteTrack or the LiDAR fusion algorithm.

## Completed initial dataset

All 24 configured train, validation and test worlds have been captured and passed structural QA, in addition to the six separate pilots. The dataset manifest and overview are generated in `data/simulation/dataset_manifest.json` and `data/simulation/dataset_overview.json`.

| Split | Sequences | RGB frames | Actor-frame labels | LiDAR beam rows |
| --- | ---: | ---: | ---: | ---: |
| Train | 12 | 1200 | 1400 | 432000 |
| Validation | 6 | 600 | 700 | 216000 |
| Test | 6 | 600 | 700 | 216000 |
| Total (excludes pilot) | 24 | 2400 | 2800 | 864000 |

The split audit verifies the stored core-file SHA-256 checksums and checks for duplicate motion-family identifiers, seeds and encoded video hashes across train/validation/test. This does not establish statistical independence of human appearance beyond the configured simulation variations.

The training actor-frame labels are 1000 Walking, 200 Standing, and 200 Sitting. The first batch is suitable for initial training and pipeline evaluation, not conclusive generalization claims. Do not train on the pilot or test split. The test split has only been structurally validated; no tracking or classifier metrics have been computed on it.

## Baseline A visual feature batch

The following script runs RF-DETR + ByteTrack, RTMO and skeleton-to-track association sequentially on the 12 training and 6 validation sequences. It does not process test data or fuse LiDAR. Each stage stores a log, output checksums, input/checkpoint fingerprints and validated artifact counts; subsequent runs reuse matching completed stages.

```powershell
.\.venv\Scripts\python.exe run_visual_baseline.py --dry-run
.\.venv\Scripts\python.exe run_visual_baseline.py
```

Use `--split train`, `--split validation`, or `--scene webots_train_crossing_001` to restrict processing. Use `--retry-incomplete` to preserve previous incomplete outputs in an `_incomplete` archive or completed older runs in `_history` before retrying. The batch does not train the GCN-TCN; training labels and windows will be constructed separately.

The original MP4 pose pilot showed that lossy encoding could drop static standing poses below the default RTMO score threshold. The revised extractor reads the lossless Webots `rgb/0001.png` sequence at the same resolution and timestamps; both RTMO thresholds remain unchanged. RF-DETR and ByteTrack outputs are retained with their original MP4 input protocol for all subsequent association comparisons. Record the exact input source for each module. Older completed MP4 pose runs are archived, not overwritten.

## Labelled windows and GCN-TCN training

`build_webots_training_dataset.py` matches predicted track rectangles to visible simulator boxes with one-to-one IoU matching, using the true actor identity and activity only as supervision. It keeps 32 consecutive frames, a stride of 16, at least 24 frames with six valid joints, at least 24 identity/label matches, and a matched final frame with no conflicting identity or activity. Ground-truth positions and joints are not model features. Results are 59 training and 34 validation windows, with rejection reasons in `results/training_dataset/window_audit.csv`.

```powershell
.\.venv\Scripts\python.exe build_webots_training_dataset.py
.\.venv\Scripts\python.exe train_gcn_tcn.py --smoke-test
.\.venv\Scripts\python.exe train_gcn_tcn.py
```

The dataset builder refuses to overwrite an existing dataset; use `--output-dir results/training_dataset_v2` for a deliberate new experiment. The training script uses the existing 64,995-parameter GCN-TCN, training-only inverse-frequency class weights, weighted cross-entropy, AdamW, and validation macro-F1 for checkpoint selection. Training runs have separate timestamped output folders under `results/training`. The GPU smoke test does not save checkpoints. Validation scores describe the quality-filtered windows, not end-to-end tracking or attribution performance. Neither the dataset builder nor the training script consumes the test split.

## Frozen Baseline A evaluation

The selected epoch-17 checkpoint (run `run_20261202_000837_934192`) and the inference settings, source files, model weights and runtime package versions are recorded in `results/baseline_A_frozen_protocol.json`. The six test scenes are excluded from training and validation. The frozen visual baseline ignores LiDAR, and the test-run option explicitly requires the frozen protocol.

From the `experiments` directory, use the following evaluation commands (the frozen protocol already exists). Keep TrackEval in its separate environment rather than changing the detector/training dependencies.

```powershell
.\.venv\Scripts\python.exe run_visual_baseline.py --split test --frozen-protocol results/baseline_A_frozen_protocol.json
.\.venv-metrics\Scripts\python.exe evaluate_baseline_tracking.py
.\.venv\Scripts\python.exe evaluate_baseline_action.py
```

The tracking evaluation uses TrackEval 1.3.0 with visible instance-mask GT boxes, HOTA across IoU thresholds 0.05–0.95, and IoU 0.5 for CLEAR and Identity. The action evaluation uses causal 32-frame rolling windows of predicted tracks, stride 1, without any GT filtering during inference. Report classification on matched predictions together with action coverage, coverage-aware macro-F1, identity attribution and abstentions. GT identity is used only for scoring. Results are stored under `results/baseline_A_test_evaluation/`. Do not tune or select models using these test results. The current sequence family has no annotated within-scene action transitions, so response delay and transition recall need a separate transition experiment.

## B/C/D frozen comparison (first test round)

`association_variants.py` changes only the second-pass similarity calculation of the same installed ByteTrack; its first pass, state prediction, assignment, spawning and lifecycle remain intact. B uses `1 - IoU + alpha * (1 - confidence/0.5)` as a cost. C adds `lambda * min(track_to_cluster_distance/gate, 1)` for eligible LiDAR observations. D multiplies C's added cost by `r = support * camera_agreement * previous_scan_consistency`, each factor bounded by [0,1]. Without usable evidence C and D fall back to B. The previous-scan term measures nearest-cluster continuity, not known actor identity. No GT observations enter tracking or pose association.

The validation grid considered three positive visual penalties, nine positive fixed LiDAR weight/gate combinations, and the matched gated variant. Validation global IDF1 was tied at 99.35%; the deterministic tie policy selected alpha=0.05, lambda=0.05, gate=0.8 m. D inherits C's lambda and gate. Parameters and source hashes were saved before test replay in `results/association_variants/frozen_bcd.json`. Cached RF-DETR observations exactly reproduce A trajectories across all six validation and six test scenes. RTMO observations are reused; skeletal matching is recomputed for each variant with the identical thresholds and the epoch-17 frozen classifier.

```powershell
.\.venv\Scripts\python.exe test_association_variants.py
# select was already run once; do not reselect on the test data
.\.venv\Scripts\python.exe run_association_variants.py test
.\.venv-metrics\Scripts\python.exe evaluate_association_variants.py tracking
.\.venv\Scripts\python.exe evaluate_association_variants.py action
.\.venv\Scripts\python.exe evaluate_association_variants.py compare
```

The first held-out comparison is a null result: all 18 variant scene trajectory files are byte-identical to the corresponding A outputs. HOTA 85.24%, IDF1 87.63%, IDSW 2, coverage-aware action macro-F1 23.55%, wrong-person attribution 19.66%. Of 37 low-confidence detections, there were only two frames with second-pass candidate pairs (four pairs total), with no eligible LiDAR detections. Validation did exercise eight LiDAR candidate pairs at the selected setting. Three independent synthetic mechanism checks passed (first-pass equivalence, fixed versus gated costs with usable observations, missing/temporally unsupported LiDAR fallback). The real test does not establish a benefit of fusion; it also does not test its benefit under sufficiently frequent eligible low-confidence associations. A new independently split challenge dataset with ambiguity, partial occlusion, reliable and degraded/missing LiDAR conditions is required to investigate this hypothesis. Preserve this test round; define the new challenge criteria and tune on new train/validation scenes only. Do not increase weights or change gates to obtain a desired result on the current held-out scenes.

## Second-pass diagnostics (development split only)

```powershell
.\.venv\Scripts\python.exe diagnose_second_pass.py
```

The diagnostic adds observational logging to frozen variant D and verifies identical output against uninstrumented D, as well as reproduction of A from cached detections. It opens only train and validation scenes (18 sequences, 1,800 frames). Ground truth is joined after replay, for diagnostic geometry only. Logs, report JSON and a chart are saved to a new timestamped directory in `results/association_diagnostics/`.

The 5 December 2026 run (`run_20261205_215755_963003`) observed 299 low detections: 257 occurred after every existing track was associated in pass one; 42 had a remaining track, in just 11 frames, all in three crossing scenes. No second-stage frame had multiple remaining tracks. Of the 42, 15 received an eligible cluster, 14 incurred a nonzero D LiDAR cost for at least one pair, and 4 matched detections incurred a nonzero cost on the selected pair (this does not imply that LiDAR changed their assignments). Of the 27 geometric failures, 11 had nearby single-point segments rejected, 9 competed for the same eligible cluster, 6 had no scan returns within the footpoint gate, and 1 had nearby returns but no eligible cluster center. All 119 low detections overlapping visible GT at IoU >= 0.5 had a high-confidence detection overlapping the same GT at that threshold. Among GT-overlapping boxes, median footpoint-to-actor-centre error was 0.163 m for high-confidence detections and 0.562 m for active low-confidence detections. The diagnostic is not a proof of human-return identity or calibration accuracy; nearest-cluster distances can include environmental objects, and actor centres are not exact footpoints.

Next experiment: independently generated multi-person partial-occlusion layouts with multiple unresolved tracks, and a development-only scan-resolution/placement comparison (e.g. 360, 720, 1080 beams). Investigate occluded/truncated footpoint uncertainty and duplicate-detection conflicts without changing frozen A/B/C/D. Keep the first held-out comparison intact; predefine an additional challenge split and report both association activation and performance.

## Independent challenge extension

The challenge generator plans six training, three validation and three held-out families. Three resolution siblings per family use 360/720/1080 native 2D LiDAR beams, 25 FPS, 1280x720 RGB and 100 synchronized frames. Crowded crossing uses four walking actors; partial occlusion uses two walkers plus standing and sitting actors; degraded LiDAR uses three walkers plus standing and sitting actors, with 22% random beam dropout, range noise SD 0.02 m and frames 44–56 fully missing. All scenario types use independent motion/layout seeds and the three resolution siblings stay in one split. They are paired observations, not three independent videos. For the first family independent captures were checked for exact RGB, masks and GT equivalence. The simultaneous-sensor world option captures three actual Webots sensors in one run and copies identical RGB and GT observations into each resolution directory; scans are separate and measured at their native resolution.

```powershell
.\.venv\Scripts\python.exe generate_challenge_dataset.py
.\.venv\Scripts\python.exe run_challenge_dataset.py
.\.venv\Scripts\python.exe summarize_challenge_dataset.py
```

`webots/challenge_scenarios/` contains the new separate scene configurations and `webots/worlds/challenge_*.wbt` contains single-resolution and simultaneous-sensor worlds. Captures live in `data/challenge_simulation/` with a separate `challenge_manifest.json`; the original `data/simulation/dataset_manifest.json` is never rewritten by the challenge launcher. The launcher skips validated captures and preserves partial captures. The summarizer verifies checksums, split integrity, identical GT and decoded RGB/mask pixels across resolution siblings, and computes actor-near-cluster coverage on train/validation only. A 0.8 m gate and the existing cluster parameters are held constant in the coverage diagnostic. A nearby cluster may be an environmental object, so the coverage result is a sensor geometry proxy only. The held-out samples undergo structural pairing/QA, not tracker inference.

Generate only one split using `--split train`, `--split validation` or `--split test`; capture selected scenes using `--scene` or `--resolution`, and summarize the development families before held-out capture using `--development-only`.

### Development-resolution geometry results (2026-12-05)

All nine train/validation families passed exact paired-observation checks, including identical raw RGB and mask pixels, GT boxes and joint CSVs. With frozen geometry settings (0.35 m segmentation gap, at least 2 points, at most 1.2 m span, 0.8 m matching gate), 3,851 visible actor-frames per resolution were assessed via one-to-one nearby cluster matching to simulator actor centres.

| Native beams | Overall coverage | Clean coverage | Degraded coverage | Mean points per matched cluster (overall) |
| --- | ---: | ---: | ---: | ---: |
| 360 | 48.38% | 60.36% | 29.01% | 2.71 |
| 720 | 68.58% | 79.53% | 50.88% | 4.20 |
| 1080 | 73.64% | 83.35% | 57.95% | 5.80 |

Higher native scan resolution increases eligible nearby-cluster coverage and cluster support under these fixed conditions; the result is not a tracker or HAR score and does not establish that a detected cluster is a human. The 720-beam setting is a reasonable candidate for a computational-cost trade-off (1080 has 50% more beam slots per frame); runtime and tracking must be measured before choosing a final resolution. The original first-test comparison is unchanged.

### Completed challenge captures (2026-12-05)

All 36 resolution-specific captures completed structural QA. The three resolution siblings repeat the same visual/GT data and must be counted as one independent family.

| Split | Independent families | Resolution-specific captures | Distinct RGB frames | Distinct actor-frame labels | LiDAR beam slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 6 | 18 | 600 | 2600 | 1296000 |
| Validation | 3 | 9 | 300 | 1300 | 648000 |
| Test | 3 | 9 | 300 | 1300 | 648000 |
| Total | 12 | 36 | 1200 | 5200 | 2592000 |

Together with the original 24 formal sequences, the dataset now has 36 independent formal motion/layout sequences, 60 resolution-specific formal captures, 3,600 distinct RGB frames, and 8,000 distinct actor-frame labels (excluding the six old pilots). The new held-out families have not been used for detector, tracker, classifier or fusion evaluation. On the nine development families, 473 of 900 distinct frames contain visible-box IoU at least 0.20, all 900 frames have at least three visible actors, and 49 actor-frames are completely invisible. The visibility-drop proxy is not a manually annotated occlusion fraction.

## Second-round development comparison (2026-12-05)

The new replay uses the nine challenge train/validation families only. Each family gets one RF-DETR Nano inference from its 360-beam encoded MP4 and one RTMO-s inference from its lossless RGB PNGs, then all resolutions and configurations reuse those cached visual observations. Same checkpoints, confidence thresholds, pose association, original alpha=0.05, lambda=0.05, gate=0.8 m, and frozen epoch-17 GCN-TCN. No new parameter selection, retraining or test inference. A and B are run once per family; C1/C2/C3 and D1/D2/D3 use 360/720/1080 native beams respectively (72 family/configuration replays).

```powershell
.\.venv\Scripts\python.exe challenge_visual.py detection
.\.venv-pose\Scripts\python.exe challenge_visual.py pose
.\.venv\Scripts\python.exe challenge_replay.py tracking
.\.venv\Scripts\python.exe challenge_replay.py pose
.\.venv-metrics\Scripts\python.exe evaluate_challenge_round2.py tracking
.\.venv\Scripts\python.exe evaluate_challenge_round2.py action
.\.venv\Scripts\python.exe evaluate_challenge_round2.py compare
```

Outputs in `results/challenge_round2/`: visual observations, input/model/source hashes, per-frame diagnostics, per-pair LiDAR audit, tracking and pose association records, TrackEval metrics, shared-classifier action predictions and audit, summary CSV/JSON and comparison PNG. The instrumented replay checks that its tracks exactly equal uninstrumented ByteTrack variants. The counterfactual assignment audit compares the chosen second-stage pairs with visual-only B cost on the same predicted-track state (not a causal ground truth judgment). Report actual changed assignments separately from nonzero LiDAR costs.

The new development data produced 6,377 detection boxes (3,204 low confidence) and 1,783 RTMO poses over 900 distinct frames. A had 502 active second-pass frames and 248 with multiple remaining tracks; B had 492 and 234 respectively. Earlier development data had only 11 active second-pass frames and zero with multiple remaining tracks. The new scenario design fixes the lack of mechanism activation, not necessarily tracking accuracy.

| Group | HOTA | IDF1 | IDSW | Coverage-aware action macro-F1 | Action coverage | Eligible LiDAR detections | Selected low matches with nonzero LiDAR cost | Changed-assignment frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 54.37% | 62.90% | 71 | 6.96% | 21.92% | 0 | 0 | 0 |
| B | 54.95% | 63.48% | 65 | 7.32% | 21.96% | 0 | 0 | 0 |
| C1 | 54.85% | 63.40% | 68 | 7.26% | 21.92% | 286 | 47 | 7 |
| C2 | 53.86% | 62.23% | 67 | 7.62% | 22.64% | 372 | 64 | 8 |
| C3 | 54.87% | 63.46% | 67 | 7.06% | 21.85% | 419 | 62 | 8 |
| D1 | 54.92% | 63.48% | 67 | 7.29% | 21.96% | 286 | 50 | 3 |
| D2 | 54.92% | 63.48% | 67 | 7.29% | 21.96% | 372 | 65 | 3 |
| D3 | 54.91% | 63.48% | 67 | 7.26% | 21.92% | 419 | 66 | 4 |

These are pooled **development** scores, not held-out generalization. Validation-only A/B/D3 IDF1 is 67.13/69.21/69.21%, and IDSW is 28/25/27. D obtains equal IDF1 to B and fewer switches than A, but more switches than B, so the current fusion formulation does not demonstrate a benefit beyond confidence-aware vision. All D decision changes occurred in crossing cases, none in degraded-LiDAR or partial-occlusion cases. On A, only 584 of 2,664 eligible GT person-frames received matched action predictions; failures included 999 insufficient contiguous history, 637 insufficient pose coverage and 444 no matched track. Standing and sitting coverage-aware recall were both zero. Low coverage and activity domain shift need separate remediation; the frozen classifier is a common controlled reference and should not be represented as a suitably trained challenge classifier.

Next: examine improved uncertainty-aware geometry and matching at the development stage, audit identity ambiguity, build new labeled training windows, choose configurations with the new validation split, and only then freeze a final protocol for the three new held-out families. No timing measured here is end-to-end FPS; the instrumented tracker timing excludes preprocessing, clustering and inference. Response delay remains unmeasurable without within-sequence transition annotations.

## D-v2: history-assisted and uncertainty-aware spatial association

This version is separate from the frozen A/B/C/D methods. `history_lidar_association.py` implements a causal robust constant-velocity estimate from up to eight recent high-confidence track footpoints (confidence >= 0.6; at least three samples, no more than 12 frames since the most recent sample). A component-wise median slope estimate, bounded speed, median residual and elapsed-frame uncertainty suppress unreliable history. Each low-confidence box uses an anisotropic image-plane uncertainty estimate that grows with lower score and relative height truncation. A numerical camera-ray Jacobian propagates it into a 2D ground-plane covariance. The resulting Mahalanobis compatibility is attenuated when the visual covariance is broad.

Instead of assigning a cluster to a detection before considering tracks, D-v2 assigns clusters one-to-one to the track-history references; tracks already matched in the unchanged high-confidence pass reserve their supported clusters. Cluster reliability combines point support, previous-scan consistency, track-prediction innovation, ambiguity between track references, and history quality. The second-pass similarity is `S_B + lambda_h * q_h * q_v * s_h + lambda_l * r_l * q_v * s_l`, with each signed compatibility `s = 2 exp(-d_M^2/2)-1`, bounded by [-1,1]. Only raw-IoU-eligible pairs can receive a correction; absent or unreliable LiDAR falls back to the history term. H is the history/uncertainty-only control with zero LiDAR weight. This is a proposed heuristic uncertainty model, not a calibrated probability distribution.

```powershell
.\.venv\Scripts\python.exe test_history_lidar_association.py
.\.venv\Scripts\python.exe run_history_lidar_v2.py develop
.\.venv-metrics\Scripts\python.exe evaluate_history_lidar_v2.py
```

Results in `results/challenge_history_v2/`. The predeclared positive weight grid (0.05, 0.15, 0.30, 0.60) is searched on six training families only, by pooled IoU-0.5 IDF1 with smaller-weight tie-break. Select history weight first, then LiDAR weight at 1080 beams. Selected weights were 0.60 and 0.30 respectively; the validation families were loaded after selection was recorded. Use `run_history_lidar_v2.py replay` to reproduce the selection without retuning. The original frozen visual confidence penalty and 0.8 m gate remain unchanged. Zero weights reproduce B trajectories exactly for all nine development families. Unit tests check causal history, uncertainty inflation and exclusive cluster assignment.

### Validation and pooled development results

| Group | Validation HOTA | Validation IDF1 | Validation IDSW | Pooled development IDF1 | Pooled development IDSW |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 55.98% | 67.13% | 28 | 62.90% | 71 |
| B | 57.42% | 69.21% | 25 | 63.48% | 65 |
| C3 | 57.35% | 69.21% | 27 | 63.46% | 67 |
| D3 | 57.35% | 69.21% | 27 | 63.48% | 67 |
| H | 57.44% | 69.37% | 25 | 64.33% | 68 |
| D-v2 360 | 57.44% | 69.37% | 25 | 64.33% | 68 |
| D-v2 720 | 57.44% | 69.37% | 25 | 64.33% | 68 |
| D-v2 1080 | 57.44% | 69.37% | 25 | 64.36% | 66 |

D-v2 1080 had 245 history-supported track/frame instances, of which 158 had assigned clusters, with 76 selected low matches receiving nonzero LiDAR correction across development data. It changed one training-frame assignment relative to H but none on validation. For nonzero Lidar correction candidate pairs, median reliability at 1080 beams was 0.214 and median absolute similarity correction 0.008. H accounts for the small observed validation improvement; the additional LiDAR term has not demonstrated benefit beyond H on validation. Do not claim a held-out or statistically significant improvement. The next geometry investigation should examine sensor-specific residual calibration and ambiguity-aware joint association, not simply increase the LiDAR weight until a desired score appears. New held-out challenge scenes remain reserved.

## Expanded GCN-TCN training (2026-12-05)

`build_expanded_gcn_dataset.py` uses the original A visual tracks/skeletons and the cached challenge A observations, with GT only as training label supervision. Three resolution siblings are deduplicated by using the 360-beam representative; no LiDAR or GT features enter GCN-TCN. Preserve 32-frame windows, six valid joints in at least 24 frames, at least 24 consistent identity/activity label frames, final-frame label, and no track gaps or mixed identity/activity labels. Training stride decreases from 16 to 8 to admit additional overlapping windows; validation stride stays 16, and the 34 prior validation windows are reproduced. This increases windows, not independent scene count.

In the existing PyCharm `experiments` project, run these scripts with the same `.venv` interpreter (CUDA PyTorch):

```powershell
.\.venv\Scripts\python.exe build_expanded_gcn_dataset.py
.\.venv\Scripts\python.exe train_expanded_gcn_tcn.py --smoke-test
.\.venv\Scripts\python.exe train_expanded_gcn_tcn.py
```

The expanded dataset directory is `results/training_dataset_expanded_v2/`; the trained run is `results/training/expanded_v2_20261205_231522_562283/`. Creation refuses to overwrite an existing dataset/run. The dataset audit, summary and feature checksums are saved alongside the tensors. The original baseline checkpoint, trainer and dataset stay intact. New training uses the same 64,995-parameter architecture, seed 2026, AdamW, class-weighted cross-entropy, batch 8, LR 0.001 and early stopping; the class weights are computed using training labels only. Model selection uses pooled validation macro-F1 then weighted loss, as previously.

| Split/domain | Windows | Walking | Standing | Sitting |
| --- | ---: | ---: | ---: | ---: |
| Original train (stride 8) | 101 | 65 | 18 | 18 |
| Challenge train (stride 8) | 32 | 32 | 0 | 0 |
| All train | 133 | 97 | 18 | 18 |
| Original validation (stride 16) | 34 | 24 | 5 | 5 |
| Challenge validation (stride 16) | 10 | 10 | 0 | 0 |
| All validation | 44 | 34 | 5 | 5 |

The challenge training windows rejected 63 track-gap, 78 pose-coverage, 19 mixed identity/label and 3 label-coverage candidates. Notably no hard-scene standing/sitting window passed; do not fabricate them or claim three-class challenge classification from walking-only windows. The new best epoch was 18, early stopping at epoch 28, training time 54.43 s, PyTorch peak allocated memory 22.20 MiB. The new checkpoint SHA-256 is `4a183a48d6ef8f0462884a6c5d57b35243f39656c121029bfa56871d1b295604`.

| Identical validation window evaluation | Original checkpoint | Expanded checkpoint |
| --- | ---: | ---: |
| Pooled accuracy (44 windows) | 63.64% | 95.45% |
| Pooled Macro-F1 | 64.74% | 92.93% |
| Original domain accuracy (34 windows) | 76.47% | 100.00% |
| Challenge walking-only accuracy (10 windows) | 20.00% | 80.00% |

The expanded checkpoint recognized 32/34 walking, 5/5 standing and 5/5 sitting in the pooled quality-filtered validation windows. Validation samples overlap within scene; no held-out generalization or statistically significant benefit is claimed.

To separate classifier improvement from missed observations, `evaluate_expanded_gcn_validation.py --run-dir results/training/expanded_v2_20261205_231522_562283` reuses fixed A/B/D3 challenge validation tracks and skeletons. Coverage-aware macro-F1 increased from 4.13% to 13.14% (A), 4.03% to 13.06% (B), and 3.93% to 13.04% (D3). On A, only 177/887 eligible person-frames have a matched action prediction; coverage 19.95% is unchanged. Standing and sitting coverage-aware recall remains zero in the challenge validation replay, so the remaining bottleneck is track continuity and valid posture observations. This is a validation-only classifier comparison, not the final fusion evaluation. Use the new candidate checkpoint consistently across methods in any later experiment after a new protocol has been frozen; retain the old checkpoint for prior comparisons.

## Occlusion recovery: ROI pose and causal gap-aware windows

The recovery experiment uses D-v2 1080 trajectories and the expanded epoch-18 GCN-TCN on the nine development families, without new test inference. It is a separate downstream experiment and does not alter original tracking or pose files.

1. Conservative online re-linking considers only new raw IDs and a recently inactive confirmed track, based on extrapolated past boxes, overlap, relative center distance, shape ratio, and an ambiguity margin. No box is generated for an unobserved frame in MOT evaluation. The train-only gap grid (0, 4, 8, 12) tied at IDF1 61.89% with zero accepted merges; zero is selected and a 4-frame ablation also had zero merges/conflicts on all development families. The identities are unchanged up to a bijective renaming. There are 49 same-ID gaps, 28 lasting 1–3 frames; gap-tolerant action windows address these without claiming tracking improvement.
2. Full-frame RTMO remains primary. Missing or inadequate (<6 valid joints) poses trigger a padded detection-ROI RTMO fallback on the original RGB image, with score threshold 0.5. Require at least six confidence-0.3 joints, majority inside the observed box, geometric consistency and no obvious duplicate competing pose. Joints outside the observed box remain masked. No GT pose or future frame fills a missing joint.
3. Gap-aware 32-frame windows begin and end on observed boxes and allow up to three consecutive and six total missing track frames. Only past observed boxes extrapolate motion during gaps, and skeleton channels are all zero (missing masks). Keep 24 adequate pose frames as the conservative candidate; 16 adequate frames is an exploratory sensitivity evaluated with the same expanded checkpoint, which was trained on >=24. Retraining on the new distribution would be a separate experiment.

```powershell
.\.venv-pose\Scripts\python.exe recover_occluded_pose.py
.\.venv\Scripts\python.exe test_occlusion_recovery.py
.\.venv\Scripts\python.exe run_occlusion_recovery.py link
.\.venv\Scripts\python.exe run_occlusion_recovery.py action
.\.venv\Scripts\python.exe summarize_occlusion_recovery.py
```

Results in `results/occlusion_recovery/`: ROI pose receipts, link selection and identity maps, action metrics, `recovery_summary.json` and comparison PNG. Validation had 1,130 observed track records; adequate poses increased from 530 to 754 (+224). Across all development data the increase was 1,743 to 2,491 (+748 of 3,461 records). Post-hoc simulator body-anchor proxy evaluation on IoU-matched validation tracks found visible-anchor coverage increased 69.88% to 82.49% and correct-within-0.2-box-height recall proxy increased 67.85% to 77.42%, while conditional localization proxy decreased 97.09% to 93.86%. These are incomplete simulator anchor proxies, not COCO pose AP. Standing adequate pose records increased from 0 to 71/157 matched standing records. Sitting had zero visible body-anchor slots among 131 matched sitting records; its posture cannot be validated or reliably recovered from the available image signal.

| Variant (same model) | Validation matched actions / 887 | Coverage | Coverage-aware macro-F1 | Wrong person attribution (conditional) |
| --- | ---: | ---: | ---: | ---: |
| Raw strict | 176 | 19.84% | 13.06% | 14.77% |
| Link strict | 176 | 19.84% | 13.06% | 14.77% |
| ROI strict | 264 | 29.76% | 14.50% | 10.23% |
| ROI gap24 | 311 | 35.06% | 17.13% | 13.83% |
| ROI gap16 (exploratory) | 378 | 42.62% | 21.85% | 16.40% |

ROI gap24 emitted 50 gap-bearing predictions (including unmatched) on validation; gap16 emitted 68. Gap16 standing recall 7.97%, sitting 0%. Candidate training-window counts retain >=24 consistent GT label matches and no mixed identity: challenge train/val at gap24 Walking 51/13, Standing 3/2, Sitting 0/0; at gap16 Walking 56/14, Standing 7/2, Sitting 0/0. These counts are an audit, not a newly trained model. Conservative gap24 improves coverage without increasing wrong-person rate relative to raw strict. Gap16 trades additional coverage for higher attribution risk and distribution shift; do not declare it final. Missing physical posture information requires independently generated partial (rather than complete) occlusion sitting/standing data or a separately justified sensor-based behavior feature, not invented joint coordinates.

## Partial Sitting, recovered skeletons and a mask-aware action head

Run `run_masked_recovery.py` from the PyCharm experiments project. It uses the existing
Webots executable and the project interpreters for CUDA detection/training and CPU RTMO.
The earlier D-v2 selection, challenge pose caches, original expanded windows and frozen
protocols are prerequisites. The entry point runs the following stages in order.

| Script | Output |
| --- | --- |
| `capture_partial_sitting.py --capture` | Seven separate development captures, native 1080-beam scans, RGB, masks, labels and visibility audits in `data/recovery_simulation/` |
| `prepare_masked_recovery.py tracking` | Shared RF-DETR detections and frozen H / D-v2 tracks for the new scenes |
| `prepare_masked_recovery.py pose` (pose interpreter) | Full-frame RTMO plus observed-box ROI fallback; reuse only for identical track files |
| `masked_recovery_windows.py` | Labelled 32-frame train and validation windows under `results/masked_recovery/` |
| `train_masked_recovery.py` | Mask-aware checkpoint and matched-data original-architecture reference, separate metrics and learning histories |
| `evaluate_masked_recovery.py` | Per-person, per-frame rolling action audit and summary for each tracker and classifier on validation |

The four training and three validation seeds have independent layouts. Five scenes use a low
shin-level blocker, and a train/validation pair uses a taller hip-side blocker. Each scene
also has a walker passing behind the chair and a standing bystander. QA counts seated frames with 1–11 of 12 body anchors visible and
both a shoulder and a hip or knee visible; at least 32 such frames and no fully hidden
frames are required. These mask-derived checks are proxies. The original heavily occluded
challenge remains a separate reporting domain.

Only the original-domain rows of the existing expanded dataset are retained. Challenge
windows are rebuilt from recovered D-v2 tracks, with the train-selected identity stitching
gap of zero. Training and rolling inference use the same causal window rule (at least 16
adequate poses, at most three consecutive or six total missing boxes). Labelled windows
additionally require 24 matched labels, a matched end frame and a single identity/action
among all matches. Strides are 8 for training, 16 for filtered validation and 1 for rolling
validation. Ground truth provides supervision and scoring only.

The original network already masks invalid joints. The new head additionally normalizes
graph aggregation over visible neighbours and feeds the 17 joint observation flags and
the observed/extrapolated box flag to the causal TCN. A matched-data reference uses the
original graph and temporal input. Both classifiers use the same windows, seed, optimizer
and validation selection. Each selected checkpoint is shared across H and D-v2. Coverage,
coverage-aware macro-F1, Sitting recall and correct identity-and-action attribution use
the same eligible person-frames. Scene and actor-frame counts should accompany results;
overlapping windows from the same scene are correlated.

The seven sequences yielded 896 seated actor-frames with partial anchor visibility.
They contributed 22 seated training windows and 14 seated validation windows. Across
all domains the Walking/Standing/Sitting window counts were 146/61/40 for training and
46/22/19 for validation. Nine training windows and zero filtered validation windows
had missing boxes. Rolling evaluation includes abstentions and track gaps.

| Validation domain | Tracker and action head | Action coverage | Coverage-aware macro-F1 | Sitting recall | Correct identity and action / eligible frames |
| --- | --- | ---: | ---: | ---: | ---: |
| Three new partial Sitting scenes | D-v2, mask-aware | 89.35% | 84.01% | 67.70% | 33.33% |
| Three new partial Sitting scenes | H, mask-aware | 89.46% | 84.12% | 67.70% | 33.45% |
| Three new partial Sitting scenes | D-v2, original architecture retrained | 89.35% | 84.77% | 76.29% | 35.62% |
| Three previous challenge scenes | D-v2, mask-aware | 42.62% | 36.17% | 0.00% | 33.93% |
| Three previous challenge scenes | D-v2, original architecture retrained | 42.62% | 39.36% | 0.00% | 35.06% |

Identity attribution uses each predicted ID's first geometrically matched simulator
person as its owner. Coverage-aware action F1 can therefore be high even when an
action is attached to a track that originally belonged to another person.

## D-v3 dual-stage tracking ablation

Reproduce the development comparison from the existing 16 challenge and partial-sitting
families (10 training, six validation). All groups consume the same verified RF-DETR
observations. Native 1080-beam scans and the frozen D-v2 weights are reused. The high-pass
candidate includes spatial terms only for eligible raw-IoU pairs with more than one
eligible candidate in the row or column, using causal track history and exclusive
cluster assignment. The actual first-stage association determines which tracks remain
for the unchanged D-v2 second-pass calculation. No new boxes or ground-truth-derived
features are introduced.

| Group | First-stage correction | Second-stage correction |
| --- | --- | --- |
| A | Original IoU | Original IoU |
| H | None | Confidence + history |
| D-v2 | None | Confidence + history + LiDAR |
| H-dual | History | Confidence + history |
| D-v3-history | History | Confidence + history + LiDAR |
| D-v3 | History + LiDAR | Confidence + history + LiDAR |

All positive history and LiDAR weights use the existing 0.60 and 0.30, respectively;
the same reliability and uncertainty compatibility rules as D-v2 are used in the
ambiguous first-stage candidates. This is a fixed-weight development ablation, with
no tuning or held-out test inference. The H and D-v2 hooks must reproduce the earlier
low-pass implementation exactly. The fixed original-architecture GCN-TCN retrained
on recovered windows is shared by all six variants. ROI pose fallback is evaluated
on each variant's actual observed boxes; identical trajectory files or pixel crops
can be reused. TrackEval measures tracking; rolling action metrics retain missing
predictions and wrong-person attribution.

```powershell
.\.venv\Scripts\python.exe run_dual_pass_ablation.py tracking
.\.venv-metrics\Scripts\python.exe run_dual_pass_ablation.py evaluate
.\.venv-pose\Scripts\python.exe evaluate_dual_pass_action.py pose
.\.venv\Scripts\python.exe evaluate_dual_pass_action.py action
```

Outputs in `results/dual_pass_ablation/`: replay receipts, trajectory files,
tracking and action comparisons, scene-wise action audits and validation chart.
The tracking latency measures replay of cached detections/clusters, excluding model
inference, sensor preprocessing and video IO; it is not an end-to-end FPS benchmark.

### Six-scene validation results

| Group | HOTA | IDF1 | ID switches | Action coverage | Coverage-aware macro-F1 | Identity and action correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 59.33% | 69.46% | 36 | 65.11% | 73.36% | 37.84% |
| H | 59.60% | 70.39% | 33 | 65.85% | 73.37% | 35.40% |
| D-v2 | 59.60% | 70.35% | 33 | 65.80% | 73.33% | 35.34% |
| H-dual | 58.78% | 71.53% | 29 | 67.05% | 71.51% | 40.68% |
| D-v3-history | 58.78% | 71.49% | 29 | 66.99% | 71.47% | 40.62% |
| D-v3 | 59.57% | 72.54% | 33 | 66.93% | 71.40% | 47.05% |

D-v3 increases IDF1 by 2.19 percentage points and joint identity/action correctness
by 11.71 points over D-v2. Its same-state high-pass assignments differ from IoU
in 14 frames and from history alone in two frames, with 443 selected high matches
receiving a nonzero LiDAR term. Relative to D-v3-history it improves IDF1 by 1.05
points and joint correctness by 6.43 points, but adds four identity switches.
Combined macro-F1 falls by 1.93 points relative to D-v2. For partial Sitting,
joint correctness increases from 35.62% to 57.73%, while Sitting recall falls
from 76.29% to 67.01%. In the older challenge domain, H-dual, D-v3-history,
and D-v3 produce identical tracking and action aggregate metrics; Sitting recall
remains zero. These fixed-weight development observations do not establish a
generalizable gain. Inspect the two first-pass LiDAR decision changes and
the added identity switches before final method selection.

## Fresh reference GCN-TCN training

Run `retrain_final_gcn.py` from PyCharm with the project's CUDA `.venv`
interpreter. Each run makes a separate verified copy of the 247 training and
87 validation windows and trains the reference classifier from initialization.
The original model and the completed D-v3 ablation retain their existing
checkpoint paths. New checkpoints and comparison receipts are stored in
`results/masked_recovery/final_retraining/<run>/`.

The 2026-12-06 run selected epoch 37 of 47, obtaining 98.85% filtered-window
accuracy and 98.89% macro-F1. Its checkpoint SHA-256, individual parameter
tensors and validation metrics exactly match the earlier reference model.
This establishes reproducibility under the current fixed training conditions;
the independent test scenes are still reserved.

## Frozen final held-out evaluation

`final_heldout_protocol.json` records the model and source hashes, association
weights, eligible scene list and prespecified scoring rules before final inference.
The selected classifier is the byte-identically reproduced reference GCN-TCN
(epoch 37). Compare all six existing ablation groups. Use three reserved challenge
families at native 1080 beams and three additional independent partial Sitting
families with seeds 13529, 24682 and 35791. These new layouts are fixed before
capture; report every family. The primary endpoint is correct identity and action
per eligible person-frame. The original development and historical held-out
results remain separate. Final test labels enter scoring after every group's
forecasts are written.

```powershell
# Freeze once; the committed protocol already exists.
.\.venv\Scripts\python.exe final_heldout_protocol.py capture
.\.venv\Scripts\python.exe final_heldout_evaluation.py detection
.\.venv\Scripts\python.exe final_heldout_evaluation.py tracking
.\.venv-pose\Scripts\python.exe final_heldout_evaluation.py pose
.\.venv\Scripts\python.exe final_heldout_evaluation.py predict
.\.venv-metrics\Scripts\python.exe final_heldout_evaluation.py score_tracking
.\.venv\Scripts\python.exe final_heldout_evaluation.py score_action
.\.venv\Scripts\python.exe final_heldout_evaluation.py report
```

Final outputs reside under `results/final_heldout/`. The capture and inference
stages validate the lock and input/output checksums before reusing completed work.

### Independent test results (2026-12-06)

The protocol was committed before inference (Git commit `4aa2a5a`).
All six families passed QA, including all 384 newly captured seated person-frames
with partial body-anchor visibility. The final set contains 684 synchronized
frames, 2,452 actor-frame annotations (2,432 visible), and 1,756 eligible
person-frames after the action-window warm-up. No resolution siblings were counted
as independent scenes. All 36 prediction and scoring receipts passed validation.

| Group | HOTA | IDF1 | IDSW | Action coverage | Coverage-aware macro-F1 | Correct identity and action |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 58.88% | 65.62% | 28 | 68.51% | 67.42% | 45.79% |
| H | 57.57% | 63.96% | 28 | 69.99% | 69.14% | 40.60% |
| D-v2 | 57.57% | 63.96% | 28 | 69.99% | 69.14% | 40.60% |
| H-dual | 60.10% | 67.97% | 30 | 71.41% | 69.64% | 41.17% |
| D-v3-history | 61.30% | 69.97% | 29 | 73.46% | 70.50% | 43.22% |
| D-v3 | 61.30% | 69.97% | 29 | 73.46% | 70.50% | 43.22% |

The dual-stage candidate improves the combined IDF1 by 4.35 percentage points
and coverage-aware macro-F1 by 3.08 points over A, but loses 2.56 points on
the prespecified primary endpoint (759/1756 correct, versus 804/1756 for A).
It matches the D-v3-history trajectory file hashes on every test scene. First-pass
LiDAR adds a nonzero term to 357 selected matches but changes zero same-state
assignments relative to history. The low-pass LiDAR term changes three same-state
decisions, all in the 24682 scene. Adding low-pass LiDAR to H-dual increases IDF1
from 67.97% to 69.97% and joint correctness from 41.17% to 43.22%.
The independent result therefore does not support an additional benefit from
the proposed first-pass LiDAR term or superior overall identity-action accuracy
over standard ByteTrack.

On the new partial-Sitting domain, D-v3 reaches 84.70% IDF1, 82.05% macro-F1,
74.91% Sitting recall and 67.24% joint correctness. A scores 73.25%, 78.60%,
67.01% and 66.55%, respectively. On the reserved challenge domain, D-v3's
joint correctness is 19.48% versus A's 25.25%; Sitting recall remains zero.
Report both domains to preserve the difference between partial visibility and severe
occlusion. These are descriptive results from six independent families, not a
statistical significance claim. Do not tune based on these test results.

## End-to-end hardware benchmark (2026-12-06)

Run the unoptimized frozen A and D-v3 pipelines sequentially on the same six
test sequences, in separate Python processes. Use the CUDA project interpreter
for RF-DETR and GCN-TCN and the frozen CPU ONNX Runtime pose interpreter for RTMO.
The persistent pose worker uses the same recovery functions. The benchmark
includes MP4 decoding, PNG reading, synchronous per-frame inference, D-v3 scan
CSV parsing and clustering, tracking with association audits, IPC, ROI recovery,
causal window construction and action classification. No prerecorded pose or
detector outputs are reused. Exclude model loading, simulator generation, live
sensor transport, rendering and writing annotated video. Warm up ten frames,
reset tracking for each of the six sequences and measure all 684 frames per
group. Report sequential throughput as frames divided by summed processing time.
The 32-frame observation window introduces a separate nominal 1.28-second
acquisition requirement at 25 FPS. The reported latency is processing latency,
not an event-to-label response delay under a live input queue.

Hardware: NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB reported capacity),
AMD Ryzen 7 7435H (8 cores, 16 threads), NVIDIA driver 591.91, PyTorch
2.7.1+cu128. RTMO uses CPU ONNX Runtime; GPU allocation covers detection and
classification. Device-wide memory includes desktop/other processes and was
sampled at 100 ms intervals through NVML.

| Group | FPS | Mean latency (ms) | Median (ms) | P95 (ms) | Peak PyTorch allocated (MiB) | Peak reserved (MiB) | Peak whole device (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 2.70 | 370.96 | 369.15 | 650.04 | 149.78 | 172.00 | 1947.66 |
| D-v3 | 2.61 | 383.20 | 299.94 | 689.49 | 149.78 | 172.00 | 1942.66 |

| Module (mean per frame) | A (ms) | D-v3 (ms) |
| --- | ---: | ---: |
| Video read and conversion | 6.85 | 6.19 |
| Scan read and clustering | 0.00 | 25.98 |
| RF-DETR detection | 71.00 | 69.47 |
| Tracking | 0.93 | 4.84 |
| RTMO + ROI + PNG IO + IPC | 286.60 | 271.39 |
| Window construction | 1.11 | 1.08 |
| GCN-TCN | 4.23 | 4.03 |

D-v3 processes the six scenes in approximately 262 seconds. With 383.20 ms
mean latency it cannot sustain the source 25 FPS in this sequential
implementation. The pose worker accounts for about 71% of mean D-v3 time.
Baseline device-wide memory before loading the models was 1589.44 MiB (A)
and 1587.81 MiB (D-v3). The small difference in total sampled peaks is not a
model memory saving. Both groups fit the 6 GB device comfortably under the
tested conditions. A preceding A run and subsequent D-v3 run constitute one
timing trial each; background load and caching can influence measurements.

All six scene checks per group exactly reproduced frozen trajectory records,
action predictions and abstentions. No evaluation thresholds or model weights
were changed. Logs, per-frame timings, memory samples and chart are stored in
`results/hardware_benchmark/`.

```powershell
.\.venv\Scripts\python.exe benchmark_end_to_end.py A
.\.venv\Scripts\python.exe benchmark_end_to_end.py D-v3
.\.venv\Scripts\python.exe benchmark_end_to_end.py compare
```

## Prediction visualization (offline)

Run `visualize_predictions.py` with the existing detector environment after the
final held-out predictions and scores are complete. The renderer joins tracking,
pose and action records by frame and raw track ID; it uses no ground-truth labels
and does not rerun inference. By default it renders both A and D-v3 for all six
scenes, plus synchronized side-by-side comparisons and frame-64 PNG snapshots.
Pose provenance is shown as full-frame, ROI fallback, or missing; absent action
decisions remain "No prediction". Track IDs and colors are method-local, not
cross-method identity correspondence.

```powershell
.\.venv\Scripts\python.exe visualize_predictions.py
.\.venv\Scripts\python.exe visualize_predictions.py --scene recovery_test_partial_sitting_13529 --group D-v3 --snapshot 80
```

Outputs are timestamped under `results/prediction_visualization/`, with a manifest
of checked source hashes and verified video properties. Export FPS follows the
original Webots recordings (25 FPS), not measured processing throughput. Use the
comparison views to illustrate both correct and failure cases, without selecting
or modifying model settings on the frozen test data.

## Regeneration and further expansion

The generator supports `train`, `validation`, and `test` layouts with different seeds, sensor poses, motion sequences, room dimensions and apparel variations. Additional worlds must pass the same capture and QA cycle before entering the dataset. All activity types in a layout include a chair, reducing a chair-presence shortcut. The built-in pedestrian mesh does not provide true independent body morphology; expand variability and class balance before formal claims. Include mixed-action transitions in a later scenario family for response-delay evaluation.

```powershell
.\.venv\Scripts\python.exe generate_webots_dataset.py --split train --replicates 2
.\.venv\Scripts\python.exe generate_webots_dataset.py --split validation
.\.venv\Scripts\python.exe generate_webots_dataset.py --split test
.\.venv\Scripts\python.exe summarize_webots_dataset.py
```

Do not tune thresholds or inspect held-out model results using the test split. Generate and QA the train/validation scenarios first. Keep repeated overlapping windows from any one video within the same split; record all configurations and model checkpoints for the A/B/C/D comparisons.
