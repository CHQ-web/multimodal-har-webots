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

## Regeneration and further expansion

The generator supports `train`, `validation`, and `test` layouts with different seeds, sensor poses, motion sequences, room dimensions and apparel variations. Additional worlds must pass the same capture and QA cycle before entering the dataset. All activity types in a layout include a chair, reducing a chair-presence shortcut. The built-in pedestrian mesh does not provide true independent body morphology; expand variability and class balance before formal claims. Include mixed-action transitions in a later scenario family for response-delay evaluation.

```powershell
.\.venv\Scripts\python.exe generate_webots_dataset.py --split train --replicates 2
.\.venv\Scripts\python.exe generate_webots_dataset.py --split validation
.\.venv\Scripts\python.exe generate_webots_dataset.py --split test
.\.venv\Scripts\python.exe summarize_webots_dataset.py
```

Do not tune thresholds or inspect held-out model results using the test split. Generate and QA the train/validation scenarios first. Keep repeated overlapping windows from any one video within the same split; record all configurations and model checkpoints for the A/B/C/D comparisons.
