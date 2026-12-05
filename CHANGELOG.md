# Research development log

This log records implemented changes and observed results, not projected improvements. Keep the first held-out experiment immutable. Record substantive new work by date, including negative results and limitations; do not add an empty entry merely to make a daily commit.

## 2026-12-05 — Second-pass diagnostic

- Added `diagnose_second_pass.py`; verified instrumented D has the same tracks as uninstrumented D and cached inputs reproduce A on all 18 development sequences.
- Observed 299 low-confidence detections in 1,800 development frames: 257 had no remaining track, 42 had a remaining track, 15 received an eligible LiDAR cluster, 14 had a nonzero candidate cost, and 4 had a selected match with nonzero cost. This does not imply a changed association.
- 11 active second-pass frames, all in three crossing scenes; none had multiple remaining tracks. Of 27 geometry failures, 11 had nearby single-point segments filtered, 9 had one-to-one cluster conflicts, 6 had no scan return within the gate and 1 had no eligible cluster centre.
- Median footprint-to-actor-centre error: 0.163 m (GT-overlapping high detections), 0.562 m (GT-overlapping active low detections). GT centres are proxies, not exact feet.
- Added repository version control, scope exclusions and updated experiment documentation. Generated data and results remain local.
- Next: expand independently split challenge scenes and evaluate scan resolution/placement on development data only.

## 2026-12-02 — Frozen classifier and association comparison

- Trained the 64,995-parameter GCN-TCN: 59 training and 34 validation windows; best epoch 17, validation macro-F1 78.52% (quality-filtered windows).
- Froze the classifier and six independent test scenes under Baseline A. Tracking: HOTA 85.24%, IDF1 87.63%, IDSW 2, fragmentation 1. Action: matched macro-F1 24.84%, coverage-aware macro-F1 23.55%, coverage 86.34%, wrong-person attribution 19.66%.
- Implemented B (visual confidence penalty), C (fixed-weight LiDAR) and D (reliability-gated LiDAR). All four groups produced the same test trajectories and scores. No eligible LiDAR match among the four second-pass test candidate pairs; the result does not establish a fusion improvement.

## 2026-12-01 — Webots data and visual pipeline

- Generated 30 scene definitions (6 pilot, 12 training, 6 validation, 6 test), synchronized video, 2D scans, and simulator identity/activity annotations. Added structural QA, source checksums, and split-aware batch processing.
- Switched RTMO to the lossless synchronized RGB frames to address missing standing skeletons, without changing pose thresholds. Added track-to-skeleton association and labeled 32-frame windows.

## 2026-11 — Initial prototypes

- Verified RF-DETR Nano on RTX 4050 Laptop GPU; integrated ByteTrack, RTMO, motion features, GCN-TCN and Webots sensor capture. Initial results were functional checks rather than accuracy evaluations.
