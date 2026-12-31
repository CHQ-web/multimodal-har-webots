# Proposal aligned experiment protocol

The governing research proposal is **Simulation-Based Identity-Consistent Human Activity Recognition with Reliability-Aware Video-Virtual 2D LiDAR Fusion**, submitted 13 November 2026. The hypothesis is that reliable planar LiDAR geometry in ByteTrack's **second, low-confidence association pass** can improve identity consistency and person-level activity attribution. The primary comparison is D versus A; C versus D isolates reliability gating.

## Research conditions

| Group | Association method |
| --- | --- |
| A | Standard ByteTrack (visual baseline). |
| B | Camera-only confidence-aware association control. |
| C | Second-pass ByteTrack cost with fixed-weight LiDAR geometry. |
| D | Second-pass ByteTrack cost with reliability-gated LiDAR geometry. |
| E (optional) | D plus a track-history safeguard, evaluated separately. |

All four principal conditions must share the same detector checkpoint and input configuration, data splits, pose estimator, activity classifier, and online settings. The high-confidence association pass stays unchanged. Weak detections must be retained. No future-frame interpolation or actor ground-truth positions may influence the evaluated tracker.

## Geometry and association

1. Compute the bottom-centre box footpoint and project its camera ray to the assumed floor plane.
2. Segment single-plane LiDAR returns into clusters using only observed scan geometry.
3. Associate eligible clusters with projected detections by a geometric gate. If there is no eligible cluster, preserve the visual association.
4. For each candidate track and low-confidence detection, compute the normalized cluster-to-predicted-track ground-plane distance `C_l(i,j)`. This is distinct from detection-footpoint-to-cluster gating distance.
5. Evaluate C with fixed weight and D with `C(i,j) = C_v(i,j) + lambda * r(i,j) * C_l(i,j)`. The reliability term uses observable cluster support and temporal consistency and falls back to zero without reliable evidence. Select thresholds and weights on validation sequences before freezing tests.

`webots_lidar_geometry.py` implements steps 1–3 as a geometry-only pilot. Its initial thresholds are exploratory and must not be represented as validated test parameters. The earlier image-plane `webots_lidar_match.py` is retained as a visualization and feasibility check, not as the proposed cost.

## Dataset and evaluation

The existing `webots_walk_001` sequence is a single-person pilot, not part of a held-out formal test. Expand to six planned scenario types: walking, standing, sitting, person crossing, partial occlusion, and missing LiDAR returns. Independently vary layout, actor motion, occlusion duration, scan height, scan noise, and partial returns. Export synchronized RGB, planar LiDAR, persistent actor identity, image boxes, joint/visibility annotations, activity labels, calibration, scenario seeds, and manifests. Separate raw observations from ground truth and derived predictions. Split by scene and actor motion sequence, not individual frames or overlapping windows.

The GCN–causal TCN receives track-aligned body-scale normalized 2D joints, confidence, and missing-joint masks. Train on labelled data using cross-entropy, with class weights if needed. Keep the classifier shared when comparing association variants.

Report HOTA, IDF1, ID switches and fragmentation; per-class precision, recall, macro-F1 and confusion matrix; wrong-person activity attribution and coverage; response delay and missed transitions; end-to-end FPS and peak memory. Record configurations, checkpoints, software versions, calibrations, seeds and checksums. Do not treat geometry coverage or preliminary detection counts as accuracy or evidence that D outperforms A.

## Independent challenge extension and paired LiDAR resolution

The first frozen A/B/C/D test remains immutable. The follow-on challenge protocol is deliberately separate: 12 independently seeded motion/layout families (six train, three validation, three test), each captured at 360, 720 and 1080 beams (36 resolution-specific captures). The family, not a resolution variant or a frame, is the unit of splitting. Scenarios comprise crowded four-person crossing, four-person partial occlusion with mixed activities, and five-person degraded-LiDAR scenes with mixed activities. Sensor, room and actor movement parameters vary across families; three resolution siblings have identical visual observations, identities, calibration and motion. The degraded condition uses a documented range-noise probability model and fixed full-scan omissions; per-beam pseudorandom draws naturally differ with resolution. This design compares resolutions within both clean and degraded strata, not the causal effect of degradation between different layouts.

Structural QA and paired observation checks precede any inference. Use the development split only to compare the proportion of visible actor centers with a one-to-one nearby cluster at a fixed 0.8 m gate, mean cluster support and observed return count. These are descriptive sensor-coverage proxies using simulator annotations only for analysis, not detector/track association accuracy or proof of improvement. A future tracking comparison must reuse identical cached visual detections within a family, keep classifier and A/B/C/D association protocols fixed unless explicitly versioning a new development-only method, and reserve the new test families for a new frozen evaluation.

The second development comparison has now been completed under these fixed settings (see `WEBOTS_DATASET.md`). Report A/B once and C/D at each beam resolution; do not treat repeated resolution siblings as independent scenes. A/B/C/D are all compared using their actual trajectory and action outcomes, including abstentions. Count cases where LiDAR has usable evidence, applies a nonzero cost to the selected low-confidence match, or actually changes the second-pass assignment relative to the same-state visual cost. The preliminary result establishes mechanism activation, but D has not demonstrated an advantage over B. Further algorithm refinement should be transparent, development-only and versioned separately from these comparisons. The three new challenge test families remain untouched by model inference.

D-v2 is a separately versioned refinement with a robust causal track-history prediction, detection-dependent ground covariance and track-to-cluster association. Its H control omits LiDAR while retaining the visual uncertainty and history terms. The train-only positive-weight selection is frozen before validation evaluation; report incremental D-v2 vs H separately from D-v2 vs B/D3. The small validation IDF1 gain is attributable to H in this run, not proven incremental LiDAR benefit. Preserve all prior comparison outputs and do not infer the new challenge held-out set until a final method and classifier have been frozen.

The expanded GCN-TCN is a separate classifier candidate built exclusively from original and challenge A development observations, deduplicating resolution siblings. Preserve the old checkpoint for all historical comparisons; the new checkpoint is selected on quality-filtered validation windows only and evaluated against the old checkpoint on identical data and fixed A/B/D3 challenge validation observations. Challenge validation is walking-only at the window level, so do not infer occluded standing/sitting generalization from the pooled window score. The challenge held-out set remains untouched and final classifier/fusion protocol selection must precede test inference.

The occlusion recovery ablation independently compares unchanged D-v2 tracks, causal conservative ID re-linking, ROI pose fallback, and explicit missing-mask gap-tolerant windows. Link selection uses training IDF1; no accepted links were found. Predicted boxes during missing periods are action features only, not reported tracking detections. Report both coverage-aware HAR and wrong-person attribution: more emitted predictions alone are not evidence of improvement. Fully occluded posture is an observation limitation; do not impute annotation-derived joints, and retain gap16 as exploratory until a matching training protocol is assessed.

## Separate SAFER development workflow (2026-12-14)

Use only subjects from the official SAFER training list for classifier development. Assign all recordings of each subject to one split before building windows. Reserve the official test subjects and household recordings for independent evaluation. Keep JRDB sensor observations within their own synchronized sequences. The frozen Webots experiments and their reported scores remain unchanged.

Use the same manifest, pose backend and extracted windows for all arms of a classifier comparison. Record the manifest hash, runtime provider and frame handling method. Count labelled intervals and accepted 32-frame windows separately. The CPU and CUDA paths use separate output directories. The short [input checks](REAL_DATA_PREPARATION.md#视频解码与图像传递) establish compatibility on the inspected samples only. A throughput comparison requires timing equivalent sequences under matched conditions.

### SAFER input benchmark (2026-12-15)

Use two H.264 training clips at 25 Hz. For each clip, compare identical spans of 120 consecutive frames after warm-up. Report the median of three timed runs per method. Separate decoding to device memory, transfer to host memory and preparation of 1280 × 720 BGR images. Check timestamps during each run and compare the prepared image hashes outside the timed region. Compare each conversion method against its own round's OpenCV baseline.

The benchmark excludes detection, tracking and pose estimation. Keep these timings separate from the frozen Webots throughput measurements. The skeleton browser displays the annotation associated with each window. Its labels cannot be counted as predictions.

### Real-data development comparisons (2026-12-16)

Keep the original Webots conditions and first held-out results fixed. The following group letters are local to each development experiment.

- **SAFER classification.** A and B use the reference and masked classifiers. C and D train the same respective architectures from scratch with per-window deletion probabilities drawn uniformly from 0 to 0.4. Match subject splits, training batch order and seeds. Choose checkpoints by validation Macro-F1 on the original windows, breaking ties by lower loss.
- **SAFER robustness.** Keep motion fixed. Evaluate 0% once and remove 10%, 20%, 30%, 40% and 50% of visible window-frame-joint entries using nested masks shared by all four models for each seed from 2026 through 2030. Zero all four joint channels. Report the mean and sample standard deviation over masks. Overlapping windows may use different masks for the same frame. These repeats quantify mask variability only.
- **MOT and Semantic2D pose recovery.** A uses full-frame poses, B adds crop recovery, and C applies spatial checks to the shared crop candidates. Keep the original track observations as the denominator and count poses with at least six valid joints. Inspect disagreements on the same frame and ID. Keep coverage, identity accuracy and action recognition separate.
- **Semantic2D geometry.** Evaluate floor-contact proxies separately from tracking. Preserve the original labels and report post hoc corrections separately. No cross-dataset time alignment or person matching is assumed.

### Additional development comparisons (2026-12-17)

These comparisons retain the original Webots protocol and frozen test results.

- **SAFER.** Use the same subject-separated validation windows for all replays. Distinguish retrained single-input models from disabling a branch after training. Report simulated feature outages separately from observed occlusion. Match the graph encoder design, data order, augmentation and checkpoint selection rule for the temporal comparison.
- **MOT.** Compare detections on MOT17-02, MOT17-11 and MOT20-01. Use one-to-one frame matching at IoU 0.50 and report confidence 0.50 as the primary detection point. Keep the ByteTrack input floor at 0.10 for the main comparison. Treat other floors as exploratory. Frame-level track box scores cannot establish identity continuity.
- **Second-round inputs.** Preserve the published train and test lists. Restrict DarkAct extraction to the three selected RGB training categories. Check stable activity boundaries and usable joint coverage before counting training windows. Keep the UP-Fall source frame clock separate until timing is verified. Never combine independent camera views across split boundaries.

### Real-data development checks (2026-12-18 and 2026-12-19)

These checks are separate from the frozen Webots experiments.

- **Action recognition.** Keep the original UP-Fall frame order and record the estimated clock derived from nominal trial duration. Resample causally for the [combined development set](FUSION_V2.md). Compare I+, J2 and J3 on paired outage masks and average the 30 conditions within each seed before reporting variation across seeds. Measure transition timing on annotated SAFER events.
- **LiDAR association.** Match L8 and L11-D on the same pose observations. Keep semantic beam labels out of the input features. Report the fraction of accepted observations separately from the fraction of scored returns labelled as people.
- **Joint windows.** Keep overlapping track histories together. Separate pending floor reviews and excluded lobby windows from the development split. Report results with visual fallback separately from the subset where both methods have at least 16 valid samples out of 32 each. Report class counts before interpreting differences. Both development splits come from the same lobby recording.

### Seated activity development checks (2026-12-20)

- Preserve the earlier lobby split and the frozen Webots results. Keep reviewed floor windows separate. For cross-floor learning, derive training targets only from the source floor. Use target-floor beam labels only for scoring frozen decisions.
- Distinguish scan availability, coverage, semantic support for a person and evidence that a return belongs to the tracked person. Report missing references separately. Keep the frame 1960 reference unknown. Report rejections alongside reductions in false matches.
- Inspect candidate images for furniture, truncation and crossed legs. Count distinct source intervals once and group fragments of a single participant together. For XRF55 scene 1, restrict development to trials 01–14. Check the stable prefix of action 37 before assigning Sitting. Keep RGB-only candidates separate from paired sensor evaluations.

### External Sitting evaluation (2026-12-21)

For the A/F/I/J3 diagnostic replay, keep the previous input hash and reproduce the original A and J3 logits. Use the F weights and I gate referenced by that same J3 configuration. Count newly incorrect and corrected predictions on paired windows, including the subset in which no missing joint had a prior observation.

Compare the frozen 2026-seed GCN-TCN A and J3 classifiers on identical 25 Hz inputs. Count each XRF55 trial once. Divide the number of predictions for each class by all 112 seated windows. Report paired subject-level comparisons alongside pooled recall, and resample participants jointly when estimating intervals. Use the four other J3 checkpoints for sensitivity analysis only. Leave the original three-class test sets and the model selection rules unchanged.

### Exploratory F diagnostics

Replay archived training masks and compare frozen A, C, E and F on the same seated windows. Hold the joints fixed when replacing the box source. Separate pose normalization from motion channels and pair each perturbation with the unmodified prediction. Check direction and size changes against three-class validation, including Standing mistaken for Sitting. Treat this cohort as development data for future model changes. See [F diagnostics](XRF55_F_DIAGNOSIS.md).

### F0–F3 feature ablation

Use archived F as F0 for seed 2026. F1 zeros the width and height inputs in training and inference. F2 horizontally reflects half the training windows in expectation, with a consistent flip across all 32 steps, left/right joint permutation and horizontal velocity reversal. F3 combines both transformations. All four retain the same box-based skeleton normalization, architecture, sample order and pre-reflection dropout masks over shared epochs.

Select by clean combined validation Macro-F1, breaking ties by lower loss. Report epoch 10 separately. Compare external Sitting recall, Standing false positives on validation and validation Macro-F1. For random joint loss average five masks per level and five nonzero levels. For contiguous skeleton loss average 18 full, upper and lower outages. Keep box-only and simultaneous outages separate. XRF55 labels are excluded from training and checkpoint selection. No LiDAR or held-out data enter this diagnostic.

### V0–V7 visual input sensitivity on the reviewed Semantic2D floors

This development diagnostic is separate from the frozen Webots comparisons. Replay the 121 reviewed floor windows using the same five M10 seeds. Apply one deterministic image transform to RTMO only, before the full-frame and fallback crop passes. Preserve RF-DETR boxes, ByteTrack identities, camera times, P4 acceptance and segmentation, M10 weights and the original gated L8 evidence. Allow pose-to-track matching and crop recovery to respond to the changed image. Require original-image skeleton agreement within 1e-6 and identical P4 and M10 decisions before interpreting differences.

Count native camera exposures once per scene, track and frame. Report full-frame and recovered coverage at six visible joints, individual joint coverage at score 0.30, and short-term interpolation residuals on identical visible triples. Compare class recalls, both walking/standing errors, coverage and Macro-F1 including abstentions. Five predictions for one window are repeated measurements of the same example. No joint ground truth, held-out data, MHI features, training or threshold selection enter this comparison. See [V0–V7 details](SEMANTIC_VISUAL_DEPENDENCY.md).

### Semantic2D Q0–Q3 development diagnostics

Fit walking vs standing heads on the reviewed lobby training split. Check eligible support and abstentions separately from conditional performance on lobby validation and the two floors. Compare the same windows before interpreting paired surfaces or motion history features. Raw scan semantics enter only post-hoc QA. Use Sitting as a separate coverage check. The Q1-first fallback and feature subsets are exploratory.

For pose warning use complete tracked observations, training on one floor and validating on the other in both directions. Compute predictors from the current and earlier frames only. Evaluate one- and three-frame horizons, event-level advance notice and frame-level false alarms. Treat the stricter threshold as exploratory. These diagnostics leave frozen activity decisions unchanged. See [Q results](SEMANTIC_Q.md).

## R0–R5 predictive visual reliability

Replay M10 and five replacements on the same reviewed windows, frozen seeds, track segments and output eligibility. Check instantaneous versus predictive weighting, then separately cross short pose memory with Q1-first radar substitution. Report both directions of Walking–Standing confusion, Sitting recall, coverage, paired corrections and losses. Keep abstentions in the denominators. Inspect the change in class scores even when labels agree.

Measure synchronized device time on isolated post-extraction windows. Use SAFER switches separately for a visual-only transfer control. No synchronized labelled switch boundary is available in the reviewed Semantic2D sequences. Preserve the independent test split and require identical outputs from two full development runs. See [R results](SEMANTIC_R.md).

## S0–S5 gait and motion reliability

Keep M10, the five K3 seeds and P4 routes fixed. Compare smoothing, local background compensation, bilateral gait and robust world-frame laser displacement individually against S0 and then jointly. Fit the two new binary heads solely on the lobby training tracks. Allow three-class decisions to change. Audit paired gains, new errors, Sitting losses and the common-support subset. Report separate optical flow cost, synchronized post-extraction inference time and SAFER switch delays without radar. The restriction to Walking–Standing swaps was explored after observing S3 and requires independent replication. See [S results](SEMANTIC_S.md).

## T0–T5 hierarchical recognition and gait gating

Reproduce S0, S3 and the restricted correction policy on the same windows. Train the Sitting branch on lobby training tracks alone. Use leave-one-track-out cue correctness for gate supervision. Compare the learned gait weight with both 0.5 and the training mean, then adjust the existing radar term separately. Distinguish corrected swaps from wrong Sitting decisions. Report early post-rise labels, paired resampling by scene and track, and both confirmation and computational latency. Keep the independent test split unused. See [T results](SEMANTIC_T.md).

## U0–U5 sit-to-stand release

Freeze T4 and reconsider only Sitting outputs. Train release and direction heads on subject-disjoint SAFER training data. Compare hip velocity, knee extension, torso and box-height changes, joint features and adaptive release. Count confirmation from the first Standing label through the third consecutive correct step. Report the mean, per-event latency, 300 ms attainment, early Standing, post-confirmation reversals and short pose outages separately. Verify Sitting retention and walking versus standing on the same Semantic2D development windows. See [U results](SEMANTIC_U.md).

## V0–V5 rise completion

For the [event 15 follow-up](EVENT15_DIAGNOSIS.md), verify original timestamps, tracking boxes and joint masks before replay. Compare K3-only input changes with full-pipeline changes. Keep annotation-relative timing separate from sample-relative timing. Boundary-dependent masking is offline attribution only.

Match U2 on every replay before comparing five causal variants. Count a success only if there was no Standing in the available 1–6 pre-boundary steps and the third consecutive correct Standing occurs within 300 ms. Keep every trial in the denominator. Count Walking in the first eight post-boundary steps separately from the earlier getting-up controls. Check direct departures into walking, paired reversals, pose interruptions, stable clips and frozen T4 decisions. Report paired changes by event because seeds reuse the same recordings. See [V results](SEMANTIC_V.md).

## W0–W5 box motion reliability

Reproduce V5 before changing displacement inputs. Use only observations inside each trailing window and preserve routing, pose masks and independent radar evidence. Compare jump removal, torso agreement, confidence weighting, decay and a final decision check. Pair all seeds by event, distinguish annotation and sample clocks, and count premature predictions, reversals, late departures, stable walking and pose outages. Event 15 informed the design and remains a diagnostic case. See [W results](SEMANTIC_W.md).

## X0–X5 post-confirmation stability

Anchor relapse counts to W4's original confirmation time. Require three consecutive unmodified Standing outputs before any hold. Compare fixed and adaptive release with and without the history reliability condition. Measure genuine departures, pose outages and stable controls. Keep continuous recordings separate from overlapping event clips. Report the torso condition as a post-hoc check. See [X results](SEMANTIC_X.md).

## Cross-person and cross-scene stability

Freeze W4, X3, X5 and the exploratory torso guard before external replay. Separate the design subject and the recording used to review false holds. Use one new XRF55 take per available development subject, and visually check MSR rises and genuine walking intervals. Compare the same five seeds with clean input and eight missing pose steps around the upright boundary. Report full 32-step and shorter 20-step follow-up separately, with a one-source-frame timing sensitivity check. Count people, events and seed repetitions separately. Keep losses on real Walking and missed confirmations visible. See [cross-scene results](CROSS_RISE.md).

## Y0–Y5 recovery reliability

Compare frozen W4 with a two-step standing hold on observed pose return, confidence alone, normalized geometry change alone, either signal and a directional displacement override. Protect only after three raw standing votes on a continuous track. Score the same W4 follow-up and report early votes, timing and genuine walking losses. Use eight missing steps as the primary development perturbation and four and twelve as external sensitivity checks. Report clean streams separately. See [Y results](SEMANTIC_Y.md).

## Z0–Z5 joint memory and temporal classification

Keep the trained J3 weights, tracking inputs, motion gate and downstream heads fixed. Compare original retention, unit retention, no carried joints, hard removal of gap contributions, adaptive attenuation and a selective override. Align by the original confirmation and also inspect each arm's own confirmation. Report initial classification, intermediate decisions, real walking losses and response costs. Keep post-hoc checks on selected errors separate from the main experiment. See [Z results](SEMANTIC_Z.md).

## AA0–AA5 gait continuity

Change only the gait term in T4. Compare 240 and 480 ms gap limits, the latest qualifying continuous segment, a four-step hold, adaptive decay and a motion veto. Keep the original source clock and deduplicate observations. Score all available development rises with a common confirmation point and each arm's own confirmation. Measure true walking recall and time to depart separately. Report the 47 selected Z errors as a diagnostic subset and show both shorter and longer gaps. See [AA results](SEMANTIC_AA.md).
