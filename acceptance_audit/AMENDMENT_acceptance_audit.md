# Amendment: sequential acceptance audit of a transferred pavement distress detector

Fixed 8 December 2026, before any detector other than YOLOv12m (seed 0) was run through the audit below. It extends
the registered study (protocol 3.3.10, doi 10.5281/zenodo.24246355); the registered inputs, predictions and matching
rules are reused unchanged. The other detectors' recalls on these collections were computed in earlier registered
analyses, so this evaluation is pre-specified, not blind. Development used YOLOv12m seed 0 only.

## 1. Decision problem

A road agency holds every image of its network and must decide, from a labeled random sample, whether a detector
trained elsewhere reaches a recall requirement r0 on that network. Outcomes: accept; adapt early; adapt at cap;
invalid (full manual review).

## 2. Procedure (code: `audit_core.py`)

| Element | Rule | Source |
| --- | --- | --- |
| Population | Every image of the network | The agency holds all images before labeling |
| Quantity | Recall at the label-free operating threshold: matched reference boxes / reference boxes; one-to-one, same class, intersection over union >= 0.5 | Registered matching (`pdt_core.py`); PASCAL VOC, Everingham et al. (2010) |
| Operating threshold | Top floor(k N / 100) predictions of the class set over all N images; k = 152.49 (four classes), 136.69 (merged cracks), 15.80 (pothole) | Registered |
| Sampling | Images, simple random sampling without replacement | Design-based on the finite network; Stark (2010, *Chance* 23(3)) on smaller sampling units |
| Per-image score | a = m - r0 ref + r0 B in [0, B] | Recall >= r0 exactly when the mean of a >= r0 B |
| Bound B | 50 reference boxes per image. Validity assumes no image of the network exceeds B; an audited image above B ends the audit as "invalid" (full manual review) | Above the largest count in ten public collections (RDD2022 44; external maximum 29) |
| Accept test | Betting supermartingale for sampling without replacement, null recall <= r0; accept when wealth >= 1/0.05 | ALPHA (Stark 2023, *Annals of Applied Statistics* 17(1), Sections 2.2.1, 2.5) |
| Adapt-early test | Mirror test on B - a, null recall >= r0, level 0.05 | AASHTO R 9-05 (2018) Section 9.1.1.3 |
| Risk limit | 0.05 per test and per requirement level; no family-wise claim | AASHTO R 9-05 (2018) Section 9.1.1.3; ALPHA Section 3 (assertions audited separately) |
| Bet | Predictable plug-in: mean shrunk toward the null by one pseudo-draw, sample variance, lambda = d/(v + d^2) clipped to [0, 0.75/mu] | ALPHA Sections 2.3, 2.5; clip 3/4: Waudby-Smith and Ramdas (2024, *JRSS B*), recommended default 1/2 or 3/4 |
| Null mean outside [0, B] | Remaining null mean <= 0 (or drawn total above the null total): null false, test rejects; >= B: test cannot reject | ALPHA Section 2.2.1 |
| Looks | After every 5% of the network's images | NCHRP Synthesis 636 (subsets of about 5%) |
| Cap | 20% of images; no decision: adapt at cap | NCHRP Synthesis 636 (manual checks on 15-20%) |
| Requirement r0 | AASHTO R 85-18 levels 0.33, 0.60, 0.85 for merged cracks only (assumption: box recall stands in for mapped-crack share) | AASHTO R 85-18 Sections 6.4.1-6.4.3 |

## 3. Evaluation (code: `build_tables.py`, `run_full.py`)

- Detectors (26): YOLOv5s, YOLOv8s, YOLOv9s, YOLOv10s, YOLO11s, YOLOv12s (seeds 0, 42, 123), YOLOv12n and YOLOv12m (seed 0); DetectionBench public checkpoints RF-DETR nano and small, YOLO26s, YOLO26m, YOLOv8n, YOLOv8s.
- Collections (9): Ecuador, Baghdad, Beijing (four classes, merged cracks, pothole); HRP4K, Kent, PDD2026, Rome (pothole); Georgia, Turkiye (merged cracks; population = calibration and held-out images).
- Cells: r0 = true recall + d, d in {-0.15, -0.10, -0.05, -0.02, +0.02, +0.05, +0.10, +0.15} (where a test can fail; logic); the R 85 levels (merged cracks); operating-characteristic sweep r0 = 0.05 to 0.95 in steps of 0.05 (the curve's axis, not a threshold; step equal to the look interval).
- 2,000 sampling orders per cell; seed = 2026 combined with a hash of (detector, collection, class set).
- Checks: in each cell with true recall < r0, exact one-sided binomial test of "wrong-acceptance rate <= 0.05" at 0.05; the same for early adaptation where true recall > r0. Minimum orders for 80% power against 0.10: 169 (Cohen 1992 for power 0.80); every cell has 2,000.
- Reported, no targets: share accepted, adapted early, adapted at cap; images to decision (median, 90th percentile).

## 4. Additions fixed in this amendment

1. **Planning table.** The same audit without the cap, at the hardest-case cells: images to a decision against the distance between true recall and r0 (median and 90th percentile). Descriptive. Precedent for a tabulated test size: NIST Technical Note 2045 (Leber, Pibida, Enders 2019).
2. **Decision record.** One record per audit (requirement and source, risk limit, images labeled, wealth at each look, outcome), produced by `decision_record()`; the pilot audit's record is printed in the paper.
3. **Labeling time.** Images to decision multiplied by the median seconds per image measured in the pilot audit; compared with labeling 15% and 20% of the network at the same rate (NCHRP Synthesis 636).
4. **Cluster-robust fixed-sample baseline.** Simple random sample of 15% and 20% of images; ratio estimate of recall with cluster-robust (sandwich, by similarity block) variance (Hong, Lim, Bae 2026, arXiv 2606.03656); accept if the one-sided 95% lower bound >= r0 (5% from AASHTO R 9).
5. **Auditor-error sensitivity** (`noise_sensitivity.py`, run after the pilot). Error rate q = the pilot auditors' measured share of released reference boxes they did not match at intersection over union 0.5, and its one-sided 95% Wilson upper bound. Models: every box missed with probability q; only detector-missed boxes missed with probability q (the direction that inflates recall).

## 5. Baselines on the same cells (`baselines.py`)

- Agency rule: random 15% and 20% of images; accept if sample recall >= r0 (NCHRP Synthesis 636).
- Fixed audit of 800 reference boxes (400 for Baghdad, four classes), images in sampling order, Wilson one-sided 95% lower bound >= r0 (the audit size of the earlier submitted rule, experiment 3).
- The earlier submitted rule: similarity blocks in random order until 800 reference boxes (400 for Baghdad, four classes); block-clustered linearization 90% interval, accept if its lower end (one-sided 95%) >= r0.
- Cluster-robust fixed sample (Section 4, item 4).
- Reported from the registered outputs, not rerun: benchmark-setting recall; the registered label-free forecast (experiment 4, `e4_errors.csv`); prediction-powered inference (experiment 3, `e3_decisions.parquet`). Their designs differ; the paper says so.
- Not run: a Learn-then-Test threshold baseline.

## 6. Sensitivity analyses (hardest-case and R 85 cells)

B = 100 (twice the bound); clip 0.5 (the value used for sampling without replacement by Waudby-Smith and Ramdas 2024); looks every 2.5% (half the guidance subset); similarity blocks drawn with probability proportional to image count (ALPHA Section 4.2), accept test only.

## 7. Pilot audit (people)

Two authors audit YOLOv12m on Ecuador, merged cracks, at r0 = 0.33, 0.60 and 0.85, all three tests on the same images; images drawn by the frozen procedure; boxes drawn blind to the detector's boxes and without software suggestions, following the RDD2022 crack definitions (Arya et al. 2024, *Geoscience Data Journal*); a shared subset of 50 images for agreement between the auditors. Recorded: seconds per image, images to decision, decisions, agreement with released labels (box matches at intersection over union 0.5 in both directions), agreement between auditors. Decisions are compared with full-label recall.

## 8. Checks run before this amendment was fixed

- Synthetic populations of known recall (independent, clustered, dense up to 45 boxes per image, sparse), r0 at, just above and just below true recall, 2,000 orders each: no cell rejects "wrong decisions <= 5%"; the stop rule fires; the uncapped audit decides every order. (`test_synthetic.py`, `synthetic_checks.json`.)
- YOLOv12m development cells rerun with this code, 300 orders: no wrong acceptance and no wrong early adaptation in 107 cells; rates within random-order variation of the development run. (`repro_dev.py`, `repro_dev_yolo12m.csv`.)
- Per-image tables built for all 390 detector, collection and class-set combinations; largest reference count per image 29; no audit was run on them before this amendment.
