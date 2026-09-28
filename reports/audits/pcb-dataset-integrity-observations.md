# PCB Dataset Integrity Audit

## Scope

This report consolidates the structural annotation audit and the cross-split leakage audit for the YOLO PCB defect dataset. It records what was measured, how the findings affect the existing model results, and the steps required before the next model comparison.

The dataset contains six classes: `open`, `short`, `mouse_bite`, `spur`, `spurious_copper`, and `missing_hole`.

## Dataset Inventory

| Split | Images | Label files | Bounding boxes | Boxes per image |
|---|---:|---:|---:|---:|
| Train | 6,372 | 6,372 | 17,721 | 2.78 |
| Validation | 1,511 | 1,511 | 4,042 | 2.67 |
| Test | 2,233 | 2,233 | 6,437 | 2.88 |
| **Total** | **10,116** | **10,116** | **28,200** | **2.79** |

## Structural Annotation Audit

| Check | Result | Observation |
|---|---:|---|
| Image-label mismatches | 0 | Every image has a corresponding label file and vice versa. |
| Unknown class IDs | 0 | All annotations use the expected six classes. |
| Malformed annotation lines | 0 | Every parsed detection annotation follows the five-value YOLO format. |
| Duplicate boxes | 0 | No exact duplicate box annotations were found within label files. |
| Physically empty label files | 0 | The dataset contains no confirmed clean negative images. |
| Boundary warnings | 58 | Every warning has an overflow of approximately `0.0000005`. |
| Genuine invalid boxes | 0 | All boundary findings fall within the configured rounding tolerance. |

The 58 boundary findings are conversion-rounding artifacts at image edges. They should not be deleted or manually changed. When the rounding tolerance is applied, all 28,200 annotations are accepted.

The files initially reported as having no strictly valid boxes are not clean negatives. Their boxes were excluded only by the strict boundary comparison.

## Class Distribution

| Class | Train | Validation | Test | Combined |
|---|---:|---:|---:|---:|
| `open` | 2,960 | 679 | 1,150 | 4,789 |
| `short` | 2,254 | 522 | 875 | 3,651 |
| `mouse_bite` | 3,432 | 804 | 1,306 | 5,542 |
| `spur` | 4,005 | 900 | 1,434 | 6,339 |
| `spurious_copper` | 2,678 | 589 | 921 | 4,188 |
| `missing_hole` | 2,392 | 548 | 751 | 3,691 |
| **Total** | **17,721** | **4,042** | **6,437** | **28,200** |

The largest-to-smallest class ratio is approximately 1.74. This is moderate imbalance and does not explain the model errors by itself. `spur` and `mouse_bite` remain difficult despite having many training examples.

The test split contains a smaller proportion of `missing_hole` instances than train and validation, but the overall class distributions are reasonably similar.

## Cross-Split Leakage Audit

| Check | Result | Interpretation |
|---|---:|---|
| Exact duplicate pairs across splits | 9 | Confirmed leakage |
| Images in exact duplicate clusters | 12 | Require label-consistency review |
| Perceptual near-duplicate candidates | 63,443 | Candidate set; not all are true duplicates |
| Images involved in near-duplicate pairs | 4,398 | 43.5% of dataset images |
| Filename or source groups crossing splits | 248 | Confirmed grouping failure |
| Images represented by leaking source groups | 1,946 | At least 19.2% of dataset images |

### Exact Duplicates

The nine exact duplicate pairs belong to three SHA-256 clusters.

| Split relationship | Pairs |
|---|---:|
| Train-test | 6 |
| Train-validation | 3 |
| Validation-test | 0 |

The exact duplicates are TDDPCB images. Differently named images have identical file bytes across splits. Their corresponding annotations must be compared because identical images with different labels would create both leakage and contradictory supervision.

### Augmentation Leakage

The filename audit identified 238 canonical TDDPCB variant groups crossing split boundaries, covering approximately 560 images. Original images and their 90-degree or 270-degree rotations are present in different splits.

Example group:

```text
train: tddpcb_rotation_270_light_01_missing_hole_01_2_600.jpg
val:   tddpcb_light_01_missing_hole_01_2_600.jpg
test:  tddpcb_rotation_90_light_01_missing_hole_01_2_600.jpg
```

This is confirmed leakage. Augmented copies of one source image must remain in the same split, and preferably augmentation should be generated only after the original images have been split.

### PCB Template Leakage

All ten detected HRIPCB board identifiers occur across train, validation, and test. These groups cover 1,386 images.

| Finding | Result |
|---|---:|
| HRIPCB board groups crossing splits | 10 |
| Images in those groups | 1,386 |
| Splits affected | Train, validation, and test |

Even when two images contain different defects, repeated PCB layouts allow the model to learn board-specific backgrounds and component arrangements. The evaluation therefore does not fully measure generalization to unseen PCB designs.

### Perceptual-Hash Candidates

| pHash distance | Candidate pairs |
|---:|---:|
| 0 | 51,391 |
| 2 | 9,129 |
| 4 | 2,923 |
| **Total** | **63,443** |

| Source pair | Candidate pairs |
|---|---:|
| TDDPCB-TDDPCB | 44,806 |
| HRIPCB-HRIPCB | 17,560 |
| DSPCBSD-DSPCBSD | 1,060 |
| DeepPCB-DeepPCB | 13 |
| DeepPCB-DSPCBSD | 4 |

The pHash total must not be interpreted as 63,443 confirmed duplicate pairs. Large PCB backgrounds dominate perceptual hashes while defects occupy small regions. The result nevertheless supports source-level splitting because many images share nearly identical board layouts.

## Bounding-Box Size Audit

Box dimensions were projected to the 640-pixel model input. Small boxes have an area below 32 by 32 pixels, medium boxes are below 96 by 96 pixels, and the remaining boxes are large.

| Split | Small | Medium | Large |
|---|---:|---:|---:|
| Train | 48.98% | 47.54% | 3.48% |
| Validation | 47.48% | 49.01% | 3.51% |
| Test | **41.71%** | 55.52% | 2.77% |

The test split contains fewer small defects than train and validation. It is therefore somewhat easier with respect to object size, which can contribute to optimistic test performance.

### Small-Object Rates for Key Classes

| Class | Train | Validation | Test | Observation |
|---|---:|---:|---:|---|
| `mouse_bite` | 52.39% | 53.86% | 47.63% | Frequently small and difficult to distinguish from `open` |
| `spur` | 54.81% | 55.89% | 48.88% | Frequently small and confused with `spurious_copper` |
| `missing_hole` | 76.13% | 72.26% | 71.37% | Very small but visually distinctive |

The weak `mouse_bite` and `spur` results are consistent with their small dimensions and visual similarity to other classes. The strong `missing_hole` result shows that size alone is not the limiting factor.

## Effect on Existing Model Results

The previous YOLO11n, YOLO12n, and YOLO26n experiments remain useful for comparing training behavior and implementation cost. They should not be treated as reliable estimates of performance on unseen PCB designs.

The main limitations are:

1. Exact images appear across split boundaries.
2. Original and rotated images appear in different splits.
3. HRIPCB board templates occur in all three splits.
4. The test split contains fewer small defects than train and validation.
5. The dataset has no confirmed clean negative images for measuring false alarms.

The combination of template leakage and an easier test-size distribution can inflate evaluation metrics. The amount of inflation cannot be determined without rebuilding the splits and retraining the models.

## Required Remediation

### 1. Freeze the Current Dataset

- Preserve the existing dataset and manifests as an immutable historical version.
- Do not overwrite the current split while constructing the replacement.
- Record a dataset version identifier, creation date, and source list.

### 2. Establish Canonical Source Groups

| Dataset source | Required grouping rule |
|---|---|
| TDDPCB | Original image plus every rotation, crop, and derived variant |
| HRIPCB | Entire PCB board or template identifier |
| DeepPCB | Original paired board or template identifier |
| DSPCBSD | Original board, acquisition sequence, or source identifier |

Filename heuristics should produce a proposed group manifest, followed by manual review of uncertain DeepPCB and DSPCBSD groups.

### 3. Reconcile Exact Duplicates

- Compare the labels for all 12 images in the exact duplicate clusters.
- If image bytes and labels are identical, retain one canonical source record.
- If image bytes are identical but labels differ, inspect the source annotations and resolve the contradiction.
- Preserve a correction log rather than silently deleting files.

### 4. Rebuild the Split

- Split canonical source groups, not individual images.
- Place every member of a group into exactly one split.
- Use a deterministic, recorded random seed.
- Keep class distributions and small-object rates reasonably aligned.
- Create augmentation only for the training split after group assignment.
- Do not generate augmented validation or test images.

A 70/15/15 train-validation-test ratio is suitable if it provides enough distinct source groups per class. Group independence takes priority over matching the ratio exactly.

### 5. Add Clean Negative Images

- Add defect-free PCB images from comparable acquisition conditions.
- Include clean images in validation and test.
- Report false positives per clean image and the clean-board rejection rate.
- Keep negative boards grouped by their source PCB or acquisition session.

### 6. Validate the Replacement Dataset

The replacement split should meet all of the following acceptance criteria:

| Criterion | Required result |
|---|---:|
| Image-label mismatches | 0 |
| Malformed annotations | 0 |
| Genuine invalid boxes | 0 |
| Exact duplicate files across splits | 0 |
| Canonical source groups across splits | 0 |
| Training augmentations in validation or test | 0 |
| Clean negative images | Present |
| Dataset manifest and split seed | Recorded |

Perceptual-hash candidates may remain between genuinely different boards or defect instances. They should be sampled visually and documented rather than automatically removed.

## Model Evaluation After Remediation

After the replacement dataset passes the integrity checks:

1. Pin one Ultralytics version for every training and validation run.
2. Retrain YOLO12n and YOLO26n from their official pretrained checkpoints.
3. Use the same image size, seed, augmentation policy, and maximum epochs.
4. Select checkpoints and confidence thresholds using validation data only.
5. Repeat the finalists with three random seeds.
6. Evaluate the selected configuration once on the locked test set.
7. Report recall, mAP50-95, per-class metrics, false positives per clean image, and inference time.
8. Run the 640-versus-960 resolution study only after establishing the corrected 640-pixel baseline.

Training beyond 100 epochs is not a priority. The earlier runs reached their best checkpoints near epoch 88, while the dataset audit identified larger sources of uncertainty than training duration.

## Ordered Next Steps

| Order | Task | Deliverable |
|---:|---|---|
| 1 | Build canonical source-group rules | Source-group manifest CSV |
| 2 | Review exact duplicate clusters | Duplicate-resolution log |
| 3 | Review DeepPCB and DSPCBSD grouping | Approved grouping rules |
| 4 | Generate grouped replacement split | New split manifest and seed |
| 5 | Add clean negative boards | Negative-image inventory |
| 6 | Re-run structural and leakage audits | Audit reports with zero confirmed cross-split leakage |
| 7 | Train corrected 640-pixel baselines | YOLO12n and YOLO26n checkpoints |
| 8 | Calibrate confidence on validation data | Selected operating threshold |
| 9 | Evaluate the locked test set | Final baseline report |
| 10 | Compare 640 and 960 input resolution | Controlled resolution study |

## Source Artifacts

- `notebooks/pcb_dataset_structural_audit.ipynb`
- `notebooks/pcb_dataset_leakage_audit.ipynb`
- `reports/experiments/yolo-nano-50-vs-100-epochs.md`
- Structural audit exports: `split_summary.csv`, `class_distribution.csv`, `annotation_issues.csv`, and `image_label_pairing_issues.csv`
- Leakage audit exports: `audit_summary.csv`, `image_inventory.csv`, `exact_duplicate_pairs.csv`, `near_duplicate_candidates.csv`, `source_group_candidates.csv`, `bbox_size_records.csv`, `bbox_size_summary.csv`, and `bbox_class_summary.csv`
