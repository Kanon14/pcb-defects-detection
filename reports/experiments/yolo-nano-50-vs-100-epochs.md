# YOLO Nano PCB Defect Detection Experiments

## Experiment Scope

This report compares YOLO11n, YOLO12n, and YOLO26n models trained for PCB defect detection. The 50-epoch experiment evaluated all three models, while the 100-epoch follow-up retained YOLO12n and YOLO26n.

All reported evaluation metrics were measured on the same held-out test split:

| Dataset property | Value |
|---|---:|
| Test images | 2,233 |
| Test instances | 6,437 |
| Classes | 6 |
| Input resolution | 640 px |

The defect classes are `open`, `short`, `mouse_bite`, `spur`, `spurious_copper`, and `missing_hole`.

## Overall Test Results

| Model | Epochs | Parameters | Precision | Recall | mAP50 | mAP75 | mAP50-95 | Inference (ms/image) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 50 | 2,591,010 | 0.9220 | 0.8755 | 0.9329 | 0.6827 | 0.6039 | 4.14 |
| YOLO12n | 50 | 2,569,218 | 0.9226 | 0.8854 | 0.9355 | **0.6859** | **0.6083** | 5.51 |
| YOLO26n | 50 | 2,506,140 | 0.9239 | 0.8897 | 0.9364 | 0.6675 | 0.5971 | 3.78 |
| YOLO12n | 100 | 2,569,218 | 0.9229 | **0.8982** | **0.9394** | 0.6833 | 0.6062 | 5.79 |
| YOLO26n | 100 | 2,506,140 | **0.9255** | 0.8945 | 0.9373 | 0.6833 | 0.6026 | **3.63** |

Bold values identify the best result in each metric across the listed experiments. Inference timing should be treated as an approximate Colab GPU measurement rather than a hardware-independent benchmark.

## Effect of Increasing the Epochs

### YOLO12n: 50 to 100 Epochs

| Metric | 50 epochs | 100 epochs | Change |
|---|---:|---:|---:|
| Precision | 0.9226 | 0.9229 | +0.0003 |
| Recall | 0.8854 | 0.8982 | **+0.0129** |
| mAP50 | 0.9355 | 0.9394 | +0.0039 |
| mAP75 | 0.6859 | 0.6833 | -0.0026 |
| mAP50-95 | 0.6083 | 0.6062 | -0.0020 |
| Inference time | 5.51 ms | 5.79 ms | +0.28 ms |

YOLO12n gained recall and mAP50, meaning it detected more defects at the more permissive IoU threshold. However, mAP75 and mAP50-95 decreased slightly. The additional training therefore improved detection coverage but did not improve strict localization quality.

### YOLO26n: 50 to 100 Epochs

| Metric | 50 epochs | 100 epochs | Change |
|---|---:|---:|---:|
| Precision | 0.9239 | 0.9255 | +0.0015 |
| Recall | 0.8897 | 0.8945 | +0.0048 |
| mAP50 | 0.9364 | 0.9373 | +0.0009 |
| mAP75 | 0.6675 | 0.6833 | **+0.0158** |
| mAP50-95 | 0.5971 | 0.6026 | **+0.0055** |
| Inference time | 3.78 ms | 3.63 ms | -0.15 ms |

YOLO26n benefited more consistently from the longer training. Its strongest improvement was at mAP75, indicating better bounding-box localization. Nevertheless, its final mAP50-95 remained slightly below both YOLO12n checkpoints.

## Per-Class mAP50-95

| Model | Epochs | Open | Short | Mouse bite | Spur | Spurious copper | Missing hole |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 50 | **0.6104** | 0.5715 | **0.5837** | 0.5604 | 0.6879 | 0.6093 |
| YOLO12n | 50 | 0.6059 | **0.5794** | 0.5773 | 0.5646 | **0.7151** | 0.6073 |
| YOLO26n | 50 | 0.5998 | 0.5759 | 0.5656 | 0.5494 | 0.6893 | 0.6026 |
| YOLO12n | 100 | 0.6008 | 0.5806 | 0.5714 | **0.5681** | 0.6906 | 0.6257 |
| YOLO26n | 100 | 0.6021 | 0.5734 | 0.5596 | 0.5513 | 0.6961 | **0.6330** |

### Per-Class Change From 50 to 100 Epochs

| Class | YOLO12n change | YOLO26n change |
|---|---:|---:|
| Open | -0.0051 | +0.0024 |
| Short | +0.0012 | -0.0025 |
| Mouse bite | -0.0058 | -0.0060 |
| Spur | +0.0036 | +0.0019 |
| Spurious copper | **-0.0245** | +0.0069 |
| Missing hole | **+0.0184** | **+0.0305** |

The largest shared improvement was for `missing_hole`. Both models regressed on `mouse_bite`, which remains one of the more difficult classes. YOLO12n's reduction in `spurious_copper` performance accounts for much of its small aggregate mAP50-95 decrease.

## Confusion-Matrix Summary

The following counts use the operating point applied when Ultralytics generated each confusion matrix.

| Model | Epochs | Correct detections | Missed objects | Class swaps | Unmatched predictions |
|---|---:|---:|---:|---:|---:|
| YOLO12n | 50 | 5,813 | 491 | 133 | 797 |
| YOLO12n | 100 | **5,867** | **439** | **131** | **695** |
| YOLO26n | 50 | 5,823 | 463 | 151 | 765 |
| YOLO26n | 100 | **5,852** | **435** | **150** | **692** |

Increasing the epochs reduced missed objects and unmatched predictions for both models. The most prominent remaining class confusions were:

- True `mouse_bite` objects predicted as `open`.
- True `spur` objects predicted as `spurious_copper`.
- Some `spur` and `short` confusion, especially for YOLO26n.

## Training Observations

| Model | Epochs completed | Approximate duration | Auto batch size | Best checkpoint epoch | Peak validation mAP50-95 |
|---|---:|---:|---:|---:|---:|
| YOLO12n | 100 | 4.22 hours | 17 | 88 | 0.5894 |
| YOLO26n | 100 | 4.09 hours | 22 | 88 | 0.5933 |

- Both runs completed all 100 epochs rather than stopping early.
- Training and validation losses continued to decline, so there was no obvious loss divergence.
- Both models selected their best checkpoint near epoch 88.
- Improvements became small during the final part of training, indicating diminishing returns.
- The reported test results use `best.pt`, not `last.pt`.

## Library-Version Limitation

The software versions were not fully controlled across training runs:

| Experiment | Ultralytics version |
|---|---:|
| YOLO11n 50 epochs | 8.4.154 |
| YOLO12n 50 epochs | 8.4.155 |
| YOLO26n 50 epochs | 8.4.155 |
| YOLO12n 100 epochs | 8.4.158 |
| YOLO26n 100 epochs | 8.4.160 |
| 100-epoch checkpoint validation | 8.4.154 |

Library changes are a plausible source of some small metric differences, but the available results do not prove causation. Model initialization, GPU execution, automatic batch selection, and training randomness can also create small differences. Future comparison notebooks should pin the same Ultralytics version for training and validation.

The auto-selected batch sizes remained consistent within each model between the 50- and 100-epoch experiments: 17 for YOLO12n and 22 for YOLO26n. This reduces one potential source of variation in the epoch comparison.

## Model Selection

| Requirement | Recommended checkpoint | Reason |
|---|---|---|
| Highest strict localization accuracy | YOLO12n 50 epochs | Highest mAP75 and mAP50-95 |
| Highest defect recall | YOLO12n 100 epochs | Highest recall and mAP50 |
| Fastest inference | YOLO26n 100 epochs | Lowest measured inference time with improved 100-epoch accuracy |
| Balanced speed and accuracy | YOLO26n 100 epochs | Approximately 2.5M parameters, 3.63 ms inference, and 0.6026 mAP50-95 |

Both 100-epoch models reached a peak F1 score of approximately 0.91. The test-set F1 curves peaked near confidence 0.406 for YOLO12n and 0.428 for YOLO26n. These values are diagnostic only: a deployment confidence threshold should be selected using the validation set and then evaluated once on the untouched test set.

## Conclusions and Next Experiments

1. Increasing training from 50 to 100 epochs produced useful recall improvements, but it did not establish a new overall accuracy winner.
2. YOLO12n at 50 epochs remains the strongest checkpoint by mAP50-95.
3. YOLO12n at 100 epochs is preferable when minimizing missed defects is more important than strict box localization.
4. YOLO26n at 100 epochs provides the best deployment-oriented speed and accuracy trade-off.
5. Training beyond 100 epochs is not the highest-priority next experiment because both models showed diminishing returns and selected epoch 88 as their best checkpoint.
6. The next controlled experiment should pin one Ultralytics version across every model and run.
7. Dataset work is likely to be more valuable than additional epochs. Priorities include source-grouped train/validation/test splitting, clean-board negative images, and reviewing labels for `mouse_bite`, `spur`, and `spurious_copper`.
8. A higher input-resolution experiment may help the smallest defects, but it should use the same split, seed, software version, and evaluation procedure.

## Source Artifacts

- `notebooks/pcb_defects_yolo11n_50ep.ipynb`
- `notebooks/pcb_defects_yolo12n_50ep.ipynb`
- `notebooks/pcb_defects_yolo26n_50ep.ipynb`
- `notebooks/pcb_defects_yolo12n_100ep.ipynb`
- `notebooks/pcb_defects_yolo26n_100ep.ipynb`
- `notebooks/pcb_defects_model_validation_100ep.ipynb`
- `pcb-validation-results.zip`
- `pcb-validation-results-100ep.zip`
