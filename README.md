# Food Waste Detection Using YOLOv11 and EfficientNet-B0

## Project Overview

This project investigates automated plate-level food-waste detection, instance segmentation, and classification using YOLOv11 and EfficientNet-B0.

YOLOv11 detects and segments objects, while EfficientNet-B0 provides selective secondary classification for eligible ambiguous food-related detections.

## Dataset

The original Roboflow source dataset contained 862 images across 86 categories. A curated subset of 175 original images was selected for the final experiment. Related images were grouped before splitting to reduce data leakage.

| Split | Images |
|---|---:|
| Training | 123 |
| Validation | 26 |
| Testing | 26 |
| **Total** | **175** |

YOLOv11 used a 17-class detection/segmentation configuration. EfficientNet-B0 used nine food classes for crop classification.

## Ensemble Implementation

The initial experiment used a YOLO confidence gate of 0.70 and weighted scores of 65% YOLOv11 and 35% EfficientNet-B0. This initial weighting was **not** the final decision rule.

The revised ensemble retained YOLOv11's object detection and segmentation masks. Selected low-confidence detections with eligible ambiguous or legacy food-related labels were reviewed by EfficientNet-B0. The final evaluated rule permitted an EfficientNet-B0 class to replace the YOLOv11 class when its confidence was at least **0.50**. Obvious non-food objects such as plates and utensils were excluded from secondary review.

## Validation Sensitivity Analysis

The following EfficientNet-B0 override thresholds were evaluated on the **validation set**:

| Configuration | Overrides | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| YOLOv11 baseline | 0 | 0.5542 | 0.5974 | 0.5750 |
| Ensemble >= 0.30 | 19 | 0.5301 | 0.5714 | 0.5500 |
| Ensemble >= 0.50 | 11 | 0.5361 | 0.5779 | 0.5563 |
| Ensemble >= 0.70 | 5 | 0.5542 | 0.5974 | 0.5750 |
| Ensemble >= 0.90 | 1 | 0.5542 | 0.5974 | 0.5750 |

More permissive overrides reduced validation performance. The 0.50 configuration was evaluated as the final ensemble experiment, although it was **not** the best-performing validation configuration.

## Final Test Results

YOLOv11 and the final ensemble were evaluated on the same 26-image test set using class-aware mask matching at IoU >= 0.50.

| Metric | YOLOv11 | Final Ensemble |
|---|---:|---:|
| True positives | 105 | 107 |
| False positives | 85 | 83 |
| False negatives | 75 | 73 |
| Precision | 0.5526 | 0.5632 |
| Recall | 0.5833 | 0.5944 |
| F1-score | 0.5676 | 0.5784 |
| Mapped mask mAP50 | 0.5089 | 0.5091 |

The ensemble improved Precision by 1.06 percentage points, Recall by 1.11 percentage points, and F1-score by approximately 1.08 percentage points. Overall mAP50 remained approximately unchanged.

## EfficientNet-B0 Standalone Results

EfficientNet-B0 was independently evaluated on 77 unseen food crops across nine food classes.

| Metric | Result |
|---|---:|
| Accuracy | 61.04% |
| Macro Precision | 0.5183 |
| Macro Recall | 0.6137 |
| Macro F1-score | 0.5223 |
| Weighted F1-score | 0.5495 |

These are classification metrics, not directly comparable to end-to-end detection metrics. mAP50 is not applicable to standalone EfficientNet-B0 because it does not localise objects.

## Evaluation Code

The final evaluation notebook is [Testing.ipynb](Testing.ipynb). It contains the YOLOv11 baseline, secondary-classification experiments, validation threshold sensitivity, final ensemble comparison, and mapped mask mAP50 and per-class AP50 calculations.

The repository also contains dataset preparation and audit scripts, `evaluate_models.py`, and `comparison_results.csv`.

## Project Structure

- `efficientnet/` - EfficientNet-B0 model and inference components.
- `restapi/` - FastAPI backend and ensemble inference.
- `ui/` - Web interface.
- `docker-compose.yml` - Container configuration.
- `Testing.ipynb` - Final research evaluation notebook.

## Interpretation and Limitations

The findings provide **limited support** for the hypothesis that selective EfficientNet-B0 classification can improve YOLOv11-based plate-level food-waste detection.

- The final test set contained only 26 images and some classes were underrepresented.
- Validation performance was sensitive to the override threshold.
- The final configuration was investigated after earlier test-set diagnostics, so its improvement should be treated as exploratory rather than an independently confirmed generalisation gain.
- Quantitative waste-percentage estimation existed as an experimental prototype feature but was **not validated** in the final evaluation.
- Larger independent evaluations are required to establish robustness.

## Future Work

Expand the dataset across canteen environments, improve class balance, explore alternative selective-classification strategies, and evaluate on larger independent test sets.
