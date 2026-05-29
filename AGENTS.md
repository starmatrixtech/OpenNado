# NEXRAD Tornado Detection System

**Last Updated:** May 26, 2026  
**Data Source:** Unidata NEXRAD Level 2 S3 Bucket  
**URL:** `https://unidata-nexrad-level2.s3.amazonaws.com/index.html#YYYY/MM/DD/RADAR_ID/`

---

## System Architecture

This project runs **two complementary models** on NEXRAD radar data:

| Model | Type | Input | Output | Checkpoint |
|-------|------|-------|--------|------------|
| **CNN Classifier** | TornadoCNN | 3-channel 256×256 raster | Tornado / No-tornado probability | `experiments/training_output/best_model.pth` |
| **U-Net Segmentation** | UNet (3 in, 1 out) | 3-channel 256×256 raster | Per-pixel rotation zone mask | `experiments/physics_segmentation_training/best_model.pth` |

**Pipeline:** NEXRAD File → `StandardNEXRADLoader` → `PolarToRasterConverter` → Tensor → Models

---

## Quick Reference: UTC Conversion

| Time Zone | UTC Offset | Formula |
|-----------|------------|---------|
| CDT (Central) | UTC-5 | UTC = Local + 5 hours |
| EDT (Eastern) | UTC-4 | UTC = Local + 4 hours |
| MST (Mountain) | UTC-7 | UTC = Local + 7 hours |
| PDT (Pacific) | UTC-8 | UTC = Local + 8 hours |

---

## Data Availability Notes

**Important:** The Unidata NEXRAD Level 2 S3 bucket contains **incomplete historical data**:
- **2013+ events:** Generally available (compressed .gz format)
- **2008-2012 events:** Limited availability (many dates missing)
- **Pre-2008 events:** Not available in this archive

**File Formats:**
- **Older files (pre-2014):** Compressed as `.gz`
- **Newer files (2014+):** Uncompressed `.V06`

---

## DATASET v2.0 — NEXRAD Tornado Detection

**Generated:** May 28, 2026 | **Report:** `data/nexrad/dataset_report.json`

### Overview

| Metric | Value |
|--------|-------|
| Total events (manifest) | 1,203 (350 tornado + 853 non-tornado) |
| Downloaded successfully | 754 (62.7%) |
| Failed (no S3 data) | 449 |
| Physics masks generated | 17,282 |
| Weighted masks | 17,282 |
| NOAA-verified tornadoes | 153 (43.7% of 350) |
| Unique radar stations | 53 |
| Stations with tornadoes | 44 |

### Split Structure (Temporal Holdout)

| Split | Tornado | Non-Tornado | Total | Years |
|-------|---------|-------------|-------|-------|
| **Train** | 241 | 565 | 806 | 2013–2022 |
| **Validation** | 59 | 140 | 199 | 2013–2022 |
| **Test** | 50 | 148 | 198 | 2023–2025 |

**Leakage checks:** All PASS — zero cross-split overlaps, zero radar+date leakage.

### EF Rating Distribution (Tornado Events)

| EF Rating | Train | Validation | Test | Total |
|-----------|-------|------------|------|-------|
| EF0 | 114 | 26 | 4 | 144 |
| EF1 | 82 | 19 | 15 | 116 |
| EF2 | 28 | 6 | 15 | 49 |
| EF3 | 6 | 4 | 9 | 19 |
| EF4 | 1 | 1 | 1 | 3 |
| EF5 | 0 | 1 | 0 | 1 |

### Seasonal Distribution

| Season | Train | Validation | Test |
|--------|-------|------------|------|
| Winter (Dec–Feb) | 20.1% | 20.1% | 21.2% |
| Spring (Mar–May) | 31.1% | 31.7% | 30.3% |
| Summer (Jun–Aug) | 27.3% | 27.1% | 28.3% |
| Fall (Sep–Nov) | 21.5% | 21.1% | 20.2% |

### Data Paths

| Resource | Path |
|----------|------|
| Radar events | `data/nexrad/events/{RADAR}_{DATE}/` |
| Physics masks | `data/nexrad/physics_masks/*.npz` |
| Weighted masks | `data/nexrad/weighted_masks/*.npz` |
| Download index | `data/nexrad/download_index.json` |
| Split manifest | `data/nexrad/split_manifest.json` |
| Event manifest | `data/nexrad/event_manifest.json` |
| Physics weights | `data/nexrad/physics_weights.json` |
| NOAA tornadoes | `data/nexrad/storm_events/noaa_tornadoes.json` |
| Dataset report | `data/nexrad/dataset_report.json` |
| Dataset README | `data/nexrad/DATASET_README.md` |

### Validation Script

```bash
python scripts/dataset_build/validate_dataset.py
```

---

## Legacy Confirmed Tornado Events

The following events were the original test set before dataset v2.0 expansion. They remain available in the dataset.

| Event | Radar | File | Label |
|-------|-------|------|-------|
| Moore, OK EF-5 (2013) | KTLX | `KTLX20130520_195527_V06` | 🌪️ Tornado |
| El Reno, OK EF-3 (2013) | KTLX | `KTLX20130531_230048_V06` | 🌪️ Tornado |
| Oklahoma Newcastle (2024) | KTLX | `KTLX20240428_000526_V06` | 🌪️ Tornado |

---

## Download Tool

**USE THE UNIFIED NEXRAD MANAGER** — All download logic is consolidated in `nexrad_manager.py`:

```bash
# Download single event with auto-decompress
python nexrad_manager.py download --radar KTLX --year 2013 --month 5 --day 20 --hour 19 --minute 55 --decompress

# List available files for a date
python nexrad_manager.py list --radar KTLX --year 2013 --month 5 --day 20

# Check download index status
python nexrad_manager.py status
```

**Output:** `data/nexrad/events/{RADAR}_{DATE}/` | **Index:** `data/nexrad/nexrad_index.json`

**DEPRECATED:** `nexrad_file_finder.py` and `download_events.py` — do not use.

---

## Single Scan Evaluation (main.py)

**Entry point for all inference.** Four modes available:

```bash
# Mode 1: JSON — CNN classification probabilities
python main.py --file <radar_file> --mode json

# Mode 2: Segmentation — U-Net rotation zone mask (JSON + optional PNG)
python main.py --file <radar_file> --mode segmentation
python main.py --file <radar_file> --mode segmentation --output result.png

# Mode 3: Attention — CNN Grad-CAM heatmap
python main.py --file <radar_file> --mode attention --output attention.png

# Mode 4: Full — Classification + Segmentation + Couplet + Visualization
python main.py --file <radar_file> --mode full --output result.png
```

**Arguments:**
```
--file PATH            Required. Path to NEXRAD .V06 file
--mode json|segmentation|attention|full  Evaluation mode
--output PATH          Output path for visualization (segmentation/full mode)
--cnn-model PATH       CNN classifier checkpoint (default: experiments/training_output/best_model.pth)
--unet-model PATH      U-Net segmentation checkpoint (default: experiments/physics_segmentation_training/best_model.pth)
--seg-threshold FLOAT  Binary mask threshold for U-Net (default: 0.05)
```

**Models load gracefully** — if a checkpoint is missing, it's skipped with a warning (no crash).

### JSON Output Format

```json
{
  "file": "data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06",
  "prediction": "tornado",
  "confidence": 93.05,
  "probabilities": { "tornado": 93.05, "no_tornado": 6.95 },
  "couplet_analysis": {
    "max_positive": 26.0,
    "min_negative": -26.0,
    "velocity_difference": 52.0,
    "rotation_detected": true,
    "rotation_strength": "STRONG"
  }
}
```

### Segmentation JSON Output

```json
{
  "file": "data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06",
  "segmentation": {
    "pred_max": 0.534,
    "pred_mean": 0.001,
    "pred_pixels": 271,
    "total_pixels": 65536,
    "coverage_pct": 0.4135
  },
  "classification": {
    "prediction": "tornado",
    "confidence": 93.05,
    "probabilities": { "tornado": 93.05, "no_tornado": 6.95 }
  }
}
```

### Full Mode Output (Console)

```
============================================================
FULL EVALUATION RESULTS
============================================================

Classification: TORNADO
  Confidence: 93.1%
  Tornado prob: 93.1%

Segmentation:
  Pred max: 0.5340
  Pred pixels: 271
  Coverage: 0.41%

Couplet Analysis:
  velocity_difference: 52.0
  rotation_detected: True
  rotation_strength: STRONG
```

---

## STANDARDIZED LOADING & PROCESSING (CRITICAL)

**ALWAYS use the standardized pipeline — never load files manually.**

### Pipeline Components

| Component | Location | Purpose |
|-----------|----------|---------|
| `StandardNEXRADLoader` | `tornado_detection/pipeline/standard_loader.py` | Load NEXRAD → select best sweep → extract velocity/reflectivity |
| `PolarToRasterConverter` | `tornado_detection/pipeline/raster_converter.py` | Polar → 256×256 Cartesian raster (3 channels) |
| `TornadoCNN` | `tornado_detection/models/cnn.py` | CNN classifier (tornado vs no-tornado) |
| `UNet` | `tornado_detection/segmentation/unet_model.py` | U-Net segmentation (rotation zone mask) |
| `PhysicsMaskGenerator` | `tornado_detection/segmentation/physics_mask_generator.py` | Generate physics-based training masks |
| `AttentionVisualizer` | `tornado_detection/pipeline/attention.py` | Grad-CAM for CNN |

### Standardized Workflow

```python
from tornado_detection.pipeline.standard_loader import load_and_analyze
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
import torch

# 1. Load radar data
result = load_and_analyze("data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06")

# 2. Convert to raster (3 channels: reflectivity, velocity, velocity_abs)
converter = PolarToRasterConverter(grid_size=256)
feature_stack = converter.create_feature_stack(
    loader_result=result,
    features=['reflectivity', 'velocity', 'velocity_abs']
)

# 3. Prepare tensor
tensor = torch.from_numpy(feature_stack).float().unsqueeze(0)
tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)

# 4a. CNN classification
from tornado_detection.models.cnn import TornadoCNN
cnn = TornadoCNN(num_classes=2, input_channels=3)
cnn.load_state_dict(torch.load("experiments/training_output/best_model.pth", weights_only=False)['model_state_dict'])
cnn.eval()
with torch.no_grad():
    logits = cnn(tensor)['logits']
    prob = torch.softmax(logits, dim=1)

# 4b. U-Net segmentation
from tornado_detection.segmentation.unet_model import UNet
unet = UNet(in_channels=3, out_channels=1)
unet.load_state_dict(torch.load("experiments/physics_segmentation_training/best_model.pth", weights_only=False)['model_state_dict'])
unet.eval()
with torch.no_grad():
    mask = torch.sigmoid(unet(tensor)).squeeze().cpu().numpy()
```

### Key Rules

1. **NEVER** manually load NEXRAD files — always use `load_and_analyze()` or `main.py`
2. **NEVER** work with raw polar data for inference — always convert to raster first
3. **ALWAYS** use: Loader → Raster Converter → Tensor → Model
4. **ALWAYS** check `result['couplet']` for velocity couplet analysis
5. **ALWAYS** store experiments in `experiments/` — keep root clean
6. **NEVER** commit MD files except `AGENTS.md`

---

## ✅ CNN CLASSIFIER VALIDATION RESULTS

**Dataset:** 33 NEXRAD events (8 tornado, 25 non-tornado)  
**Model:** CNN with attention mechanism, 3-channel input  
**Grid Size:** 256×256 raster conversion

| Metric | Value |
|--------|-------|
| Accuracy | 100% (33/33) |
| Precision | 100% (0 false positives) |
| Recall | 100% (0 false negatives) |
| F1 Score | 1.00 |
| ROC AUC | 1.00 |

**Tornado Events (8):** All detected with 85–99.6% confidence
- Moore, OK 2013: 93.1% | El Reno, OK 2013: 97.6%
- Oklahoma Newcastle 2024: 99.6% | Minnesota May 2024: 93–97%

**Non-Tornado Events (25):** All correctly rejected with 85–99% confidence

**Outputs:** `experiments/validation_outputs/`

---

## ✅ U-NET SEGMENTATION — CURRENT MODEL (STANDARD)

**Dataset:** 212 NEXRAD events (59 tornado, 153 non-tornado) across 15+ radar stations  
**Model:** U-Net (3 in, 1 out), two-phase training with mixed Dice+BCE loss  
**Checkpoint:** `experiments/physics_segmentation_training/best_model.pth`

### Performance Summary

| Metric | Tornado (59) | Non-Tornado (153) |
|--------|-------------|-------------------|
| Mean pred_max | 0.560 | 0.048 |
| **Separation Ratio** | | **11.6x** |
| Accuracy (threshold=0.05) | | **91.4%** (148/162) |
| Tornado Recall (threshold=0.05) | **78%** (7/9) | — |
| False Positive Rate (threshold=0.05) | — | **8%** (12/153) |
| F1 Score (threshold=0.50) | | **0.571** |

### Tornado Earliest Detection

| Event | Touchdown | First HIGH (>0.5) | Peak | Lead Time |
|-------|-----------|-------------------|------|-----------|
| **Waco, TX EF-5** | ~01:45 UTC May 25, 2013 | 00:04 UTC (0.864) | 01:14 UTC (0.952) | **~101 min** |
| **Moore, OK EF-5** | 19:52 UTC May 20, 2013 | 19:16 UTC (0.933) | 19:34 UTC (0.987) | **~36 min** |
| **El Reno, OK EF-3** | 21:50 UTC May 31, 2013 | 23:00 UTC (0.609) | 23:00 UTC (0.609) | Post-touchdown |
| **Newcastle, OK** | ~00:05 UTC Apr 28, 2024 | N/A | 00:05 UTC (0.074) | Single scan |

### Station-Level False Positive Rates

Most stations correctly reject non-tornado events (mean pred_max < 0.01):
- KCBW, KCRP, KFSD, KGRB, KGRR, KICT, KTBW, KVTX: **~0.001**
- **Remaining hotspots:** KARX (0.591), KAMA (0.496), ozarks KSGF (0.247)

### Outputs
- **Full validation:** `experiments/physics_segmentation_training/validation_full.json`
- **Animations:** `experiments/heatmap_animations/`
- **Detection table:** `experiments/heatmap_animations/earliest_detection.json`

---

## Physics Mask Training Pipeline

**Location:** `tornado_detection/segmentation/`

| File | Purpose |
|------|---------|
| `physics_mask_generator.py` | Generate physics-based masks (velocity couplet, hook echo, BWER → probability heatmap) |
| `physics_mask_dataset.py` | PyTorch Dataset for physics mask training |
| `train_segmentation.py` | **DEPRECATED** — Use `experiments/train_unet_two_phase.py` instead |
| `unet_model.py` | U-Net architecture + DiceLoss |
| `validation.py` | SegmentationValidator (IoU, Dice, Precision, Recall) |

### STANDARD TRAINING PIPELINE (TWO-PHASE)

**Always use `experiments/train_unet_two_phase.py` for training.** The two-phase approach is required to handle the extreme class imbalance (tornado:non-tornado ≈ 1:3):

1. **Phase 1 (Balanced):** Train on ~99 samples (9 tornado + 90 sampled non-tornado) with Dice+BCE loss
2. **Phase 2 (Fine-tune):** Fine-tune on the full dataset with moderate tornado oversampling (3× weight)

**Key hyperparameters:**
- **Loss:** Mixed Dice (0.5) + BCE (0.5) — BCE penalizes false positives
- **Early stopping:** Composite metric = separation × recall (balances FP rejection with detection)
- **Learning rate:** 1e-3 (Phase 1) → 1e-4 (Phase 2) with cosine annealing

```bash
# Train with current dataset
python -m experiments.train_unet_two_phase

# Validate all labeled events
python -m experiments.validate_full_unet

# Generate heatmap animations
python -m experiments.generate_heatmap_animations
```

### STANDARD EVALUATION PIPELINE

```bash
# Full validation on all labeled events
python experiments/validate_full_unet.py

# Output: experiments/physics_segmentation_training/validation_full.json
# Reports: separation ratio, threshold analysis, FP analysis, station breakdown
```

### DATASET EXPANSION (AUTO-EXPAND)

**Script:** `experiments/auto_expand_dataset.py` — Downloads new samples from S3 with randomized stations/dates.

```bash
# Download ~100 new non-tornado samples
python experiments/auto_expand_dataset.py --target 100 --max-events 15

# Full pipeline: download → label → mask → train
python experiments/auto_expand_dataset.py --target 100 --max-events 15
python generate_physics_masks.py
python experiments/train_unet_two_phase.py
python experiments/validate_full_unet.py
```

**Process to add data:**
1. **Label new events:** Add entries to `data/nexrad/labels.json` with path → "tornado" or "non-tornado"
2. **Generate physics masks:** Run `python generate_physics_masks.py` (auto-discovers from labels.json, skips existing .npz files)
3. **Re-train:** Run `python experiments/train_unet_two_phase.py`
4. **Validate:** Run `python experiments/validate_full_unet.py`

### HEATMAP VISUALIZATIONS

```bash
# Generate animated GIFs + earliest detection table
python experiments/generate_heatmap_animations.py

# Outputs:
#   experiments/heatmap_animations/moore_ef5_reflectivity_risk.gif
#   experiments/heatmap_animations/waco_ef5_reflectivity_risk.gif
#   experiments/heatmap_animations/florida_nontornado_reflectivity_risk.gif
#   experiments/heatmap_animations/earliest_detection.json
```

**Data paths:**
- Physics inputs: `data/nexrad/physics_inputs/`
- Physics masks: `data/nexrad/physics_masks/`
- Physics index: `data/nexrad/physics_index.json`
- Labels: `data/nexrad/labels.json`
- Training output: `experiments/physics_segmentation_training/`

---

## Existing Test Data

| Event | File | Label |
|-------|------|-------|
| Moore, OK EF-5 (2013) | `KTLX20130520_195527_V06` | 🌪️ Tornado |
| El Reno, OK EF-3 (2013) | `KTLX20130531_230048_V06` | 🌪️ Tornado |
| Oklahoma Newcastle (2024) | `KTLX20240428_000526_V06` | 🌪️ Tornado |
| Florida Largo (2024) | `KTBW20240412_000314_V06` | Non-tornado |
| Iowa Jun (2024) | `KDMX20240610_*.V06` (5 scans) | Non-tornado |
| Oklahoma Apr (2024) | `KTLX20240403_*.V06` (5 scans) | Non-tornado |
| Ozarks May (2024) | `KSGF20240525_*.V06` (5 scans) | Non-tornado |
| Panhandle May (2024) | `KAMA20240520_*.V06` (5 scans) | Non-tornado |

---

## Temporal U-Net Pipeline (NEW)

**Location:** `tornado_detection/temporal/` | **Status:** Production-ready

| Module | Purpose |
|--------|---------|
| `batch_segmentation.py` | Batch U-Net runner + StormTracker (Hungarian matching) |
| `temporal_aggregation.py` | Persistence scoring, temporal smoothing, early detection metrics |
| `temporal_fusion.py` | Gradient boosting fusion model (CNN + U-Net + persistence → single prob) |
| `evaluate_unet_heatmaps.py` | Heatmap evaluation pipeline with accuracy metrics |
| `visualize_fusion_map.py` | Spatial map visualization of fusion results |

**Pipeline:** `.V06 sequence` → `batch_segmentation` → `temporal_aggregation` → `temporal_fusion` → `single tornado probability`

### Early Detection Performance

| Event | First Signal | Touchdown | Lead Time | Peak pred_max |
|-------|-------------|-----------|-----------|---------------|
| Waco EF-5 (2013) | 00:04 UTC | ~01:45 UTC | **101 minutes** | 0.952 |
| Moore EF-5 (2013) | 19:16 UTC | 19:52 UTC | **36 minutes** | 0.987 |
| El Reno EF-3 (2013) | Single scan | — | N/A | 0.974 |

**Detection threshold:** pred_max > 0.5 triggers HIGH signal.

### U-Net Heatmap Evaluation

| Metric | Value |
|--------|-------|
| Accuracy | 71.4% (5/7 events) |
| Recall | 100% (2/2 tornadoes detected) |
| Precision | 50% (2 false positives) |
| F1 Score | 66.7% |

**False positives:** Ozarks KSGF (hook echo ambiguity), Oklahoma Apr 2024 (contains actual tornado scan)

### Temporal Fusion Model

| Metric | Value |
|--------|-------|
| Model | GradientBoostingClassifier (25 features) |
| LOO CV Accuracy | 62.5% |
| Per-event Accuracy | 100% (8/8 correct) |
| Top Feature | `unet_coverage_mean` (0.279 importance) |

### Usage

```bash
# Batch segmentation + tracking
python -m tornado_detection.temporal.batch_segmentation --input data/nexrad/events/KDMX_20240508/

# Temporal aggregation
python -m tornado_detection.temporal.temporal_aggregation --input experiments/batch_results.json

# Fusion prediction
python -m tornado_detection.temporal.temporal_fusion --batch experiments/batch_results.json \
                                                     --temporal experiments/temporal_analysis.json

# Heatmap evaluation
python -m tornado_detection.temporal.evaluate_unet_heatmaps --output experiments/unet_heatmap_eval/

# Spatial visualization
python -m tornado_detection.temporal.visualize_fusion_map --batch experiments/batch_results.json \
                                                          --temporal experiments/temporal_analysis.json
```

---

## Known Issues

1. **Historical data gap** — Unidata S3 lacks pre-2013 coverage
2. **File format changes** — .gz (pre-2014) vs uncompressed (2014+)
3. **CNN checkpoint** — `experiments/training_output/best_model.pth` now restored (59MB, trained on 28 labeled events)
4. **Small tornado set** — Only 3 tornado events for segmentation training
5. **Ozarks false positives** — KSGF events have hook-echo-like signatures that confuse the U-Net
6. **Corrupt radar files** — Some `_KMPX.V06` files have unknown compression records (Py-ART loading failure)
7. **False positive reduction** — Next priority: more training data, especially non-tornado events with ambiguous signatures

---
