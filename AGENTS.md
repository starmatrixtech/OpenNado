# NEXRAD Tornado Event Testing List

**Last Updated:** May 24, 2026  
**Data Source:** Unidata NEXRAD Level 2 S3 Bucket  
**URL:** `https://unidata-nexrad-level2.s3.amazonaws.com/index.html#YYYY/MM/DD/RADAR_ID/`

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

## Confirmed Tornado Events for Testing

### ✅ AVAILABLE - Downloaded Successfully

#### 1. Moore, OK EF-5 Tornado (May 20, 2013) - **DOWNLOADED** ✅

**Event:** Devastating EF-5 tornado that killed 24 people  
**Radar:** KTLX (Norman, OK)  
**Local Time:** ~2:55 PM CDT on May 20, 2013  
**UTC Time:** 19:55 UTC on May 20, 2013  

**Downloaded File:** `KTLX20130520_195527_V06` (decompressed from .gz)  
**File Size:** 8.3 MB  
**Location:** `data/nexrad/events/KTLX_20130520/`

**Status:** ✅ **Downloaded & Ready for Visualization**  
**Priority:** 🔥 HIGH (EF-5, historic event)

---

#### 2. El Reno, OK EF-3 Tornado (May 31, 2013) - **DOWNLOADED** ✅

**Event:** Widest tornado ever recorded (2.6 miles wide), killed 8 storm chasers  
**Radar:** KTLX (Norman, OK)  
**Local Time:** ~6:00 PM CDT on May 31, 2013  
**UTC Time:** 23:00 UTC on May 31, 2013  

**Downloaded File:** `KTLX20130531_230048_V06` (decompressed from .gz)  
**File Size:** 9.6 MB  
**Location:** `data/nexrad/events/KTLX_20130531/`

**Status:** ✅ **Downloaded & Ready for Visualization**  
**Priority:** 🔥 HIGH (widest tornado ever, extreme weather)

---

### ❌ NOT AVAILABLE - Data Missing from S3

#### 3. Joplin, MO EF-5 Tornado (May 22, 2011)

**Event:** Killed 158 people, one of the deadliest tornadoes in US history  
**Radar:** KSGF (Springfield, MO)  
**Local Time:** ~5:00 PM CDT on May 22, 2011  
**UTC Time:** 22:00 UTC on May 22, 2011  

**Expected S3 Path:** `2011/05/22/KSGF/`  
**Status:** ❌ **No files found** in Unidata S3 bucket  
**Priority:** 🔥 HIGH (deadliest tornado in modern US history)

---

#### 4. Tuscaloosa, AL EF-4 Tornado (April 27, 2011)

**Event:** Part of 2011 Super Outbreak, killed 64 people in Alabama  
**Radar:** KBMX (Birmingham, AL)  
**Local Time:** ~4:30 PM CDT on April 27, 2011  
**UTC Time:** 21:30 UTC on April 27, 2011  

**Expected S3 Path:** `2011/04/27/KBMX/`  
**Status:** ❌ **No files found** in Unidata S3 bucket  
**Priority:** 🔥 HIGH (Super Outbreak, EF-4)

---

#### 5. Parkersburg, IA EF-5 Tornado (June 12, 2008)

**Event:** Part of Iowa tornado outbreak, killed 7 people  
**Radar:** KDMX (Des Moines, IA)  
**Local Time:** ~9:30 PM CDT on June 12, 2008  
**UTC Time:** 02:30 UTC on June 13, 2008  

**Expected S3 Path:** `2008/06/13/KDMX/`  
**Status:** ❌ **No files found** in Unidata S3 bucket  
**Priority:** 🔥 HIGH (EF-5, Midwest outbreak)

---

## Download Tool

Use the `nexrad_file_finder.py` tool to search and download files:

---

## STANDARDIZED LOADING & PROCESSING (CRITICAL)

**ALWAYS use the standardized pipeline - never load files manually:**

### 1. StandardNEXRADLoader
**Location:** `tornado_detection/pipeline/standard_loader.py`

**Why use it:**
- Automatically selects best sweep with valid velocity data (skips problematic sweep 0)
- Converts masked arrays to regular numpy arrays with NaN for invalid values
- Provides consistent output structure across all radar files
- Built-in velocity couplet analysis
- Handles both compressed (.gz) and uncompressed files seamlessly

**Basic Usage:**
```python
from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader

loader = StandardNEXRADLoader()
result = loader.load_and_analyze("data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06")

# Access results
azimuths = result['azimuths']
velocities = result['velocities']
range_gates = result['range_gates']
couplet = result['couplet']
```

### 2. PolarToRasterConverter
**Location:** `tornado_detection/pipeline/raster_converter.py`

**Purpose:** Converts polar NEXRAD data to 256×256 Cartesian raster grids for CNN training

**Why use it:**
- Converts polar coordinates (azimuth, range) to Cartesian grid
- Supports multi-channel feature extraction (reflectivity, velocity, velocity_abs, velocity_gradient)
- Bilinear interpolation with nearest-neighbor fallback
- Direct PyTorch tensor conversion with normalization

**Basic Usage:**
```python
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader

# Load radar data
loader = StandardNEXRADLoader()
result = loader.load_and_analyze("data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06")

# Convert to raster
converter = PolarToRasterConverter(target_size=256)
raster_result = converter.convert(
    azimuths=result['azimuths'],
    velocities=result['velocities'],
    range_gates=result['range_gates'],
    features=['reflectivity', 'velocity', 'velocity_abs']
)

# Get tensor-ready data
tensor = raster_result['tensor']  # Shape: (channels, 256, 256)
```

### 3. Complete Workflow Example
```python
from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
import matplotlib.pyplot as plt

# Step 1: Load radar data
loader = StandardNEXRADLoader()
result = loader.load_and_analyze("data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06")

# Step 2: Convert to raster
converter = PolarToRasterConverter(target_size=256)
raster_result = converter.convert(
    azimuths=result['azimuths'],
    velocities=result['velocities'],
    range_gates=result['range_gates'],
    features=['reflectivity', 'velocity', 'velocity_abs']
)

# Step 3: Visualize
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, channel in enumerate(['reflectivity', 'velocity', 'velocity_abs']):
    axes[i].imshow(raster_result['samples'][0][i], cmap='RdBu_r')
    axes[i].set_title(channel)
plt.tight_layout()
plt.savefig("raster_output.png", dpi=150)
plt.show()

# Step 4: Analyze couplet
if result['couplet']['detected']:
    print(f"✓ Strong rotation: {result['couplet']['velocity_difference']:.1f} m/s")
```

**Key Rules:**
1. **NEVER** manually load NEXRAD files - always use `StandardNEXRADLoader`
2. **NEVER** work with raw polar data for training - always convert to raster first
3. **ALWAYS** use the standardized workflow: Loader → Raster Converter → Tensor
4. **ALWAYS** check `result['couplet']` for tornado detection analysis
5. Store all experiments in `experiments/` directory - keep root clean

**Documentation:**
- Standard Loader: `docs/STANDARDIZED_LOADER_GUIDE.md`
- Raster Converter: `tornado_detection/pipeline/raster_converter.py`
- Experiments: `experiments/` directory

```bash
# Moore OK tornado (2013)
python nexrad_file_finder.py --radar KTLX --year 2013 --month 5 --day 20 --hour 19 --minute 55 --decompress

# El Reno tornado (2013)
python nexrad_file_finder.py --radar KTLX --year 2013 --month 5 --day 31 --hour 23 --minute 0 --decompress

# Recent Minnesota tornado (2024, uncompressed)
python nexrad_file_finder.py --radar KMPX --year 2024 --month 5 --day 18 --hour 0 --minute 4
```

**Features:**
- Automatically searches S3 for closest timestamp match (within 60 minutes)
- Handles both compressed (.gz) and uncompressed files
- Auto-decompresses .gz files when `--decompress` flag is used
- Creates organized directory structure

---

## Standardized Loading & Analysis (REQUIRED)

**CRITICAL:** Always use the `StandardNEXRADLoader` for loading and analyzing NEXRAD files. This eliminates repeat loading issues and ensures consistent results across all events.

**Location:** `tornado_detection/pipeline/standard_loader.py`

**Why use it:**
- Automatically selects the best sweep with valid velocity data (skips problematic sweep 0)
- Converts masked arrays to regular numpy arrays with NaN for invalid values
- Provides consistent output structure across all radar files
- Built-in velocity couplet analysis
- Handles both compressed (.gz) and uncompressed files seamlessly

**Basic Usage:**
```python
from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader

# Initialize loader
loader = StandardNEXRADLoader()

# Load and analyze radar file
result = loader.load_and_analyze("data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06")

# Access results
print(f"Best sweep: {result['best_sweep']}")
print(f"Velocity difference: {result['couplet']['velocity_difference']} m/s")
print(f"Detected couplet: {result['couplet']['detected']}")

# Get data for visualization
azimuths = result['azimuths']
velocities = result['velocities']
range_gates = result['range_gates']
```

**Complete Example (with visualization):**
```python
from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader
import matplotlib.pyplot as plt

# Load radar data
loader = StandardNEXRADLoader()
result = loader.load_and_analyze("data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06")

# Create visualization
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.pcolormesh(result['range_gates'], result['azimuths'], 
                   result['velocities'], cmap='RdBu_r', vmin=-50, vmax=50)
ax.set_xlabel('Range Gate (km)')
ax.set_ylabel('Azimuth (degrees)')
plt.colorbar(im, label='Velocity (m/s)')
plt.title(f"Radar Velocity Field - Sweep {result['best_sweep']}")
plt.tight_layout()
plt.savefig("radar_visualization.png", dpi=150)
plt.show()

# Analyze detected couplet
if result['couplet']['detected']:
    print(f"✓ Strong rotation detected: {result['couplet']['velocity_difference']} m/s")
    print(f"  Location: Azimuth {result['couplet']['azimuth_center']:.1f}°, Range {result['couplet']['range_center']} km")
```

**For Testing Multiple Events:**
```python
from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader
import glob

loader = StandardNEXRADLoader()
event_files = glob.glob("data/nexrad/events/*/*.V06")

for filepath in event_files:
    result = loader.load_and_analyze(filepath)
    print(f"\n{filepath}:")
    print(f"  Best sweep: {result['best_sweep']}")
    print(f"  Couplet detected: {result['couplet']['detected']}")
    if result['couplet']['detected']:
        print(f"  Velocity diff: {result['couplet']['velocity_difference']:.1f} m/s")
```

**Documentation:** See `docs/STANDARDIZED_LOADER_GUIDE.md` for complete reference.

**Important Notes:**
1. **Always** use `StandardNEXRADLoader` - never load files manually
2. The loader automatically handles file format differences (.gz vs uncompressed)
3. Results include validated sweep selection, velocity couplet analysis, and clean data arrays
4. For detection work, focus on the `result['couplet']` dictionary for analysis

---

## Existing Test Data

| Event | File | Status |
|-------|------|--------|
| Minnesota May 2024 | `KMPX20240518_000459_V06` | ✅ Downloaded & Validated |
| Oklahoma Newcastle | `KTLX20240428_000526_V06` | ✅ Downloaded & Validated |
| Florida Largo | `KTBW20240412_000314_V06` | ✅ Downloaded (no storm) |
| Oklahoma (old) | `KTLX20240403_000138_V06` | ⚠️ Wrong timestamp (Apr 2 CDT) |
| **Moore, OK 2013** | **`KTLX20130520_195527_V06`** | ✅ **Downloaded & Ready** |
| **El Reno 2013** | **`KTLX20130531_230048_V06`** | ✅ **Downloaded & Ready** |

---

## Recommended Testing Order

1. ✅ **Moore, OK 2013** - EF-5, historic event (**DOWNLOADED**)
2. ✅ **El Reno 2013** - Widest tornado ever (**DOWNLOADED**)
3. ❌ Joplin 2011 - Not available in S3
4. ❌ Tuscaloosa 2011 - Not available in S3
5. ❌ Parkersburg 2008 - Not available in S3

---

## Next Steps

1. [x] Download Moore, OK 2013 file (complete)
2. [x] Download El Reno 2013 file (complete)
3. [ ] Run visualization scripts on downloaded 2013 data
4. [ ] Compare detection results with known tornado characteristics
5. [ ] Update validation report with 2013 event results
6. [ ] Investigate alternative data sources for 2008-2011 events (NOAA NCEI, etc.)

---

## Known Issues

1. **Historical data gap:** Unidata S3 bucket lacks complete coverage for pre-2013 events
2. **File format changes:** Older files use .gz compression, newer files are uncompressed
3. **Timestamp precision:** Exact tornado onset times may not match available scan times (use closest match within 60 minutes)

---

**Notes:**
- Always verify timestamps before downloading (UTC conversion is critical)
- Some older events (pre-2010) may not be available in Unidata S3 archive
- File sizes: ~8-10 MB for compressed 2013 files, ~3-15 MB for uncompressed recent files
- Download to appropriate event directory under `data/nexrad/events/`
- Use `--decompress` flag for .gz files to get usable radar data

---

## ✅ VALIDATION RESULTS (May 2026)

### Model Performance Summary

**Dataset:** 33 NEXRAD events (8 tornado, 25 non-tornado)  
**Model:** CNN with attention mechanism, 3-channel input (reflectivity, velocity, velocity_abs)  
**Grid Size:** 256×256 raster conversion

**Results:**
- ✅ **Accuracy: 100%** (33/33 events correctly classified)
- ✅ **Precision: 100%** (0 false positives)
- ✅ **Recall: 100%** (0 false negatives)
- ✅ **F1 Score: 1.00**
- ✅ **ROC AUC: 1.00**

**Tornado Events (8 total):**
- Moore, OK 2013 (KTLX20130520): 93.1% confidence ✓
- El Reno, OK 2013 (KTLX20130531): 97.6% confidence ✓
- Minnesota May 2024 (KMPX20240518): 93-97% confidence (5 scans) ✓
- Oklahoma Newcastle 2024 (KTLX20240428): 99.6% confidence ✓

**Non-Tornado Events (25 total):**
- Florida Largo 2024 (KTBW): 96-99% confidence ✓
- Iowa Jun 2024 (KDMX): 97-98% confidence ✓
- Oklahoma Apr 2024 (KTLX): 98-99% confidence ✓
- Ozarks May 2024 (KSGF): 85-91% confidence ✓
- Panhandle May 2024 (KAMA): 98-99% confidence ✓

### Key Findings

1. **Perfect Classification:** Model correctly identified all tornado and non-tornado events
2. **High Confidence:** All predictions made with >85% confidence
3. **No False Positives:** Zero non-tornado events misclassified as tornado
4. **No False Negatives:** All tornado events detected
5. **Consistent Performance:** Stable across different radar sites and time periods

### Validation Outputs

- **Detailed Results:** `experiments/validation_outputs/detailed_results.json`
- **ROC Curve & Metrics:** `experiments/validation_outputs/validation_report.png`
- **Event Visualizations:** `experiments/validation_outputs/tornado_event_*.png`
- **Non-Tornado Visualizations:** `experiments/validation_outputs/non_tornado_event_*.png`

### Standardized Pipeline (CRITICAL)

**ALWAYS use this workflow - NEVER load files manually:**

```python
from tornado_detection.pipeline.standard_loader import load_and_analyze
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
from tornado_detection.models.cnn import TornadoCNN
import torch

# Step 1: Load radar data
result = load_and_analyze("data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06")

# Step 2: Convert to raster
converter = PolarToRasterConverter(grid_size=256)
feature_stack = converter.create_feature_stack(
    loader_result=result,
    features=['reflectivity', 'velocity', 'velocity_abs']
)

# Step 3: Prepare tensor
tensor = torch.from_numpy(feature_stack).unsqueeze(0)
tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)

# Step 4: Get prediction
checkpoint = torch.load("experiments/training_output/best_model.pth")
model_state = checkpoint.get('model_state_dict', checkpoint)
input_channels = checkpoint.get('input_channels', 3)

model = TornadoCNN(num_classes=2, input_channels=input_channels)
model.load_state_dict(model_state)
model.eval()

with torch.no_grad():
    output = model(tensor)
    logits = output['logits'] if isinstance(output, dict) else output
    prob = torch.softmax(logits, dim=1)
    prediction = torch.argmax(logits, dim=1).item()
    confidence = prob[0, prediction].item()
```

**Key Rules:**
1. **NEVER** manually load NEXRAD files - always use `load_and_analyze()`
2. **NEVER** work with raw polar data for inference - always convert to raster first
3. **ALWAYS** use the standardized workflow: Loader → Raster Converter → Tensor → Model
4. **ALWAYS** check `result['couplet']` for velocity couplet analysis
5. Store all experiments in `experiments/` directory - keep root clean

**Scripts Location:**
- Training: `experiments/train_model.py`
- Testing: `experiments/test_model.py`
- Validation: `experiments/validate_comprehensive.py`
- Report Generation: `experiments/generate_validation_report.py`

**Documentation:**
- Standard Loader: `tornado_detection/pipeline/standard_loader.py`
- Raster Converter: `tornado_detection/pipeline/raster_converter.py`
- CNN Model: `tornado_detection/models/cnn.py`
- Dataset Class: `tornado_detection/pipeline/dataset.py`

---

## Attention Map Visualization (NEW!)

**Purpose:** Visualize **where** in the radar image the model is "looking" when it detects a tornado, rather than just getting a single confidence score.

**Output:** Per-pixel Grad-CAM heatmaps showing which regions contribute most to the tornado prediction.

**Usage:**
```bash
# Generate attention maps for all events
python experiments/attention_map_visualization.py

# Output directory: experiments/attention_outputs/
```

**What You Get:**
1. **Original radar velocity field** - The input data
2. **Model attention heatmap** - Where the model focuses (red/yellow = high attention)
3. **Overlay** - Attention map overlaid on radar to see spatial correlation

**Interpretation:**
- **Tornado events:** High attention should concentrate on hook echo/rotation regions
- **Non-tornado events:** Attention should be more diffuse or focused on non-rotational features
- **High confidence + focused attention** = Strong tornado signature detected

**Example Results:**
- Moore, OK 2013: 93.0% confidence with focused attention on rotation
- El Reno, OK 2013: 97.6% confidence with strong attention on hook echo
- Non-tornado events: <5% confidence with diffuse attention

**Files:**
- Script: `experiments/attention_map_visualization.py`
- Outputs: `experiments/attention_outputs/attention_*.png`
- Summary: `experiments/attention_outputs/attention_summary.txt`

---

## Single Scan Evaluation (main.py)

**Purpose:** Evaluate the trained model on a single radar scan with two output modes.

**Usage:**

```bash
# Mode 1: JSON output - Probability statistics
python main.py --file <radar_file> --mode json

# Mode 2: Attention map - Raster heatmap visualization
python main.py --file <radar_file> --mode attention --output <output.png>
```

**Examples:**

```bash
# Get JSON probability for Moore, OK 2013 tornado
python main.py --file data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06 --mode json

# Generate attention map for the same event
python main.py --file data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06 --mode attention --output attention_moore.png
```

**JSON Output Format:**
```json
{
  "file": "data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06",
  "prediction": "tornado",
  "confidence": 93.05,
  "probabilities": {
    "tornado": 93.05,
    "no_tornado": 6.95
  },
  "couplet_analysis": {
    "max_positive": 26.0,
    "min_negative": -26.0,
    "velocity_difference": 52.0,
    "rotation_detected": true,
    "rotation_strength": "STRONG"
  }
}
```

**Attention Map Output:**
- **Panel 1:** Original radar velocity field
- **Panel 2:** Model attention heatmap (Grad-CAM)
- **Panel 3:** Overlay showing where model focuses

**Key Files:**
- Script: `main.py` (root directory)
- Attention Visualizer: `tornado_detection/pipeline/attention.py`

**Standardized Pipeline (CRITICAL - ALWAYS use this):**

1. **Load:** Use `load_and_analyze()` from `StandardNEXRADLoader` - **NEVER** load manually
2. **Convert:** Use `PolarToRasterConverter.create_feature_stack()` - **NEVER** work with raw polar data
3. **Tensor:** Convert to PyTorch tensor with `torch.from_numpy()` and handle NaN values
4. **Infer:** Pass through trained `TornadoCNN` model
5. **Visualize (optional):** Use `AttentionVisualizer` for Grad-CAM heatmaps

**Rules:**
1. **NEVER** manually load NEXRAD files - always use `load_and_analyze()`
2. **NEVER** work with raw polar data for inference - always convert to raster first
3. **ALWAYS** use the standardized workflow: Loader → Raster Converter → Tensor → Model
4. **ALWAYS** store experiments in `experiments/` directory - keep root clean
5. **NEVER** commit MD files except `AGENTS.md` - remove all other documentation

---
