# Training Script Guide

## 🛡️ SAFETY FEATURES (NEW!)

Your training script now has **automatic backup protection** to prevent accidental overwriting:

1. **Automatic Backup**: Before overwriting `best_model.pth`, the script automatically creates a backup at `best_model.pth.backup`
2. **Force Overwrite Flag**: Use `--force-overwrite` to explicitly override (no backup)
3. **Checkpoint History**: All epoch checkpoints are saved separately (`checkpoint_epoch_N.pth`)

---

## QUICK START

### Test the pipeline (no training):
```bash
python train.py --test
```

### Train with defaults (50 epochs, 3 channels):
```bash
python train.py
```

### Train with custom parameters:
```bash
python train.py --epochs 100 --batch-size 8 --lr 0.001 --input-channels 3
```

### Resume from checkpoint:
```bash
python train.py --resume experiments/training_output/checkpoint_epoch_10.pth
```

### Force overwrite (NO BACKUP - use with caution):
```bash
python train.py --force-overwrite
```

---

## COMMAND LINE OPTIONS

| Option | Default | Description |
|--------|---------|-------------|
| `--data-dir` | `data/nexrad/events` | Directory with NEXRAD data |
| `--input-channels` | `3` | 1=reflectivity, 2=ref+vel, 3=ref+vel+abs, 4=+gradient |
| `--epochs` | `50` | Number of training epochs |
| `--batch-size` | `4` | Batch size for training |
| `--lr` | `0.001` | Learning rate |
| `--weight-decay` | `1e-4` | L2 regularization |
| `--resume` | `None` | Resume from checkpoint |
| `--output-dir` | `experiments/training_output` | Where to save models |
| `--force-overwrite` | `False` | **Override without backup** |
| `--device` | `auto` | `cpu`, `cuda`, or `auto` |

---

## WHAT GETS SAVED

### In `experiments/training_output/`:
- **`best_model.pth`** - Best model (highest validation accuracy)
  - ⚠️ **Auto-backup created before overwrite** (unless `--force-overwrite`)
- **`checkpoint_epoch_N.pth`** - Checkpoint from each epoch
- **`best_model.pth.backup`** - Previous best model (auto-created)

### Checkpoint contains:
- Model state dict
- Optimizer state dict
- Epoch number
- Loss & accuracy metrics

---

## TRAINING FLOW

1. **Load data** → Auto-split 80/20 train/val
2. **Initialize model** → CNN with attention
3. **Train epochs** → Forward/backward passes
4. **Validate** → Check accuracy on held-out data
5. **Save best** → If val accuracy improves, save `best_model.pth`
   - Old `best_model.pth` → `best_model.pth.backup`
6. **Save checkpoint** → Every epoch saved as `checkpoint_epoch_N.pth`
7. **LR scheduling** → Auto-adjust learning rate based on val loss

---

## COMMON USE CASES

### 1. Quick test before full training:
```bash
python train.py --test
```

### 2. Train with existing model as starting point:
```bash
python train.py --resume experiments/training_output/best_model.pth --epochs 100
```

### 3. Train with different input features:
```bash
python train.py --input-channels 4 --epochs 100  # Add velocity gradient
```

### 4. Start fresh (overwrite everything):
```bash
python train.py --force-overwrite --epochs 200
```

### 5. Train on CPU only:
```bash
python train.py --device cpu
```

---

## RECOVERING FROM ACCIDENTAL OVERWRITE

If you accidentally overwrite your model without `--force-overwrite`:

```bash
# Your previous model is safe here:
cp experiments/training_output/best_model.pth.backup experiments/training_output/best_model.pth
```

---

## MONITORING TRAINING

Watch for:
- **Training loss decreasing** → Model learning
- **Validation accuracy increasing** → Generalizing well
- **Learning rate dropping** → Scheduler responding to plateau
- **Best model updating** → New best found

---

## TROUBLESHOOTING

**"No labels found"** → Your dataset needs `labels.json` for supervised training
**"CUDA out of memory"** → Reduce `--batch-size`
**"Model not improving"** → Try lower `--lr` or more `--epochs`

---

## FILES

- **Script**: `train.py` (root directory)
- **Model**: `tornado_detection/models/cnn.py`
- **Dataset**: `tornado_detection/pipeline/dataset.py`
- **Loader**: `tornado_detection/pipeline/standard_loader.py`
- **Converter**: `tornado_detection/pipeline/raster_converter.py`

---

**Remember**: Always let the script create backups automatically. Use `--force-overwrite` only when you're absolutely sure you want to lose the previous best model.
