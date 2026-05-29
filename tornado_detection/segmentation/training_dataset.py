"""
Training Dataset for U-Net Segmentation (v3.0)

Loads pre-computed weighted masks from split_manifest.json +
weighted_masks/ directories. Supports train/val/test splits and
balanced sampling for two-phase training.

Weighted masks preserve continuous physics signal with class-based
weighting: tornado (weight=1.0, range 0-1) and non-tornado (weight=0.5, range 0-0.5).
"""

import os
import json
import glob
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


class PhysicsMaskDataset(Dataset):
    """
    PyTorch Dataset that loads pre-computed weighted physics masks.

    Each sample is a (features, mask, label) tuple loaded directly from
    .npz files in data/nexrad/physics_inputs/ and data/nexrad/weighted_masks/.
    Splits are taken from split_manifest.json so the temporal holdout is respected.

    Mask files are named: {event_id}_{scan_filename}.npz
    e.g. KTLX_20130520_KTLX20130520_180717_V06.npz
    """

    def __init__(
        self,
        split: str = "train",
        base_dir: str = "data/nexrad",
        include_label: Optional[str] = None,
    ):
        """
        Args:
            split: One of 'train', 'validation', 'test'.
            base_dir: Root data directory.
            include_label: If set, only include samples with this label
                           ('tornado' or 'non_tornado').  None = all.
        """
        self.base_dir = Path(base_dir)
        self.split = split
        self.inputs_dir = self.base_dir / "physics_inputs"
        self.masks_dir = self.base_dir / "weighted_masks"

        # Load split manifest
        manifest_path = self.base_dir / "split_manifest.json"
        with open(manifest_path) as f:
            manifest = json.load(f)

        # Get event IDs for this split
        split_events = manifest["splits"][split]
        tornado_ids = split_events.get("tornado", [])
        non_tornado_ids = split_events.get("non_tornado", [])

        # Build lookup: event_id -> label
        self.event_ids = []
        self.labels = []
        self.mask_files = []

        for event_id, label in (
            [(e, "tornado") for e in tornado_ids]
            + [(e, "non_tornado") for e in non_tornado_ids]
        ):
            if include_label is not None and label != include_label:
                continue

            # Find matching .npz files
            # event_id in manifest: KTLX_20130520_UTC20
            # mask prefix: KTLX_20130520_ (strip _UTCxx)
            prefix = event_id.rsplit("_", 1)[0]  # strip _UTCxx
            pattern = str(self.masks_dir / f"{prefix}_*.npz")
            files = sorted(glob.glob(pattern))

            for fp in files:
                self.event_ids.append(event_id)
                self.mask_files.append(fp)
                self.labels.append(label)

        print(
            f"PhysicsMaskDataset [{split}]: "
            f"{len(self)} samples "
            f"(tornado={sum(1 for l in self.labels if l == 'tornado')}, "
            f"non_tornado={sum(1 for l in self.labels if l == 'non_tornado')})"
        )

    def __len__(self) -> int:
        return len(self.mask_files)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        mask_path = self.mask_files[idx]

        # Load features from physics_inputs (same stem)
        stem = os.path.splitext(os.path.basename(mask_path))[0]
        features_path = self.inputs_dir / f"{stem}.npz"

        features_data = np.load(str(features_path))
        features = features_data["features"]  # (C, H, W)

        # Load weighted mask
        mask_data = np.load(str(mask_path))
        mask = mask_data["mask"]  # (H, W)

        # Clean NaN/Inf in features (radar data has大量 NaN for no-coverage areas)
        features = np.nan_to_num(features, nan=0.0, posinf=100.0, neginf=-100.0)

        # Convert to tensors
        features_tensor = torch.from_numpy(features.astype(np.float32))
        mask_tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)  # (1, H, W)

        return {
            "features": features_tensor,
            "mask": mask_tensor,
            "label": self.labels[idx],
            "event_id": self.event_ids[idx],
            "stem": stem,
        }


def get_train_val_datasets(
    base_dir: str = "data/nexrad",
    balanced_phase1: bool = True,
    phase1_max_per_class: int = 90,
):
    """
    Get train and validation datasets.

    For Phase 1 (balanced): subsample to ~90 events per class.
    For Phase 2 (full): use all samples.

    Args:
        base_dir: Root data directory.
        balanced_phase1: If True, subsample for balanced Phase 1 training.
        phase1_max_per_class: Max events per class for Phase 1.

    Returns:
        train_dataset, val_dataset
    """
    if balanced_phase1:
        # Phase 1: balanced sampling
        train_t = PhysicsMaskDataset(split="train", base_dir=base_dir, include_label="tornado")
        train_nt = PhysicsMaskDataset(split="train", base_dir=base_dir, include_label="non_tornado")

        # Subsample to phase1_max_per_class events each
        # Group by event_id
        def subsample_by_event(dataset, max_events):
            events = {}
            for i in range(len(dataset)):
                eid = dataset.event_ids[i]
                if eid not in events:
                    events[eid] = []
                events[eid].append(i)

            selected_indices = []
            for eid, indices in events.items():
                if len(selected_indices) < max_events * len(indices):
                    # Take all scans from this event
                    selected_indices.extend(indices)
                if len([i for i in selected_indices if dataset.event_ids[selected_indices.index(i)] in list(events.keys())[:max_events]]) >= max_events * 20:
                    break

            # Simpler: just take first max_events from each
            event_list = list(events.keys())[:max_events]
            final_indices = []
            for eid in event_list:
                final_indices.extend(events[eid])

            # Create subset dataset
            subset = SubsetDataset(dataset, final_indices)
            return subset

        # Simpler approach: just limit total samples
        import random
        random.seed(42)

        # Sample tornado events
        t_events = list(set(train_t.event_ids))[:phase1_max_per_class]
        t_indices = [i for i in range(len(train_t)) if train_t.event_ids[i] in t_events]

        # Sample non-tornado events
        nt_events = list(set(train_nt.event_ids))[:phase1_max_per_class]
        nt_indices = [i for i in range(len(train_nt)) if train_nt.event_ids[i] in nt_events]

        train_dataset = CombinedDataset(
            [train_t, train_nt],
            [t_indices, nt_indices]
        )
    else:
        train_dataset = PhysicsMaskDataset(split="train", base_dir=base_dir)

    val_dataset = PhysicsMaskDataset(split="validation", base_dir=base_dir)

    return train_dataset, val_dataset


class SubsetDataset(Dataset):
    """Subset of a dataset using specific indices."""
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


class CombinedDataset(Dataset):
    """Combine multiple datasets with specific index selections."""
    def __init__(self, datasets, index_lists):
        self.datasets = datasets
        self.index_lists = index_lists
        self.total = sum(len(idx) for idx in index_lists)
        # Build flat mapping
        self._mapping = []
        for ds, indices in zip(datasets, index_lists):
            for i in indices:
                self._mapping.append((ds, i))

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        ds, i = self._mapping[idx]
        return ds[i]


def get_dataloaders(
    batch_size: int = 8,
    balanced_phase1: bool = True,
    tornado_oversample_weight: float = 3.0,
    base_dir: str = "data/nexrad",
):
    """
    Get train and validation dataloaders.

    Args:
        batch_size: Batch size.
        balanced_phase1: If True, use balanced Phase 1 sampling.
        tornado_oversample_weight: Oversampling weight for tornado events in Phase 2.
        base_dir: Root data directory.

    Returns:
        train_loader, val_loader
    """
    train_dataset, val_dataset = get_train_val_datasets(
        base_dir=base_dir,
        balanced_phase1=balanced_phase1,
    )

    if not balanced_phase1:
        # Phase 2: weighted sampling for tornado oversampling
        weights = []
        for label in train_dataset.labels:
            if label == "tornado":
                weights.append(tornado_oversample_weight)
            else:
                weights.append(1.0)

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=2,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return train_loader, val_loader
