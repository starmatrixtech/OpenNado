"""
Batch Segmentation Runner — Phase 1 of Temporal U-Net Pipeline

Processes a sequence of NEXRAD .V06 files through the U-Net segmentation model,
feeds the binary masks into StormTracker for cross-scan identity, and outputs
a per-track timeline: position, size, confidence over time.

Usage:
    python experiments/batch_segmentation.py --input data/nexrad/events/KDMX_20240610/
    python experiments/batch_segmentation.py --input data/nexrad/events/KDMX_20240610/ --output results.json
    python experiments/batch_segmentation.py --input data/nexrad/events/KDMX_20240610/ --output results.json --vis
    python experiments/batch_segmentation.py --files file1.V06 file2.V06 file3.V06
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

# ─── Project imports ─────────────────────────────────────────────────────────

from tornado_detection.pipeline.standard_loader import load_and_analyze
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
from tornado_detection.segmentation.unet_model import UNet
from tornado_detection.segmentation.storm_tracker import StormTracker
from tornado_detection.segmentation.models import StormSegment, StormTrack

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("batch_segmentation")


# ─── Data classes ────────────────────────────────────────────────────────────

@dataclass
class ScanResult:
    """Per-scan segmentation + tracking result."""
    file: str
    scan_index: int
    timestamp: Optional[str]
    raw_pred_max: float  # max of raw U-Net probability (before threshold)
    pred_max: float      # max of binary mask (0 or 1)
    pred_mean: float
    pred_pixels: int
    coverage_pct: float
    objects: List[Dict[str, Any]]  # StormSegment dicts
    tracks: List[Dict[str, Any]]   # Active StormTrack dicts


@dataclass
class BatchResult:
    """Full batch result with all scans + track timelines."""
    input_files: List[str]
    scans: List[ScanResult] = field(default_factory=list)
    track_timelines: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_files": self.input_files,
            "num_scans": len(self.scans),
            "scans": [asdict(s) for s in self.scans],
            "track_timelines": self.track_timelines,
            "summary": self.summary,
        }


# ─── Pipeline helpers ────────────────────────────────────────────────────────

def load_unet(model_path: str, device: str) -> UNet:
    """Load U-Net checkpoint, return model in eval mode."""
    if not os.path.exists(model_path):
        log.warning("U-Net checkpoint not found at %s — skipping segmentation", model_path)
        return None

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Handle both state_dict-only and full checkpoint formats
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        state_dict = checkpoint.state_dict()

    model = UNet(in_channels=3, out_channels=1)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    log.info("U-Net loaded from %s", model_path)
    return model


def run_segmentation(
    file_path: str,
    model: UNet,
    converter: PolarToRasterConverter,
    device: str,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, Optional[str]]:
    """
    Run single-scan segmentation.
    Returns (binary_mask, raw_probability_map, timestamp_str).
    """
    loader_result = load_and_analyze(file_path)
    if loader_result is None:
        raise RuntimeError(f"Failed to load {file_path}")

    # Extract timestamp from loader result if available
    timestamp = None
    metadata = loader_result.get("metadata", {})
    if isinstance(metadata, dict):
        ts = metadata.get("time", metadata.get("timestamp", None))
        if ts:
            timestamp = str(ts)

    feature_stack = converter.create_feature_stack(
        loader_result=loader_result,
        features=["reflectivity", "velocity", "velocity_abs"],
    )

    tensor = torch.from_numpy(feature_stack).float().unsqueeze(0)
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)
    tensor = tensor.to(device)

    with torch.no_grad():
        raw = torch.sigmoid(model(tensor)).squeeze().cpu().numpy()

    binary_mask = (raw > threshold).astype(np.uint8)
    return binary_mask, raw, timestamp


def mask_to_segments(mask: np.ndarray) -> List[StormSegment]:
    """
    Extract connected components from binary mask and convert to StormSegment list.
    Uses scipy ndimage label for connected-components.
    """
    from scipy import ndimage

    labeled, num_features = ndimage.label(mask)
    segments = []

    for i in range(1, num_features + 1):
        component = (labeled == i)
        coords = np.column_stack(np.where(component))  # (y, x)

        centroid_y, centroid_x = np.mean(coords, axis=0)
        area = int(component.sum())

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        seg = StormSegment(
            storm_id=i,
            centroid=(float(centroid_y), float(centroid_x)),
            area=area,
            bbox=(int(y_min), int(x_min), int(y_max), int(x_max)),
        )
        segments.append(seg)

    return segments


# ─── Main batch runner ──────────────────────────────────────────────────────

def run_batch(
    file_paths: List[str],
    unet_model_path: str,
    output_path: Optional[str] = None,
    vis: bool = False,
    threshold: float = 0.05,
    grid_size: int = 256,
    tracker_params: Optional[Dict[str, Any]] = None,
) -> BatchResult:
    """
    Process a sequence of .V06 files through U-Net + StormTracker.

    Args:
        file_paths: List of .V06 file paths (should be chronological).
        unet_model_path: Path to U-Net checkpoint.
        output_path: Optional path to write JSON results.
        vis: If True, generate per-scan visualization PNGs.
        threshold: Binary mask threshold for U-Net predictions.
        grid_size: Raster grid size (default 256).
        tracker_params: Optional dict of StormTracker parameters.

    Returns:
        BatchResult with all scans, track timelines, and summary.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s", device)

    model = load_unet(unet_model_path, device)
    if model is None:
        log.error("Cannot proceed without U-Net model.")
        sys.exit(1)

    converter = PolarToRasterConverter(grid_size=grid_size)

    tracker_init = tracker_params or {}
    tracker = StormTracker(**tracker_init)

    batch = BatchResult(input_files=file_paths)
    track_timelines: Dict[int, List[Dict[str, Any]]] = {}

    for idx, fpath in enumerate(file_paths):
        log.info("--- Scan %d/%d: %s ---", idx + 1, len(file_paths), os.path.basename(fpath))
        t0 = time.time()

        try:
            mask, raw_prob, timestamp = run_segmentation(fpath, model, converter, device, threshold)
        except Exception as e:
            log.warning("Skipping %s: %s", os.path.basename(fpath), e)
            # Record empty scan to maintain index alignment
            scan_result = ScanResult(
                file=fpath,
                scan_index=idx,
                timestamp=None,
                raw_pred_max=0.0,
                pred_max=0.0,
                pred_mean=0.0,
                pred_pixels=0,
                coverage_pct=0.0,
                objects=[],
                tracks=[],
            )
            batch.scans.append(scan_result)
            continue

        # Raw U-Net probability statistics (before threshold)
        raw_pred_max = float(raw_prob.max()) if raw_prob.size else 0.0

        # Binary mask statistics
        pred_max = float(mask.max()) if mask.size else 0.0
        pred_mean = float(mask.mean())
        pred_pixels = int(mask.sum())
        coverage_pct = float(pred_pixels / mask.size * 100) if mask.size else 0.0

        # Extract segments from mask
        segments = mask_to_segments(mask)

        # Feed into tracker
        tracker.track(segments, timestamp=float(timestamp) if timestamp else None)

        # Build scan result
        scan_result = ScanResult(
            file=fpath,
            scan_index=idx,
            timestamp=timestamp,
            raw_pred_max=raw_pred_max,
            pred_max=pred_max,
            pred_mean=pred_mean,
            pred_pixels=pred_pixels,
            coverage_pct=coverage_pct,
            objects=[asdict(o) for o in segments],
            tracks=[asdict(t) for t in tracker.get_active_tracks()],
        )
        batch.scans.append(scan_result)

        elapsed = time.time() - t0
        active_tracks = tracker.get_active_tracks()
        log.info(
            "  pred_max=%.4f  pred_pixels=%d  segments=%d  active_tracks=%d  (%.1fs)",
            pred_max, pred_pixels, len(segments), len(active_tracks), elapsed,
        )

        # Record track timelines
        for track in tracker.get_active_tracks():
            tid = track.track_id
            if tid not in track_timelines:
                track_timelines[tid] = []
            seg_history = track.segment_history
            latest_seg = seg_history[-1] if seg_history else None
            track_timelines[tid].append({
                "track_id": tid,
                "scan_index": idx,
                "file": os.path.basename(fpath),
                "timestamp": timestamp,
                "centroid": list(latest_seg.centroid) if latest_seg else None,
                "area": latest_seg.area if latest_seg else None,
                "max_reflectivity": latest_seg.max_reflectivity if latest_seg else None,
                "age": track.total_scans,
                "active": track.is_active,
            })

        # Optional visualization
        if vis and segments:
            _generate_vis(
                mask=mask,
                segments=segments,
                tracker=tracker,
                scan_idx=idx,
                file_path=fpath,
            )

    # Build summary
    batch.track_timelines = track_timelines
    batch.summary = _build_summary(batch)

    # Write JSON output
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(batch.to_dict(), f, indent=2, default=str)
        log.info("Results written to %s", output_path)

    return batch


def _build_summary(batch: BatchResult) -> Dict[str, Any]:
    """Build a human-readable summary of the batch run."""
    total_scans = len(batch.scans)
    scans_with_objects = sum(1 for s in batch.scans if s.objects)
    total_tracks = len(batch.track_timelines)

    # Persistence analysis
    persistent_tracks = []
    transient_tracks = []

    for tid, timeline in batch.track_timelines.items():
        # Count consecutive active frames
        max_consecutive = 0
        current_consecutive = 0
        for entry in timeline:
            if entry["active"]:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0

        total_frames = len(timeline)
        if max_consecutive >= 3:
            persistent_tracks.append({
                "track_id": tid,
                "total_frames": total_frames,
                "max_consecutive": max_consecutive,
                "persistence_ratio": max_consecutive / total_frames if total_frames else 0,
            })
        else:
            transient_tracks.append({
                "track_id": tid,
                "total_frames": total_frames,
                "max_consecutive": max_consecutive,
            })

    # Per-scan statistics
    scan_stats = {
        "mean_pred_max": float(np.mean([s.pred_max for s in batch.scans])) if batch.scans else 0,
        "max_pred_max": float(np.max([s.pred_max for s in batch.scans])) if batch.scans else 0,
        "mean_coverage_pct": float(np.mean([s.coverage_pct for s in batch.scans])) if batch.scans else 0,
    }

    return {
        "total_scans": total_scans,
        "scans_with_objects": scans_with_objects,
        "object_ratio": scans_with_objects / total_scans if total_scans else 0,
        "total_tracks": total_tracks,
        "persistent_tracks": len(persistent_tracks),
        "transient_tracks": len(transient_tracks),
        "persistent_details": persistent_tracks,
        "transient_details": transient_tracks,
        "scan_stats": scan_stats,
    }


def _generate_vis(
    mask: np.ndarray,
    segments: List[StormSegment],
    tracker: StormTracker,
    scan_idx: int,
    file_path: str,
):
    """Generate a per-scan visualization PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(mask, cmap="hot", interpolation="nearest")

    # Annotate segments with track IDs
    for seg in segments:
        cy, cx = seg.centroid
        # Find which track this segment belongs to
        track_id = "?"
        for t in tracker.get_active_tracks():
            if t.segment_history and t.segment_history[-1].storm_id == seg.storm_id:
                track_id = str(t.track_id)
                break

        label = f"T{track_id} A={seg.area}"
        ax.plot(cx, cy, "wx", markersize=10, markeredgewidth=2)
        ax.annotate(label, (cx + 5, cy), color="white", fontsize=8, fontweight="bold")

    ax.set_title(f"Scan {scan_idx}: {os.path.basename(file_path)}")
    ax.axis("off")

    out_dir = Path("experiments/batch_vis")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"scan_{scan_idx:03d}.png"
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    log.info("  Visualization saved to %s", out_path)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch Segmentation Runner — Process .V06 sequences through U-Net + StormTracker",
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        help="Input directory containing .V06 files (sorted chronologically by filename)",
    )
    parser.add_argument(
        "--files", "-f",
        nargs="+",
        type=str,
        help="Explicit list of .V06 files (alternative to --input)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="experiments/batch_results.json",
        help="Output JSON path (default: experiments/batch_results.json)",
    )
    parser.add_argument(
        "--vis", "-v",
        action="store_true",
        help="Generate per-scan visualization PNGs",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.05,
        help="Binary mask threshold for U-Net (default: 0.05)",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=256,
        help="Raster grid size (default: 256)",
    )
    parser.add_argument(
        "--unet-model",
        type=str,
        default="experiments/physics_segmentation_training/best_model.pth",
        help="Path to U-Net checkpoint",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=500.0,
        help="StormTracker max cost for Hungarian matching (default: 500.0)",
    )
    parser.add_argument(
        "--min-iou",
        type=float,
        default=0.1,
        help="StormTracker min IoU for matching (default: 0.1)",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=10,
        help="StormTracker max age before deactivation (default: 10)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=10,
        help="StormTracker min object area (default: 10)",
    )
    return parser.parse_args()


def collect_files(input_dir: str) -> List[str]:
    """Collect .V06 files from directory, sorted by filename (chronological)."""
    p = Path(input_dir)
    if not p.is_dir():
        log.error("Input directory does not exist: %s", input_dir)
        sys.exit(1)

    # Match both *.V06 and *_V06 (some files lack the dot)
    files = sorted(p.glob("*.V06")) + sorted(p.glob("*_V06"))
    # Deduplicate (a file matching both patterns would appear twice)
    seen = set()
    unique_files = []
    for f in files:
        if f not in seen:
            seen.add(f)
            unique_files.append(f)
    files = unique_files
    if not files:
        log.error("No *_V06 files found in %s", input_dir)
        sys.exit(1)

    log.info("Found %d radar files in %s", len(files), input_dir)
    return [str(f) for f in files]


def main():
    args = parse_args()

    # Collect file list
    if args.files:
        file_paths = args.files
    elif args.input:
        file_paths = collect_files(args.input)
    else:
        log.error("Specify --input <directory> or --files <file1> <file2> ...")
        sys.exit(1)

    log.info("Processing %d files...", len(file_paths))

    tracker_params = {
        "max_displacement": args.max_cost,       # maps to max pixel displacement
        "track_timeout": args.max_age,           # maps to orphaned track timeout
        "motion_prediction_window": 4,
    }

    batch = run_batch(
        file_paths=file_paths,
        unet_model_path=args.unet_model,
        output_path=args.output,
        vis=args.vis,
        threshold=args.threshold,
        grid_size=args.grid_size,
        tracker_params=tracker_params,
    )

    # Print summary
    summary = batch.summary
    print("\n" + "=" * 60)
    print("BATCH SEGMENTATION SUMMARY")
    print("=" * 60)
    print(f"  Total scans:          {summary['total_scans']}")
    print(f"  Scans with objects:   {summary['scans_with_objects']}")
    print(f"  Object ratio:         {summary['object_ratio']:.1%}")
    print(f"  Total tracks:         {summary['total_tracks']}")
    print(f"  Persistent (3+):      {summary['persistent_tracks']}")
    print(f"  Transient:            {summary['transient_tracks']}")
    print(f"  Mean pred_max:        {summary['scan_stats']['mean_pred_max']:.4f}")
    print(f"  Max pred_max:         {summary['scan_stats']['max_pred_max']:.4f}")
    print(f"  Mean coverage:        {summary['scan_stats']['mean_coverage_pct']:.4f}%")
    print("=" * 60)

    if summary["persistent_tracks"]:
        print("\nPersistent tracks (3+ consecutive frames):")
        for pt in summary["persistent_details"]:
            print(f"  Track {pt['track_id']}: {pt['max_consecutive']}/{pt['total_frames']} frames "
                  f"({pt['persistence_ratio']:.0%} persistence)")

    if summary["transient_tracks"]:
        print("\nTransient tracks:")
        for tt in summary["transient_details"]:
            print(f"  Track {tt['track_id']}: max {tt['max_consecutive']} consecutive "
                  f"({tt['total_frames']} total frames)")

    print(f"\nResults: {args.output}")


if __name__ == "__main__":
    main()
