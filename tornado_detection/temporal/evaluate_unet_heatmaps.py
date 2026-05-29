"""
U-Net Heatmap Evaluation — Generate probability heatmaps and evaluate against ground truth

For each labeled event:
  1. Run U-Net segmentation → raw probability heatmap
  2. Compute per-scan metrics (pred_max, coverage, etc.)
  3. Aggregate to event-level prediction
  4. Compare against ground truth label
  5. Generate heatmap visualizations

Usage:
    python experiments/evaluate_unet_heatmaps.py --output experiments/unet_heatmap_eval/
    python experiments/evaluate_unet_heatmaps.py --events KTLX_20130520 KTLX_20130531 --output experiments/unet_heatmap_eval/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("unet_heatmap_eval")


# ─── Data classes ────────────────────────────────────────────────────────────

@dataclass
class ScanHeatmap:
    """Per-scan U-Net heatmap result."""
    file: str
    scan_index: int
    heatmap: np.ndarray  # raw probability map [0, 1]
    pred_max: float
    pred_mean: float
    pred_std: float
    pred_p95: float  # 95th percentile
    coverage_pct: float  # % pixels > threshold
    top_region_centroid: Tuple[float, float]  # (x, y) of max probability pixel
    top_region_value: float


@dataclass
class EventHeatmapResult:
    """Aggregated heatmap result for an event."""
    event_name: str
    label: str  # "tornado" or "non-tornado"
    num_scans: int
    scans_processed: int = 0
    scan_results: List[ScanHeatmap] = field(default_factory=list)
    # Aggregated features
    mean_pred_max: float = 0.0
    max_pred_max: float = 0.0
    mean_coverage: float = 0.0
    max_coverage: float = 0.0
    mean_pred_mean: float = 0.0
    # Prediction
    predicted_tornado: bool = False
    confidence: float = 0.0
    # Heatmap composite (average across scans)
    composite_heatmap: Optional[np.ndarray] = None


# ─── U-Net Loading ───────────────────────────────────────────────────────────

def load_unet(model_path: str, device: str) -> torch.nn.Module:
    """Load U-Net checkpoint."""
    from tornado_detection.segmentation.unet_model import UNet

    if not Path(model_path).exists():
        raise FileNotFoundError(f"U-Net checkpoint not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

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
    return model


# ─── Single Scan Processing ─────────────────────────────────────────────────

def process_scan(
    file_path: str,
    model: torch.nn.Module,
    converter,
    device: str,
    threshold: float = 0.05,
) -> Optional[ScanHeatmap]:
    """Process a single scan through U-Net and return heatmap result."""
    from tornado_detection.pipeline.standard_loader import load_and_analyze

    try:
        result = load_and_analyze(file_path)
        if result is None:
            return None

        feature_stack = converter.create_feature_stack(
            loader_result=result,
            features=["reflectivity", "velocity", "velocity_abs"],
        )

        tensor = torch.from_numpy(feature_stack).float().unsqueeze(0)
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)
        tensor = tensor.to(device)

        with torch.no_grad():
            raw_prob = torch.sigmoid(model(tensor)).squeeze().cpu().numpy()

        # Compute metrics
        pred_max = float(raw_prob.max())
        pred_mean = float(raw_prob.mean())
        pred_std = float(raw_prob.std())
        pred_p95 = float(np.percentile(raw_prob, 95))

        binary_mask = (raw_prob > threshold).astype(np.uint8)
        coverage_pct = float(binary_mask.sum() / binary_mask.size * 100)

        # Find top region
        flat_idx = raw_prob.argmax()
        y, x = np.unravel_index(flat_idx, raw_prob.shape)

        return ScanHeatmap(
            file=file_path,
            scan_index=0,  # will be set by caller
            heatmap=raw_prob,
            pred_max=pred_max,
            pred_mean=pred_mean,
            pred_std=pred_std,
            pred_p95=pred_p95,
            coverage_pct=coverage_pct,
            top_region_centroid=(float(x), float(y)),
            top_region_value=pred_max,
        )
    except Exception as e:
        log.warning("Failed to process %s: %s", Path(file_path).name, e)
        return None


# ─── Event Processing ────────────────────────────────────────────────────────

def process_event(
    event_dir: Path,
    label: str,
    model: torch.nn.Module,
    converter,
    device: str,
    threshold: float = 0.05,
) -> Optional[EventHeatmapResult]:
    """Process all scans in an event directory."""
    event_name = event_dir.name

    # Collect files (sorted chronologically)
    files = sorted(event_dir.glob("*.V06")) + sorted(event_dir.glob("*_V06"))
    seen = set()
    unique_files = []
    for f in files:
        if f not in seen:
            seen.add(f)
            unique_files.append(f)
    files = unique_files

    if not files:
        log.warning("No radar files in %s", event_name)
        return None

    log.info("Processing %s (%s, %d files)...", event_name, label, len(files))

    result = EventHeatmapResult(
        event_name=event_name,
        label=label,
        num_scans=len(files),
    )

    heatmaps = []
    for idx, fpath in enumerate(files):
        t0 = time.time()
        scan = process_scan(str(fpath), model, converter, device, threshold)
        if scan is not None:
            scan.scan_index = idx
            result.scan_results.append(scan)
            heatmaps.append(scan.heatmap)
            elapsed = time.time() - t0
            log.info("  Scan %d/%d: pred_max=%.4f coverage=%.2f%% (%.1fs)",
                     idx + 1, len(files), scan.pred_max, scan.coverage_pct, elapsed)

    result.scans_processed = len(result.scan_results)

    if not result.scan_results:
        log.warning("No scans processed for %s", event_name)
        return None

    # Aggregate features
    pred_maxes = [s.pred_max for s in result.scan_results]
    coverages = [s.coverage_pct for s in result.scan_results]
    pred_means = [s.pred_mean for s in result.scan_results]

    result.mean_pred_max = float(np.mean(pred_maxes))
    result.max_pred_max = float(np.max(pred_maxes))
    result.mean_coverage = float(np.mean(coverages))
    result.max_coverage = float(np.max(coverages))
    result.mean_pred_mean = float(np.mean(pred_means))

    # Composite heatmap (average across scans)
    result.composite_heatmap = np.mean(heatmaps, axis=0)

    # Simple threshold-based prediction
    # If max pred_max > 0.3, predict tornado
    result.predicted_tornado = result.max_pred_max > 0.3
    result.confidence = result.max_pred_max * 100

    return result


# ─── Heatmap Visualization ──────────────────────────────────────────────────

def generate_heatmap_viz(
    event_result: EventHeatmapResult,
    output_path: str,
    show_composite: bool = True,
    show_peak_scan: bool = True,
):
    """Generate heatmap visualization for an event."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_panels = sum([show_composite, show_peak_scan])
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    panel_idx = 0

    # Composite (average) heatmap
    if show_composite and event_result.composite_heatmap is not None:
        ax = axes[panel_idx]
        im = ax.imshow(event_result.composite_heatmap, cmap="inferno", vmin=0, vmax=1)
        ax.set_title(
            f"{event_result.event_name}\n"
            f"Composite (avg {event_result.scans_processed} scans)\n"
            f"Max: {event_result.max_pred_max:.3f} | "
            f"Label: {event_result.label.upper()}",
            fontsize=11, fontweight="bold"
        )
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        panel_idx += 1

    # Peak scan heatmap
    if show_peak_scan and event_result.scan_results:
        peak_scan = max(event_result.scan_results, key=lambda s: s.pred_max)
        ax = axes[panel_idx]
        im = ax.imshow(peak_scan.heatmap, cmap="inferno", vmin=0, vmax=1)

        # Mark the max probability pixel
        x, y = peak_scan.top_region_centroid
        ax.plot(x, y, "wx", markersize=15, markeredgewidth=2)
        ax.annotate(
            f"max={peak_scan.pred_max:.3f}",
            (x + 8, y), color="white", fontsize=9, fontweight="bold",
        )

        ax.set_title(
            f"Peak Scan ({Path(peak_scan.file).name})\n"
            f"pred_max={peak_scan.pred_max:.3f} | "
            f"coverage={peak_scan.coverage_pct:.1f}%\n"
            f"Prediction: {'TORNADO' if event_result.predicted_tornado else 'NO_TORNADO'}",
            fontsize=11, fontweight="bold"
        )
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        panel_idx += 1

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=120, bbox_inches="tight")
    plt.close(fig)


def generate_all_heatmaps_grid(
    results: List[EventHeatmapResult],
    output_path: str,
    max_events: int = 12,
):
    """Generate a grid of heatmaps for multiple events."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    events = results[:max_events]
    n = len(events)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    for i, event in enumerate(events):
        r, c = divmod(i, cols)
        ax = axes[r][c] if rows > 1 else axes[c]

        if event.composite_heatmap is not None:
            im = ax.imshow(event.composite_heatmap, cmap="inferno", vmin=0, vmax=1)
            correct = (event.predicted_tornado and event.label == "tornado") or \
                      (not event.predicted_tornado and event.label == "non-tornado")
            color = "green" if correct else "red"

            ax.set_title(
                f"{event.event_name}\n"
                f"max={event.max_pred_max:.2f} | label={event.label.upper()}\n"
                f"pred={'🌪️' if event.predicted_tornado else '✅'}",
                fontsize=9, color=color, fontweight="bold"
            )
            ax.axis("off")
        else:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(event.event_name, fontsize=9)
            ax.axis("off")

    # Hide unused subplots
    for i in range(n, rows * cols):
        r, c = divmod(i, cols)
        if rows > 1:
            axes[r][c].axis("off")
        else:
            axes[c].axis("off")

    plt.suptitle("U-Net Heatmap Evaluation — Composite Probability Maps", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("Grid saved to %s", out)


# ─── Accuracy Evaluation ────────────────────────────────────────────────────

def evaluate_accuracy(results: List[EventHeatmapResult]) -> Dict[str, Any]:
    """Compute accuracy metrics across all events."""
    if not results:
        return {}

    tp = fp = tn = fn = 0
    predictions = []

    for r in results:
        true_tornado = r.label == "tornado"
        pred_tornado = r.predicted_tornado

        if true_tornado and pred_tornado:
            tp += 1
        elif not true_tornado and pred_tornado:
            fp += 1
        elif not true_tornado and not pred_tornado:
            tn += 1
        else:
            fn += 1

        predictions.append({
            "event": r.event_name,
            "true_label": r.label,
            "predicted": "tornado" if pred_tornado else "no_tornado",
            "correct": true_tornado == pred_tornado,
            "max_pred_max": r.max_pred_max,
            "mean_pred_max": r.mean_pred_max,
            "max_coverage": r.max_coverage,
        })

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return {
        "total_events": total,
        "tornado_events": tp + fn,
        "non_tornado_events": tn + fp,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "predictions": predictions,
    }


# ─── Main Pipeline ──────────────────────────────────────────────────────────

def run_evaluation(
    events_dir: str = "data/nexrad/events",
    labels_file: str = "data/nexrad/labels.json",
    unet_model_path: str = "experiments/physics_segmentation_training/best_model.pth",
    output_dir: str = "experiments/unet_heatmap_eval",
    event_filter: Optional[List[str]] = None,
    threshold: float = 0.05,
    generate_viz: bool = True,
) -> Tuple[List[EventHeatmapResult], Dict[str, Any]]:
    """Run full U-Net heatmap evaluation."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s", device)

    # Load U-Net
    model = load_unet(unet_model_path, device)
    log.info("U-Net loaded from %s", unet_model_path)

    # Load converter
    from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
    converter = PolarToRasterConverter(grid_size=256)

    # Load labels
    with open(labels_file) as f:
        labels = json.load(f)

    # Group labels by event directory
    event_labels: Dict[str, str] = {}
    for file_path, label in labels.items():
        parts = file_path.split("/")
        if len(parts) >= 4:
            event_name = parts[3]
            event_labels[event_name] = label

    # Filter events
    if event_filter:
        event_labels = {k: v for k, v in event_labels.items() if k in event_filter}

    log.info("Evaluating %d labeled events...", len(event_labels))

    events_path = Path(events_dir)
    results: List[EventHeatmapResult] = []

    for event_name, label in event_labels.items():
        event_dir = events_path / event_name
        if not event_dir.is_dir():
            log.warning("Event directory not found: %s", event_dir)
            continue

        result = process_event(event_dir, label, model, converter, device, threshold)
        if result is not None:
            results.append(result)

            # Generate per-event heatmap
            if generate_viz:
                viz_path = Path(output_dir) / f"heatmap_{event_name}.png"
                generate_heatmap_viz(result, str(viz_path))

    # Generate grid visualization
    if generate_viz and results:
        grid_path = Path(output_dir) / "heatmap_grid.png"
        generate_all_heatmaps_grid(results, str(grid_path))

    # Compute accuracy
    metrics = evaluate_accuracy(results)

    # Save results
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save detailed results
    detailed = {
        "events": [
            {
                "event_name": r.event_name,
                "label": r.label,
                "num_scans": r.num_scans,
                "scans_processed": r.scans_processed,
                "mean_pred_max": r.mean_pred_max,
                "max_pred_max": r.max_pred_max,
                "mean_coverage": r.mean_coverage,
                "max_coverage": r.max_coverage,
                "predicted_tornado": r.predicted_tornado,
                "confidence": r.confidence,
            }
            for r in results
        ],
        "metrics": metrics,
    }

    with open(out_dir / "evaluation_results.json", "w") as f:
        json.dump(detailed, f, indent=2)
    log.info("Results saved to %s/evaluation_results.json", output_dir)

    return results, metrics


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="U-Net Heatmap Evaluation — Generate probability heatmaps and evaluate against ground truth",
    )
    parser.add_argument("--events", "-e", nargs="+", type=str, help="Specific event directories to evaluate")
    parser.add_argument("--output", "-o", type=str, default="experiments/unet_heatmap_eval")
    parser.add_argument("--threshold", "-t", type=float, default=0.05, help="Binary mask threshold")
    parser.add_argument("--unet-model", type=str, default="experiments/physics_segmentation_training/best_model.pth")
    parser.add_argument("--no-viz", action="store_true", help="Skip visualization generation")
    return parser.parse_args()


def main():
    args = parse_args()

    results, metrics = run_evaluation(
        event_filter=args.events,
        output_dir=args.output,
        threshold=args.threshold,
        unet_model_path=args.unet_model,
        generate_viz=not args.no_viz,
    )

    # Print summary
    print("\n" + "=" * 70)
    print("U-NET HEATMAP EVALUATION RESULTS")
    print("=" * 70)
    print(f"  Total events:       {metrics.get('total_events', 0)}")
    print(f"  Tornado events:     {metrics.get('tornado_events', 0)}")
    print(f"  Non-tornado events: {metrics.get('non_tornado_events', 0)}")
    print()
    print(f"  Accuracy:           {metrics.get('accuracy', 0) * 100:.1f}%")
    print(f"  Precision:          {metrics.get('precision', 0) * 100:.1f}%")
    print(f"  Recall:             {metrics.get('recall', 0) * 100:.1f}%")
    print(f"  F1 Score:           {metrics.get('f1_score', 0) * 100:.1f}%")
    print()
    print(f"  True Positives:     {metrics.get('true_positives', 0)}")
    print(f"  False Positives:    {metrics.get('false_positives', 0)}")
    print(f"  True Negatives:     {metrics.get('true_negatives', 0)}")
    print(f"  False Negatives:    {metrics.get('false_negatives', 0)}")
    print()

    print("Per-event predictions:")
    print(f"  {'Event':<25} {'Label':<12} {'Predicted':<12} {'Max Pred':<10} {'Correct':<8}")
    print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*10} {'-'*8}")
    for pred in metrics.get("predictions", []):
        status = "✓" if pred["correct"] else "✗"
        print(f"  {pred['event']:<25} {pred['true_label']:<12} "
              f"{pred['predicted']:<12} {pred['max_pred_max']:<10.3f} {status:<8}")

    print(f"\n  Output: {args.output}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
