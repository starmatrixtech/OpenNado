"""
Temporal Aggregation & Persistence — Phase 2 of Temporal U-Net Pipeline

Takes batch segmentation results and computes:
  1. Persistence scoring: rotation zones in 3+ consecutive scans are more likely real
  2. Temporal smoothing: average U-Net predictions across N-scan windows
  3. Early detection metrics: scans before known onset when rotation is first predicted
  4. Evolution integration: wire to evolution_agent for strengthening/weakening trends

Usage:
    python experiments/temporal_aggregation.py --input experiments/batch_results.json
    python experiments/temporal_aggregation.py --input experiments/batch_results.json --output experiments/temporal_analysis.json
    python experiments/temporal_aggregation.py --input experiments/batch_results.json --vis --onset-scan 5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("temporal_aggregation")


# ─── Data classes ────────────────────────────────────────────────────────────

@dataclass
class PersistenceScore:
    """Persistence analysis for a single track."""
    track_id: int
    total_frames: int
    max_consecutive: int
    persistence_ratio: float
    persistence_score: float  # 0-1 composite score
    is_persistent: bool  # True if 3+ consecutive
    frames_active: List[int]  # scan indices where track was active
    trend: str  # "strengthening", "weakening", "stable", "unknown"


@dataclass
class SmoothedSignal:
    """Temporally smoothed U-Net signal."""
    scan_index: int
    raw_pred_max: float
    smoothed_pred_max: float  # moving average
    smoothed_area: float  # moving average of pixel count
    window_size: int


@dataclass
class EarlyDetection:
    """Early detection analysis."""
    first_detection_scan: Optional[int]
    onset_scan: Optional[int]
    lead_scans: Optional[int]  # scans before onset
    lead_minutes: Optional[float]  # estimated minutes before onset
    detection_confidence: Optional[float]  # pred_max at first detection
    track_id: Optional[int]  # track that triggered first detection


@dataclass
class TemporalAnalysis:
    """Full temporal analysis result."""
    input_file: str
    num_scans: int
    persistence_scores: List[PersistenceScore] = field(default_factory=list)
    smoothed_signals: List[SmoothedSignal] = field(default_factory=list)
    early_detection: Optional[EarlyDetection] = None
    evolution_summary: Dict[str, Any] = field(default_factory=dict)
    high_confidence_tracks: List[int] = field(default_factory=list)
    filtered_tracks: List[int] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_file": self.input_file,
            "num_scans": self.num_scans,
            "persistence_scores": [asdict(p) for p in self.persistence_scores],
            "smoothed_signals": [asdict(s) for s in self.smoothed_signals],
            "early_detection": asdict(self.early_detection) if self.early_detection else None,
            "evolution_summary": self.evolution_summary,
            "high_confidence_tracks": self.high_confidence_tracks,
            "filtered_tracks": self.filtered_tracks,
            "summary": self.summary,
        }


# ─── Persistence scoring ─────────────────────────────────────────────────────

def compute_persistence_scores(
    track_timelines: Dict[int, List[Dict[str, Any]]],
    persistence_threshold: int = 3,
) -> List[PersistenceScore]:
    """
    Compute persistence score for each track.

    A track is considered persistent if it appears in >= persistence_threshold
    consecutive scans. The persistence score combines:
      - Consecutive ratio (max_consecutive / total_frames)
      - Frame coverage (active_frames / total_scans)
      - Area stability (lower variance = more persistent)
    """
    scores = []

    for tid, timeline in track_timelines.items():
        total_frames = len(timeline)
        if total_frames == 0:
            continue

        # Find max consecutive active frames
        max_consecutive = 0
        current_consecutive = 0
        frames_active = []

        for entry in timeline:
            if entry.get("active", False):
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
                frames_active.append(entry["scan_index"])
            else:
                current_consecutive = 0

        persistence_ratio = max_consecutive / total_frames if total_frames else 0

        # Area stability: lower variance = more persistent
        areas = [e.get("area", 0) for e in timeline if e.get("active")]
        area_stability = 1.0 - min(np.std(areas) / max(np.mean(areas), 1), 1.0) if len(areas) > 1 else 0.5

        # Composite persistence score (weighted)
        persistence_score = (
            0.4 * persistence_ratio +
            0.3 * (len(frames_active) / total_frames) +
            0.3 * area_stability
        )

        is_persistent = max_consecutive >= persistence_threshold

        # Determine trend from area sequence
        trend = _classify_trend(areas)

        scores.append(PersistenceScore(
            track_id=tid,
            total_frames=total_frames,
            max_consecutive=max_consecutive,
            persistence_ratio=persistence_ratio,
            persistence_score=persistence_score,
            is_persistent=is_persistent,
            frames_active=frames_active,
            trend=trend,
        ))

    # Sort by persistence score descending
    scores.sort(key=lambda s: s.persistence_score, reverse=True)
    return scores


def _classify_trend(values: List[float]) -> str:
    """Classify a numeric sequence as strengthening, weakening, or stable."""
    if len(values) < 3:
        return "unknown"

    # Simple linear regression slope
    x = np.arange(len(values), dtype=float)
    y = np.array(values, dtype=float)
    slope = np.polyfit(x, y, 1)[0]

    mean_val = np.mean(y)
    if mean_val == 0:
        return "unknown"

    relative_slope = slope / mean_val

    if relative_slope > 0.05:
        return "strengthening"
    elif relative_slope < -0.05:
        return "weakening"
    else:
        return "stable"


# ─── Temporal smoothing ──────────────────────────────────────────────────────

def compute_temporal_smoothing(
    scans: List[Dict[str, Any]],
    window_size: int = 3,
) -> List[SmoothedSignal]:
    """
    Apply moving-average smoothing to per-scan U-Net signals.

    Reduces per-scan noise by averaging pred_max and pixel counts across
    a sliding window.
    """
    if not scans:
        return []

    # Use raw_pred_max (continuous U-Net probability) for meaningful smoothing
    # Fall back to pred_max for older batch results that lack it
    pred_maxes = np.array([s.get("raw_pred_max", s.get("pred_max", 0)) for s in scans], dtype=float)
    pred_pixels = np.array([s["pred_pixels"] for s in scans], dtype=float)
    half_w = window_size // 2

    smoothed_max = np.copy(pred_maxes)
    smoothed_area = np.copy(pred_pixels)

    for i in range(len(pred_maxes)):
        lo = max(0, i - half_w)
        hi = min(len(pred_maxes), i + half_w + 1)
        smoothed_max[i] = np.mean(pred_maxes[lo:hi])
        smoothed_area[i] = np.mean(pred_pixels[lo:hi])

    signals = []
    for i, scan in enumerate(scans):
        signals.append(SmoothedSignal(
            scan_index=i,
            raw_pred_max=float(pred_maxes[i]),
            smoothed_pred_max=float(smoothed_max[i]),
            smoothed_area=float(smoothed_area[i]),
            window_size=window_size,
        ))

    return signals


# ─── Early detection ─────────────────────────────────────────────────────────

def compute_early_detection(
    track_timelines: Dict[int, List[Dict[str, Any]]],
    scans: List[Dict[str, Any]],
    onset_scan: Optional[int] = None,
    scans_per_minute: float = 5.0,
) -> EarlyDetection:
    """
    Determine how many scans before a known tornado onset the U-Net
    first predicts a rotation zone.

    Args:
        track_timelines: Per-track timeline from batch results.
        scans: Per-scan results.
        onset_scan: Scan index of known tornado onset (None = unknown).
        scans_per_minute: Estimated scan rate for converting scans to minutes.
    """
    # Find the earliest scan where any persistent track first appears
    first_detection_scan = None
    first_detection_track = None
    first_detection_confidence = None

    for tid, timeline in track_timelines.items():
        for entry in timeline:
            if entry.get("active"):
                si = entry["scan_index"]
                if first_detection_scan is None or si < first_detection_scan:
                    first_detection_scan = si
                    first_detection_track = tid
                    # Use area as proxy confidence
                    first_detection_confidence = entry.get("area", 0)

    if first_detection_scan is None:
        return EarlyDetection(
            first_detection_scan=None,
            onset_scan=onset_scan,
            lead_scans=None,
            lead_minutes=None,
            detection_confidence=None,
            track_id=None,
        )

    lead_scans = None
    lead_minutes = None

    if onset_scan is not None and first_detection_scan < onset_scan:
        lead_scans = onset_scan - first_detection_scan
        lead_minutes = lead_scans / scans_per_minute if scans_per_minute > 0 else None

    return EarlyDetection(
        first_detection_scan=first_detection_scan,
        onset_scan=onset_scan,
        lead_scans=lead_scans,
        lead_minutes=lead_minutes,
        detection_confidence=float(first_detection_confidence) if first_detection_confidence else None,
        track_id=first_detection_track,
    )


# ─── Evolution integration ───────────────────────────────────────────────────

def compute_evolution(
    track_timelines: Dict[int, List[Dict[str, Any]]],
    persistence_scores: List[PersistenceScore],
) -> Dict[str, Any]:
    """
    Compute per-track evolution trends using area and centroid sequences.
    Lightweight alternative to evolution_agent — focuses on rotation zone
    strengthening/weakening.
    """
    evolution = {}

    # Build persistence lookup
    persistence_lookup = {p.track_id: p for p in persistence_scores}

    for tid, timeline in track_timelines.items():
        areas = [e.get("area", 0) for e in timeline if e.get("active")]
        centroids = [e.get("centroid") for e in timeline if e.get("active") and e.get("centroid")]

        if len(areas) < 2:
            continue

        ps = persistence_lookup.get(tid)

        # Area trend
        area_trend = _classify_trend(areas)
        area_change_pct = ((areas[-1] - areas[0]) / max(areas[0], 1)) * 100 if len(areas) > 1 else 0

        # Centroid motion (speed estimate)
        speed = 0.0
        if len(centroids) >= 2:
            displacements = []
            for i in range(1, len(centroids)):
                dx = centroids[i][0] - centroids[i - 1][0]
                dy = centroids[i][1] - centroids[i - 1][1]
                displacements.append(np.sqrt(dx * dx + dy * dy))
            speed = float(np.mean(displacements))

        # Risk assessment based on persistence + trend
        risk = _assess_track_risk(ps, area_trend, areas)

        evolution[tid] = {
            "track_id": tid,
            "area_trend": area_trend,
            "area_change_pct": round(area_change_pct, 2),
            "mean_area": float(np.mean(areas)),
            "max_area": int(max(areas)),
            "min_area": int(min(areas)),
            "centroid_speed": round(speed, 2),
            "frames_analyzed": len(areas),
            "persistence_score": ps.persistence_score if ps else 0,
            "is_persistent": ps.is_persistent if ps else False,
            "risk": risk,
        }

    return evolution


def _assess_track_risk(
    persistence: Optional[PersistenceScore],
    area_trend: str,
    areas: List[int],
) -> str:
    """
    Assess risk level for a track based on persistence and trend.

    Returns: "HIGH", "MEDIUM", "LOW", "UNKNOWN"
    """
    if persistence is None or not persistence.is_persistent:
        return "LOW"

    score = persistence.persistence_score
    mean_area = np.mean(areas) if areas else 0

    # High persistence + strengthening = HIGH risk
    if score > 0.7 and area_trend == "strengthening":
        return "HIGH"
    # High persistence + stable/large area = MEDIUM risk
    elif score > 0.5 and (area_trend == "stable" or mean_area > 50):
        return "MEDIUM"
    # Moderate persistence = LOW risk
    elif score > 0.3:
        return "LOW"
    else:
        return "UNKNOWN"


# ─── Track filtering ─────────────────────────────────────────────────────────

def filter_tracks_by_persistence(
    persistence_scores: List[PersistenceScore],
    min_persistence_score: float = 0.3,
    min_consecutive: int = 3,
) -> tuple[List[int], List[int]]:
    """
    Separate tracks into high-confidence (persistent) and filtered-out (transient).

    Returns (high_confidence_track_ids, filtered_track_ids).
    """
    high_confidence = []
    filtered = []

    for ps in persistence_scores:
        if ps.is_persistent and ps.persistence_score >= min_persistence_score:
            high_confidence.append(ps.track_id)
        else:
            filtered.append(ps.track_id)

    return high_confidence, filtered


# ─── Main analysis runner ────────────────────────────────────────────────────

def run_temporal_analysis(
    batch_results_path: str,
    output_path: Optional[str] = None,
    onset_scan: Optional[int] = None,
    smoothing_window: int = 3,
    persistence_threshold: int = 3,
    vis: bool = False,
) -> TemporalAnalysis:
    """
    Run full temporal analysis on batch segmentation results.

    Args:
        batch_results_path: Path to batch_results.json from batch_segmentation.py.
        output_path: Optional path to write analysis JSON.
        onset_scan: Scan index of known tornado onset (for early detection).
        smoothing_window: Window size for temporal smoothing (default 3).
        persistence_threshold: Min consecutive frames for persistence (default 3).
        vis: If True, generate visualization.

    Returns:
        TemporalAnalysis with all computed metrics.
    """
    with open(batch_results_path) as f:
        batch_data = json.load(f)

    scans = batch_data.get("scans", [])
    track_timelines = batch_data.get("track_timelines", {})

    analysis = TemporalAnalysis(
        input_file=batch_results_path,
        num_scans=len(scans),
    )

    # 1. Persistence scoring
    log.info("Computing persistence scores...")
    persistence_scores = compute_persistence_scores(track_timelines, persistence_threshold)
    analysis.persistence_scores = persistence_scores
    log.info("  %d persistent, %d transient tracks",
             sum(1 for p in persistence_scores if p.is_persistent),
             sum(1 for p in persistence_scores if not p.is_persistent))

    # 2. Track filtering
    high_conf, filtered = filter_tracks_by_persistence(persistence_scores)
    analysis.high_confidence_tracks = high_conf
    analysis.filtered_tracks = filtered
    log.info("  %d high-confidence tracks, %d filtered out", len(high_conf), len(filtered))

    # 3. Temporal smoothing
    log.info("Computing temporal smoothing (window=%d)...", smoothing_window)
    smoothed = compute_temporal_smoothing(scans, smoothing_window)
    analysis.smoothed_signals = smoothed

    # 4. Early detection
    log.info("Computing early detection...")
    early_det = compute_early_detection(track_timelines, scans, onset_scan)
    analysis.early_detection = early_det
    if early_det.lead_scans is not None:
        log.info("  First detection at scan %d, onset at scan %d, lead: %d scans (%.1f min)",
                 early_det.first_detection_scan, early_det.onset_scan,
                 early_det.lead_scans, early_det.lead_minutes or 0)
    else:
        log.info("  No early detection (onset unknown or no pre-onset detection)")

    # 5. Evolution analysis
    log.info("Computing evolution trends...")
    evolution = compute_evolution(track_timelines, persistence_scores)
    analysis.evolution_summary = evolution

    # 6. Summary
    analysis.summary = _build_summary(analysis)

    # Write output
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(analysis.to_dict(), f, indent=2, default=str)
        log.info("Analysis written to %s", output_path)

    # Optional visualization
    if vis:
        vis_path = (Path(output_path or "experiments/temporal_analysis").with_suffix(".png")) if output_path else "experiments/temporal_analysis.png"
        _generate_temporal_vis(analysis, str(vis_path))

    return analysis


def _build_summary(analysis: TemporalAnalysis) -> Dict[str, Any]:
    """Build a human-readable summary."""
    persistent = [p for p in analysis.persistence_scores if p.is_persistent]
    transient = [p for p in analysis.persistence_scores if not p.is_persistent]

    # Trend distribution
    trends = {"strengthening": 0, "weakening": 0, "stable": 0, "unknown": 0}
    for p in analysis.persistence_scores:
        trends[p.trend] = trends.get(p.trend, 0) + 1

    # Risk distribution
    risks = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "UNKNOWN": 0}
    for tid, ev in analysis.evolution_summary.items():
        risks[ev.get("risk", "UNKNOWN")] = risks.get(ev.get("risk", "UNKNOWN"), 0) + 1

    # Smoothing effect
    raw_maxes = [s.raw_pred_max for s in analysis.smoothed_signals]
    smooth_maxes = [s.smoothed_pred_max for s in analysis.smoothed_signals]
    smoothing_reduction = (
        (np.std(raw_maxes) - np.std(smooth_maxes)) / max(np.std(raw_maxes), 1e-8) * 100
    ) if raw_maxes else 0

    return {
        "total_tracks": len(analysis.persistence_scores),
        "persistent_tracks": len(persistent),
        "transient_tracks": len(transient),
        "high_confidence_tracks": len(analysis.high_confidence_tracks),
        "filtered_tracks": len(analysis.filtered_tracks),
        "trend_distribution": trends,
        "risk_distribution": risks,
        "smoothing_std_reduction_pct": round(smoothing_reduction, 2),
        "early_detection": {
            "first_detection_scan": analysis.early_detection.first_detection_scan,
            "lead_scans": analysis.early_detection.lead_scans,
            "lead_minutes": analysis.early_detection.lead_minutes,
        } if analysis.early_detection else None,
    }


def _generate_temporal_vis(analysis: TemporalAnalysis, output_path: str):
    """Generate a temporal analysis visualization."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Persistence score histogram
    scores = [p.persistence_score for p in analysis.persistence_scores]
    colors = ["green" if p.is_persistent else "red" for p in analysis.persistence_scores]
    axes[0, 0].bar(range(len(scores)), scores, color=colors, alpha=0.7)
    axes[0, 0].set_title("Persistence Scores by Track")
    axes[0, 0].set_xlabel("Track ID")
    axes[0, 0].set_ylabel("Persistence Score")
    axes[0, 0].axhline(y=0.3, color="orange", linestyle="--", label="Filter threshold")
    axes[0, 0].legend()

    # 2. Temporal smoothing
    if analysis.smoothed_signals:
        scan_indices = [s.scan_index for s in analysis.smoothed_signals]
        raw = [s.raw_pred_max for s in analysis.smoothed_signals]
        smooth = [s.smoothed_pred_max for s in analysis.smoothed_signals]
        axes[0, 1].plot(scan_indices, raw, "o-", label="Raw pred_max", alpha=0.5)
        axes[0, 1].plot(scan_indices, smooth, "s-", label="Smoothed pred_max", linewidth=2)
        axes[0, 1].set_title("Temporal Smoothing")
        axes[0, 1].set_xlabel("Scan Index")
        axes[0, 1].set_ylabel("pred_max")
        axes[0, 1].legend()

    # 3. Trend distribution
    trends = analysis.summary.get("trend_distribution", {})
    labels = list(trends.keys())
    values = list(trends.values())
    axes[1, 0].pie(values, labels=labels, autopct="%1.0f%%", startangle=90)
    axes[1, 0].set_title("Track Trend Distribution")

    # 4. Risk distribution
    risks = analysis.summary.get("risk_distribution", {})
    labels = list(risks.keys())
    values = list(risks.values())
    axes[1, 1].pie(values, labels=labels, autopct="%1.0f%%", startangle=90,
                   colors=["red", "orange", "green", "gray"])
    axes[1, 1].set_title("Track Risk Distribution")

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=100, bbox_inches="tight")
    plt.close(fig)
    log.info("Visualization saved to %s", out)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Temporal Aggregation — Analyze batch segmentation results for persistence, smoothing, and early detection",
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Input batch results JSON (from batch_segmentation.py)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="experiments/temporal_analysis.json",
        help="Output analysis JSON path",
    )
    parser.add_argument(
        "--onset-scan",
        type=int,
        default=None,
        help="Scan index of known tornado onset (for early detection metric)",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=3,
        help="Window size for temporal smoothing (default: 3)",
    )
    parser.add_argument(
        "--persistence-threshold",
        type=int,
        default=3,
        help="Min consecutive frames for persistence (default: 3)",
    )
    parser.add_argument(
        "--vis", "-v",
        action="store_true",
        help="Generate temporal analysis visualization",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.input):
        log.error("Input file not found: %s", args.input)
        sys.exit(1)

    analysis = run_temporal_analysis(
        batch_results_path=args.input,
        output_path=args.output,
        onset_scan=args.onset_scan,
        smoothing_window=args.smoothing_window,
        persistence_threshold=args.persistence_threshold,
        vis=args.vis,
    )

    # Print summary
    summary = analysis.summary
    print("\n" + "=" * 60)
    print("TEMPORAL AGGREGATION SUMMARY")
    print("=" * 60)
    print(f"  Total tracks:           {summary['total_tracks']}")
    print(f"  Persistent (3+):        {summary['persistent_tracks']}")
    print(f"  Transient:              {summary['transient_tracks']}")
    print(f"  High-confidence:        {summary['high_confidence_tracks']}")
    print(f"  Filtered out:           {summary['filtered_tracks']}")
    print(f"  Smoothing reduction:    {summary['smoothing_std_reduction_pct']:.1f}%")
    print(f"\n  Trend distribution:")
    for trend, count in summary.get("trend_distribution", {}).items():
        print(f"    {trend}: {count}")
    print(f"  Risk distribution:")
    for risk, count in summary.get("risk_distribution", {}).items():
        print(f"    {risk}: {count}")

    ed = summary.get("early_detection")
    if ed:
        print(f"\n  Early detection:")
        print(f"    First detection:  scan {ed['first_detection_scan']}")
        if ed["lead_scans"] is not None:
            print(f"    Lead time:        {ed['lead_scans']} scans ({ed['lead_minutes']:.1f} min)")
        else:
            print(f"    Lead time:        N/A (no pre-onset detection)")

    print(f"\n  Output: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
