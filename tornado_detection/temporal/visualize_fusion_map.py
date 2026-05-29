"""
Spatial Fusion Visualization — Map the temporal fusion model results

Overlays U-Net segmentation masks, tracked storm centroids, and fusion
probability onto a geographic map centered on the radar station.

Usage:
    python experiments/visualize_fusion_map.py --batch experiments/batch_results.json \
                                                --temporal experiments/temporal_analysis.json \
                                                --fusion experiments/temporal_fusion_results.json
    python experiments/visualize_fusion_map.py --batch experiments/batch_results.json \
                                                --temporal experiments/temporal_analysis.json \
                                                --fusion experiments/temporal_fusion_results.json \
                                                --scan 0 --output experiments/fusion_map_scan0.png
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.collections import LineCollection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("fusion_map")


def load_radar_metadata(file_path: str) -> Dict[str, Any]:
    """Load radar metadata to get station coordinates."""
    from tornado_detection.pipeline.standard_loader import load_and_analyze
    result = load_and_analyze(file_path)
    if result is None:
        raise RuntimeError(f"Failed to load {file_path}")
    meta = result.get("metadata")
    if meta is None:
        raise RuntimeError("No metadata in radar result")
    return {
        "lat": float(meta.latitude),
        "lon": float(meta.longitude),
        "elevation": float(meta.elevation) if hasattr(meta, "elevation") else 0.0,
    }


def polar_to_geo(
    pixel_x: float, pixel_y: float,
    grid_size: int, max_range_km: float,
    radar_lat: float, radar_lon: float,
) -> tuple[float, float]:
    """
    Convert pixel coordinates to approximate lat/lon.

    Assumes the raster is a square centered on the radar with
    max_range_km as the half-width. Uses simple equirectangular projection.
    """
    # Pixel to km offset
    center = grid_size / 2.0
    km_per_pixel = 2.0 * max_range_km / grid_size

    dx_km = (pixel_x - center) * km_per_pixel
    dy_km = (pixel_y - center) * km_per_pixel

    # km to degrees (rough: 111.32 km/deg at equator, adjust for latitude)
    deg_per_km_lat = 1.0 / 111.32
    deg_per_km_lon = 1.0 / (111.32 * np.cos(np.radians(radar_lat)))

    lat = radar_lat + dy_km * deg_per_km_lat
    lon = radar_lon + dx_km * deg_per_km_lon

    return lat, lon


def generate_fusion_map(
    batch_results: Dict[str, Any],
    temporal_analysis: Dict[str, Any],
    fusion_result: Dict[str, Any],
    scan_index: int = 0,
    output_path: str = "experiments/fusion_map.png",
    grid_size: int = 256,
    max_range_km: float = 115.0,  # half of 230km range
):
    """Generate a spatial map visualization of the fusion model results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import BoundaryNorm, ListedColormap

    # Get radar station coordinates from the first scan file
    scan_file = batch_results.get("scans", [{}])[scan_index].get("file", "")
    if not scan_file:
        scan_file = batch_results.get("input_files", [""])[0]

    try:
        meta = load_radar_metadata(scan_file)
    except Exception as e:
        log.error("Cannot load radar metadata: %s", e)
        sys.exit(1)

    radar_lat, radar_lon = meta["lat"], meta["lon"]
    log.info("Radar station: %.4f, %.4f", radar_lat, radar_lon)

    # Get scan data
    scans = batch_results.get("scans", [])
    if scan_index >= len(scans):
        log.error("Scan index %d out of range (only %d scans)", scan_index, len(scans))
        sys.exit(1)

    scan = scans[scan_index]
    objects = scan.get("objects", [])
    tracks = scan.get("tracks", [])

    # Get temporal data for this scan
    smoothed = temporal_analysis.get("smoothed_signals", [])
    smooth_signal = smoothed[scan_index] if scan_index < len(smoothed) else None

    # Get track timelines
    track_timelines = batch_results.get("track_timelines", {})

    # ── Build the figure ──
    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 1, 1], hspace=0.3, wspace=0.3)

    # ── Main map panel ──
    ax_map = fig.add_subplot(gs[0, :])

    # Determine map bounds
    center = grid_size / 2.0
    km_per_pixel = 2.0 * max_range_km / grid_size
    deg_per_km_lat = 1.0 / 111.32
    deg_per_km_lon = 1.0 / (111.32 * np.cos(np.radians(radar_lat)))

    lat_extent = 2 * max_range_km * deg_per_km_lat
    lon_extent = 2 * max_range_km * deg_per_km_lon

    ax_map.set_xlim(radar_lon - lon_extent, radar_lon + lon_extent)
    ax_map.set_ylim(radar_lat - lat_extent, radar_lat + lat_extent)
    ax_map.set_aspect("equal")

    # Draw range rings
    for r_km in [25, 50, 75, 100]:
        r_deg = r_km * deg_per_km_lat
        circle = Circle((radar_lon, radar_lat), r_deg, fill=False,
                        edgecolor="gray", linestyle=":", linewidth=0.5, alpha=0.5)
        ax_map.add_patch(circle)
        ax_map.text(radar_lon + r_deg * 0.9, radar_lat + 0.01, f"{r_km}km",
                    fontsize=7, color="gray", alpha=0.6)

    # Plot segmentation objects
    for obj in objects:
        centroid = obj.get("centroid", (0, 0))
        area = obj.get("area", 0)
        storm_id = obj.get("storm_id", "?")

        # Convert centroid (y, x) to lat/lon
        cy, cx = centroid[0], centroid[1]
        obj_lat, obj_lon = polar_to_geo(cx, cy, grid_size, max_range_km, radar_lat, radar_lon)

        # Color by area size
        color = "yellow" if area > 100 else "orange" if area > 30 else "lightgreen"
        size = max(20, min(200, area * 2))

        ax_map.scatter([obj_lon], [obj_lat], s=size, c=color, alpha=0.6,
                       edgecolors="white", linewidth=0.5, zorder=5)

    # Plot track trajectories
    for tid, timeline in track_timelines.items():
        if not timeline:
            continue

        lats, lons = [], []
        for entry in timeline:
            centroid = entry.get("centroid")
            if centroid and entry.get("active"):
                cy, cx = centroid[0], centroid[1]
                lat, lon = polar_to_geo(cx, cy, grid_size, max_range_km, radar_lat, radar_lon)
                lats.append(lat)
                lons.append(lon)

        if len(lons) < 2:
            continue

        # Draw trajectory line
        ax_map.plot(lons, lats, "b-", alpha=0.3, linewidth=1, zorder=3)

        # Draw arrows showing motion direction
        for i in range(len(lons) - 1):
            dx = lons[i + 1] - lons[i]
            dy = lats[i + 1] - lats[i]
            if abs(dx) + abs(dy) > 0.001:
                arrow = FancyArrowPatch(
                    (lons[i], lats[i]), (lons[i + 1], lats[i + 1]),
                    arrowstyle="->", mutation_scale=8, color="blue",
                    alpha=0.3, linewidth=0.8, zorder=4
                )
                ax_map.add_patch(arrow)

        # Mark track endpoint
        if lons:
            ax_map.scatter([lons[-1]], [lats[-1]], s=80, c="red",
                           marker="*", edgecolors="darkred", linewidth=1, zorder=6)
            ax_map.annotate(f"T{tid}", (lons[-1], lats[-1]),
                           textcoords="offset points", xytext=(8, 8),
                           fontsize=8, color="red", fontweight="bold", zorder=7)

    # Radar station marker
    ax_map.scatter([radar_lon], [radar_lat], s=150, c="white", marker="*",
                   edgecolors="black", linewidth=2, zorder=10)
    ax_map.annotate("RADAR", (radar_lon, radar_lat),
                   textcoords="offset points", xytext=(-15, -15),
                   fontsize=10, color="black", fontweight="bold", zorder=10)

    ax_map.set_title(
        f"Fusion Model Spatial Map — Scan {scan_index}/{len(scans)}\n"
        f"Fusion Probability: {fusion_result.get('fusion_probability', 0):.1%} | "
        f"Prediction: {fusion_result.get('prediction', 'N/A').upper()}",
        fontsize=14, fontweight="bold"
    )
    ax_map.set_xlabel("Longitude")
    ax_map.set_ylabel("Latitude")

    # ── Feature importance panel ──
    ax_feat = fig.add_subplot(gs[1, 0])
    feat = fusion_result.get("features", {})
    # Select most relevant spatial features
    spatial_feats = {
        "U-Net Peak": feat.get("unet_pred_max_peak", 0),
        "U-Net Mean": feat.get("unet_pred_max_mean", 0),
        "Smoothed Max": feat.get("smoothed_pred_max_max", 0),
        "Coverage %": feat.get("unet_coverage_max", 0),
        "Pixels": feat.get("pred_pixels_max", 0),
    }
    names = list(spatial_feats.keys())
    values = list(spatial_feats.values())
    colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#3498db"]
    ax_feat.barh(names, values, color=colors, alpha=0.8)
    ax_feat.set_xlabel("Value")
    ax_feat.set_title("Key Spatial Features")

    # ── Persistence panel ──
    ax_pers = fig.add_subplot(gs[1, 1])
    pers_scores = temporal_analysis.get("persistence_scores", [])
    if pers_scores:
        # Show top 10 tracks by persistence score
        top_tracks = sorted(pers_scores, key=lambda p: p.get("persistence_score", 0), reverse=True)[:10]
        track_ids = [str(t.get("track_id", "?")) for t in top_tracks]
        scores = [t.get("persistence_score", 0) for t in top_tracks]
        consecutive = [t.get("max_consecutive", 0) for t in top_tracks]
        bar_colors = ["green" if s >= 0.5 else "orange" if s >= 0.3 else "red" for s in scores]
        ax_pers.bar(track_ids, scores, color=bar_colors, alpha=0.7)
        ax_pers.set_xlabel("Track ID")
        ax_pers.set_ylabel("Persistence Score")
        ax_pers.set_title("Track Persistence (Top 10)")
        ax_pers.axhline(y=0.3, color="orange", linestyle="--", alpha=0.5)
    else:
        ax_pers.text(0.5, 0.5, "No persistence data", ha="center", va="center", transform=ax_pers.transAxes)
        ax_pers.set_title("Track Persistence")

    # ── Evolution panel ──
    ax_evo = fig.add_subplot(gs[2, :])
    evolution = temporal_analysis.get("evolution_summary", {})
    if evolution:
        trends = {}
        for tid, ev in evolution.items():
            trend = ev.get("area_trend", "unknown")
            risk = ev.get("risk", "UNKNOWN")
            key = f"{trend} ({risk})"
            trends[key] = trends.get(key, 0) + 1

        if trends:
            trend_names = list(trends.keys())
            trend_counts = list(trends.values())
            trend_colors = []
            for name in trend_names:
                if "HIGH" in name:
                    trend_colors.append("red")
                elif "MEDIUM" in name:
                    trend_colors.append("orange")
                elif "strengthening" in name:
                    trend_colors.append("darkorange")
                elif "weakening" in name:
                    trend_colors.append("blue")
                else:
                    trend_colors.append("gray")

            ax_evo.bar(range(len(trend_names)), trend_counts, color=trend_colors, alpha=0.7)
            ax_evo.set_xticks(range(len(trend_names)))
            ax_evo.set_xticklabels(trend_names, rotation=30, ha="right", fontsize=8)
            ax_evo.set_ylabel("Track Count")
            ax_evo.set_title("Track Evolution Trends & Risk Levels")

    # ── Save ──
    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Map saved to %s", out)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Spatial Fusion Map — Overlay fusion model results on a geographic map",
    )
    parser.add_argument("--batch", "-b", type=str, required=True, help="Batch results JSON")
    parser.add_argument("--temporal", "-t", type=str, required=True, help="Temporal analysis JSON")
    parser.add_argument("--fusion", "-f", type=str, default="experiments/temporal_fusion_results.json",
                        help="Fusion result JSON")
    parser.add_argument("--scan", "-s", type=int, default=0, help="Scan index to visualize (default: 0)")
    parser.add_argument("--output", "-o", type=str, default="experiments/fusion_map.png", help="Output PNG path")
    parser.add_argument("--grid-size", type=int, default=256, help="Raster grid size")
    parser.add_argument("--max-range-km", type=float, default=115.0, help="Half-range in km")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.batch) as f:
        batch_data = json.load(f)
    with open(args.temporal) as f:
        temporal_data = json.load(f)

    fusion_data = {}
    if Path(args.fusion).exists():
        with open(args.fusion) as f:
            fusion_data = json.load(f)

    generate_fusion_map(
        batch_results=batch_data,
        temporal_analysis=temporal_data,
        fusion_result=fusion_data,
        scan_index=args.scan,
        output_path=args.output,
        grid_size=args.grid_size,
        max_range_km=args.max_range_km,
    )

    print(f"\nSpatial fusion map saved to: {args.output}")


if __name__ == "__main__":
    main()
