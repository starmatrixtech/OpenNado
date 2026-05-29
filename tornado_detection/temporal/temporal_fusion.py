"""
Temporal Fusion Model — Phase 4 of Temporal U-Net Pipeline

Combines CNN classification + U-Net segmentation + track persistence
into a single tornado probability that leverages both spatial and temporal
evidence.

Architecture:
  1. Extract per-scan features (CNN prob, U-Net pred_max, track count, etc.)
  2. Aggregate across time (mean, max, persistence, trend)
  3. Feed into a small MLP classifier
  4. Output: single tornado probability [0, 1]

Usage:
    # Train on all labeled events
    python experiments/temporal_fusion.py --train

    # Predict on a single batch result
    python experiments/temporal_fusion.py --batch experiments/batch_results.json
                                          --temporal experiments/temporal_analysis.json

    # Predict with visualization
    python experiments/temporal_fusion.py --batch experiments/batch_results.json
                                          --temporal experiments/temporal_analysis.json --vis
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
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.preprocessing import StandardScaler
import joblib

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("temporal_fusion")

# ─── Feature Names ───────────────────────────────────────────────────────────

FEATURE_NAMES = [
    # Spatial (U-Net)
    "unet_pred_max_mean",
    "unet_pred_max_peak",
    "unet_pred_max_std",
    "unet_coverage_mean",
    "unet_coverage_max",
    "pred_pixels_mean",
    "pred_pixels_max",
    # Spatial (CNN)
    "cnn_prob_mean",
    "cnn_prob_peak",
    # Temporal smoothing
    "smoothed_pred_max_mean",
    "smoothed_pred_max_max",
    "smoothing_reduction",
    # Tracking
    "total_tracks",
    "persistent_tracks",
    "high_confidence_tracks",
    "max_persistence_score",
    "mean_persistence_score",
    "max_track_lifetime",
    # Evolution
    "strengthening_tracks",
    "weakening_tracks",
    "stable_tracks",
    "high_risk_tracks",
    "medium_risk_tracks",
    # Derived
    "object_ratio",
    "scans_with_objects",
]


# ─── Feature Extraction ──────────────────────────────────────────────────────

def extract_event_features(
    batch_results: Dict[str, Any],
    temporal_analysis: Dict[str, Any],
) -> Dict[str, float]:
    """Extract a feature vector from batch + temporal results for a single event."""
    features: Dict[str, float] = {}
    scans = batch_results.get("scans", [])

    # ── Spatial (U-Net) ──
    if scans:
        raw_pred_maxes = [s.get("raw_pred_max", 0) for s in scans]
        coverage_pcts = [s.get("coverage_pct", 0) for s in scans]
        pred_pixels = [s.get("pred_pixels", 0) for s in scans]

        features["unet_pred_max_mean"] = float(np.mean(raw_pred_maxes))
        features["unet_pred_max_peak"] = float(np.max(raw_pred_maxes))
        features["unet_pred_max_std"] = float(np.std(raw_pred_maxes))
        features["unet_coverage_mean"] = float(np.mean(coverage_pcts))
        features["unet_coverage_max"] = float(np.max(coverage_pcts))
        features["pred_pixels_mean"] = float(np.mean(pred_pixels))
        features["pred_pixels_max"] = float(np.max(pred_pixels))
        features["scans_with_objects"] = float(sum(1 for s in scans if s.get("objects")))
        features["object_ratio"] = features["scans_with_objects"] / len(scans)
    else:
        for k in ["unet_pred_max_mean", "unet_pred_max_peak", "unet_pred_max_std",
                   "unet_coverage_mean", "unet_coverage_max", "pred_pixels_mean",
                   "pred_pixels_max", "scans_with_objects", "object_ratio"]:
            features[k] = 0.0

    # ── Spatial (CNN) — not available in batch results, use 0 placeholder
    features["cnn_prob_mean"] = 0.0
    features["cnn_prob_peak"] = 0.0

    # ── Temporal smoothing ──
    smoothed = temporal_analysis.get("smoothed_signals", [])
    if smoothed:
        smooth_maxes = [s.get("smoothed_pred_max", 0) for s in smoothed]
        features["smoothed_pred_max_mean"] = float(np.mean(smooth_maxes))
        features["smoothed_pred_max_max"] = float(np.max(smooth_maxes))
    else:
        features["smoothed_pred_max_mean"] = 0.0
        features["smoothed_pred_max_max"] = 0.0

    summary = temporal_analysis.get("summary", {})
    features["smoothing_reduction"] = summary.get("smoothing_std_reduction_pct", 0)

    # ── Tracking ──
    persistence_scores = temporal_analysis.get("persistence_scores", [])
    if persistence_scores:
        scores = [p.get("persistence_score", 0) for p in persistence_scores]
        features["total_tracks"] = float(len(persistence_scores))
        features["persistent_tracks"] = float(sum(1 for p in persistence_scores if p.get("is_persistent")))
        features["high_confidence_tracks"] = float(len(temporal_analysis.get("high_confidence_tracks", [])))
        features["max_persistence_score"] = float(max(scores))
        features["mean_persistence_score"] = float(np.mean(scores))

        # Max track lifetime
        track_timelines = batch_results.get("track_timelines", {})
        lifetimes = [len(tl) for tl in track_timelines.values()]
        features["max_track_lifetime"] = float(max(lifetimes)) if lifetimes else 0.0
    else:
        for k in ["total_tracks", "persistent_tracks", "high_confidence_tracks",
                   "max_persistence_score", "mean_persistence_score", "max_track_lifetime"]:
            features[k] = 0.0

    # ── Evolution ──
    evolution = temporal_analysis.get("evolution_summary", {})
    if evolution:
        trends = [e.get("area_trend", "unknown") for e in evolution.values()]
        risks = [e.get("risk", "UNKNOWN") for e in evolution.values()]
        features["strengthening_tracks"] = float(trends.count("strengthening"))
        features["weakening_tracks"] = float(trends.count("weakening"))
        features["stable_tracks"] = float(trends.count("stable"))
        features["high_risk_tracks"] = float(risks.count("HIGH"))
        features["medium_risk_tracks"] = float(risks.count("MEDIUM"))
    else:
        for k in ["strengthening_tracks", "weakening_tracks", "stable_tracks",
                   "high_risk_tracks", "medium_risk_tracks"]:
            features[k] = 0.0

    return features


def features_to_array(features: Dict[str, float]) -> np.ndarray:
    """Convert feature dict to ordered numpy array."""
    return np.array([features.get(name, 0.0) for name in FEATURE_NAMES], dtype=np.float32)


# ─── Fusion Result ───────────────────────────────────────────────────────────

@dataclass
class FusionResult:
    """Result from temporal fusion model."""
    event_name: str
    fusion_probability: float
    prediction: str  # "tornado" or "no_tornado"
    confidence: float
    features: Dict[str, float]
    model_type: str
    threshold: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_name": self.event_name,
            "fusion_probability": round(self.fusion_probability, 4),
            "prediction": self.prediction,
            "confidence": round(self.confidence, 2),
            "features": {k: round(v, 4) for k, v in self.features.items()},
            "model_type": self.model_type,
            "threshold": self.threshold,
        }


# ─── Heuristic Fallback ─────────────────────────────────────────────────────

def _heuristic_fusion(
    batch_results: Dict[str, Any],
    temporal_analysis: Dict[str, Any],
    threshold: float = 0.5,
) -> FusionResult:
    """Heuristic fallback when no trained model is available."""
    features = extract_event_features(batch_results, temporal_analysis)

    # Weighted combination of key signals
    unet_score = min(features.get("unet_pred_max_peak", 0), 1.0)
    total = max(features.get("total_tracks", 1), 1)
    persistence_score = features.get("persistent_tracks", 0) / total
    trend_score = features.get("strengthening_tracks", 0) / max(
        features.get("strengthening_tracks", 0) + features.get("weakening_tracks", 0) + features.get("stable_tracks", 0), 1
    )
    coverage_score = min(features.get("unet_coverage_max", 0) / 5.0, 1.0)

    fusion_prob = (
        0.35 * unet_score +
        0.25 * persistence_score +
        0.20 * trend_score +
        0.20 * coverage_score
    )

    event_name = Path(batch_results.get("input_files", ["unknown"])[0]).parent.name

    return FusionResult(
        event_name=event_name,
        fusion_probability=float(fusion_prob),
        prediction="tornado" if fusion_prob >= threshold else "no_tornado",
        confidence=max(fusion_prob, 1 - fusion_prob) * 100,
        features=features,
        model_type="heuristic",
        threshold=threshold,
    )


# ─── Training Pipeline ──────────────────────────────────────────────────────

def collect_event_features(
    events_dir: str = "data/nexrad/events",
    labels_file: str = "data/nexrad/labels.json",
) -> List[Dict[str, Any]]:
    """For each labeled event, extract features from batch + temporal results."""
    with open(labels_file) as f:
        labels = json.load(f)

    # Group labels by event directory
    event_labels: Dict[str, str] = {}
    for file_path, label in labels.items():
        parts = file_path.split("/")
        if len(parts) >= 4:
            event_name = parts[3]
            event_labels[event_name] = label

    results = []
    project_root = Path(__file__).parent.parent

    for event_name, label in event_labels.items():
        batch_file = project_root / "experiments" / f"batch_{event_name}.json"
        temporal_file = project_root / "experiments" / f"temporal_{event_name}.json"

        if not (batch_file.exists() and temporal_file.exists()):
            log.warning("Skipping %s — no batch/temporal results", event_name)
            continue

        with open(batch_file) as f:
            batch_data = json.load(f)
        with open(temporal_file) as f:
            temporal_data = json.load(f)

        features = extract_event_features(batch_data, temporal_data)
        is_tornado = 1 if label == "tornado" else 0

        results.append({
            "event_name": event_name,
            "features": features,
            "label": is_tornado,
        })

    return results


def train_fusion_model(
    event_data: List[Dict[str, Any]],
    model_type: str = "gradient_boost",
    output_path: str = "experiments/temporal_fusion_model.json",
) -> Dict[str, Any]:
    """Train a fusion model on extracted event features."""
    if len(event_data) < 2:
        log.error("Need at least 2 events for training, got %d", len(event_data))
        return {}

    X = np.array([features_to_array(e["features"]) for e in event_data])
    y = np.array([e["label"] for e in event_data])

    log.info("Training fusion model: %d events, %d features, %d tornado",
             len(event_data), X.shape[1], int(y.sum()))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Select model
    if model_type == "logistic":
        model = LogisticRegression(max_iter=1000, C=1.0)
    elif model_type == "random_forest":
        model = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
    elif model_type == "gradient_boost":
        model = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42
        )
    else:
        log.error("Unknown model type: %s", model_type)
        return {}

    # Cross-validation (leave-one-out for small datasets)
    loo = LeaveOneOut()
    cv_scores = cross_val_score(model, X_scaled, y, cv=loo, scoring="accuracy")
    log.info("LOO CV accuracy: %.1f%% (+/- %.1f%%)", cv_scores.mean() * 100, cv_scores.std() * 100)

    # Train on full data
    model.fit(X_scaled, y)

    # Per-event predictions
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_scaled)[:, 1]
    else:
        probs = model.predict(X_scaled).astype(float)

    # Feature importance
    feature_importance = {}
    if hasattr(model, "feature_importances_"):
        feature_importance = {
            FEATURE_NAMES[i]: float(model.feature_importances_[i])
            for i in range(len(FEATURE_NAMES))
        }
    elif hasattr(model, "coef_"):
        feature_importance = {
            FEATURE_NAMES[i]: float(model.coef_[0][i])
            for i in range(len(FEATURE_NAMES))
        }

    # Save model metadata
    metadata = {
        "model_type": model_type,
        "num_events": len(event_data),
        "num_features": X.shape[1],
        "feature_names": FEATURE_NAMES,
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "cv_scores": [float(s) for s in cv_scores],
        "feature_importance": feature_importance,
        "per_event_predictions": [
            {
                "event": e["event_name"],
                "true_label": e["label"],
                "predicted_prob": float(probs[i]),
                "correct": int(probs[i] >= 0.5) == e["label"],
            }
            for i, e in enumerate(event_data)
        ],
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(metadata, f, indent=2)
    log.info("Model metadata saved to %s", out)

    # Save sklearn model
    model_path = str(out.with_suffix(".pkl"))
    joblib.dump({"model": model, "scaler": scaler}, model_path)
    log.info("Model saved to %s", model_path)

    return metadata


def predict_fusion(
    batch_results: Dict[str, Any],
    temporal_analysis: Dict[str, Any],
    model_path: str = "experiments/temporal_fusion_model.pkl",
    threshold: float = 0.5,
) -> FusionResult:
    """Run temporal fusion prediction on a single event."""
    if not os.path.exists(model_path):
        log.warning("Fusion model not found at %s — using heuristic fallback", model_path)
        return _heuristic_fusion(batch_results, temporal_analysis, threshold)

    loaded = joblib.load(model_path)
    model = loaded["model"]
    scaler = loaded["scaler"]

    features = extract_event_features(batch_results, temporal_analysis)
    X = features_to_array(features).reshape(1, -1)
    X_scaled = scaler.transform(X)

    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(X_scaled)[0, 1])
    else:
        prob = float(model.predict(X_scaled)[0])

    event_name = Path(batch_results.get("input_files", ["unknown"])[0]).parent.name

    return FusionResult(
        event_name=event_name,
        fusion_probability=prob,
        prediction="tornado" if prob >= threshold else "no_tornado",
        confidence=max(prob, 1 - prob) * 100,
        features=features,
        model_type=type(model).__name__,
        threshold=threshold,
    )


# ─── Visualization ──────────────────────────────────────────────────────────

def generate_fusion_vis(
    results: List[FusionResult],
    output_path: str = "experiments/temporal_fusion.png",
):
    """Generate a fusion model visualization."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 1. Fusion probability bar chart
    names = [r.event_name[:18] for r in results]
    probs = [r.fusion_probability for r in results]
    colors = ["red" if r.prediction == "tornado" else "green" for r in results]
    axes[0].barh(names, probs, color=colors, alpha=0.7)
    axes[0].set_xlabel("Fusion Probability")
    axes[0].set_title("Fusion Probability by Event")
    axes[0].axvline(x=0.5, color="orange", linestyle="--", label="Threshold")
    axes[0].legend()

    # 2. Feature importance from first result
    if results:
        feat = results[0].features
        sorted_feats = sorted(feat.items(), key=lambda x: abs(x[1]), reverse=True)[:12]
        feat_names = [f[0].replace("_", " ")[:18] for f in sorted_feats]
        feat_vals = [f[1] for f in sorted_feats]
        axes[1].barh(feat_names, feat_vals, color="steelblue", alpha=0.7)
        axes[1].set_xlabel("Feature Value")
        axes[1].set_title("Top Features (First Event)")

    # 3. Prediction scatter
    if results:
        labels = [1 if r.prediction == "tornado" else 0 for r in results]
        preds = [r.fusion_probability for r in results]
        axes[2].scatter(labels, preds, s=100, c=colors, alpha=0.7, edgecolors="black")
        axes[2].set_xlabel("Prediction (0=no, 1=tornado)")
        axes[2].set_ylabel("Fusion Probability")
        axes[2].set_title("Fusion Predictions")
        axes[2].axhline(y=0.5, color="orange", linestyle="--")
        axes[2].set_xticks([0, 1])
        axes[2].set_xticklabels(["No Tornado", "Tornado"])

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=100, bbox_inches="tight")
    plt.close(fig)
    log.info("Visualization saved to %s", out)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Temporal Fusion Model — Combine CNN + U-Net + persistence into single tornado probability",
    )
    parser.add_argument("--batch", "-b", type=str, help="Input batch results JSON")
    parser.add_argument("--temporal", "-t", type=str, help="Input temporal analysis JSON")
    parser.add_argument("--train", action="store_true", help="Train fusion model on all labeled events")
    parser.add_argument(
        "--model-type", type=str, default="gradient_boost",
        choices=["logistic", "random_forest", "gradient_boost"],
        help="Model type (default: gradient_boost)",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold")
    parser.add_argument("--vis", "-v", action="store_true", help="Generate visualization")
    parser.add_argument("--output", "-o", type=str, default="experiments/temporal_fusion_results.json")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Training mode ──
    if args.train:
        log.info("Training fusion model on all labeled events...")
        event_data = collect_event_features()

        if not event_data:
            log.error("No event data collected. Ensure labeled events have batch/temporal results.")
            sys.exit(1)

        metadata = train_fusion_model(
            event_data=event_data,
            model_type=args.model_type,
            output_path="experiments/temporal_fusion_model.json",
        )

        print("\n" + "=" * 60)
        print("FUSION MODEL TRAINING SUMMARY")
        print("=" * 60)
        print(f"  Model type:       {metadata.get('model_type', 'unknown')}")
        print(f"  Events:           {metadata.get('num_events', 0)}")
        print(f"  Features:         {metadata.get('num_features', 0)}")
        print(f"  LOO CV accuracy:  {metadata.get('cv_accuracy_mean', 0) * 100:.1f}%")
        print(f"  LOO CV std:       {metadata.get('cv_accuracy_std', 0) * 100:.1f}%")

        print("\n  Per-event predictions:")
        for pred in metadata.get("per_event_predictions", []):
            status = "✓" if pred["correct"] else "✗"
            print(f"    {status} {pred['event']}: prob={pred['predicted_prob']:.3f} "
                  f"(true={'tornado' if pred['true_label'] else 'non-tornado'})")

        if metadata.get("feature_importance"):
            print("\n  Feature importance (top 10):")
            sorted_imp = sorted(
                metadata["feature_importance"].items(),
                key=lambda x: abs(x[1]), reverse=True
            )[:10]
            for name, imp in sorted_imp:
                print(f"    {name}: {imp:.4f}")
        print("=" * 60)
        return

    # ── Prediction mode ──
    if not args.batch or not args.temporal:
        log.error("Provide --batch and --temporal for prediction, or --train for training.")
        sys.exit(1)

    with open(args.batch) as f:
        batch_data = json.load(f)
    with open(args.temporal) as f:
        temporal_data = json.load(f)

    result = predict_fusion(batch_data, temporal_data, threshold=args.threshold)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    log.info("Result saved to %s", out)

    print("\n" + "=" * 60)
    print("TEMPORAL FUSION RESULT")
    print("=" * 60)
    print(f"  Event:            {result.event_name}")
    print(f"  Fusion prob:      {result.fusion_probability:.4f}")
    print(f"  Prediction:       {result.prediction.upper()}")
    print(f"  Confidence:       {result.confidence:.1f}%")
    print(f"  Model type:       {result.model_type}")
    print(f"  Threshold:        {result.threshold}")
    print(f"\n  Key features:")
    for name in ["unet_pred_max_peak", "persistent_tracks", "high_risk_tracks",
                  "strengthening_tracks", "max_persistence_score",
                  "smoothed_pred_max_max", "smoothing_reduction"]:
        print(f"    {name}: {result.features.get(name, 'N/A')}")
    print("=" * 60)

    if args.vis:
        generate_fusion_vis([result], "experiments/temporal_fusion.png")


if __name__ == "__main__":
    main()
