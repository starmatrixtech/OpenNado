"""
Temporal U-Net Pipeline — Batch segmentation, tracking, aggregation, and fusion.

Modules:
    batch_segmentation: Batch U-Net runner + storm tracking
    temporal_aggregation: Persistence scoring, smoothing, evolution
    temporal_fusion: Gradient boosting fusion model
    evaluate_unet_heatmaps: Heatmap evaluation pipeline
    visualize_fusion_map: Spatial map visualization
"""

from .batch_segmentation import run_batch, collect_files
from .temporal_aggregation import run_temporal_analysis, compute_persistence_scores
from .temporal_fusion import predict_fusion, train_fusion_model, collect_event_features
from .evaluate_unet_heatmaps import run_evaluation, evaluate_accuracy
from .visualize_fusion_map import generate_fusion_map

__all__ = [
    "run_batch",
    "collect_files",
    "run_temporal_analysis",
    "compute_persistence_scores",
    "predict_fusion",
    "train_fusion_model",
    "collect_event_features",
    "run_evaluation",
    "evaluate_accuracy",
    "generate_fusion_map",
]
