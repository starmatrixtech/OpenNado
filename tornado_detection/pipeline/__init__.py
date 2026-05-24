"""Tornado detection data pipeline.

Modules:
    ingestion — Read NEXRAD Level II and NetCDF radar files
    preprocessing — Quality control, calibration, normalization
    features — Feature extraction for ML models
    tornet — TorNet dataset loader
    orchestrator — End-to-end pipeline orchestration
"""

from tornado_detection.pipeline.features import FeatureExtractor, ExtractedFeatures
from tornado_detection.pipeline.orchestrator import (
    DetectionPipeline,
    DetectionResult,
    create_pipeline,
)
from tornado_detection.pipeline.preprocessing import RadarPreprocessor
from tornado_detection.pipeline.tornet import TorNetLoader

__all__ = [
    "DetectionPipeline",
    "DetectionResult",
    "FeatureExtractor",
    "ExtractedFeatures",
    "RadarPreprocessor",
    "TorNetLoader",
    "create_pipeline",
]
