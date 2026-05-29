"""
Evaluation Package for Tornado Detection Algorithm Improvement

This package provides a comprehensive evaluation framework to test and compare
different algorithmic approaches for reducing false positives in tornado detection.

Modules:
    framework: Core evaluation framework with metrics calculation
    spatial_filters: Spatial coherence filters for couplet validation
    temporal_tracker: Temporal persistence tracking across scans
    batch_runner: Batch experiment runner for parameter sweeps

Quick Start:
    from evaluation.batch_runner import BatchExperimentRunner, load_ground_truth_events
    
    # Load events
    event_files, ground_truths = load_ground_truth_events()
    
    # Initialize runner
    runner = BatchExperimentRunner(event_files, ground_truths)
    
    # Run experiments
    results = runner.run_spatial_experiments()
    runner.generate_report()
"""

from evaluation.framework import (
    EvaluationFramework,
    ParameterConfig,
    DetectionMethod,
    DetectionResult,
    ExperimentResults,
    MetricsCalculator,
    DetectionRunner
)
from evaluation.spatial_filters import (
    SpatialCoherenceFilter,
    AdaptiveSpatialFilter,
    SpatialCoupletMetrics
)
from evaluation.temporal_tracker import (
    TemporalPersistenceTracker,
    BatchTemporalTracker,
    ScanData,
    TemporalPersistenceMetrics
)
from evaluation.batch_runner import (
    BatchExperimentRunner,
    ExperimentConfig,
    load_ground_truth_events
)

__all__ = [
    # Framework
    'EvaluationFramework',
    'ParameterConfig',
    'DetectionMethod',
    'DetectionResult',
    'ExperimentResults',
    'MetricsCalculator',
    'DetectionRunner',
    
    # Spatial Filters
    'SpatialCoherenceFilter',
    'AdaptiveSpatialFilter',
    'SpatialCoupletMetrics',
    
    # Temporal Tracker
    'TemporalPersistenceTracker',
    'BatchTemporalTracker',
    'ScanData',
    'TemporalPersistenceMetrics',
    
    # Batch Runner
    'BatchExperimentRunner',
    'ExperimentConfig',
    'load_ground_truth_events'
]
