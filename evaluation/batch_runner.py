"""
Batch Experiment Runner for Tornado Detection Evaluation

This module provides a comprehensive batch testing system to evaluate multiple
parameter combinations for spatial filters, temporal persistence, and hybrid approaches.

Usage:
    from evaluation.batch_runner import BatchExperimentRunner
    
    runner = BatchExperimentRunner(ground_truth_events)
    
    # Define parameter grids
    spatial_configs = [
        {"azimuth_window": 15, "range_window": 10},
        {"azimuth_window": 20, "range_window": 15},
        {"azimuth_window": 25, "range_window": 20}
    ]
    
    temporal_configs = [
        {"min_scans": 2},
        {"min_scans": 3},
        {"min_scans": 4}
    ]
    
    # Run experiments
    results = runner.run_spatial_experiments(spatial_configs)
    results = runner.run_temporal_experiments(temporal_configs)
    results = runner.run_hybrid_experiments(spatial_configs, temporal_configs)
    
    # Generate reports
    runner.generate_report(output_dir="experiments/evaluation_outputs")
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Iterator
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from itertools import product
import sys

from evaluation.framework import (
    EvaluationFramework, 
    ParameterConfig, 
    DetectionMethod,
    DetectionResult,
    ExperimentResults,
    MetricsCalculator
)
from evaluation.spatial_filters import SpatialCoherenceFilter
from evaluation.temporal_tracker import TemporalPersistenceTracker, BatchTemporalTracker
from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader


@dataclass
class ExperimentConfig:
    """Complete experiment configuration"""
    name: str
    method: DetectionMethod
    spatial_params: Optional[Dict] = None
    temporal_params: Optional[Dict] = None
    velocity_threshold: float = 30.0
    description: str = ""


class BatchExperimentRunner:
    """
    Run batch experiments with multiple parameter configurations
    
    Supports:
    - Spatial coherence filter parameter sweeps
    - Temporal persistence parameter sweeps
    - Hybrid (spatial + temporal) combinations
    - Baseline comparisons
    """
    
    def __init__(self,
                 event_files: List[str],
                 ground_truths: List[bool],
                 output_dir: str = "experiments/evaluation_outputs"):
        """
        Args:
            event_files: List of radar event file paths
            ground_truths: List of ground truth labels (True=tornado, False=no tornado)
            output_dir: Directory for experiment outputs
        """
        self.event_files = event_files
        self.ground_truths = ground_truths
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.loader = StandardNEXRADLoader()
        self.framework = EvaluationFramework(str(self.output_dir))
        self.all_results: List[ExperimentResults] = []
    
    def _create_detection_system(self, 
                                 config: ExperimentConfig) -> callable:
        """Create detection system with given configuration"""
        
        # Initialize filters
        spatial_filter = None
        if config.spatial_params:
            spatial_filter = SpatialCoherenceFilter(**config.spatial_params)
        
        temporal_tracker = None
        if config.temporal_params:
            temporal_tracker = TemporalPersistenceTracker(**config.temporal_params)
        
        def detect(event_file: str, params: Dict, ground_truth: bool) -> DetectionResult:
            """Detection function with spatial and temporal filters"""
            # Load radar data
            result = self.loader.load_and_analyze(event_file)
            couplet = result['couplet']
            
            # Extract data
            azimuths = result['azimuths']
            velocities = result['velocities']
            
            # Get couplet data
            pos_az = couplet.get('positive_azimuth', 0.0)
            neg_az = couplet.get('negative_azimuth', 0.0)
            pos_range = couplet.get('positive_range', 0.0)
            neg_range = couplet.get('negative_range', 0.0)
            vel_diff = couplet.get('velocity_difference', 0.0)
            detected = couplet.get('detected', False)
            
            # Create couplet data dict
            couplet_data = {
                'positive_azimuth': pos_az,
                'negative_azimuth': neg_az,
                'positive_range': pos_range,
                'negative_range': neg_range,
                'velocity_difference': vel_diff,
                'detected': detected
            }
            
            # Apply spatial filter
            spatial_coherence = True
            if spatial_filter:
                spatial_coherence, _ = spatial_filter.check_couplet(
                    azimuths, velocities, couplet_data
                )
            
            # Apply temporal filter
            temporal_persistence = True
            if temporal_tracker:
                # Add scan to tracker
                scan_data = {
                    'timestamp': Path(event_file).stem.split('_')[1] if '_' in Path(event_file).stem else "",
                    'azimuths': azimuths,
                    'velocities': velocities,
                    'couplet': couplet_data,
                    'confidence': min(vel_diff / 100.0, 1.0) if detected else 0.0
                }
                temporal_tracker.add_scan(
                    timestamp=scan_data['timestamp'],
                    azimuths=azimuths,
                    velocities=velocities,
                    couplet_data=couplet_data,
                    confidence=scan_data['confidence']
                )
                temporal_persistence, _ = temporal_tracker.check_persistence()
            
            # Apply detection logic based on method
            predicted_tornado = False
            confidence = 0.0
            
            velocity_threshold = config.velocity_threshold
            
            if config.method == DetectionMethod.SPATIAL_COHERENCE:
                predicted_tornado = (
                    detected and
                    vel_diff >= velocity_threshold and
                    spatial_coherence
                )
                confidence = min(vel_diff / 100.0, 1.0) if predicted_tornado else 0.0
                
            elif config.method == DetectionMethod.TEMPORAL_PERSISTENCE:
                predicted_tornado = (
                    detected and
                    vel_diff >= velocity_threshold and
                    temporal_persistence
                )
                confidence = min(vel_diff / 100.0, 1.0) if predicted_tornado else 0.0
                
            elif config.method == DetectionMethod.HYBRID:
                predicted_tornado = (
                    detected and
                    vel_diff >= velocity_threshold and
                    spatial_coherence and
                    temporal_persistence
                )
                confidence = min(vel_diff / 100.0, 1.0) if predicted_tornado else 0.0
                
            else:  # Baseline
                predicted_tornado = detected and vel_diff >= velocity_threshold
                confidence = min(vel_diff / 100.0, 1.0) if predicted_tornado else 0.0
            
            # Extract timestamp from filename
            timestamp = Path(event_file).stem.split('_')[1] if '_' in Path(event_file).stem else "unknown"
            
            return DetectionResult(
                event_file=event_file,
                timestamp=timestamp,
                is_tornado=ground_truth,
                predicted_tornado=predicted_tornado,
                confidence=confidence,
                couplet_detected=detected,
                couplet_velocity_diff=vel_diff,
                spatial_coherence=spatial_coherence,
                temporal_persistence=temporal_persistence,
                method=config.method.value
            )
        
        return detect
    
    def run_experiment(self, config: ExperimentConfig) -> ExperimentResults:
        """Run single experiment with given configuration"""
        print(f"\n{'='*60}")
        print(f"Running Experiment: {config.name}")
        print(f"{'='*60}")
        print(f"Method: {config.method.value}")
        if config.spatial_params:
            print(f"Spatial params: {config.spatial_params}")
        if config.temporal_params:
            print(f"Temporal params: {config.temporal_params}")
        print(f"Velocity threshold: {config.velocity_threshold}")
        print(f"{'='*60}\n")
        
        # Create detection system
        detection_fn = self._create_detection_system(config)
        
        # Wrap in DetectionRunner
        from evaluation.framework import DetectionRunner
        runner = DetectionRunner(detection_fn)
        
        # Create parameter config
        param_config = ParameterConfig(
            name=config.name,
            method=config.method,
            params={
                **({'spatial': config.spatial_params} if config.spatial_params else {}),
                **({'temporal': config.temporal_params} if config.temporal_params else {}),
                'velocity_threshold': config.velocity_threshold,
                'method': config.method.value
            },
            description=config.description
        )
        
        # Run batch detection
        results = runner.run_batch_detection(
            self.event_files, param_config, self.ground_truths
        )
        
        # Calculate metrics
        metrics_calculator = MetricsCalculator()
        metrics, confusion_matrix = metrics_calculator.calculate_metrics(results)
        
        # Create experiment result
        experiment_result = ExperimentResults(
            config=param_config,
            results=results,
            metrics=metrics,
            confusion_matrix=confusion_matrix
        )
        
        self.all_results.append(experiment_result)
        
        # Print summary
        print(f"\n✓ Experiment Complete: {config.name}")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall: {metrics['recall']:.3f}")
        print(f"  F1 Score: {metrics['f1_score']:.3f}")
        print(f"  Accuracy: {metrics['accuracy']:.3f}")
        print(f"  ROC AUC: {metrics['roc_auc']:.3f}")
        print(f"  Confusion Matrix: TP={confusion_matrix['tp']}, "
              f"FP={confusion_matrix['fp']}, "
              f"TN={confusion_matrix['tn']}, "
              f"FN={confusion_matrix['fn']}")
        
        return experiment_result
    
    def run_spatial_experiments(self,
                               azimuth_windows: List[float] = [15, 20, 25],
                               range_windows: List[float] = [10, 15, 20],
                               velocity_threshold: float = 30.0) -> List[ExperimentResults]:
        """Run experiments with varying spatial coherence parameters"""
        results = []
        
        for az_window, range_window in product(azimuth_windows, range_windows):
            config = ExperimentConfig(
                name=f"spatial_az{az_window}_range{range_window}",
                method=DetectionMethod.SPATIAL_COHERENCE,
                spatial_params={
                    'azimuth_window': az_window,
                    'range_window': range_window,
                    'min_velocity_diff': velocity_threshold
                },
                velocity_threshold=velocity_threshold,
                description=f"Spatial filter: az={az_window}°, range={range_window}km"
            )
            
            result = self.run_experiment(config)
            results.append(result)
        
        return results
    
    def run_temporal_experiments(self,
                                min_scans_list: List[int] = [2, 3, 4],
                                velocity_threshold: float = 30.0) -> List[ExperimentResults]:
        """Run experiments with varying temporal persistence parameters"""
        results = []
        
        for min_scans in min_scans_list:
            # Reset temporal tracker for each experiment
            config = ExperimentConfig(
                name=f"temporal_scans{min_scans}",
                method=DetectionMethod.TEMPORAL_PERSISTENCE,
                temporal_params={
                    'min_scans': min_scans,
                    'position_tolerance': 15.0,
                    'velocity_tolerance': 0.3
                },
                velocity_threshold=velocity_threshold,
                description=f"Temporal persistence: min {min_scans} consecutive scans"
            )
            
            result = self.run_experiment(config)
            results.append(result)
        
        return results
    
    def run_hybrid_experiments(self,
                              spatial_configs: List[Dict],
                              temporal_configs: List[Dict],
                              velocity_threshold: float = 30.0) -> List[ExperimentResults]:
        """Run experiments combining spatial and temporal filters"""
        results = []
        
        for spatial in spatial_configs:
            for temporal in temporal_configs:
                config = ExperimentConfig(
                    name=f"hybrid_az{spatial['azimuth_window']}_{temporal['min_scans']}scans",
                    method=DetectionMethod.HYBRID,
                    spatial_params={
                        'azimuth_window': spatial['azimuth_window'],
                        'range_window': spatial.get('range_window', 15),
                        'min_velocity_diff': velocity_threshold
                    },
                    temporal_params={
                        'min_scans': temporal['min_scans'],
                        'position_tolerance': 15.0,
                        'velocity_tolerance': 0.3
                    },
                    velocity_threshold=velocity_threshold,
                    description=f"Hybrid: spatial (az={spatial['azimuth_window']}°) + temporal ({temporal['min_scans']} scans)"
                )
                
                result = self.run_experiment(config)
                results.append(result)
        
        return results
    
    def run_baseline_comparison(self, 
                               velocity_thresholds: List[float] = [20, 30, 40, 50]) -> List[ExperimentResults]:
        """Run baseline experiments without spatial/temporal filters"""
        results = []
        
        for vel_threshold in velocity_thresholds:
            config = ExperimentConfig(
                name=f"baseline_vel{vel_threshold}",
                method=DetectionMethod.HYBRID,  # Will be treated as baseline
                velocity_threshold=vel_threshold,
                description=f"Baseline: velocity threshold only ({vel_threshold} m/s)"
            )
            
            result = self.run_experiment(config)
            results.append(result)
        
        return results
    
    def find_best_configuration(self,
                               metric: str = 'f1_score') -> Optional[ExperimentResults]:
        """Find best performing configuration across all experiments"""
        if not self.all_results:
            return None
        
        return max(self.all_results, key=lambda r: r.metrics.get(metric, 0))
    
    def generate_report(self, 
                       output_file: Optional[str] = None) -> Path:
        """Generate comprehensive evaluation report"""
        output_file = output_file or self.output_dir / "batch_evaluation_report.json"
        
        # Save detailed results
        report_data = {
            "timestamp": datetime.now().isoformat(),
            "num_experiments": len(self.all_results),
            "num_events": len(self.event_files),
            "ground_truth_distribution": {
                "tornado": sum(self.ground_truths),
                "non_tornado": len(self.ground_truths) - sum(self.ground_truths)
            },
            "experiments": [r.to_dict() for r in self.all_results]
        }
        
        with open(output_file, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"\n✓ Batch evaluation report saved to: {output_file}")
        
        # Generate visualizations using framework
        self.framework.generate_report(self.all_results)
        
        # Generate summary table
        self._generate_summary_table(output_file)
        
        return output_file
    
    def _generate_summary_table(self, report_file: Path):
        """Generate ASCII summary table of results"""
        summary_file = self.output_dir / "summary_table.txt"
        
        with open(summary_file, 'w') as f:
            f.write("=" * 100 + "\n")
            f.write("BATCH EXPERIMENT SUMMARY\n")
            f.write("=" * 100 + "\n\n")
            
            f.write(f"{'Configuration':<40} {'Method':<15} {'Precision':<10} "
                   f"{'Recall':<10} {'F1':<10} {'AUC':<10}\n")
            f.write("-" * 100 + "\n")
            
            for result in sorted(self.all_results, key=lambda r: -r.metrics['f1_score']):
                f.write(f"{result.config.name:<40} {result.config.method.value:<15} "
                       f"{result.metrics['precision']:<10.3f} "
                       f"{result.metrics['recall']:<10.3f} "
                       f"{result.metrics['f1_score']:<10.3f} "
                       f"{result.metrics['roc_auc']:<10.3f}\n")
            
            f.write("-" * 100 + "\n")
            
            # Find best
            best = self.find_best_configuration()
            if best:
                f.write(f"\nBEST CONFIGURATION: {best.config.name}\n")
                f.write(f"  F1 Score: {best.metrics['f1_score']:.3f}\n")
                f.write(f"  Precision: {best.metrics['precision']:.3f}\n")
                f.write(f"  Recall: {best.metrics['recall']:.3f}\n")
                f.write(f"  ROC AUC: {best.metrics['roc_auc']:.3f}\n")
        
        print(f"✓ Summary table saved to: {summary_file}")


def load_ground_truth_events() -> Tuple[List[str], List[bool]]:
    """
    Load ground truth events from data directory
    
    Returns:
        Tuple of (event_files, ground_truth_labels)
    """
    # Define ground truth events based on available data
    # Using representative scans from each event
    ground_truth_events = {
        # Tornado events (True) - Use Moore, OK 2013 tornado onset time
        "data/nexrad/events/KTLX_20130520/KTLX20130520_195527_V06": True,  # Moore, OK EF-5
        "data/nexrad/events/KTLX_20130531/KTLX20130531_230048_V06": True,  # El Reno, OK (widest)
        
        # Non-tornado events (False) - Representative scans from each event
        "data/nexrad/events/florida_apr2024/KTBW20240412_000314_V06": False,  # Florida Largo (no storm)
        "data/nexrad/events/oklahoma_apr2024/KTLX20240403_000138_V06": False,  # Oklahoma (no tornado)
        "data/nexrad/events/ozarks_may2024/KSGF20240518_220537_V06": False,   # Ozarks (non-tornado)
        "data/nexrad/events/panhandle_may2024/KAMA20240518_220537_V06": False, # Panhandle (non-tornado)
    }
    
    # Check which files exist
    event_files = []
    ground_truths = []
    
    for filepath, is_tornado in ground_truth_events.items():
        if Path(filepath).exists():
            event_files.append(filepath)
            ground_truths.append(is_tornado)
        else:
            print(f"Warning: File not found - {filepath}")
    
    return event_files, ground_truths


if __name__ == "__main__":
    """Run batch experiments"""
    print("\n" + "=" * 70)
    print("BATCH EXPERIMENT RUNNER - Tornado Detection Evaluation")
    print("=" * 70)
    
    # Load ground truth events
    event_files, ground_truths = load_ground_truth_events()
    
    if not event_files:
        print("Error: No ground truth events found. Please download events first.")
        sys.exit(1)
    
    print(f"\nLoaded {len(event_files)} events:")
    print(f"  Tornado events: {sum(ground_truths)}")
    print(f"  Non-tornado events: {len(ground_truths) - sum(ground_truths)}")
    
    # Initialize runner
    runner = BatchExperimentRunner(event_files, ground_truths)
    
    # Run baseline comparison
    print("\n" + "=" * 70)
    print("STEP 1: Baseline Comparison (velocity thresholds only)")
    print("=" * 70)
    baseline_results = runner.run_baseline_comparison([20, 30, 40, 50])
    
    # Run spatial experiments
    print("\n" + "=" * 70)
    print("STEP 2: Spatial Coherence Filter Experiments")
    print("=" * 70)
    spatial_results = runner.run_spatial_experiments(
        azimuth_windows=[15, 20, 25],
        range_windows=[10, 15, 20],
        velocity_threshold=30.0
    )
    
    # Run temporal experiments
    print("\n" + "=" * 70)
    print("STEP 3: Temporal Persistence Experiments")
    print("=" * 70)
    temporal_results = runner.run_temporal_experiments(
        min_scans_list=[2, 3, 4],
        velocity_threshold=30.0
    )
    
    # Run hybrid experiments (best spatial + temporal combinations)
    print("\n" + "=" * 70)
    print("STEP 4: Hybrid (Spatial + Temporal) Experiments")
    print("=" * 70)
    hybrid_results = runner.run_hybrid_experiments(
        spatial_configs=[
            {'azimuth_window': 15, 'range_window': 10},
            {'azimuth_window': 20, 'range_window': 15}
        ],
        temporal_configs=[
            {'min_scans': 2},
            {'min_scans': 3}
        ],
        velocity_threshold=30.0
    )
    
    # Find best configuration
    best = runner.find_best_configuration()
    print("\n" + "=" * 70)
    print("BEST CONFIGURATION FOUND")
    print("=" * 70)
    if best:
        print(f"Configuration: {best.config.name}")
        print(f"Method: {best.config.method.value}")
        print(f"F1 Score: {best.metrics['f1_score']:.3f}")
        print(f"Precision: {best.metrics['precision']:.3f}")
        print(f"Recall: {best.metrics['recall']:.3f}")
        print(f"ROC AUC: {best.metrics['roc_auc']:.3f}")
    
    # Generate report
    print("\n" + "=" * 70)
    print("GENERATING REPORT")
    print("=" * 70)
    runner.generate_report()
    
    print("\n" + "=" * 70)
    print("BATCH EXPERIMENTS COMPLETE")
    print("=" * 70)
