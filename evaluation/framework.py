"""
Evaluation Framework for Tornado Detection Algorithm Improvements

This module provides a flexible evaluation system to test algorithmic improvements
including spatial coherence filters, temporal persistence tracking, and ensemble methods.

Architecture:
1. ParameterConfig: Defines algorithm parameters to test
2. DetectionRunner: Executes detection with given parameters
3. MetricsCalculator: Computes precision, recall, F1, confusion matrix
4. ExperimentRunner: Tests multiple parameter combinations
5. ReportGenerator: Creates detailed evaluation reports with visualizations

Usage:
    from evaluation.framework import EvaluationFramework
    
    framework = EvaluationFramework(ground_truth_events, detection_system)
    results = framework.run_experiment(parameter_configs)
    framework.generate_report(results, output_dir="experiments/evaluation_outputs")
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from enum import Enum

from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader
from tornado_detection.risk_detection.risk_assessor import RiskAssessor


class DetectionMethod(Enum):
    """Detection algorithm methods to evaluate"""
    SPATIAL_COHERENCE = "spatial_coherence"
    TEMPORAL_PERSISTENCE = "temporal_persistence"
    ENSEMBLE_CNN = "ensemble_cnn"
    HYBRID = "hybrid"


@dataclass
class ParameterConfig:
    """Configuration for algorithm parameters to test"""
    name: str
    method: DetectionMethod
    params: Dict[str, Any]
    description: str = ""
    
    def __hash__(self):
        return hash(self.name)


@dataclass
class DetectionResult:
    """Single detection result from the system"""
    event_file: str
    timestamp: str
    is_tornado: bool  # Ground truth
    predicted_tornado: bool  # Model prediction
    confidence: float
    risk_score: Optional[float] = None
    couplet_detected: bool = False
    couplet_velocity_diff: Optional[float] = None
    spatial_coherence: bool = False
    temporal_persistence: bool = False
    method: str = "baseline"
    
    def to_dict(self) -> Dict:
        return {
            "event_file": self.event_file,
            "timestamp": self.timestamp,
            "is_tornado": self.is_tornado,
            "predicted_tornado": self.predicted_tornado,
            "confidence": self.confidence,
            "risk_score": self.risk_score,
            "couplet_detected": self.couplet_detected,
            "couplet_velocity_diff": self.couplet_velocity_diff,
            "spatial_coherence": self.spatial_coherence,
            "temporal_persistence": self.temporal_persistence,
            "method": self.method
        }


@dataclass
class ExperimentResults:
    """Results from running an experiment with specific parameters"""
    config: ParameterConfig
    results: List[DetectionResult]
    metrics: Dict[str, float]
    confusion_matrix: Dict[str, int]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return {
            "config": {
                "name": self.config.name,
                "method": self.config.method.value,
                "params": self.config.params,
                "description": self.config.description
            },
            "metrics": self.metrics,
            "confusion_matrix": self.confusion_matrix,
            "timestamp": self.timestamp,
            "num_samples": len(self.results)
        }


class MetricsCalculator:
    """Calculate evaluation metrics for detection system"""
    
    def __init__(self):
        pass
    
    def calculate_metrics(
        self, 
        results: List[DetectionResult]
    ) -> Tuple[Dict[str, float], Dict[str, int]]:
        """
        Calculate precision, recall, F1, accuracy, and confusion matrix
        
        Returns:
            Tuple of (metrics_dict, confusion_matrix_dict)
        """
        # Count true positives, false positives, true negatives, false negatives
        tp = sum(1 for r in results if r.is_tornado and r.predicted_tornado)
        fp = sum(1 for r in results if not r.is_tornado and r.predicted_tornado)
        tn = sum(1 for r in results if not r.is_tornado and not r.predicted_tornado)
        fn = sum(1 for r in results if r.is_tornado and not r.predicted_tornado)
        
        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / len(results) if len(results) > 0 else 0.0
        
        # ROC analysis: calculate TPR and FPR at different thresholds
        roc_points = self._calculate_roc_points(results)
        
        metrics = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "accuracy": accuracy,
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "roc_auc": self._calculate_roc_auc(results),
            "roc_points": roc_points
        }
        
        confusion_matrix = {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "total_positive": tp + fn,
            "total_negative": tn + fp
        }
        
        return metrics, confusion_matrix
    
    def _calculate_roc_points(self, results: List[DetectionResult]) -> List[Dict]:
        """Calculate ROC curve points (FPR, TPR) at different thresholds"""
        thresholds = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        roc_points = []
        
        for threshold in thresholds:
            tp = sum(1 for r in results if r.is_tornado and r.confidence >= threshold)
            fp = sum(1 for r in results if not r.is_tornado and r.confidence >= threshold)
            fn = sum(1 for r in results if r.is_tornado and r.confidence < threshold)
            tn = sum(1 for r in results if not r.is_tornado and r.confidence < threshold)
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            
            roc_points.append({
                "threshold": threshold,
                "tpr": tpr,
                "fpr": fpr
            })
        
        return roc_points
    
    def _calculate_roc_auc(self, results: List[DetectionResult]) -> float:
        """Calculate ROC AUC using trapezoidal rule"""
        roc_points = self._calculate_roc_points(results)
        
        # Sort by FPR ascending
        roc_points.sort(key=lambda x: x["fpr"])
        
        auc = 0.0
        for i in range(1, len(roc_points)):
            dx = roc_points[i]["fpr"] - roc_points[i-1]["fpr"]
            y_avg = (roc_points[i]["tpr"] + roc_points[i-1]["tpr"]) / 2
            auc += dx * y_avg
        
        return auc


class DetectionRunner:
    """Execute detection system with configurable parameters"""
    
    def __init__(self, detection_system: Callable):
        """
        Args:
            detection_system: Function that takes (event_file, params) and returns DetectionResult
        """
        self.detection_system = detection_system
    
    def run_detection(
        self, 
        event_file: str,
        config: ParameterConfig,
        ground_truth: bool
    ) -> DetectionResult:
        """Run detection on single event with given parameters"""
        result = self.detection_system(event_file, config.params, ground_truth)
        result.method = config.method.value
        return result
    
    def run_batch_detection(
        self,
        event_files: List[str],
        config: ParameterConfig,
        ground_truths: List[bool]
    ) -> List[DetectionResult]:
        """Run detection on multiple events"""
        results = []
        for i, event_file in enumerate(event_files):
            result = self.run_detection(event_file, config, ground_truths[i])
            results.append(result)
        return results


class EvaluationFramework:
    """Main evaluation framework for testing algorithmic improvements"""
    
    def __init__(self, output_dir: str = "experiments/evaluation_outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_calculator = MetricsCalculator()
        self.all_results: List[ExperimentResults] = []
    
    def run_experiment(
        self,
        configs: List[ParameterConfig],
        detection_runner: DetectionRunner,
        event_files: List[str],
        ground_truths: List[bool]
    ) -> List[ExperimentResults]:
        """
        Run experiments with multiple parameter configurations
        
        Args:
            configs: List of parameter configurations to test
            detection_runner: DetectionRunner instance
            event_files: List of event file paths
            ground_truths: List of ground truth labels (True=tornado, False=no tornado)
            
        Returns:
            List of ExperimentResults for each configuration
        """
        print(f"\n{'='*60}")
        print(f"Starting Evaluation Framework")
        print(f"{'='*60}")
        print(f"Number of configurations: {len(configs)}")
        print(f"Number of events: {len(event_files)}")
        print(f"Ground truth distribution:")
        print(f"  Tornado events: {sum(ground_truths)}")
        print(f"  Non-tornado events: {len(ground_truths) - sum(ground_truths)}")
        print(f"{'='*60}\n")
        
        experiment_results = []
        
        for i, config in enumerate(configs):
            print(f"\n[{i+1}/{len(configs)}] Running experiment: {config.name}")
            print(f"  Method: {config.method.value}")
            print(f"  Parameters: {config.params}")
            
            # Run detection
            results = detection_runner.run_batch_detection(
                event_files, config, ground_truths
            )
            
            # Calculate metrics
            metrics, confusion_matrix = self.metrics_calculator.calculate_metrics(results)
            
            # Store results
            experiment_result = ExperimentResults(
                config=config,
                results=results,
                metrics=metrics,
                confusion_matrix=confusion_matrix
            )
            experiment_results.append(experiment_result)
            self.all_results.append(experiment_result)
            
            # Print summary
            print(f"  ✓ Precision: {metrics['precision']:.3f}")
            print(f"  ✓ Recall: {metrics['recall']:.3f}")
            print(f"  ✓ F1 Score: {metrics['f1_score']:.3f}")
            print(f"  ✓ Accuracy: {metrics['accuracy']:.3f}")
            print(f"  ✓ ROC AUC: {metrics['roc_auc']:.3f}")
            print(f"  Confusion Matrix: TP={confusion_matrix['tp']}, "
                  f"FP={confusion_matrix['fp']}, "
                  f"TN={confusion_matrix['tn']}, "
                  f"FN={confusion_matrix['fn']}")
        
        return experiment_results
    
    def generate_report(
        self,
        results: List[ExperimentResults],
        output_file: Optional[str] = None
    ) -> Path:
        """Generate detailed evaluation report with visualizations"""
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        output_file = output_file or self.output_dir / "evaluation_report.json"
        
        # Save detailed results
        report_data = {
            "timestamp": datetime.now().isoformat(),
            "num_experiments": len(results),
            "experiments": [r.to_dict() for r in results]
        }
        
        with open(output_file, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"\n✓ Detailed results saved to: {output_file}")
        
        # Generate visualizations
        self._generate_metrics_comparison_plot(results)
        self._generate_confusion_matrix_plots(results)
        self._generate_roc_curve_plot(results)
        
        return output_file
    
    def _generate_metrics_comparison_plot(self, results: List[ExperimentResults]):
        """Generate bar plot comparing metrics across configurations"""
        import matplotlib.pyplot as plt
        
        config_names = [r.config.name for r in results]
        metrics_to_plot = ['precision', 'recall', 'f1_score', 'accuracy']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics_to_plot):
            values = [r.metrics[metric] for r in results]
            axes[i].bar(range(len(config_names)), values, color='steelblue')
            axes[i].set_xticks(range(len(config_names)))
            axes[i].set_xticklabels(config_names, rotation=45, ha='right')
            axes[i].set_ylabel(metric.replace('_', ' ').title())
            axes[i].set_title(f'{metric.replace("_", " ").title()} Comparison')
            axes[i].set_ylim(0, 1.0)
            
            # Add value labels on bars
            for j, v in enumerate(values):
                axes[i].text(j, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)
        
        plt.tight_layout()
        plot_file = self.output_dir / "metrics_comparison.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Metrics comparison plot saved to: {plot_file}")
    
    def _generate_confusion_matrix_plots(self, results: List[ExperimentResults]):
        """Generate confusion matrix heatmaps for each configuration"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, len(results), figsize=(4*len(results), 4))
        if len(results) == 1:
            axes = [axes]
        
        for i, result in enumerate(results):
            cm = result.confusion_matrix
            data = np.array([
                [cm['tp'], cm['fn']],
                [cm['fp'], cm['tn']]
            ])
            
            im = axes[i].imshow(data, cmap='Blues')
            
            # Add annotations
            for ii in range(2):
                for jj in range(2):
                    axes[i].text(jj, ii, str(data[ii, jj]), 
                               ha="center", va="center", color="black", fontsize=12)
            
            axes[i].set_xticks([0, 1])
            axes[i].set_yticks([0, 1])
            axes[i].set_xticklabels(['Predicted+', 'Predicted-'])
            axes[i].set_yticklabels(['Actual+', 'Actual-'])
            axes[i].set_title(f"{result.config.name}\nF1={result.metrics['f1_score']:.3f}")
            
            plt.colorbar(im, ax=axes[i], shrink=0.8)
        
        plt.tight_layout()
        plot_file = self.output_dir / "confusion_matrices.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Confusion matrix plots saved to: {plot_file}")
    
    def _generate_roc_curve_plot(self, results: List[ExperimentResults]):
        """Generate ROC curve comparison plot"""
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(8, 8))
        
        # Plot diagonal (random classifier)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        
        # Plot ROC curves for each configuration
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        for i, result in enumerate(results):
            roc_points = result.metrics['roc_points']
            fpr = [p['fpr'] for p in roc_points]
            tpr = [p['tpr'] for p in roc_points]
            
            plt.plot(fpr, tpr, color=colors[i], linewidth=2,
                    label=f"{result.config.name}\n(AUC={result.metrics['roc_auc']:.3f})")
        
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        plt.xlabel('False Positive Rate (FPR)')
        plt.ylabel('True Positive Rate (TPR)')
        plt.title('ROC Curve Comparison')
        plt.legend(loc='lower right', fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        
        plot_file = self.output_dir / "roc_curve_comparison.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ ROC curve plot saved to: {plot_file}")
    
    def find_best_configuration(self, results: List[ExperimentResults], 
                                metric: str = 'f1_score') -> Optional[ExperimentResults]:
        """Find the best performing configuration based on specified metric"""
        if not results:
            return None
        
        best = max(results, key=lambda r: r.metrics.get(metric, 0))
        return best


def create_baseline_detection_system(event_files: List[str], 
                                       ground_truths: List[bool]) -> Callable:
    """
    Create a detection system wrapper that loads existing detection pipeline
    
    Returns a function with signature: (event_file, params, ground_truth) -> DetectionResult
    """
    from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader
    from tornado_detection.risk_detection.risk_assessor import RiskAssessor
    
    loader = StandardNEXRADLoader()
    risk_assessor = RiskAssessor()
    
    def detect(event_file: str, params: Dict, ground_truth: bool) -> DetectionResult:
        """
        Run detection with configurable parameters
        
        Args:
            event_file: Path to radar file
            params: Detection parameters (velocity_diff_threshold, spatial_window, etc.)
            ground_truth: Ground truth label
            
        Returns:
            DetectionResult with prediction and metadata
        """
        # Load radar data
        result = loader.load_and_analyze(event_file)
        
        # Extract default parameters
        velocity_diff_threshold = params.get('velocity_diff_threshold', 30.0)
        spatial_window_azimuth = params.get('spatial_window_azimuth', 20.0)
        spatial_window_range = params.get('spatial_window_range', 15.0)
        temporal_scan_count = params.get('temporal_scan_count', 1)
        
        # Get couplet analysis
        couplet = result['couplet']
        velocity_diff = couplet.get('velocity_difference', 0.0)
        couplet_detected = couplet.get('detected', False)
        
        # Check spatial coherence (simplified - will be improved in actual implementation)
        spatial_coherence = True  # Placeholder - will be implemented in spatial filter
        if 'spatial_coherence' in params:
            spatial_coherence = params['spatial_coherence']
        
        # Check temporal persistence (simplified - will be improved in actual implementation)
        temporal_persistence = True  # Placeholder - will be implemented in temporal tracker
        if 'temporal_persistence' in params:
            temporal_persistence = params['temporal_persistence']
        
        # Apply detection logic
        predicted_tornado = False
        confidence = 0.0
        
        if params.get('method') == 'spatial_coherence':
            # Spatial coherence check
            predicted_tornado = (couplet_detected and 
                               velocity_diff >= velocity_diff_threshold and
                               spatial_coherence)
            confidence = min(velocity_diff / 100.0, 1.0) if predicted_tornado else 0.0
            
        elif params.get('method') == 'temporal_persistence':
            # Temporal persistence check
            predicted_tornado = (couplet_detected and 
                               velocity_diff >= velocity_diff_threshold and
                               temporal_persistence)
            confidence = min(velocity_diff / 100.0, 1.0) if predicted_tornado else 0.0
            
        elif params.get('method') == 'hybrid':
            # Combined check
            predicted_tornado = (couplet_detected and 
                               velocity_diff >= velocity_diff_threshold and
                               spatial_coherence and temporal_persistence)
            confidence = min(velocity_diff / 100.0, 1.0) if predicted_tornado else 0.0
            
        else:
            # Baseline - just velocity threshold
            predicted_tornado = couplet_detected and velocity_diff >= velocity_diff_threshold
            confidence = min(velocity_diff / 100.0, 1.0) if predicted_tornado else 0.0
        
        # Extract timestamp from filename
        timestamp = Path(event_file).stem.split('_')[1] if '_' in Path(event_file).stem else "unknown"
        
        return DetectionResult(
            event_file=event_file,
            timestamp=timestamp,
            is_tornado=ground_truth,
            predicted_tornado=predicted_tornado,
            confidence=confidence,
            couplet_detected=couplet_detected,
            couplet_velocity_diff=velocity_diff,
            spatial_coherence=spatial_coherence,
            temporal_persistence=temporal_persistence
        )
    
    return detect
