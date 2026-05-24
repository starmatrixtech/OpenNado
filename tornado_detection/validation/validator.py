"""
Multi-event validation suite for tornado detection.

This module provides comprehensive validation across multiple events,
coordinating timing metrics, false-positive rates, and lead time analysis.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from tornado_detection.models.radar import DetectionResult
from tornado_detection.pipeline.tornet import TorNetEvent, TorNetLoader
from tornado_detection.pipeline.nexrad_loader import NEXRADLoader
from tornado_detection.validation.metrics import (
    DetectionTimingMetrics,
    DetectionTimingAnalyzer,
    FalsePositiveRateCalculator,
    FalsePositiveRateMetrics,
    LeadTimeAnalyzer,
    LeadTimeMetrics,
    ValidationMetrics,
)


@dataclass
class ValidationResult:
    """Complete validation result for a single event."""
    
    event_id: str
    event_type: str  # "tornadic" or "non-tornadic"
    event_source: str  # "TorNet" or "NEXRAD"
    
    # Detection metrics
    total_scans: int = 0
    final_probability: Optional[float] = None
    max_probability: Optional[float] = None
    detected: bool = False
    
    # Timing metrics
    detection_timing: Optional[DetectionTimingMetrics] = None
    
    # False-positive metrics (for non-tornadic)
    fp_metrics: Optional[FalsePositiveRateMetrics] = None
    
    # Lead time metrics
    lead_time: Optional[LeadTimeMetrics] = None
    
    # Signature detection
    debris_detected: bool = False
    debris_detection_time: Optional[float] = None
    tvs_detected: bool = False
    tvs_detection_time: Optional[float] = None
    
    # Ground truth
    is_tornadic: bool = False
    tornado_onset_time: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        # Convert datetime to string for JSON serialization
        onset_time_str = None
        if self.tornado_onset_time is not None:
            if hasattr(self.tornado_onset_time, 'isoformat'):
                onset_time_str = self.tornado_onset_time.isoformat()
            else:
                onset_time_str = str(self.tornado_onset_time)
        
        result = {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "event_source": self.event_source,
            "total_scans": self.total_scans,
            "final_probability": self.final_probability,
            "max_probability": self.max_probability,
            "detected": self.detected,
            "is_tornadic": self.is_tornadic,
            "tornado_onset_time": onset_time_str,
            "debris_detected": self.debris_detected,
            "debris_detection_time_min": self.debris_detection_time,
            "tvs_detected": self.tvs_detected,
            "tvs_detection_time_min": self.tvs_detection_time,
        }
        
        if self.detection_timing:
            result["detection_timing"] = self.detection_timing.to_dict()
        
        if self.fp_metrics:
            result["fp_metrics"] = self.fp_metrics.to_dict()
        
        if self.lead_time:
            result["lead_time"] = self.lead_time.to_dict()
        
        return result


@dataclass
class AggregatedValidationResults:
    """Aggregated validation results across all events."""
    
    # Event counts
    total_events: int = 0
    tornadic_events: int = 0
    non_tornadic_events: int = 0
    
    # Detection performance
    true_positives: int = 0
    true_negatives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    
    # Rates
    detection_rate: float = 0.0  # TP / (TP + FN) for tornadic
    false_positive_rate: float = 0.0  # FP / (FP + TN) for non-tornadic
    specificity: float = 0.0  # TN / (TN + FP) for non-tornadic
    accuracy: float = 0.0  # (TP + TN) / Total
    
    # Timing statistics
    mean_time_to_detection: Optional[float] = None
    mean_lead_time: Optional[float] = None
    mean_scans_before_detection: Optional[float] = None
    
    # Lead time statistics
    mean_debris_lead_time: Optional[float] = None
    mean_tvs_lead_time: Optional[float] = None
    mean_signature_lead_time: Optional[float] = None
    
    # Per-event results
    individual_results: List[ValidationResult] = field(default_factory=list)
    
    def calculate_rates(self) -> None:
        """Calculate detection rates from counts."""
        if self.true_positives + self.false_negatives > 0:
            self.detection_rate = self.true_positives / (self.true_positives + self.false_negatives)
        
        if self.false_positives + self.true_negatives > 0:
            self.false_positive_rate = self.false_positives / (self.false_positives + self.true_negatives)
            self.specificity = self.true_negatives / (self.false_positives + self.true_negatives)
        
        if self.total_events > 0:
            self.accuracy = (self.true_positives + self.true_negatives) / self.total_events
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "summary": {
                "total_events": self.total_events,
                "tornadic_events": self.tornadic_events,
                "non_tornadic_events": self.non_tornadic_events,
                "true_positives": self.true_positives,
                "true_negatives": self.true_negatives,
                "false_positives": self.false_positives,
                "false_negatives": self.false_negatives,
                "detection_rate": self.detection_rate,
                "false_positive_rate": self.false_positive_rate,
                "specificity": self.specificity,
                "accuracy": self.accuracy,
            },
            "timing": {
                "mean_time_to_detection_min": self.mean_time_to_detection,
                "mean_lead_time_min": self.mean_lead_time,
                "mean_scans_before_detection": self.mean_scans_before_detection,
            },
            "lead_time": {
                "mean_debris_lead_time_min": self.mean_debris_lead_time,
                "mean_tvs_lead_time_min": self.mean_tvs_lead_time,
                "mean_signature_lead_time_min": self.mean_signature_lead_time,
            },
            "individual_results": [r.to_dict() for r in self.individual_results],
        }


class MultiEventValidator:
    """
    Multi-event validation suite for tornado detection.
    
    Coordinates validation across multiple events, calculating detection
    timing, false-positive rates, and lead time metrics.
    """
    
    def __init__(
        self,
        detection_threshold: float = 0.5,
        fp_threshold: float = 0.3,
    ):
        """
        Initialize the validator.
        
        Args:
            detection_threshold: Probability threshold for tornado detection
            fp_threshold: Probability threshold for false positive classification
        """
        self.detection_threshold = detection_threshold
        self.fp_threshold = fp_threshold
        
        # Analyzers
        self.timing_analyzer = DetectionTimingAnalyzer(detection_threshold)
        self.fp_calculator = FalsePositiveRateCalculator(fp_threshold)
        self.lead_time_analyzer = LeadTimeAnalyzer()
        
        # Results storage
        self.results: List[ValidationResult] = []
        self.aggregated: Optional[AggregatedValidationResults] = None
    
    def validate_event(
        self,
        event: TorNetEvent,
        detection_results: List[DetectionResult],
        debris_detection_time: Optional[float] = None,
        tvs_detection_time: Optional[float] = None,
        source: str = "TorNet",
    ) -> ValidationResult:
        """
        Validate a single event against detection results.
        
        Args:
            event: TorNet event with ground truth
            detection_results: List of detection results for each scan
            debris_detection_time: Time (minutes) when debris signature was detected
            tvs_detection_time: Time (minutes) when TVS was detected
            source: Data source name ("TorNet" or "NEXRAD")
            
        Returns:
            ValidationResult for this event
        """
        is_tornadic = event.is_tornadic
        onset_time = getattr(event, 'tornado_onset_time', None) or getattr(event, 'timestamp', None)
        result = ValidationResult(
            event_id=event.event_id,
            event_type="tornadic" if is_tornadic else "non-tornadic",
            event_source=source,
            is_tornadic=is_tornadic,
            tornado_onset_time=onset_time,
        )
        
        # Basic metrics
        result.total_scans = len(detection_results)
        if detection_results:
            result.final_probability = detection_results[-1].tornado_probability
            result.max_probability = max(r.tornado_probability for r in detection_results)
            result.detected = result.final_probability >= self.detection_threshold
        
        # Debris and TVS detection
        result.debris_detected = debris_detection_time is not None
        result.debris_detection_time = debris_detection_time
        result.tvs_detected = tvs_detection_time is not None
        result.tvs_detection_time = tvs_detection_time
        
        # Timing analysis for tornadic events
        if is_tornadic:
            timing_metrics = self.timing_analyzer.analyze_event(event, detection_results)
            result.detection_timing = timing_metrics
            
            # Lead time analysis
            lead_metrics = self.lead_time_analyzer.analyze_detection_timing(
                event, detection_results, debris_detection_time, tvs_detection_time
            )
            result.lead_time = lead_metrics
        
        # False-positive analysis for non-tornadic events
        if not is_tornadic:
            fp_metrics = self.fp_calculator.analyze_event(event, detection_results)
            result.fp_metrics = fp_metrics
        
        self.results.append(result)
        return result
    
    def validate_tornet_dataset(
        self,
        loader: TorNetLoader,
        event_ids: Optional[List[str]] = None,
    ) -> List[ValidationResult]:
        """
        Validate a TorNet dataset.
        
        Args:
            loader: TorNet loader with events
            event_ids: Optional list of specific event IDs to validate
            
        Returns:
            List of ValidationResult for each event
        """
        # Get events to validate
        if event_ids:
            events = [loader.get_event(eid) for eid in event_ids if loader.get_event(eid)]
        else:
            # Use a sample if dataset is large
            all_events = loader.get_events()
            if len(all_events) > 100:
                events = all_events[:100]  # Sample first 100
            else:
                events = all_events
        
        # Validate each event
        for event in events:
            # Get detection results (would need to run detection pipeline)
            # For now, we'll create a placeholder
            detection_results = []
            self.validate_event(event, detection_results, source="TorNet")
        
        return self.results
    
    def aggregate_results(self) -> AggregatedValidationResults:
        """
        Aggregate validation results across all events.
        
        Returns:
            AggregatedValidationResults with summary statistics
        """
        aggregated = AggregatedValidationResults()
        aggregated.individual_results = self.results
        aggregated.total_events = len(self.results)
        
        # Count event types
        tornadic = [r for r in self.results if r.is_tornadic]
        non_tornadic = [r for r in self.results if not r.is_tornadic]
        aggregated.tornadic_events = len(tornadic)
        aggregated.non_tornadic_events = len(non_tornadic)
        
        # Calculate detection performance
        # True positives: tornadic events detected
        tp = sum(1 for r in tornadic if r.detected)
        # False negatives: tornadic events not detected
        fn = sum(1 for r in tornadic if not r.detected)
        # True negatives: non-tornadic events not detected
        tn = sum(1 for r in non_tornadic if not r.detected)
        # False positives: non-tornadic events detected
        fp = sum(1 for r in non_tornadic if r.detected)
        
        aggregated.true_positives = tp
        aggregated.false_negatives = fn
        aggregated.true_negatives = tn
        aggregated.false_positives = fp
        
        # Calculate rates
        if tp + fn > 0:
            aggregated.detection_rate = tp / (tp + fn)
        
        if fp + tn > 0:
            aggregated.false_positive_rate = fp / (fp + tn)
            aggregated.specificity = tn / (fp + tn)
        
        if aggregated.total_events > 0:
            aggregated.accuracy = (tp + tn) / aggregated.total_events
        
        # Aggregate timing metrics
        timing_stats = self.timing_analyzer.aggregate_timing()
        aggregated.mean_time_to_detection = timing_stats.get("mean_time_to_detection")
        aggregated.mean_lead_time = timing_stats.get("mean_lead_time")
        aggregated.mean_scans_before_detection = timing_stats.get("mean_scans_before_detection")
        
        # Aggregate lead time metrics
        lead_stats = self.lead_time_analyzer.aggregate_lead_times()
        aggregated.mean_debris_lead_time = lead_stats.get("mean_debris_lead_time")
        aggregated.mean_tvs_lead_time = lead_stats.get("mean_tvs_lead_time")
        aggregated.mean_signature_lead_time = lead_stats.get("mean_any_signature_lead_time")
        
        self.aggregated = aggregated
        return aggregated
    
    def get_summary_statistics(self) -> Dict:
        """
        Get comprehensive summary statistics.
        
        Returns:
            Dictionary with all summary statistics
        """
        if not self.aggregated:
            self.aggregate_results()
        
        return self.aggregated.to_dict()
    
    def save_results(self, output_path: Union[str, Path]) -> None:
        """
        Save validation results to JSON file.
        
        Args:
            output_path: Path to output JSON file
        """
        if not self.aggregated:
            self.aggregate_results()
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(self.aggregated.to_dict(), f, indent=2)
