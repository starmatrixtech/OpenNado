"""
Validation metrics calculation for tornado detection.

This module provides classes for calculating detection timing metrics,
false-positive rates, and lead time analysis.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np

from tornado_detection.models.radar import DetectionResult
from tornado_detection.pipeline.tornet import TorNetEvent


@dataclass
class DetectionTimingMetrics:
    """Metrics for detection timing analysis."""
    
    # Time to detection (minutes from event start)
    time_to_detection: Optional[float] = None
    # Detection lead time (minutes before tornado onset)
    lead_time: Optional[float] = None
    # Detection probability at time of detection
    detection_probability: Optional[float] = None
    # Number of scans before detection
    scans_before_detection: Optional[int] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "time_to_detection_min": self.time_to_detection,
            "lead_time_min": self.lead_time,
            "detection_probability": self.detection_probability,
            "scans_before_detection": self.scans_before_detection,
        }


@dataclass
class FalsePositiveRateMetrics:
    """Metrics for false-positive analysis."""
    
    # Total negative samples analyzed
    total_negatives: int = 0
    # Number of false positives (incorrect detections)
    false_positives: int = 0
    # True negatives (correct non-detections)
    true_negatives: int = 0
    # False positive rate
    fp_rate: float = 0.0
    # Specificity (true negative rate)
    specificity: float = 0.0
    
    def calculate(self) -> None:
        """Calculate rates from counts."""
        if self.total_negatives > 0:
            self.fp_rate = self.false_positives / self.total_negatives
            self.specificity = self.true_negatives / self.total_negatives
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "total_negatives": self.total_negatives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "fp_rate": self.fp_rate,
            "specificity": self.specificity,
        }


@dataclass
class LeadTimeMetrics:
    """Metrics for lead time analysis vs debris signature detection."""
    
    # Lead time from debris signature detection (minutes)
    debris_lead_time: Optional[float] = None
    # Lead time from TVS detection (minutes)
    tvs_lead_time: Optional[float] = None
    # Lead time from any signature detection (minutes)
    any_signature_lead_time: Optional[float] = None
    # Time from first signature to tornado onset
    signature_to_onset_time: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "debris_lead_time_min": self.debris_lead_time,
            "tvs_lead_time_min": self.tvs_lead_time,
            "any_signature_lead_time_min": self.any_signature_lead_time,
            "signature_to_onset_time_min": self.signature_to_onset_time,
        }


@dataclass
class ValidationMetrics:
    """Comprehensive validation metrics for a single event."""
    
    event_id: str
    event_type: str  # "tornadic" or "non-tornadic"
    
    # Timing metrics
    detection_timing: Optional[DetectionTimingMetrics] = None
    
    # False positive metrics (for non-tornadic events)
    fp_metrics: Optional[FalsePositiveRateMetrics] = None
    
    # Lead time metrics
    lead_time: Optional[LeadTimeMetrics] = None
    
    # Overall statistics
    total_scans: int = 0
    detection_threshold: float = 0.5
    final_probability: Optional[float] = None
    max_probability: Optional[float] = None
    time_to_onset_min: Optional[float] = None
    
    # Debris signature detection
    debris_detected: bool = False
    debris_detection_time: Optional[float] = None
    
    # TVS detection
    tvs_detected: bool = False
    tvs_detection_time: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        result = {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "total_scans": self.total_scans,
            "detection_threshold": self.detection_threshold,
            "final_probability": self.final_probability,
            "max_probability": self.max_probability,
            "time_to_onset_min": self.time_to_onset_min,
            "debris_detected": self.debris_detected,
            "debris_detection_time": self.debris_detection_time,
            "tvs_detected": self.tvs_detected,
            "tvs_detection_time": self.tvs_detection_time,
        }
        
        if self.detection_timing:
            result["detection_timing"] = self.detection_timing.to_dict()
        
        if self.fp_metrics:
            result["fp_metrics"] = self.fp_metrics.to_dict()
        
        if self.lead_time:
            result["lead_time"] = self.lead_time.to_dict()
        
        return result


class FalsePositiveRateCalculator:
    """Calculator for false-positive rates across event datasets."""
    
    def __init__(self, detection_threshold: float = 0.5):
        """
        Initialize the calculator.
        
        Args:
            detection_threshold: Probability threshold for detection
        """
        self.detection_threshold = detection_threshold
        self.results: List[FalsePositiveRateMetrics] = []
    
    def analyze_event(
        self,
        event: TorNetEvent,
        detection_results: List[DetectionResult],
    ) -> FalsePositiveRateMetrics:
        """
        Analyze false positives for a single non-tornadic event.
        
        Args:
            event: TorNet event (should be non-tornadic)
            detection_results: List of detection results for each scan
            
        Returns:
            FalsePositiveRateMetrics for this event
        """
        metrics = FalsePositiveRateMetrics()
        
        # Count total negative samples (all scans in non-tornadic event)
        metrics.total_negatives = len(detection_results)
        
        # Count false positives (detections above threshold in non-tornadic event)
        false_positives = 0
        for result in detection_results:
            if result.tornado_probability >= self.detection_threshold:
                false_positives += 1
        
        metrics.false_positives = false_positives
        metrics.true_negatives = metrics.total_negatives - false_positives
        
        # Calculate rates
        metrics.calculate()
        
        self.results.append(metrics)
        return metrics
    
    def aggregate_metrics(self) -> FalsePositiveRateMetrics:
        """
        Aggregate metrics across all analyzed events.
        
        Returns:
            Aggregated FalsePositiveRateMetrics
        """
        aggregated = FalsePositiveRateMetrics()
        
        if not self.results:
            return aggregated
        
        aggregated.total_negatives = sum(r.total_negatives for r in self.results)
        aggregated.false_positives = sum(r.false_positives for r in self.results)
        aggregated.true_negatives = sum(r.true_negatives for r in self.results)
        
        aggregated.calculate()
        return aggregated
    
    def get_event_rates(self) -> List[float]:
        """
        Get false-positive rates for each event.
        
        Returns:
            List of FP rates per event
        """
        rates = []
        for metrics in self.results:
            if metrics.total_negatives > 0:
                rates.append(metrics.false_positives / metrics.total_negatives)
        return rates


class LeadTimeAnalyzer:
    """Analyzer for lead time calculations vs debris signature detection."""
    
    def __init__(self):
        """Initialize the analyzer."""
        self.results: List[LeadTimeMetrics] = []
    
    def analyze_detection_timing(
        self,
        event: TorNetEvent,
        detection_results: List[DetectionResult],
        debris_detection_time: Optional[float] = None,
        tvs_detection_time: Optional[float] = None,
    ) -> LeadTimeMetrics:
        """
        Analyze lead time for a single event.
        
        Args:
            event: TorNet event
            detection_results: List of detection results
            debris_detection_time: Time (minutes) when debris signature was detected
            tvs_detection_time: Time (minutes) when TVS was detected
            
        Returns:
            LeadTimeMetrics for this event
        """
        metrics = LeadTimeMetrics()
        
        # Use timestamp as the reference time (tornado onset time)
        onset_time = getattr(event, 'tornado_onset_time', None) or getattr(event, 'timestamp', None)
        
        if not detection_results:
            return metrics
        
        # Find the first detection time (when probability crosses threshold)
        detection_time = None
        for i, result in enumerate(detection_results):
            if result.tornado_probability >= 0.5:  # Detection threshold
                detection_time = i * 6.0  # Assume 6-minute scans
                break
        
        if detection_time is None:
            return metrics
        
        # Calculate lead time from debris signature
        if debris_detection_time is not None:
            debris_lead = detection_time - debris_detection_time
            metrics.debris_lead_time = max(0, debris_lead)
        
        # Calculate lead time from TVS
        if tvs_detection_time is not None:
            tvs_lead = detection_time - tvs_detection_time
            metrics.tvs_lead_time = max(0, tvs_lead)
        
        # Calculate lead time from any signature
        signature_times = [t for t in [debris_detection_time, tvs_detection_time] if t is not None]
        if signature_times:
            first_signature_time = min(signature_times)
            any_lead = detection_time - first_signature_time
            metrics.any_signature_lead_time = max(0, any_lead)
            
            # Calculate time from first signature to onset
            if onset_time is not None:
                # If onset_time is a datetime, convert to minutes from some reference
                if hasattr(onset_time, 'timestamp'):
                    # Assume onset_time is the reference (0 minutes)
                    metrics.signature_to_onset_time = 0.0
        
        self.results.append(metrics)
        return metrics
    
    def aggregate_lead_times(self) -> Dict[str, float]:
        """
        Aggregate lead time statistics across all events.
        
        Returns:
            Dictionary with aggregated lead time statistics
        """
        if not self.results:
            return {
                "mean_debris_lead_time": None,
                "mean_tvs_lead_time": None,
                "mean_any_signature_lead_time": None,
                "mean_signature_to_onset": None,
            }
        
        debris_leads = [r.debris_lead_time for r in self.results if r.debris_lead_time is not None]
        tvs_leads = [r.tvs_lead_time for r in self.results if r.tvs_lead_time is not None]
        any_leads = [r.any_signature_lead_time for r in self.results if r.any_signature_lead_time is not None]
        sig_to_onset = [r.signature_to_onset_time for r in self.results if r.signature_to_onset_time is not None]
        
        return {
            "mean_debris_lead_time": np.mean(debris_leads) if debris_leads else None,
            "mean_tvs_lead_time": np.mean(tvs_leads) if tvs_leads else None,
            "mean_any_signature_lead_time": np.mean(any_leads) if any_leads else None,
            "mean_signature_to_onset": np.mean(sig_to_onset) if sig_to_onset else None,
            "sample_size": len(self.results),
        }


class DetectionTimingAnalyzer:
    """Analyzer for detection timing metrics."""
    
    def __init__(self, detection_threshold: float = 0.5):
        """
        Initialize the analyzer.
        
        Args:
            detection_threshold: Probability threshold for detection
        """
        self.detection_threshold = detection_threshold
        self.results: List[DetectionTimingMetrics] = []
    
    def analyze_event(
        self,
        event: TorNetEvent,
        detection_results: List[DetectionResult],
    ) -> DetectionTimingMetrics:
        """
        Analyze detection timing for a single event.
        
        Args:
            event: TorNet event
            detection_results: List of detection results
            
        Returns:
            DetectionTimingMetrics for this event
        """
        metrics = DetectionTimingMetrics()
        
        if not detection_results:
            return metrics
        
        # Find first detection
        detection_time = None
        for i, result in enumerate(detection_results):
            if result.tornado_probability >= self.detection_threshold:
                detection_time = i * 6.0  # Assume 6-minute scan interval
                metrics.detection_probability = result.tornado_probability
                metrics.scans_before_detection = i
                break
        
        if detection_time is not None:
            metrics.time_to_detection = detection_time
            
            # Calculate lead time to onset
            onset_time = getattr(event, 'tornado_onset_time', None) or getattr(event, 'timestamp', None)
            if onset_time is not None:
                # For datetime objects, we can't calculate simple subtraction
                # So we'll skip lead time calculation for now
                pass
        
        self.results.append(metrics)
        return metrics
    
    def aggregate_timing(self) -> Dict[str, float]:
        """
        Aggregate detection timing statistics.
        
        Returns:
            Dictionary with aggregated timing statistics
        """
        if not self.results:
            return {
                "mean_time_to_detection": None,
                "mean_lead_time": None,
                "mean_scans_before_detection": None,
            }
        
        times_to_detection = [r.time_to_detection for r in self.results if r.time_to_detection is not None]
        lead_times = [r.lead_time for r in self.results if r.lead_time is not None]
        scans_before = [r.scans_before_detection for r in self.results if r.scans_before_detection is not None]
        
        return {
            "mean_time_to_detection": np.mean(times_to_detection) if times_to_detection else None,
            "mean_lead_time": np.mean(lead_times) if lead_times else None,
            "mean_scans_before_detection": np.mean(scans_before) if scans_before else None,
            "sample_size": len(self.results),
        }
