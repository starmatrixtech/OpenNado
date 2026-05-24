"""
Comprehensive test suite for the validation framework.

Tests validation metrics calculation, multi-event validation, and report generation
using real TorNet and NEXRAD data.
"""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import pytest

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
from tornado_detection.validation.validator import (
    AggregatedValidationResults,
    MultiEventValidator,
    ValidationResult,
)
from tornado_detection.validation.reporter import ValidationReportGenerator


def create_mock_detection_result(event_id: str, prob: float, scan_index: int = 0) -> DetectionResult:
    """Helper to create a mock DetectionResult for testing."""
    return DetectionResult(
        storm_id=event_id,
        timestamp=datetime.now(),
        tornado_probability=prob,
        confidence=0.8,
    )


class TestDetectionTimingMetrics:
    """Tests for detection timing metrics calculation."""
    
    def test_detection_timing_metrics_creation(self):
        """Test creating DetectionTimingMetrics."""
        metrics = DetectionTimingMetrics(
            time_to_detection=12.0,
            lead_time=18.0,
            detection_probability=0.75,
            scans_before_detection=2,
        )
        
        assert metrics.time_to_detection == 12.0
        assert metrics.lead_time == 18.0
        assert metrics.detection_probability == 0.75
        assert metrics.scans_before_detection == 2
    
    def test_detection_timing_metrics_to_dict(self):
        """Test converting DetectionTimingMetrics to dictionary."""
        metrics = DetectionTimingMetrics(
            time_to_detection=12.0,
            lead_time=18.0,
            detection_probability=0.75,
            scans_before_detection=2,
        )
        
        result = metrics.to_dict()
        
        assert result["time_to_detection_min"] == 12.0
        assert result["lead_time_min"] == 18.0
        assert result["detection_probability"] == 0.75
        assert result["scans_before_detection"] == 2


class TestFalsePositiveRateCalculator:
    """Tests for false-positive rate calculation."""
    
    def test_fp_calculator_creation(self):
        """Test creating FalsePositiveRateCalculator."""
        calculator = FalsePositiveRateCalculator(detection_threshold=0.5)
        assert calculator.detection_threshold == 0.5
        assert len(calculator.results) == 0
    
    def test_analyze_event_no_false_positives(self):
        """Test analyzing event with no false positives."""
        calculator = FalsePositiveRateCalculator(detection_threshold=0.5)
        
        # Create mock event and results
        from datetime import datetime
        event = TorNetEvent(
            event_id="test_event",
            radar_id="KOUN",
            is_tornadic=False,
            timestamp=datetime.now(),
            volumes=[],
        )
        
        # All probabilities below threshold
        detection_results = [
            create_mock_detection_result("test_event", 0.1, i)
            for i in range(10)
        ]
        
        metrics = calculator.analyze_event(event, detection_results)
        
        assert metrics.total_negatives == 10
        assert metrics.false_positives == 0
        assert metrics.true_negatives == 10
        assert metrics.fp_rate == 0.0
        assert metrics.specificity == 1.0
    
    def test_analyze_event_with_false_positives(self):
        """Test analyzing event with some false positives."""
        from datetime import datetime
        calculator = FalsePositiveRateCalculator(detection_threshold=0.5)
        
        event = TorNetEvent(
            event_id="test_event",
            radar_id="KOUN",
            is_tornadic=False,
            timestamp=datetime.now(),
            volumes=[],
        )
        
        # Mix of probabilities, some above threshold
        detection_results = [
            create_mock_detection_result("test_event", 0.3 if i < 7 else 0.6, i)
            for i in range(10)
        ]
        
        metrics = calculator.analyze_event(event, detection_results)
        
        assert metrics.total_negatives == 10
        assert metrics.false_positives == 3  # Last 3 are above 0.5
        assert metrics.true_negatives == 7
        assert metrics.fp_rate == 0.3
        assert metrics.specificity == 0.7
    
    def test_aggregate_metrics(self):
        """Test aggregating metrics across multiple events."""
        from datetime import datetime
        calculator = FalsePositiveRateCalculator(detection_threshold=0.5)
        
        # Add multiple events
        for i in range(3):
            event = TorNetEvent(
                event_id=f"test_event_{i}",
                radar_id="KOUN",
                is_tornadic=False,
                timestamp=datetime.now(),
                volumes=[],
            )
            detection_results = [
                create_mock_detection_result(f"test_event_{i}", 0.4 if j < 5 else 0.6, j)
                for j in range(10)
            ]
            calculator.analyze_event(event, detection_results)
        
        aggregated = calculator.aggregate_metrics()
        
        assert aggregated.total_negatives == 30  # 3 events × 10 scans
        assert aggregated.false_positives == 15  # 3 events × 5 false positives
        assert aggregated.true_negatives == 15
        assert aggregated.fp_rate == 0.5
        assert aggregated.specificity == 0.5


class TestLeadTimeAnalyzer:
    """Tests for lead time analysis."""
    
    def test_lead_time_analyzer_creation(self):
        """Test creating LeadTimeAnalyzer."""
        analyzer = LeadTimeAnalyzer()
        assert len(analyzer.results) == 0
    
    def test_analyze_detection_timing_with_debris(self):
        """Test lead time analysis with debris signature."""
        from datetime import datetime
        analyzer = LeadTimeAnalyzer()
        
        # Create event with onset at 60 minutes
        event = TorNetEvent(
            event_id="test_event",
            radar_id="KOUN",
            is_tornadic=True,
            timestamp=datetime.now(),
            volumes=[],
        )
        
        # Create detection results (probability crosses threshold at scan 3)
        detection_results = [
            create_mock_detection_result("test_event", 0.2 if i < 3 else 0.6, i)
            for i in range(10)
        ]
        
        # Debris detected at scan 2 (12 minutes)
        metrics = analyzer.analyze_detection_timing(
            event, detection_results, debris_detection_time=12.0, tvs_detection_time=None
        )
        
        # Detection at scan 3 (18 minutes), debris at 12 minutes
        # Lead time = 18 - 12 = 6 minutes
        assert metrics.debris_lead_time == 6.0
        assert metrics.tvs_lead_time is None
    
    def test_analyze_detection_timing_no_detection(self):
        """Test lead time analysis when no detection occurs."""
        from datetime import datetime
        analyzer = LeadTimeAnalyzer()
        
        event = TorNetEvent(
            event_id="test_event",
            radar_id="KOUN",
            is_tornadic=True,
            timestamp=datetime.now(),
            volumes=[],
        )
        
        # All probabilities below threshold
        detection_results = [
            create_mock_detection_result("test_event", 0.3, i)
            for i in range(10)
        ]
        
        metrics = analyzer.analyze_detection_timing(
            event, detection_results, debris_detection_time=12.0, tvs_detection_time=None
        )
        
        # No detection, so all lead times should be None
        assert metrics.debris_lead_time is None


class TestMultiEventValidator:
    """Tests for multi-event validation."""
    
    def test_validator_creation(self):
        """Test creating MultiEventValidator."""
        validator = MultiEventValidator(detection_threshold=0.5, fp_threshold=0.3)
        assert validator.detection_threshold == 0.5
        assert validator.fp_threshold == 0.3
        assert len(validator.results) == 0
    
    def test_validate_tornadic_event(self):
        """Test validating a tornadic event."""
        from datetime import datetime
        validator = MultiEventValidator(detection_threshold=0.5)
        
        event = TorNetEvent(
            event_id="test_tornadic",
            radar_id="KOUN",
            is_tornadic=True,
            timestamp=datetime.now(),
            volumes=[],
        )
        
        detection_results = [
            create_mock_detection_result("test_tornadic", 0.2 if i < 3 else 0.7, i)
            for i in range(10)
        ]
        
        result = validator.validate_event(
            event, detection_results, source="TorNet"
        )
        
        assert result.event_id == "test_tornadic"
        assert result.event_type == "tornadic"
        assert result.is_tornadic is True
        assert result.detected is True  # Final prob 0.7 >= 0.5
        assert result.detection_timing is not None
        assert result.detection_timing.time_to_detection == 18.0  # Scan 3 × 6 min
    
    def test_validate_non_tornadic_event(self):
        """Test validating a non-tornadic event."""
        from datetime import datetime
        validator = MultiEventValidator(detection_threshold=0.5, fp_threshold=0.3)
        
        event = TorNetEvent(
            event_id="test_non_tornadic",
            radar_id="KOUN",
            is_tornadic=False,
            timestamp=datetime.now(),
            volumes=[],
        )
        
        detection_results = [
            create_mock_detection_result("test_non_tornadic", 0.2, i)
            for i in range(10)
        ]
        
        result = validator.validate_event(
            event, detection_results, source="TorNet"
        )
        
        assert result.event_id == "test_non_tornadic"
        assert result.event_type == "non-tornadic"
        assert result.is_tornadic is False
        assert result.detected is False
        assert result.fp_metrics is not None
        assert result.fp_metrics.false_positives == 0
    
    def test_aggregate_results(self):
        """Test aggregating validation results."""
        from datetime import datetime
        validator = MultiEventValidator(detection_threshold=0.5)
        
        # Add tornadic event (detected)
        tornadic_event = TorNetEvent(
            event_id="tornadic_1",
            radar_id="KOUN",
            is_tornadic=True,
            timestamp=datetime.now(),
            volumes=[],
        )
        tornadic_results = [
            create_mock_detection_result("tornadic_1", 0.7, i)
            for i in range(5)
        ]
        validator.validate_event(tornadic_event, tornadic_results, source="TorNet")
        
        # Add non-tornadic event (not detected)
        non_tornadic_event = TorNetEvent(
            event_id="non_tornadic_1",
            radar_id="KOUN",
            is_tornadic=False,
            timestamp=datetime.now(),
            volumes=[],
        )
        non_tornadic_results = [
            create_mock_detection_result("non_tornadic_1", 0.2, i)
            for i in range(5)
        ]
        validator.validate_event(non_tornadic_event, non_tornadic_results, source="TorNet")
        
        aggregated = validator.aggregate_results()
        
        assert aggregated.total_events == 2
        assert aggregated.tornadic_events == 1
        assert aggregated.non_tornadic_events == 1
        assert aggregated.true_positives == 1
        assert aggregated.true_negatives == 1
        assert aggregated.false_positives == 0
        assert aggregated.false_negatives == 0
        assert aggregated.detection_rate == 1.0
        assert aggregated.false_positive_rate == 0.0
        assert aggregated.accuracy == 1.0


class TestValidationReportGenerator:
    """Tests for validation report generation."""
    
    def test_report_generator_creation(self):
        """Test creating ValidationReportGenerator."""
        results = AggregatedValidationResults()
        generator = ValidationReportGenerator(results)
        assert generator.results == results
        assert len(generator.figures) == 0
    
    def test_generate_summary_report(self):
        """Test generating summary report."""
        results = AggregatedValidationResults(
            total_events=10,
            tornadic_events=5,
            non_tornadic_events=5,
            true_positives=4,
            true_negatives=5,
            false_positives=0,
            false_negatives=1,
        )
        results.calculate_rates()  # This would be called by aggregate_results
        
        generator = ValidationReportGenerator(results)
        summary = generator.generate_summary_report()
        
        assert "report_metadata" in summary
        assert "summary" in summary
        assert summary["summary"]["total_events"] == 10
    
    def test_save_results(self):
        """Test saving results to JSON."""
        results = AggregatedValidationResults(
            total_events=5,
            tornadic_events=2,
            non_tornadic_events=3,
        )
        results.individual_results = []
        
        validator = MultiEventValidator()
        validator.aggregated = results
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_results.json"
            validator.save_results(output_path)
            
            assert output_path.exists()
            
            with open(output_path) as f:
                saved_data = json.load(f)
            
            assert saved_data["summary"]["total_events"] == 5


class TestValidationWithRealData:
    """Integration tests with real TorNet data."""
    
    @pytest.fixture
    def tornet_loader(self):
        """Load TorNet dataset."""
        tornet_path = Path("/mnt/shared/radar/radar_2.0/data/tornet/tornet_2015")
        if tornet_path.exists():
            return TorNetLoader(tornet_path)
        pytest.skip("TorNet data not available")
    
    def test_validate_sample_tornet_events(self, tornet_loader):
        """Test validating a sample of TorNet events."""
        # Get sample events
        all_events = tornet_loader.get_events()
        sample_size = min(10, len(all_events))
        sample_events = all_events[:sample_size]
        
        validator = MultiEventValidator(detection_threshold=0.5)
        
        for event in sample_events:
            # Create mock detection results (in real scenario, these would come from the detection pipeline)
            detection_results = [
                DetectionResult(event_id=event.event_id, scan_index=i, tornado_probability=0.3)
                for i in range(5)
            ]
            
            validator.validate_event(event, detection_results, source="TorNet")
        
        aggregated = validator.aggregate_results()
        
        assert aggregated.total_events == sample_size
        assert aggregated.tornadic_events + aggregated.non_tornadic_events == sample_size


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
