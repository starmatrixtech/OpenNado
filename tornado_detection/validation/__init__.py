"""
Validation framework for multi-event detection evaluation.

This module provides comprehensive validation tools for evaluating tornado detection
performance across multiple events, including:
- Detection timing metrics
- False-positive rate calculations
- Lead time analysis vs debris signature detection
- Comprehensive reporting and visualization
"""

from .metrics import (
    DetectionTimingMetrics,
    FalsePositiveRateCalculator,
    LeadTimeAnalyzer,
    ValidationMetrics,
)
from .validator import MultiEventValidator
from .reporter import ValidationReportGenerator

__all__ = [
    "DetectionTimingMetrics",
    "FalsePositiveRateCalculator",
    "LeadTimeAnalyzer",
    "ValidationMetrics",
    "MultiEventValidator",
    "ValidationReportGenerator",
]
