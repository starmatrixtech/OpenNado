"""
Multi-Agent Error Correction System for Tornado Detection.

This module implements a multi-agent system for detecting and validating
tornadic signatures in radar data with error correction and explainable evidence.

Agents:
- DetectionAgent: Identifies TVS, mesocyclone, and debris ball signatures
- PhysicsAgent: Validates detections against physical constraints
- FalsePositiveFilterAgent: Filters radar artifacts and noise
- AlertEscalationAgent: Manages alert levels and escalation logic
- HistoricalComparisonAgent: Matches current signatures to historical cases
- EvolutionAgent: Tracks time-series evolution of signatures
"""

from .detection_agent import DetectionAgent, DetectionResult, DetectionConfidence
from .physics_agent import PhysicsAgent, PhysicsValidationResult, KinematicState
from .false_positive_agent import FalsePositiveFilterAgent, FilteringDecision, ArtifactType
from .alert_escalation_agent import AlertEscalationAgent, AlertDecision, AlertLevel, AlertContext
from .historical_agent import HistoricalComparisonAgent, ComparisonResult, HistoricalCase
from .evolution_agent import EvolutionAgent, EvolutionAnalysis, EvolutionTrend, EvolutionPattern, EvolutionState

__all__ = [
    # Detection
    "DetectionAgent",
    "DetectionResult", 
    "DetectionConfidence",
    
    # Physics
    "PhysicsAgent",
    "PhysicsValidationResult",
    "KinematicState",
    
    # False-positive filtering
    "FalsePositiveFilterAgent",
    "FilteringDecision",
    "ArtifactType",
    
    # Alert escalation
    "AlertEscalationAgent",
    "AlertDecision",
    "AlertLevel",
    "AlertContext",
    
    # Historical comparison
    "HistoricalComparisonAgent",
    "ComparisonResult",
    "HistoricalCase",
    
    # Evolution tracking
    "EvolutionAgent",
    "EvolutionAnalysis",
    "EvolutionTrend",
    "EvolutionPattern",
    "EvolutionState",
]
