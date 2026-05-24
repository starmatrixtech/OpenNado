"""
Orchestrator for tornado detection pipeline with multi-agent error correction.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict

from tornado_detection.models.radar import RadarVolume, RadarSlice

from ..agents import (
    DetectionAgent,
    PhysicsAgent,
    FalsePositiveFilterAgent,
    AlertEscalationAgent,
    HistoricalComparisonAgent,
    EvolutionAgent,
    AlertLevel,
    AlertContext,
)


class TornadoDetectionOrchestrator:
    """
    Orchestrates the tornado detection pipeline with multi-agent error correction.
    
    Pipeline stages:
    1. Detection: Identify tornadic signatures
    2. Physics validation: Check against physical constraints
    3. False-positive filtering: Remove radar artifacts
    4. Evolution tracking: Analyze time-series patterns
    5. Historical comparison: Match to past cases
    6. Alert escalation: Determine alert level
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self._initialize_agents()
        self._initialize_state()
    
    def _initialize_agents(self):
        """Initialize all detection agents."""
        self.detection_agent = DetectionAgent(self.config.get("detection", {}))
        self.physics_agent = PhysicsAgent(self.config.get("physics", {}))
        self.filter_agent = FalsePositiveFilterAgent(self.config.get("filtering", {}))
        self.escalation_agent = AlertEscalationAgent(self.config.get("escalation", {}))
        self.historical_agent = HistoricalComparisonAgent(self.config.get("historical", {}))
        self.evolution_agent = EvolutionAgent(self.config.get("evolution", {}))
    
    def _initialize_state(self):
        """Initialize pipeline state."""
        self._scan_history: List[Dict] = []
        self._current_alert_level = AlertLevel.NO_ALERT
        self._processed_locations: Dict[str, float] = {}  # location -> last processed timestamp
    
    def process_scan(self, radar_data: Dict, 
                    environmental_data: Optional[Dict] = None,
                    tornet_dataset: Optional[List[Dict]] = None) -> Dict:
        """
        Process a radar scan through the complete multi-agent pipeline.
        
        Args:
            radar_data: Dictionary containing radar measurements:
                - velocity: Velocity data array
                - correlation: Correlation coefficient data
                - diff_polarization: Differential polarization data
                - location: Radar location info (lat, lon, alt)
                - timestamp: Current timestamp
                - range_km: Distance from radar
                - elevation_angle: Elevation angle
                - beam_height_km: Height of radar beam
                - signal_to_noise: SNR in dB
            environmental_data: Optional environmental conditions:
                - cape: Convective Available Potential Energy
                - shear_6km: 6km bulk shear
                - srh_1km: 1km storm relative helicity
            tornet_dataset: Optional TorNet dataset for historical comparison
            
        Returns:
            Complete detection results with multi-agent validation
        """
        timestamp = radar_data.get("timestamp", datetime.now().timestamp())
        location = radar_data.get("location", (0, 0, 0))
        
        # Load historical data if provided
        if tornet_dataset is not None:
            self.historical_agent.load_tornet_data(tornet_dataset)
        
        # Stage 1: Detection
        detections = self.detection_agent.analyze(radar_data)
        
        # Stage 2: Physics validation
        physics_validations = []
        for detection in detections:
            validation = self.physics_agent.validate(detection, environmental_data)
            physics_validations.append(validation)
        
        # Stage 3: False-positive filtering
        radar_context = {
            "range_km": radar_data.get("range_km", 0),
            "elevation_angle": radar_data.get("elevation_angle", 0),
            "beam_height_km": radar_data.get("beam_height_km", 0),
            "signal_to_noise": radar_data.get("signal_to_noise", 0),
            "velocity": radar_data.get("velocity", np.array([])),
        }
        
        filter_decisions = []
        for detection in detections:
            decision = self.filter_agent.evaluate(detection, radar_context)
            filter_decisions.append(decision)
        
        # Filter out flagged detections
        filtered_detections = []
        for detection, decision in zip(detections, filter_decisions):
            if not decision.should_filter:
                detection.adjusted_confidence = decision.adjusted_confidence
                filtered_detections.append(detection)
        
        # Stage 4: Evolution tracking
        evolution_analyses = {}
        for detection in filtered_detections:
            key = f"{detection.signature_type}_{detection.location}"
            self.evolution_agent.update({
                "signature_type": detection.signature_type,
                "location": detection.location,
                "intensity": detection.intensity,
                "evidence": detection.evidence,
            }, detection.timestamp)
            
            evolution_analysis = self.evolution_agent.analyze(key)
            if evolution_analysis:
                evolution_analyses[key] = evolution_analysis
        
        # Stage 5: Historical comparison
        historical_comparison = None
        if tornet_dataset is not None and filtered_detections:
            comparison = self.historical_agent.compare(
                filtered_detections,
                environmental_data or {},
                timestamp
            )
            historical_comparison = comparison
        
        # Stage 6: Alert escalation
        alert_context = AlertContext(
            detections=filtered_detections,
            physics_validations=physics_validations,
            filter_decisions=filter_decisions,
            timestamp=timestamp,
            location=location,
            environmental_data=environmental_data
        )
        
        alert_decision = self.escalation_agent.evaluate(alert_context)
        
        # Calculate final probability
        probability, feature_importance = self._calculate_final_probability(
            filtered_detections,
            physics_validations,
            filter_decisions,
            evolution_analyses,
            historical_comparison,
            alert_decision
        )
        
        # Build comprehensive result
        result = {
            "detections": [self._detection_to_dict(d) for d in filtered_detections],
            "physics_validations": [self._validation_to_dict(v) for v in physics_validations],
            "filter_decisions": [self._filter_to_dict(f) for f in filter_decisions],
            "evolution_analyses": {
                k: self._evolution_to_dict(v) 
                for k, v in evolution_analyses.items()
            },
            "historical_comparison": (
                self._comparison_to_dict(historical_comparison) 
                if historical_comparison else None
            ),
            "alert_decision": self._alert_to_dict(alert_decision),
            "tornado_probability": probability,
            "feature_importance": feature_importance,
            "status": "complete",
            "pipeline_stages": [
                "detection",
                "physics_validation", 
                "false_positive_filtering",
                "evolution_tracking",
                "historical_comparison",
                "alert_escalation"
            ]
        }
        
        # Store in history
        self._scan_history.append(result)
        self._current_alert_level = alert_decision.alert_level
        
        return result
    
    def _calculate_final_probability(self, 
                                    detections: List,
                                    physics_validations: List,
                                    filter_decisions: List,
                                    evolution_analyses: Dict,
                                    historical_comparison,
                                    alert_decision) -> tuple[float, list[dict]]:
        """Calculate final tornado probability from all agent inputs.
        
        Returns:
            Tuple of (probability, feature_importance)
        """
        if not detections:
            return 0.0, []
        
        # Calculate feature importance from detections
        feature_importance = []
        for detection in detections:
            # Convert DetectionConfidence enum to numeric value
            conf_enum = detection.confidence.value if hasattr(detection.confidence, 'value') else detection.confidence
            if isinstance(conf_enum, str):
                conf_str = conf_enum
            else:
                conf_str = str(conf_enum)
            
            confidence_map = {
                "very_high": 0.95,
                "high": 0.8,
                "medium": 0.6,
                "low": 0.4,
                "DetectionConfidence.VERY_HIGH": 0.95,
                "DetectionConfidence.HIGH": 0.8,
                "DetectionConfidence.MEDIUM": 0.6,
                "DetectionConfidence.LOW": 0.4,
            }
            conf_val = confidence_map.get(conf_str, 0.6)
            
            feature_importance.append({
                "name": detection.signature_type,
                "contribution": round(conf_val * 0.3, 3),  # Base contribution from signature
                "confidence": round(conf_val, 3),
                "location": detection.location,
            })
        
        # Add evolution-based features
        for key, analysis in evolution_analyses.items():
            if analysis.risk_assessment == "critical":
                feature_importance.append({
                    "name": f"evolution_{analysis.risk_assessment}",
                    "contribution": 0.15,
                    "pattern": analysis.patterns,
                })
            elif analysis.risk_assessment == "high":
                feature_importance.append({
                    "name": f"evolution_{analysis.risk_assessment}",
                    "contribution": 0.1,
                    "pattern": analysis.patterns,
                })
        
        # Start with alert-based probability
        base_prob = alert_decision.confidence
        
        # Apply evolution adjustments
        evolution_bonus = 0.0
        for key, analysis in evolution_analyses.items():
            if analysis.risk_assessment == "critical":
                evolution_bonus += 0.15
            elif analysis.risk_assessment == "high":
                evolution_bonus += 0.1
            elif analysis.risk_assessment == "moderate":
                evolution_bonus += 0.05
            
            # Pattern bonuses
            if EvolutionPattern.TIGHTENING in analysis.patterns:
                evolution_bonus += 0.05
            if EvolutionPattern.DESCENDING in analysis.patterns:
                evolution_bonus += 0.05
            if EvolutionPattern.RAPID_DEVELOPMENT in analysis.patterns:
                evolution_bonus += 0.1
        
        base_prob = min(base_prob + evolution_bonus, 1.0)
        
        # Apply historical comparison adjustment
        if historical_comparison:
            hist_prob = historical_comparison.tornado_probability
            # Blend with current probability
            hist_weight = 0.2 if len(historical_comparison.matched_cases) >= 5 else 0.1
            base_prob = base_prob * (1 - hist_weight) + hist_prob * hist_weight
        
        # Sort feature importance by contribution
        feature_importance.sort(key=lambda x: x.get("contribution", 0), reverse=True)
        
        return round(base_prob, 3), feature_importance
    
    def _detection_to_dict(self, detection) -> Dict:
        """Convert detection to dictionary."""
        return {
            "signature_type": detection.signature_type,
            "confidence": detection.confidence.value if hasattr(detection.confidence, 'value') else str(detection.confidence),
            "location": detection.location,
            "intensity": detection.intensity,
            "timestamp": detection.timestamp,
            "evidence": detection.evidence,
            "false_positive_likelihood": getattr(detection, 'false_positive_likelihood', 0.0),
            "adjusted_confidence": getattr(detection, 'adjusted_confidence', None),
        }
    
    def _validation_to_dict(self, validation) -> Dict:
        """Convert physics validation to dictionary."""
        return {
            "is_valid": validation.is_valid,
            "validation_status": validation.validation_status.value,
            "confidence_adjustment": validation.confidence_adjustment,
            "reasons": validation.reasons,
            "physical_evidence": validation.physical_evidence,
        }
    
    def _filter_to_dict(self, decision) -> Dict:
        """Convert filter decision to dictionary."""
        return {
            "should_filter": decision.should_filter,
            "confidence": decision.confidence,
            "reasons": decision.reasons,
            "artifacts": [
                {
                    "type": a.artifact_type.value,
                    "severity": a.severity,
                    "description": a.description,
                }
                for a in decision.artifacts
            ],
            "adjusted_confidence": decision.adjusted_confidence,
        }
    
    def _evolution_to_dict(self, analysis) -> Dict:
        """Convert evolution analysis to dictionary."""
        return {
            "trends": {k.value: v for k, v in analysis.trends.items()},
            "patterns": [p.value for p in analysis.patterns],
            "evolution_score": analysis.evolution_score,
            "risk_assessment": analysis.risk_assessment,
            "evidence": analysis.evidence,
        }
    
    def _comparison_to_dict(self, comparison) -> Dict:
        """Convert comparison result to dictionary."""
        return {
            "matched_cases": len(comparison.matched_cases),
            "similarity_scores": comparison.similarity_scores[:5],
            "tornado_probability": comparison.tornado_probability,
            "recommendations": comparison.recommendations,
            "evidence": comparison.evidence,
        }
    
    def _alert_to_dict(self, alert) -> Dict:
        """Convert alert decision to dictionary."""
        return {
            "alert_level": alert.alert_level.value,
            "confidence": alert.confidence,
            "reasons": alert.reasons,
            "recommended_actions": alert.recommended_actions,
            "evidence_summary": alert.evidence_summary,
            "time_to_escalate": alert.time_to_escalate,
        }
    
    def get_current_alert_level(self) -> AlertLevel:
        """Get current alert level."""
        return self._current_alert_level
    
    def get_scan_history(self, limit: int = 10) -> List[Dict]:
        """Get recent scan history."""
        return self._scan_history[-limit:]
    
    def clear_history(self):
        """Clear scan history."""
        self._scan_history.clear()
    
    def reset(self):
        """Reset orchestrator state."""
        self._initialize_state()
        self.detection_agent = DetectionAgent(self.config.get("detection", {}))
        self.physics_agent = PhysicsAgent(self.config.get("physics", {}))
        self.filter_agent = FalsePositiveFilterAgent(self.config.get("filtering", {}))
        self.escalation_agent = AlertEscalationAgent(self.config.get("escalation", {}))
        self.evolution_agent = EvolutionAgent(self.config.get("evolution", {}))


class DetectionResult(BaseModel):
    """Result from running the detection pipeline on a radar volume."""
    
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    volume: RadarVolume
    probability: float = Field(ge=0.0, le=1.0)
    signatures: list[dict] = Field(default_factory=list)
    features: dict = Field(default_factory=dict)
    metadata: dict = Field(default_factory=dict)
    
    @property
    def is_tornado_confirmed(self) -> bool:
        """High probability indicates tornado confirmed."""
        return self.probability >= 0.85
    
    @property
    def is_tornado_likely(self) -> bool:
        """Moderate-high probability indicates tornado likely."""
        return self.probability >= 0.5
    
    def summary(self) -> str:
        """Generate a human-readable summary."""
        station = self.volume.radar_id
        prob_pct = f"{self.probability:.1%}"
        return f"Station {station}: Tornado probability {prob_pct}, {len(self.signatures)} signatures detected"


class DetectionPipeline:
    """Pipeline for running tornado detection on radar volumes."""
    
    def __init__(
        self,
        preprocess: bool = True,
        probability_threshold: float = 0.5,
        config: Optional[Dict] = None,
    ):
        self.preprocess = preprocess
        self.probability_threshold = probability_threshold
        self.config = config or {}
        self._orchestrator = TornadoDetectionOrchestrator(self.config)
    
    def run(self, volume: RadarVolume) -> DetectionResult:
        """Run detection on a single radar volume."""
        # Convert volume to dict format expected by orchestrator
        radar_data = {
            "timestamp": volume.timestamp,
            "location": (volume.latitude, volume.longitude, volume.altitude),
            "radar_id": volume.radar_id,
        }
        
        # Add slice data
        for field, slices in volume.slices.items():
            for slice_obj in slices:
                key = field.value.lower()
                if key not in radar_data:
                    radar_data[key] = slice_obj.data
        
        # Process through orchestrator
        result_dict = self._orchestrator.process_scan(radar_data)
        
        # Calculate probability from result
        probability = result_dict.get("tornado_probability", 0.0)
        
        return DetectionResult(
            volume=volume,
            probability=probability,
            signatures=result_dict.get("signatures", []),
            features=result_dict.get("features", {}),
            metadata={
                "station_id": volume.radar_id,
                "timestamp": volume.timestamp.isoformat(),
            },
        )
    
    def run_batch(self, volumes: list[RadarVolume]) -> list[DetectionResult]:
        """Run detection on multiple radar volumes."""
        return [self.run(volume) for volume in volumes]


def create_pipeline(config: Optional[Dict] = None) -> DetectionPipeline:
    """Factory function to create a detection pipeline."""
    return DetectionPipeline(config=config)
