"""
Historical Comparison Agent - Matches current signatures to historical tornado cases.
"""
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import numpy as np
from datetime import datetime

from .detection_agent import DetectionResult, DetectionConfidence


@dataclass
class HistoricalCase:
    """A historical tornado case for comparison."""
    case_id: str
    timestamp: float
    location: tuple
    signatures: List[dict]  # Signature features
    environmental_conditions: dict
    outcome: str  # "tornado", "no_tornado", "unknown"
    severity: Optional[str] = None  # EF rating if tornado
    similarity_score: float = 0.0


@dataclass
class ComparisonResult:
    """Result from historical comparison."""
    matched_cases: List[HistoricalCase]
    similarity_scores: List[float]
    tornado_probability: float
    recommendations: List[str]
    evidence: dict


class HistoricalComparisonAgent:
    """
    Compares current signatures to historical tornado cases.
    Uses similarity matching to identify analogous situations.
    """
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self._case_database: List[HistoricalCase] = []
        self._initialize_similarity_weights()
    
    def _initialize_similarity_weights(self):
        """Set similarity calculation weights."""
        defaults = {
            "velocity_weight": 0.25,
            "shear_weight": 0.20,
            "signature_type_weight": 0.20,
            "environmental_weight": 0.25,
            "temporal_weight": 0.10,
        }
        self.weights = {**defaults, **self.config.get("weights", {})}
    
    def load_tornet_data(self, tornet_dataset: List[dict]):
        """
        Load TorNet dataset for historical comparison.
        
        Args:
            tornet_dataset: List of TorNet case dictionaries
        """
        self._case_database = []
        
        for case in tornet_dataset:
            historical_case = HistoricalCase(
                case_id=case.get("case_id", f"unknown_{len(self._case_database)}"),
                timestamp=case.get("timestamp", 0),
                location=tuple(case.get("location", (0, 0, 0))),
                signatures=case.get("signatures", []),
                environmental_conditions=case.get("environmental_conditions", {}),
                outcome=case.get("outcome", "unknown"),
                severity=case.get("severity")
            )
            self._case_database.append(historical_case)
    
    def compare(self, current_detections: List[DetectionResult],
                environmental_data: dict,
                timestamp: float) -> ComparisonResult:
        """
        Compare current situation to historical cases.
        
        Args:
            current_detections: List of current DetectionResult objects
            environmental_data: Current environmental conditions
            timestamp: Current timestamp
            
        Returns:
            ComparisonResult with matched cases and probability
        """
        if not self._case_database:
            return ComparisonResult(
                matched_cases=[],
                similarity_scores=[],
                tornado_probability=0.5,  # Neutral if no data
                recommendations=["No historical data available"],
                evidence={"error": "No historical cases loaded"}
            )
        
        # Extract current signature features
        current_features = self._extract_features(current_detections, environmental_data)
        
        # Calculate similarity to all cases
        similarities = []
        for case in self._case_database:
            similarity = self._calculate_similarity(current_features, case)
            case.similarity_score = similarity
            similarities.append(similarity)
        
        # Sort by similarity
        sorted_indices = np.argsort(similarities)[::-1]  # Descending
        top_matches = [self._case_database[i] for i in sorted_indices[:10]]
        top_scores = [similarities[i] for i in sorted_indices[:10]]
        
        # Calculate tornado probability from matched cases
        tornado_prob = self._calculate_tornado_probability(top_matches, top_scores)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(top_matches, tornado_prob)
        
        # Build evidence summary
        evidence = {
            "total_cases_in_database": len(self._case_database),
            "top_similarity_score": max(top_scores) if top_scores else 0,
            "average_similarity": np.mean(top_scores) if top_scores else 0,
            "tornado_cases_matched": sum(1 for c in top_matches if c.outcome == "tornado"),
            "no_tornado_cases_matched": sum(1 for c in top_matches if c.outcome == "no_tornado"),
        }
        
        return ComparisonResult(
            matched_cases=top_matches,
            similarity_scores=top_scores,
            tornado_probability=tornado_prob,
            recommendations=recommendations,
            evidence=evidence
        )
    
    def _extract_features(self, detections: List[DetectionResult],
                         env_data: dict) -> dict:
        """Extract feature vector from current situation."""
        features = {
            "signature_types": [],
            "max_velocity": 0,
            "max_shear": 0,
            "num_detections": len(detections),
            "has_debris_ball": False,
            "has_tvs": False,
            "has_mesocyclone": False,
            "avg_confidence": 0,
            **env_data  # Include environmental data
        }
        
        conf_values = []
        
        for detection in detections:
            features["signature_types"].append(detection.signature_type)
            
            # Track max velocity
            if detection.intensity > features["max_velocity"]:
                features["max_velocity"] = detection.intensity
            
            # Track signature types
            if detection.signature_type == "debris_ball":
                features["has_debris_ball"] = True
            elif detection.signature_type == "tvs":
                features["has_tvs"] = True
            elif detection.signature_type == "mesocyclone":
                features["has_mesocyclone"] = True
            
            # Track confidence
            conf_map = {
                "very_high": 0.95,
                "high": 0.8,
                "medium": 0.6,
                "low": 0.4
            }
            conf_value = conf_map.get(
                detection.confidence.value if hasattr(detection.confidence, 'value') else "medium",
                0.5
            )
            conf_values.append(conf_value)
            
            # Extract shear from evidence if available
            shear = detection.evidence.get("shear", 0)
            if shear > features["max_shear"]:
                features["max_shear"] = shear
        
        if conf_values:
            features["avg_confidence"] = np.mean(conf_values)
        
        return features
    
    def _calculate_similarity(self, current_features: dict, 
                             case: HistoricalCase) -> float:
        """Calculate similarity between current situation and historical case."""
        similarities = []
        weights = []
        
        # Velocity similarity (0-1)
        if "max_velocity" in current_features and "max_velocity" in case.signatures[0] if case.signatures else False:
            curr_vel = current_features["max_velocity"]
            case_vel = case.signatures[0].get("max_velocity", 0) if case.signatures else 0
            vel_sim = 1 - min(abs(curr_vel - case_vel) / 50, 1)  # Normalize to 50 m/s
            similarities.append(vel_sim)
            weights.append(self.weights["velocity_weight"])
        
        # Shear similarity
        if "max_shear" in current_features:
            curr_shear = current_features["max_shear"]
            case_shear = case.signatures[0].get("shear", 0) if case.signatures else 0
            shear_sim = 1 - min(abs(curr_shear - case_shear) / 0.05, 1)  # Normalize to 0.05
            similarities.append(shear_sim)
            weights.append(self.weights["shear_weight"])
        
        # Signature type match
        signature_match = self._calculate_signature_similarity(
            current_features["signature_types"],
            case.signatures
        )
        similarities.append(signature_match)
        weights.append(self.weights["signature_type_weight"])
        
        # Environmental similarity
        env_sim = self._calculate_environmental_similarity(
            current_features,
            case.environmental_conditions
        )
        similarities.append(env_sim)
        weights.append(self.weights["environmental_weight"])
        
        # Temporal similarity (seasonal, time of day)
        if "timestamp" in case.__dict__:
            temp_sim = self._calculate_temporal_similarity(
                current_features.get("timestamp", 0),
                case.timestamp
            )
            similarities.append(temp_sim)
            weights.append(self.weights["temporal_weight"])
        
        # Weighted average
        if not similarities:
            return 0.5
        
        weighted_sim = np.average(similarities, weights=weights)
        return weighted_sim
    
    def _calculate_signature_similarity(self, current_types: List[str],
                                       case_signatures: List[dict]) -> float:
        """Calculate signature type similarity."""
        if not current_types or not case_signatures:
            return 0.5
        
        # Check for key signature matches
        case_types = []
        for sig in case_signatures:
            if isinstance(sig, dict):
                case_types.append(sig.get("type", ""))
            else:
                case_types.append(str(sig))
        
        # Jaccard similarity
        current_set = set(current_types)
        case_set = set(case_types)
        
        intersection = len(current_set & case_set)
        union = len(current_set | case_set)
        
        jaccard = intersection / union if union > 0 else 0
        
        # Bonus for debris ball match (strongest indicator)
        if "debris_ball" in current_set and "debris_ball" in case_set:
            jaccard = min(jaccard + 0.2, 1.0)
        
        return jaccard
    
    def _calculate_environmental_similarity(self, current: dict,
                                            case_env: dict) -> float:
        """Calculate environmental condition similarity."""
        env_vars = ["cape", "shear_6km", "srh_1km", "lifted_index"]
        similarities = []
        
        for var in env_vars:
            if var in current and var in case_env:
                curr_val = current[var]
                case_val = case_env[var]
                
                # Relative difference
                if case_val > 0:
                    diff = abs(curr_val - case_val) / case_val
                    sim = max(1 - diff, 0)
                else:
                    sim = 1.0 if curr_val == 0 else 0.5
                
                similarities.append(sim)
        
        return np.mean(similarities) if similarities else 0.5
    
    def _calculate_temporal_similarity(self, current_ts: float,
                                       case_ts: float) -> float:
        """Calculate temporal similarity (seasonal, diurnal)."""
        # Convert to datetime
        try:
            current_dt = datetime.fromtimestamp(current_ts)
            case_dt = datetime.fromtimestamp(case_ts)
            
            # Seasonal similarity (same month)
            month_diff = abs(current_dt.month - case_dt.month)
            month_sim = 1 - (month_diff / 6)  # 6 months = 0 similarity
            
            # Hourly similarity (same time of day)
            hour_diff = abs(current_dt.hour - case_dt.hour)
            hour_sim = 1 - (hour_diff / 12)  # 12 hours = 0 similarity
            
            return 0.6 * month_sim + 0.4 * hour_sim
        except:
            return 0.5
    
    def _calculate_tornado_probability(self, matched_cases: List[HistoricalCase],
                                       similarities: List[float]) -> float:
        """Calculate tornado probability from matched cases."""
        if not matched_cases:
            return 0.5
        
        # Weighted average of outcomes
        tornado_weights = []
        total_weight = 0
        
        for case, similarity in zip(matched_cases, similarities):
            weight = similarity ** 2  # Emphasize high similarities
            
            if case.outcome == "tornado":
                tornado_weights.append(weight)
                total_weight += weight
            elif case.outcome == "no_tornado":
                total_weight += weight
        
        if total_weight == 0:
            return 0.5
        
        return sum(tornado_weights) / total_weight if tornado_weights else 0.5
    
    def _generate_recommendations(self, matched_cases: List[HistoricalCase],
                                  tornado_prob: float) -> List[str]:
        """Generate recommendations based on historical comparison."""
        recommendations = []
        
        if not matched_cases:
            return ["No historical cases for comparison"]
        
        # Count outcomes
        tornado_cases = [c for c in matched_cases if c.outcome == "tornado"]
        no_tornado_cases = [c for c in matched_cases if c.outcome == "no_tornado"]
        
        # High probability recommendations
        if tornado_prob > 0.7:
            recommendations.append("High similarity to historical tornado cases")
            recommendations.append("Follow established tornado warning protocols")
            
            # Find common patterns
            if tornado_cases:
                common_patterns = self._find_common_patterns(tornado_cases)
                if common_patterns:
                    recommendations.append(f"Common patterns: {', '.join(common_patterns[:3])}")
        
        elif tornado_prob > 0.5:
            recommendations.append("Moderate similarity to historical tornado cases")
            recommendations.append("Enhanced monitoring recommended")
        
        else:
            recommendations.append("Low similarity to historical tornado cases")
            recommendations.append("Continue monitoring for evolution")
        
        # Specific case-based recommendations
        if tornado_cases:
            highest_match = tornado_cases[0]
            if highest_match.severity:
                recommendations.append(
                    f"Similar to {highest_match.severity} event - consider severity potential"
                )
        
        return recommendations
    
    def _find_common_patterns(self, cases: List[HistoricalCase]) -> List[str]:
        """Find common patterns in tornado cases."""
        patterns = []
        
        # Check for common signature types
        debris_count = sum(1 for c in cases if "debris_ball" in str(c.signatures))
        tvs_count = sum(1 for c in cases if "tvs" in str(c.signatures))
        
        if debris_count >= len(cases) * 0.7:
            patterns.append("debris ball present")
        if tvs_count >= len(cases) * 0.7:
            patterns.append("strong TVS")
        
        # Check environmental patterns
        high_cape_count = sum(1 for c in cases 
                            if c.environmental_conditions.get("cape", 0) > 2500)
        if high_cape_count >= len(cases) * 0.7:
            patterns.append("high CAPE")
        
        return patterns
    
    def clear_database(self):
        """Clear the case database."""
        self._case_database.clear()
