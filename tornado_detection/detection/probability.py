"""Tornado probability computation and detection orchestration.

This module defines the interface for combining signature detections
into a tornado probability estimate, along with the main orchestrator
that runs all detectors and produces DetectionResult outputs.
"""

from __future__ import annotations

import abc
from datetime import datetime
from typing import Any

import numpy as np

from tornado_detection.models.radar import (
    AlertState,
    DetectedSignature,
    DetectionResult,
    RadarVolume,
)


class TornadoProbabilityModel(abc.ABC):
    """Abstract interface for tornado probability models.

    Implementations can range from simple weighted scoring to
    random forests to neural networks. All must produce a
    probability score with feature importance.
    """

    @abc.abstractmethod
    def predict(
        self,
        signatures: list[DetectedSignature],
        features: dict[str, float],
        history: list[DetectionResult] | None = None,
    ) -> tuple[float, float, list[dict[str, Any]]]:
        """Predict tornado probability from signatures and features.

        Args:
            signatures: List of detected radar signatures.
            features: Extracted radar features (rotation metrics,
                      reflectivity stats, dual-pol indicators).
            history: Previous detection results for temporal context.

        Returns:
            Tuple of (probability, confidence, feature_importance).
            - probability: Tornado probability (0-1).
            - confidence: Model confidence in the prediction (0-1).
            - feature_importance: List of {'name': str, 'contribution': float}.
        """
        ...

    @abc.abstractmethod
    def compute_lead_time(self, probability: float, features: dict[str, float]) -> float | None:
        """Estimate lead time to potential tornado touchdown.

        Args:
            probability: Current tornado probability.
            features: Current radar features.

        Returns:
            Estimated minutes until touchdown, or None if not estimable.
        """
        ...

    @abc.abstractmethod
    def generate_explanation(
        self,
        signatures: list[DetectedSignature],
        probability: float,
        feature_importance: list[dict[str, Any]],
    ) -> str:
        """Generate a human-readable explanation of the detection.

        Args:
            signatures: Detected signatures.
            probability: Tornado probability.
            feature_importance: Ranked feature contributions.

        Returns:
            Human-readable explanation string.
        """
        ...


class WeightedScoringModel(TornadoProbabilityModel):
    """Simple weighted scoring probability model.

    Each signature type has a base weight. The probability is computed
    as a weighted sum, optionally adjusted by temporal trends.

    This is the simplest model — useful as a baseline before training
    random forests or neural networks.
    """

    # Base weights for each signature type (tunable)
    SIGNATURE_WEIGHTS = {
        "velocity_couplet": 0.25,
        "rotation_shear": 0.20,
        "mesocyclone": 0.20,
        "hook_echo": 0.15,
        "bwer": 0.10,
        "debris_signature": 0.30,  # High weight but low lead time
    }

    # Minimum probability thresholds for alert states
    ALERT_THRESHOLDS = {
        AlertState.MONITORING: 0.0,
        AlertState.WATCH: 0.3,
        AlertState.WARNING: 0.6,
        AlertState.CONFIRMED: 0.85,
    }

    def predict(
        self,
        signatures: list[DetectedSignature],
        features: dict[str, float],
        history: list[DetectionResult] | None = None,
    ) -> tuple[float, float, list[dict[str, Any]]]:
        """Compute probability from weighted signature scores."""
        if not signatures:
            return 0.0, 1.0, []

        # Weighted sum of signature confidences
        total_weight = 0.0
        weighted_score = 0.0
        importance: list[dict[str, Any]] = []

        for sig in signatures:
            weight = self.SIGNATURE_WEIGHTS.get(sig.signature_type, 0.1)
            score = sig.confidence * weight
            weighted_score += score
            total_weight += weight
            importance.append({
                "name": sig.signature_type,
                "contribution": score,
                "confidence": sig.confidence,
            })

        # Normalize
        probability = min(weighted_score / max(total_weight, 0.001), 1.0)

        # Temporal trend adjustment
        if history and len(history) >= 2:
            trend = self._compute_temporal_trend(history)
            probability = probability * (1.0 + trend * 0.2)  # ±20% adjustment
            probability = min(max(probability, 0.0), 1.0)

        # Confidence decreases with fewer signatures
        confidence = min(len(signatures) / 3.0, 1.0)

        # Sort importance by contribution
        importance.sort(key=lambda x: x["contribution"], reverse=True)

        return probability, confidence, importance

    def _compute_temporal_trend(self, history: list[DetectionResult]) -> float:
        """Compute the trend in probability over time.

        Returns a value between -1 (decreasing) and +1 (increasing).
        """
        probs = [h.tornado_probability for h in history[-5:]]  # Last 5 observations
        if len(probs) < 2:
            return 0.0

        # Simple linear trend
        n = len(probs)
        x = np.arange(n, dtype=float)
        y = np.array(probs)
        x_mean = x.mean()
        y_mean = y.mean()
        numerator = ((x - x_mean) * (y - y_mean)).sum()
        denominator = ((x - x_mean) ** 2).sum() ** 0.5 * ((y - y_mean) ** 2).sum() ** 0.5

        if denominator < 1e-10:
            return 0.0
        return float(np.clip(numerator / denominator, -1.0, 1.0))

    def compute_lead_time(self, probability: float, features: dict[str, float]) -> float | None:
        """Estimate lead time based on probability and rotation metrics.

        Higher probability and tighter rotation → shorter lead time.
        """
        if probability < 0.2:
            return None

        # Base lead time inversely proportional to probability
        base_lead_time = max(5.0, 60.0 * (1.0 - probability))

        # Adjust for rotation metrics if available
        rotation_rate = features.get("rotation_rate", 0.0)
        if rotation_rate > 0:
            # Faster rotation → shorter lead time
            base_lead_time *= max(0.3, 1.0 - rotation_rate * 10)

        return round(base_lead_time, 1)

    def generate_explanation(
        self,
        signatures: list[DetectedSignature],
        probability: float,
        feature_importance: list[dict[str, Any]],
    ) -> str:
        """Generate human-readable explanation."""
        if not signatures:
            return "No tornadic signatures detected."

        sig_types = [s.signature_type.replace("_", " ").title() for s in signatures]
        parts = [f"Detected: {', '.join(sig_types)}."]

        if feature_importance:
            top = feature_importance[0]
            parts.append(
                f"Primary indicator: {top['name'].replace('_', ' ')} "
                f"(contribution: {top['contribution']:.2f})."
            )

        if probability >= 0.6:
            parts.append("Storm shows increasing tornadic potential based on radar evolution.")
        elif probability >= 0.3:
            parts.append("Storm shows some tornadic characteristics under observation.")
        else:
            parts.append("Weak or inconclusive tornadic indicators.")

        return " ".join(parts)

    def determine_alert_state(self, probability: float) -> AlertState:
        """Determine alert state from probability."""
        state = AlertState.MONITORING
        for alert_state, threshold in self.ALERT_THRESHOLDS.items():
            if probability >= threshold:
                state = alert_state
        return state


class TornadoDetector:
    """Main detection orchestrator.

    Coordinates signature detectors and probability models to produce
    DetectionResult outputs. This is the primary entry point for
    tornado detection.

    Usage:
        detector = TornadoDetector()
        result = detector.analyze(volume, storm_id="CELL_001")
        print(result.summary())
    """

    def __init__(
        self,
        probability_model: TornadoProbabilityModel | None = None,
    ):
        self._probability_model = probability_model or WeightedScoringModel()
        self._detectors: list[Any] | None = None  # Lazy import to avoid circular deps

    def _get_detectors(self):
        """Lazy-load signature detectors."""
        if self._detectors is None:
            from tornado_detection.detection.signatures import get_all_detectors
            self._detectors = get_all_detectors()
        return self._detectors

    def analyze(
        self,
        volume: RadarVolume,
        storm_id: str = "unknown",
        history: list[DetectionResult] | None = None,
        feature_extractor: Any | None = None,
    ) -> DetectionResult:
        """Analyze a radar volume for tornadic signatures.

        Args:
            volume: Complete radar volume scan.
            storm_id: Identifier for the storm being analyzed.
            history: Previous detection results for temporal context.
            feature_extractor: Optional feature extractor for ML models.

        Returns:
            DetectionResult with probability, signatures, and explanation.
        """
        # Step 1: Run all signature detectors
        all_signatures: list[DetectedSignature] = []
        for detector in self._get_detectors():
            signatures = detector.detect(volume)
            all_signatures.extend(signatures)

        # Step 2: Extract features for ML model
        features = self._extract_basic_features(volume, all_signatures)
        if feature_extractor:
            features.update(feature_extractor.extract(volume))

        # Step 3: Compute tornado probability
        probability, confidence, importance = self._probability_model.predict(
            all_signatures, features, history
        )

        # Step 4: Compute lead time
        lead_time = self._probability_model.compute_lead_time(probability, features)

        # Step 5: Determine alert state
        alert_state = self._determine_alert_state(probability, all_signatures)

        # Step 6: Generate explanation
        explanation = self._probability_model.generate_explanation(
            all_signatures, probability, importance
        )

        # Step 7: Check for false positive conditions
        fp_flags = self._check_false_positives(volume, all_signatures)

        # Step 8: Build result
        result = DetectionResult(
            storm_id=storm_id,
            timestamp=volume.timestamp,
            tornado_probability=probability,
            confidence=confidence,
            alert_state=alert_state,
            lead_time_minutes=lead_time,
            signatures=all_signatures,
            feature_importance=importance,
            radar_evidence=explanation,
            false_positive_flags=fp_flags,
            agent_votes={},  # Populated by agent system
        )

        return result

    def analyze_sequence(
        self,
        volumes: list[RadarVolume],
        storm_id: str = "unknown",
    ) -> list[DetectionResult]:
        """Analyze a sequence of radar volumes with temporal context.

        Args:
            volumes: Ordered list of radar volumes.
            storm_id: Identifier for the storm.

        Returns:
            List of DetectionResults, one per volume.
        """
        results: list[DetectionResult] = []
        for volume in volumes:
            result = self.analyze(volume, storm_id, history=results)
            results.append(result)
        return results

    def _extract_basic_features(
        self,
        volume: RadarVolume,
        signatures: list[DetectedSignature],
    ) -> dict[str, float]:
        """Extract basic features from the volume and signatures."""
        features: dict[str, float] = {
            "num_signatures": float(len(signatures)),
            "has_velocity_couplet": float(any(
                s.signature_type == "velocity_couplet" for s in signatures
            )),
            "has_debris": float(any(
                s.signature_type == "debris_signature" for s in signatures
            )),
            "has_hook_echo": float(any(
                s.signature_type == "hook_echo" for s in signatures
            )),
            "has_bwer": float(any(
                s.signature_type == "bwer" for s in signatures
            )),
            "max_signature_confidence": max(
                (s.confidence for s in signatures), default=0.0
            ),
            "mean_signature_confidence": (
                sum(s.confidence for s in signatures) / len(signatures)
                if signatures else 0.0
            ),
        }

        # Aggregate metrics from signatures
        for sig in signatures:
            for key, value in sig.metrics.items():
                if isinstance(value, (int, float)):
                    features[f"sig_{sig.signature_type}_{key}"] = float(value)

        return features

    def _determine_alert_state(
        self,
        probability: float,
        signatures: list[DetectedSignature],
    ) -> AlertState:
        """Determine alert state from probability and signature types."""
        model = self._probability_model
        if isinstance(model, WeightedScoringModel):
            return model.determine_alert_state(probability)

        # Generic fallback
        if probability >= 0.85:
            return AlertState.CONFIRMED
        elif probability >= 0.6:
            return AlertState.WARNING
        elif probability >= 0.3:
            return AlertState.WATCH
        return AlertState.MONITORING

    def _check_false_positives(
        self,
        volume: RadarVolume,
        signatures: list[DetectedSignature],
    ) -> list[str]:
        """Check for common false positive conditions.

        Returns a list of flags indicating potential issues.
        """
        flags: list[str] = []

        # Check for signatures only at high elevation (may be aloft rotation)
        high_elev_sigs = [s for s in signatures if s.elevation_angle > 3.0]
        if high_elev_sigs and len(high_elev_sigs) == len(signatures):
            flags.append("all_signatures_high_elevation")

        # Check for signatures only at far range (beam broadening)
        # This would require range info from signatures — placeholder
        # flags.append("far_range_beam_broadening")

        # Check for single-elevation detection (no vertical confirmation)
        elevations = set(s.elevation_angle for s in signatures)
        if len(elevations) <= 1 and signatures:
            flags.append("single_elevation_detection")

        return flags
