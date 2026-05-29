"""
Real-time Monitoring and Logging for Live Tornado Predictions

This module provides monitoring capabilities for live tornado prediction systems,
including prediction tracking, alerting, and performance metrics.
"""

import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from collections import deque
import logging


class LivePredictionMonitor:
    """
    Monitor for live tornado prediction systems.
    
    Tracks predictions over time, detects anomalies, and provides
    real-time alerts and performance metrics.
    
    Attributes:
        prediction_buffer: Rolling buffer of recent predictions
        alert_threshold: Probability threshold for alerts
        min_history_length: Minimum history before monitoring activates
    """
    
    def __init__(
        self,
        log_dir: str = "experiments/live_monitoring",
        buffer_size: int = 50,
        alert_threshold: float = 0.70,
        min_history_length: int = 5
    ):
        """
        Initialize LivePredictionMonitor.
        
        Args:
            log_dir: Directory for monitoring logs and outputs
            buffer_size: Maximum number of predictions to keep in buffer
            alert_threshold: Probability threshold for triggering alerts
            min_history_length: Minimum predictions before monitoring activates
        """
        self.log_dir = log_dir
        self.buffer_size = buffer_size
        self.alert_threshold = alert_threshold
        self.min_history_length = min_history_length
        
        # Prediction buffer
        self.prediction_buffer: deque = deque(maxlen=buffer_size)
        
        # Statistics
        self.total_predictions = 0
        self.tornado_alerts = 0
        self.high_confidence_alerts = 0
        
        # Create log directory
        os.makedirs(log_dir, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        log_file = os.path.join(self.log_dir, "live_predictions.log")
        
        self.logger = logging.getLogger("LivePredictionMonitor")
        self.logger.setLevel(logging.INFO)
        
        # File handler
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.INFO)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        # Add handlers
        self.logger.addHandler(fh)
    
    def record_prediction(self, prediction_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Record a new prediction and update monitoring state.
        
        Args:
            prediction_result: Dictionary from MLRiskAssessor.predict()
        
        Returns:
            Monitoring summary including alerts and statistics
        """
        # Store prediction
        self.prediction_buffer.append({
            'timestamp': datetime.now().isoformat(),
            'probability': prediction_result.get('probability', 0),
            'prediction': prediction_result.get('prediction', 'unknown'),
            'confidence': prediction_result.get('confidence', 0),
            'history_length': prediction_result.get('history_length', 0)
        })
        
        # Update statistics
        self.total_predictions += 1
        
        if prediction_result.get('prediction') == 'tornado':
            self.tornado_alerts += 1
        
        if prediction_result.get('confidence', 0) >= 0.80:
            self.high_confidence_alerts += 1
        
        # Generate monitoring summary
        summary = self._generate_summary()
        
        # Log prediction
        self._log_prediction(prediction_result, summary)
        
        # Check for alerts
        alerts = self._check_alerts(prediction_result, summary)
        
        return {
            **prediction_result,
            'monitoring': summary,
            'alerts': alerts
        }
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generate current monitoring summary."""
        if not self.prediction_buffer:
            return {
                'total_predictions': 0,
                'tornado_alerts': 0,
                'high_confidence_alerts': 0,
                'mean_probability': 0,
                'max_probability': 0,
                'trend': 'insufficient_data'
            }
        
        # Calculate statistics
        probs = [p['probability'] for p in self.prediction_buffer]
        
        mean_prob = sum(probs) / len(probs)
        max_prob = max(probs)
        
        # Calculate trend (last 5 vs previous 5)
        if len(self.prediction_buffer) >= 10:
            recent = list(self.prediction_buffer)[-5:]
            older = list(self.prediction_buffer)[-10:-5]
            
            recent_mean = sum(p['probability'] for p in recent) / len(recent)
            older_mean = sum(p['probability'] for p in older) / len(older)
            
            trend_diff = recent_mean - older_mean
            if trend_diff > 0.1:
                trend = 'increasing'
            elif trend_diff < -0.1:
                trend = 'decreasing'
            else:
                trend = 'stable'
        else:
            trend = 'insufficient_data'
        
        return {
            'total_predictions': self.total_predictions,
            'tornado_alerts': self.tornado_alerts,
            'high_confidence_alerts': self.high_confidence_alerts,
            'mean_probability': round(mean_prob, 4),
            'max_probability': round(max_prob, 4),
            'trend': trend,
            'buffer_size': len(self.prediction_buffer)
        }
    
    def _log_prediction(
        self,
        prediction_result: Dict[str, Any],
        summary: Dict[str, Any]
    ) -> None:
        """Log prediction to file."""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'probability': prediction_result.get('probability'),
            'prediction': prediction_result.get('prediction'),
            'confidence': prediction_result.get('confidence'),
            'trend': summary['trend']
        }
        
        self.logger.info(json.dumps(log_entry))
    
    def _check_alerts(
        self,
        prediction_result: Dict[str, Any],
        summary: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Check for alert conditions.
        
        Args:
            prediction_result: Current prediction
            summary: Current monitoring summary
        
        Returns:
            List of active alerts
        """
        alerts = []
        
        # High probability alert
        if prediction_result.get('probability', 0) >= self.alert_threshold:
            alerts.append({
                'type': 'HIGH_PROBABILITY',
                'severity': 'WARNING',
                'message': f"Tornado probability {prediction_result['probability']:.2%} exceeds threshold {self.alert_threshold:.0%}",
                'timestamp': datetime.now().isoformat()
            })
        
        # High confidence alert
        if prediction_result.get('confidence', 0) >= 0.85:
            alerts.append({
                'type': 'HIGH_CONFIDENCE',
                'severity': 'CRITICAL',
                'message': f"High confidence prediction ({prediction_result['confidence']:.2%})",
                'timestamp': datetime.now().isoformat()
            })
        
        # Increasing trend alert
        if summary.get('trend') == 'increasing':
            alerts.append({
                'type': 'INCREASING_RISK',
                'severity': 'WARNING',
                'message': 'Risk trend is increasing',
                'timestamp': datetime.now().isoformat()
            })
        
        return alerts
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive monitoring statistics.
        
        Returns:
            Dictionary containing all monitoring statistics
        """
        summary = self._generate_summary()
        
        # Additional statistics
        if self.prediction_buffer:
            probs = [p['probability'] for p in self.prediction_buffer]
            confidences = [p['confidence'] for p in self.prediction_buffer]
            
            stats = {
                'probability_stats': {
                    'mean': round(sum(probs) / len(probs), 4),
                    'std': self._std(probs),
                    'min': round(min(probs), 4),
                    'max': round(max(probs), 4)
                },
                'confidence_stats': {
                    'mean': round(sum(confidences) / len(confidences), 4),
                    'std': self._std(confidences),
                    'min': round(min(confidences), 4),
                    'max': round(max(confidences), 4)
                }
            }
        else:
            stats = {
                'probability_stats': {},
                'confidence_stats': {}
            }
        
        return {
            **summary,
            **stats,
            'alert_threshold': self.alert_threshold,
            'buffer_size': self.buffer_size
        }
    
    def _std(self, values: List[float]) -> float:
        """Calculate standard deviation."""
        if len(values) < 2:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return round(variance ** 0.5, 4)
    
    def export_report(self, output_file: Optional[str] = None) -> str:
        """
        Export monitoring report to JSON file.
        
        Args:
            output_file: Optional specific output file path
        
        Returns:
            Path to exported report
        """
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(
                self.log_dir,
                f"monitoring_report_{timestamp}.json"
            )
        
        report = {
            'exported_at': datetime.now().isoformat(),
            'statistics': self.get_statistics(),
            'recent_predictions': list(self.prediction_buffer)[-20:],
            'total_predictions': self.total_predictions,
            'tornado_alerts': self.tornado_alerts,
            'high_confidence_alerts': self.high_confidence_alerts
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        return output_file
    
    def reset(self) -> None:
        """Reset monitor state."""
        self.prediction_buffer.clear()
        self.total_predictions = 0
        self.tornado_alerts = 0
        self.high_confidence_alerts = 0
        
        self.logger.info("Monitor state reset")


class LivePredictionDashboard:
    """
    Simple text-based dashboard for live tornado predictions.
    
    Provides real-time display of prediction statistics and alerts.
    """
    
    def __init__(self, monitor: LivePredictionMonitor):
        """
        Initialize dashboard.
        
        Args:
            monitor: LivePredictionMonitor instance
        """
        self.monitor = monitor
    
    def display_status(self) -> str:
        """
        Display current monitoring status.
        
        Returns:
            Formatted status string
        """
        stats = self.monitor.get_statistics()
        
        lines = [
            "=" * 60,
            "LIVE PREDICTION MONITORING STATUS",
            "=" * 60,
            f"Total Predictions: {stats['total_predictions']}",
            f"Tornado Alerts: {stats['tornado_alerts']}",
            f"High Confidence Alerts: {stats['high_confidence_alerts']}",
            "",
            "Probability Statistics:",
            f"  Mean: {stats['probability_stats'].get('mean', 'N/A')}",
            f"  Std:  {stats['probability_stats'].get('std', 'N/A')}",
            f"  Min:  {stats['probability_stats'].get('min', 'N/A')}",
            f"  Max:  {stats['probability_stats'].get('max', 'N/A')}",
            "",
            f"Current Trend: {stats['trend']}",
            f"Buffer Size: {stats['buffer_size']}/{stats['buffer_size']}",
            "=" * 60
        ]
        
        return "\n".join(lines)


# Convenience function for quick monitoring
def create_monitor(
    log_dir: str = "experiments/live_monitoring",
    alert_threshold: float = 0.70
) -> LivePredictionMonitor:
    """
    Create and configure a live prediction monitor.
    
    Args:
        log_dir: Directory for monitoring logs
        alert_threshold: Probability threshold for alerts
    
    Returns:
        Configured LivePredictionMonitor instance
    """
    return LivePredictionMonitor(
        log_dir=log_dir,
        alert_threshold=alert_threshold
    )
