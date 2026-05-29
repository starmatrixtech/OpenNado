"""
Risk visualization tools for storm evolution analysis.

Creates visualizations of risk trends, temporal patterns, and risk heatmaps
for tornado risk assessment.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
from ..segmentation.models import StormTrack
from ..risk_detection import RiskAssessor


class RiskVisualizer:
    """
    Visualizes storm risk assessments and temporal trends.
    
    Creates:
    - Risk timeline plots (risk over time)
    - Feature evolution plots (reflectivity, velocity trends)
    - Risk heatmaps (spatial risk distribution)
    - Multi-track comparison plots
    """
    
    def __init__(self):
        """Initialize risk visualizer."""
        self.risk_assessor = RiskAssessor()
    
    def plot_risk_timeline(self, track: StormTrack, 
                          assessment: Dict,
                          output_path: Optional[str] = None,
                          show: bool = False) -> plt.Figure:
        """
        Plot risk timeline for a storm track.
        
        Args:
            track: StormTrack with evolution history
            assessment: Risk assessment dictionary
            output_path: Optional path to save figure
            show: Whether to display figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Extract temporal features
        features = assessment.get('temporal_features', {})
        risk_indicators = assessment.get('risk_indicators', {})
        
        # Get time series from track
        history = track.segment_history
        timestamps = [s.timestamp if hasattr(s, 'timestamp') else 0 for s in history]
        if len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
            time_minutes = np.array([(t - timestamps[0]) / 60.0 for t in timestamps])
        else:
            time_minutes = np.arange(len(history))
        
        # Extract feature time series
        reflectivity = [s.max_reflectivity if hasattr(s, 'max_reflectivity') else 0 for s in history]
        velocity = [s.max_velocity if hasattr(s, 'max_velocity') else 0 for s in history]
        area = [s.area if hasattr(s, 'area') else 0 for s in history]
        
        # Panel 1: Risk score over time
        ax1 = axes[0, 0]
        ax1.axhline(y=0.7, color='red', linestyle='--', alpha=0.5, label='HIGH threshold')
        ax1.axhline(y=0.4, color='orange', linestyle='--', alpha=0.5, label='MEDIUM threshold')
        ax1.axhline(y=0.2, color='yellow', linestyle='--', alpha=0.5, label='LOW threshold')
        
        # Create risk timeline (assume constant risk for now, could be improved)
        risk_values = [assessment['total_risk']] * len(time_minutes)
        ax1.plot(time_minutes, risk_values, 'b-', linewidth=2, label='Risk Score')
        ax1.fill_between(time_minutes, 0, risk_values, alpha=0.3, color='blue')
        
        ax1.set_xlabel('Time (minutes)')
        ax1.set_ylabel('Risk Score')
        ax1.set_title(f"Risk Timeline - {assessment['risk_level']} Risk")
        ax1.legend(loc='lower right')
        ax1.set_ylim(0, 1.1)
        
        # Panel 2: Reflectivity evolution
        ax2 = axes[0, 1]
        ax2.plot(time_minutes, reflectivity, 'r-', linewidth=2, label='Reflectivity')
        ax2.set_xlabel('Time (minutes)')
        ax2.set_ylabel('Reflectivity (dBZ)')
        ax2.set_title('Reflectivity Evolution')
        ax2.legend(loc='upper right')
        
        # Panel 3: Velocity evolution
        ax3 = axes[1, 0]
        ax3.plot(time_minutes, velocity, 'b-', linewidth=2, label='Velocity')
        ax3.set_xlabel('Time (minutes)')
        ax3.set_ylabel('Velocity (m/s)')
        ax3.set_title('Velocity Evolution')
        ax3.legend(loc='upper right')
        
        # Panel 4: Risk indicators
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        title = f"Risk Indicators\nTotal Risk: {assessment['total_risk']:.2f}\nLevel: {assessment['risk_level']}"
        ax4.text(0.1, 0.9, title, transform=ax4.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace')
        
        if risk_indicators:
            indicator_text = "\n".join([f"{k}: {'✓' if v else '✗'}" 
                                       for k, v in risk_indicators.items()])
            ax4.text(0.1, 0.4, indicator_text, transform=ax4.transAxes, fontsize=10,
                    verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def plot_feature_trends(self, track: StormTrack,
                           output_path: Optional[str] = None,
                           show: bool = False) -> plt.Figure:
        """
        Plot temporal feature trends for a storm track.
        
        Args:
            track: StormTrack with evolution history
            output_path: Optional path to save figure
            show: Whether to display figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Get time series
        history = track.segment_history
        timestamps = [s.timestamp if hasattr(s, 'timestamp') else 0 for s in history]
        if len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
            time_minutes = np.array([(t - timestamps[0]) / 60.0 for t in timestamps])
        else:
            time_minutes = np.arange(len(history))
        
        # Extract features from segments
        reflectivity = [s.max_reflectivity if hasattr(s, 'max_reflectivity') else 0 for s in history]
        velocity = [s.max_velocity if hasattr(s, 'max_velocity') else 0 for s in history]
        area = [s.area if hasattr(s, 'area') else 0 for s in history]
        
        # Panel 1: Reflectivity trend
        ax1 = axes[0, 0]
        ax1.plot(time_minutes, reflectivity, 'r-o', linewidth=2, markersize=6)
        ax1.set_xlabel('Time (minutes)')
        ax1.set_ylabel('Reflectivity (dBZ)')
        ax1.set_title('Reflectivity Trend')
        
        # Add trend line
        if len(time_minutes) >= 2:
            coeffs = np.polyfit(time_minutes, reflectivity, 1)
            trend_line = np.poly1d(coeffs)
            ax1.plot(time_minutes, trend_line(time_minutes), 'r--', alpha=0.5, label=f'Trend: {coeffs[0]:.2f} dBZ/min')
            ax1.legend(loc='upper right')
        
        # Panel 2: Velocity trend
        ax2 = axes[0, 1]
        ax2.plot(time_minutes, velocity, 'b-o', linewidth=2, markersize=6)
        ax2.set_xlabel('Time (minutes)')
        ax2.set_ylabel('Velocity (m/s)')
        ax2.set_title('Velocity Trend')
        
        # Add trend line
        if len(time_minutes) >= 2:
            coeffs = np.polyfit(time_minutes, velocity, 1)
            trend_line = np.poly1d(coeffs)
            ax2.plot(time_minutes, trend_line(time_minutes), 'b--', alpha=0.5, label=f'Trend: {coeffs[0]:.2f} m/s/min')
            ax2.legend(loc='upper right')
        
        # Panel 3: Area trend
        ax3 = axes[1, 0]
        ax3.plot(time_minutes, area, 'g-o', linewidth=2, markersize=6)
        ax3.set_xlabel('Time (minutes)')
        ax3.set_ylabel('Area (pixels)')
        ax3.set_title('Storm Area Trend')
        
        # Panel 4: Combined view
        ax4 = axes[1, 1]
        ax4.plot(time_minutes, reflectivity, 'r-', linewidth=2, label='Reflectivity')
        ax4.plot(time_minutes, velocity, 'b-', linewidth=2, label='Velocity')
        ax4.set_xlabel('Time (minutes)')
        ax4.set_ylabel('Value')
        ax4.set_title('Combined Feature Trends')
        ax4.legend(loc='upper right')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def plot_multi_track_comparison(self, tracks: List[StormTrack],
                                   assessments: List[Dict],
                                   output_path: Optional[str] = None,
                                   show: bool = False) -> plt.Figure:
        """
        Compare risk levels across multiple storm tracks.
        
        Args:
            tracks: List of StormTrack objects
            assessments: List of risk assessments
            output_path: Optional path to save figure
            show: Whether to display figure
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Extract data
        track_ids = [f"Track {i+1}" for i in range(len(tracks))]
        risk_scores = [a['total_risk'] for a in assessments]
        risk_levels = [a['risk_level'] for a in assessments]
        
        # Color by risk level
        colors = []
        for level in risk_levels:
            if level == 'HIGH':
                colors.append('red')
            elif level == 'MEDIUM':
                colors.append('orange')
            elif level == 'LOW':
                colors.append('yellow')
            else:
                colors.append('gray')
        
        # Panel 1: Risk scores bar chart
        ax1.bar(track_ids, risk_scores, color=colors, alpha=0.7)
        ax1.set_xlabel('Storm Track')
        ax1.set_ylabel('Risk Score')
        ax1.set_title('Risk Scores Across Tracks')
        ax1.set_ylim(0, 1.1)
        
        # Add risk level labels
        for i, (track_id, level) in enumerate(zip(track_ids, risk_levels)):
            ax1.text(i, risk_scores[i] + 0.05, level, ha='center', fontsize=10)
        
        # Panel 2: Risk timeline
        ax2 = fig.add_axes([0.1, 0.3, 0.8, 0.6])  # Adjust position
        
        all_times = []
        all_risks = []
        for track, assessment in zip(tracks, assessments):
            history = track.segment_history
            timestamps = [s.timestamp if hasattr(s, 'timestamp') else 0 for s in history]
            if len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
                time_minutes = np.array([(t - timestamps[0]) / 60.0 for t in timestamps])
            else:
                time_minutes = np.arange(len(history))
            
            all_times.append(time_minutes)
            all_risks.append([assessment['total_risk']] * len(time_minutes))
        
        for i, (times, risks) in enumerate(zip(all_times, all_risks)):
            ax2.plot(times, risks, color=colors[i], linewidth=2, label=track_ids[i])
        
        ax2.axhline(y=0.7, color='red', linestyle='--', alpha=0.5, label='HIGH')
        ax2.axhline(y=0.4, color='orange', linestyle='--', alpha=0.5, label='MEDIUM')
        ax2.axhline(y=0.2, color='yellow', linestyle='--', alpha=0.5, label='LOW')
        
        ax2.set_xlabel('Time (minutes)')
        ax2.set_ylabel('Risk Score')
        ax2.set_title('Risk Timeline Comparison')
        ax2.set_ylim(0, 1.1)
        ax2.legend(loc='lower right')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def plot_risk_heatmap(self, reflectivity: np.ndarray,
                         velocity: np.ndarray,
                         risk_map: Optional[np.ndarray] = None,
                         output_path: Optional[str] = None,
                         show: bool = False) -> plt.Figure:
        """
        Create a risk heatmap visualization.
        
        Args:
            reflectivity: 2D reflectivity array
            velocity: 2D velocity array
            risk_map: Optional pre-computed risk map
            output_path: Optional path to save figure
            show: Whether to display figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Panel 1: Reflectivity
        ax1 = axes[0]
        im1 = ax1.pcolormesh(reflectivity, cmap='Spectral_r', vmin=0, vmax=70)
        ax1.set_title('Reflectivity')
        plt.colorbar(im1, ax=ax1, label='dBZ')
        
        # Panel 2: Velocity
        ax2 = axes[1]
        im2 = ax2.pcolormesh(velocity, cmap='RdBu_r', vmin=-50, vmax=50)
        ax2.set_title('Velocity')
        plt.colorbar(im2, ax=ax2, label='m/s')
        
        # Panel 3: Risk heatmap (if provided)
        ax3 = axes[2]
        if risk_map is not None:
            im3 = ax3.pcolormesh(risk_map, cmap='Reds', vmin=0, vmax=1)
            ax3.set_title('Risk Map')
            plt.colorbar(im3, ax=ax3, label='Risk')
        else:
            ax3.text(0.5, 0.5, 'No Risk Map\nProvided', ha='center', va='center',
                    transform=ax3.transAxes, fontsize=14)
            ax3.set_title('Risk Map')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig


def visualize_risk_assessment(track: StormTrack,
                             assessment: Dict,
                             output_dir: Optional[str] = None) -> Dict[str, str]:
    """
    Generate all visualizations for a risk assessment.
    
    Args:
        track: StormTrack object
        assessment: Risk assessment dictionary
        output_dir: Directory to save figures
        
    Returns:
        Dictionary with paths to generated figures
    """
    visualizer = RiskVisualizer()
    outputs = {}
    
    # Risk timeline
    if output_dir:
        timeline_path = f"{output_dir}/risk_timeline_{track.track_id}.png"
    else:
        timeline_path = None
    visualizer.plot_risk_timeline(track, assessment, output_path=timeline_path, show=False)
    if timeline_path:
        outputs['timeline'] = timeline_path
    
    # Feature trends
    if output_dir:
        trends_path = f"{output_dir}/feature_trends_{track.track_id}.png"
    else:
        trends_path = None
    visualizer.plot_feature_trends(track, output_path=trends_path, show=False)
    if trends_path:
        outputs['trends'] = trends_path
    
    return outputs
