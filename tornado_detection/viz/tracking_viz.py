"""
Storm tracking visualization and analysis tools.

Provides visualization for storm trajectories, motion vectors, and track statistics
across sequential radar scans.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arrow
from matplotlib.collections import PatchCollection
from typing import List, Dict, Optional, Tuple
import logging

from ..segmentation import StormTrack, StormSegment

logger = logging.getLogger(__name__)


class StormTrackVisualizer:
    """
    Visualizes storm tracking results with trajectories, motion vectors, and statistics.
    
    Features:
    - Trajectory plotting with direction arrows
    - Motion vector visualization
    - Track statistics display
    - Multi-track comparison
    """
    
    def __init__(
        self,
        figure_size: Tuple[int, int] = (15, 10),
        dpi: int = 150
    ):
        """
        Initialize visualizer.
        
        Args:
            figure_size: (width, height) in inches
            dpi: Resolution in dots per inch
        """
        self.figure_size = figure_size
        self.dpi = dpi
    
    def plot_trajectory(
        self,
        track: StormTrack,
        ax: Optional[plt.Axes] = None,
        show_points: bool = True,
        show_arrows: bool = True,
        color: str = 'blue',
        linewidth: float = 2.0
    ) -> plt.Axes:
        """
        Plot storm trajectory on axes.
        
        Args:
            track: StormTrack to visualize
            ax: Matplotlib axes (creates new figure if None)
            show_points: Show trajectory points
            show_arrows: Show direction arrows
            color: Line color
            linewidth: Line width
            
        Returns:
            Matplotlib Axes object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figure_size, dpi=self.dpi)
        
        # Get trajectory points
        if len(track.trajectory_points) < 2:
            logger.warning(f"Track {track.track_id} has insufficient trajectory points")
            return ax
        
        trajectories = np.array(track.trajectory_points)
        x_coords = trajectories[:, 0]
        y_coords = trajectories[:, 1]
        
        # Plot trajectory line
        ax.plot(x_coords, y_coords, color=color, linewidth=linewidth, 
                alpha=0.8, label=f'Track {track.track_id}')
        
        # Plot trajectory points
        if show_points:
            ax.scatter(x_coords, y_coords, c=color, s=50, alpha=0.6, zorder=5)
        
        # Plot direction arrows
        if show_arrows and len(trajectories) >= 2:
            for i in range(0, len(trajectories) - 1, max(1, len(trajectories) // 5)):
                start = trajectories[i]
                end = trajectories[min(i + 1, len(trajectories) - 1)]
                
                dx = end[0] - start[0]
                dy = end[1] - start[1]
                
                # Draw arrow
                arrow = Arrow(start[0], start[1], dx, dy, 
                             width=5, color=color, alpha=0.6)
                ax.add_patch(arrow)
        
        # Add track statistics as text
        stats_text = self._format_track_stats(track)
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_xlabel('X (pixels)')
        ax.set_ylabel('Y (pixels)')
        ax.set_title(f'Storm Track {track.track_id} Trajectory')
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()  # Match radar image coordinates
        
        return ax
    
    def plot_multiple_trajectories(
        self,
        tracks: List[StormTrack],
        figsize: Optional[Tuple[int, int]] = None,
        show_legend: bool = True
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Plot multiple storm trajectories on the same axes.
        
        Args:
            tracks: List of StormTrack objects
            figsize: Figure size (width, height)
            show_legend: Show legend
            
        Returns:
            Tuple of (Figure, Axes)
        """
        if figsize is None:
            figsize = self.figure_size
        
        fig, ax = plt.subplots(figsize=figsize, dpi=self.dpi)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(tracks)))
        
        for i, track in enumerate(tracks):
            if not track.is_active and track.total_scans < 2:
                continue  # Skip short completed tracks
            
            color = colors[i % len(colors)]
            self.plot_trajectory(track, ax=ax, color=color, show_arrows=True)
        
        if show_legend:
            ax.legend(loc='best')
        
        ax.set_xlabel('X (pixels)')
        ax.set_ylabel('Y (pixels)')
        ax.set_title('Storm Trajectories - Multiple Tracks')
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()
        
        return fig, ax
    
    def plot_motion_vectors(
        self,
        track: StormTrack,
        ax: Optional[plt.Axes] = None,
        scale_factor: float = 1.0,
        color: str = 'red'
    ) -> plt.Axes:
        """
        Plot motion vectors for a storm track.
        
        Args:
            track: StormTrack with velocity information
            ax: Matplotlib axes
            scale_factor: Scale for vector arrows
            color: Arrow color
            
        Returns:
            Matplotlib Axes
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figure_size, dpi=self.dpi)
        
        if len(track.trajectory_points) < 2:
            logger.warning(f"Track {track.track_id} has insufficient points for motion vectors")
            return ax
        
        trajectories = np.array(track.trajectory_points)
        
        # Plot trajectory as background
        ax.plot(trajectories[:, 0], trajectories[:, 1], 'b-', alpha=0.3, linewidth=1)
        
        # Plot motion vectors
        for i in range(1, len(trajectories)):
            prev_point = trajectories[i-1]
            curr_point = trajectories[i]
            
            dx = curr_point[0] - prev_point[0]
            dy = curr_point[1] - prev_point[1]
            
            # Scale vector
            arrow = Arrow(prev_point[0], prev_point[1], 
                         dx * scale_factor, dy * scale_factor,
                         width=10, color=color, alpha=0.7)
            ax.add_patch(arrow)
        
        # Add velocity info
        if track.velocity_magnitude:
            velocity_text = f"Speed: {track.velocity_magnitude:.2f} m/s\n"
            velocity_text += f"Direction: {track.velocity_direction:.1f}°"
            ax.text(0.02, 0.98, velocity_text, transform=ax.transAxes,
                   fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        ax.set_xlabel('X (pixels)')
        ax.set_ylabel('Y (pixels)')
        ax.set_title(f'Storm Track {track.track_id} - Motion Vectors')
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()
        
        return ax
    
    def plot_track_statistics(
        self,
        tracks: List[StormTrack],
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot track statistics (velocity, lifetime, etc.).
        
        Args:
            tracks: List of StormTrack objects
            ax: Matplotlib axes
            
        Returns:
            Matplotlib Axes
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6), dpi=self.dpi)
        
        active_tracks = [t for t in tracks if t.is_active]
        
        if not active_tracks:
            logger.warning("No active tracks to plot")
            return ax
        
        track_ids = [t.track_id for t in active_tracks]
        velocities = [t.velocity_magnitude or 0 for t in active_tracks]
        lifetimes = [t.total_lifetime_seconds / 60 for t in active_tracks]  # Convert to minutes
        scan_counts = [t.total_scans for t in active_tracks]
        
        # Create twin axes for dual y-axis plot
        ax1 = ax
        ax2 = ax.twinx()
        
        # Plot velocity
        bars1 = ax1.bar(track_ids, velocities, color='blue', alpha=0.6, label='Velocity (m/s)')
        ax1.set_ylabel('Velocity (m/s)', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax1.set_xlabel('Track ID')
        
        # Plot lifetime
        bars2 = ax2.bar(track_ids, lifetimes, color='green', alpha=0.6, label='Lifetime (min)')
        ax2.set_ylabel('Lifetime (minutes)', color='green')
        ax2.tick_params(axis='y', labelcolor='green')
        
        # Add legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        ax1.set_title('Storm Track Statistics')
        ax1.grid(True, alpha=0.3)
        
        return ax
    
    def _format_track_stats(self, track: StormTrack) -> str:
        """Format track statistics as text string."""
        stats = []
        stats.append(f"Track ID: {track.track_id}")
        stats.append(f"Scans: {track.total_scans}")
        stats.append(f"Active: {'Yes' if track.is_active else 'No'}")
        
        if track.velocity_magnitude:
            stats.append(f"Speed: {track.velocity_magnitude:.2f} m/s")
        
        if track.velocity_direction:
            stats.append(f"Direction: {track.velocity_direction:.1f}°")
        
        if track.total_lifetime_seconds > 0:
            stats.append(f"Lifetime: {track.total_lifetime_seconds/60:.1f} min")
        
        return '\n'.join(stats)
    
    def create_tracking_summary(
        self,
        tracks: List[StormTrack],
        output_path: Optional[str] = None
    ) -> Dict:
        """
        Create comprehensive tracking summary with visualizations.
        
        Args:
            tracks: List of StormTrack objects
            output_path: Optional path to save figure
            
        Returns:
            Dictionary with summary statistics
        """
        active_tracks = [t for t in tracks if t.is_active]
        
        # Create figure with multiple subplots
        fig = plt.figure(figsize=(20, 12), dpi=self.dpi)
        
        # Plot 1: All trajectories
        ax1 = fig.add_subplot(2, 2, 1)
        self.plot_multiple_trajectories(tracks, ax=ax1, show_legend=True)
        
        # Plot 2: Track statistics
        ax2 = fig.add_subplot(2, 2, 2)
        self.plot_track_statistics(tracks, ax=ax2)
        
        # Plot 3-4: Individual track details (if available)
        for i, track in enumerate(active_tracks[:2], start=3):
            ax = fig.add_subplot(2, 2, i)
            self.plot_motion_vectors(track, ax=ax)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Saved tracking summary to {output_path}")
        
        # Create summary statistics
        summary = {
            'total_tracks': len(tracks),
            'active_tracks': len(active_tracks),
            'avg_lifetime_minutes': np.mean([t.total_lifetime_seconds/60 for t in active_tracks]) if active_tracks else 0,
            'avg_velocity': np.mean([t.velocity_magnitude or 0 for t in active_tracks]) if active_tracks else 0,
            'tracks_with_velocity': sum(1 for t in active_tracks if t.velocity_magnitude),
            'max_lifetime_minutes': max([t.total_lifetime_seconds/60 for t in active_tracks], default=0),
            'max_velocity': max([t.velocity_magnitude or 0 for t in active_tracks], default=0)
        }
        
        plt.close(fig)
        
        return summary


def visualize_tracking_results(
    tracks: List[StormTrack],
    output_path: Optional[str] = None
) -> Dict:
    """
    Convenience function to visualize storm tracking results.
    
    Args:
        tracks: List of StormTrack objects
        output_path: Optional path to save figure
        
    Returns:
        Summary statistics dictionary
    """
    visualizer = StormTrackVisualizer()
    return visualizer.create_tracking_summary(tracks, output_path)
