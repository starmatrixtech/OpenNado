"""
Temporal Radar Animation - Generate GIF animations from NEXRAD time series.

This module provides utilities for creating animated visualizations of
radar reflectivity and velocity data over time.
"""

import os
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Union

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
import matplotlib.cm as cm

from .temporal_dataset import NEXRADTemporalDataset


class RadarAnimationGenerator:
    """
    Generate animated GIFs from temporal radar sequences.
    
    Supports reflectivity, velocity, and custom feature animations
    with configurable colormaps, time labels, and output formats.
    
    Args:
        output_dir: Directory to save animation files
        dpi: DPI for output images
        frame_interval: Milliseconds between frames in GIF
    
    Example:
        >>> generator = RadarAnimationGenerator("output/animations")
        >>> dataset = NEXRADTemporalDataset("data/nexrad/events/KTLX_20130520")
        >>> sequence = dataset[0]
        >>> generator.animate_reflectivity(
        ...     sequence['sequence'],
        ...     sequence['timestamps'],
        ...     output_file="moore_animation.gif"
        ... )
    """
    
    def __init__(
        self,
        output_dir: str = "output/animations",
        dpi: int = 150,
        frame_interval: int = 500
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        self.frame_interval = frame_interval
    
    def _create_frame(
        self,
        data: np.ndarray,
        ax: plt.Axes,
        title: str,
        cmap_name: str = 'RdBu_r',
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        timestamp: Optional[datetime] = None
    ) -> plt.Axes:
        """Create a single radar frame."""
        ax.clear()
        
        # Handle NaN values
        data = np.nan_to_num(data, nan=0.0)
        
        # Create colormap
        cmap = plt.get_cmap(cmap_name)
        norm = Normalize(vmin=vmin, vmax=vmax) if vmin is not None or vmax is not None else None
        
        # Plot
        im = ax.pcolormesh(
            data,
            cmap=cmap,
            norm=norm,
            shading='gouraud'
        )
        
        # Title with timestamp
        if timestamp:
            time_str = timestamp.strftime('%H:%M:%S UTC')
            ax.set_title(f"{title}\n{time_str}", fontsize=10)
        else:
            ax.set_title(title, fontsize=10)
        
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        
        return ax, im
    
    def animate_reflectivity(
        self,
        sequence: np.ndarray,
        timestamps: List[datetime],
        output_file: str,
        cmap: str = 'Nipy_spectral',
        vmin: float = 0,
        vmax: float = 75,
        figsize: tuple = (10, 8)
    ) -> str:
        """
        Generate reflectivity animation GIF.
        
        Args:
            sequence: (T, C, H, W) array of radar sequences
            timestamps: List of datetime objects for each frame
            output_file: Output filename (relative to output_dir)
            cmap: Matplotlib colormap name
            vmin: Minimum reflectivity value (dBZ)
            vmax: Maximum reflectivity value (dBZ)
            figsize: Figure size (width, height)
        
        Returns:
            Full path to generated GIF
        """
        # Find reflectivity channel (usually first channel)
        reflectivity_channel = 0 if sequence.shape[1] > 0 else 0
        
        fig, ax = plt.subplots(figsize=figsize)
        fig.tight_layout()
        
        # Create initial frame
        frame_idx = 0
        data = sequence[frame_idx, reflectivity_channel]
        ax, im = self._create_frame(
            data, ax,
            "Reflectivity (dBZ)",
            cmap_name=cmap,
            vmin=vmin,
            vmax=vmax,
            timestamp=timestamps[frame_idx]
        )
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, label='Reflectivity (dBZ)')
        
        def update(frame):
            data = sequence[frame, reflectivity_channel]
            ax, im = self._create_frame(
                data, ax,
                "Reflectivity (dBZ)",
                cmap_name=cmap,
                vmin=vmin,
                vmax=vmax,
                timestamp=timestamps[frame]
            )
            return [ax]
        
        # Create frames manually and save as GIF
        output_path = self.output_dir / output_file
        
        frames = []
        for i in range(len(sequence)):
            fig, ax = plt.subplots(figsize=figsize)
            fig.tight_layout()
            
            data = sequence[i, reflectivity_channel]
            ax, im = self._create_frame(
                data, ax,
                "Reflectivity (dBZ)",
                cmap_name=cmap,
                vmin=vmin,
                vmax=vmax,
                timestamp=timestamps[i]
            )
            plt.colorbar(im, ax=ax, label='Reflectivity (dBZ)')
            
            # Save frame to list
            import io
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=self.dpi, bbox_inches='tight')
            buf.seek(0)
            from PIL import Image
            frames.append(Image.open(buf))
            plt.close(fig)
        
        # Save as GIF
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=self.frame_interval,
            loop=0
        )
        
        print(f"Saved reflectivity animation: {output_path}")
        return str(output_path)
    
    def animate_velocity(
        self,
        sequence: np.ndarray,
        timestamps: List[datetime],
        output_file: str,
        cmap: str = 'RdBu_r',
        vmin: float = -50,
        vmax: float = 50,
        figsize: tuple = (10, 8)
    ) -> str:
        """
        Generate velocity animation GIF.
        
        Args:
            sequence: (T, C, H, W) array of radar sequences
            timestamps: List of datetime objects for each frame
            output_file: Output filename (relative to output_dir)
            cmap: Matplotlib colormap name
            vmin: Minimum velocity value (m/s)
            vmax: Maximum velocity value (m/s)
            figsize: Figure size (width, height)
        
        Returns:
            Full path to generated GIF
        """
        # Find velocity channel (usually second channel)
        velocity_channel = 1 if sequence.shape[1] > 1 else 0
        
        fig, ax = plt.subplots(figsize=figsize)
        fig.tight_layout()
        
        # Create initial frame
        frame_idx = 0
        data = sequence[frame_idx, velocity_channel]
        ax, im = self._create_frame(
            data, ax,
            "Velocity (m/s)",
            cmap_name=cmap,
            vmin=vmin,
            vmax=vmax,
            timestamp=timestamps[frame_idx]
        )
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, label='Velocity (m/s)')
        
        def update(frame):
            data = sequence[frame, velocity_channel]
            ax, im = self._create_frame(
                data, ax,
                "Velocity (m/s)",
                cmap_name=cmap,
                vmin=vmin,
                vmax=vmax,
                timestamp=timestamps[frame]
            )
            return [ax]
        
        ani = FuncAnimation(
            fig,
            update,
            frames=len(sequence),
            interval=self.frame_interval,
            blit=False
        )
        
        # Save
        output_path = self.output_dir / output_file
        writer = PillowWriter(fps=2)
        ani.save(output_path, writer=writer)
        plt.close(fig)
        
        print(f"Saved velocity animation: {output_path}")
        return str(output_path)
    
    def animate_multiple_channels(
        self,
        sequence: np.ndarray,
        timestamps: List[datetime],
        output_file: str,
        channels: List[int] = None,
        channel_names: List[str] = None,
        colormaps: List[str] = None,
        vmin_max: List[tuple] = None,
        figsize: tuple = (15, 5)
    ) -> str:
        """
        Generate multi-channel animation (multiple panels).
        
        Args:
            sequence: (T, C, H, W) array of radar sequences
            timestamps: List of datetime objects for each frame
            output_file: Output filename (relative to output_dir)
            channels: Channel indices to display
            channel_names: Names for each channel
            colormaps: Colormaps for each channel
            vmin_max: (vmin, vmax) tuples for each channel
            figsize: Figure size (width, height)
        
        Returns:
            Full path to generated GIF
        """
        if channels is None:
            channels = list(range(min(3, sequence.shape[1])))
        if channel_names is None:
            channel_names = [f"Channel {i}" for i in channels]
        if colormaps is None:
            colormaps = ['Nipy_spectral'] * len(channels)
        if vmin_max is None:
            vmin_max = [(None, None)] * len(channels)
        
        fig, axes = plt.subplots(1, len(channels), figsize=figsize)
        if len(channels) == 1:
            axes = [axes]
        
        fig.tight_layout()
        
        # Create initial frames
        ims = []
        for i, (channel, name, cmap, vmin_vmax) in enumerate(
            zip(channels, channel_names, colormaps, vmin_max)
        ):
            data = sequence[0, channel]
            vmin, vmax = vmin_vmax
            ax, im = self._create_frame(
                data, axes[i],
                name,
                cmap_name=cmap,
                vmin=vmin,
                vmax=vmax,
                timestamp=timestamps[0]
            )
            plt.colorbar(im, ax=axes[i], label=name.split('\n')[0])
            ims.append(im)
        
        def update(frame):
            updated_axes = []
            for i, (channel, name, cmap, vmin_vmax) in enumerate(
                zip(channels, channel_names, colormaps, vmin_max)
            ):
                data = sequence[frame, channel]
                vmin, vmax = vmin_vmax
                ax, im = self._create_frame(
                    data, axes[i],
                    name,
                    cmap_name=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    timestamp=timestamps[frame]
                )
                updated_axes.append(ax)
            return updated_axes
        
        ani = FuncAnimation(
            fig,
            update,
            frames=len(sequence),
            interval=self.frame_interval,
            blit=False
        )
        
        # Save
        output_path = self.output_dir / output_file
        writer = PillowWriter(fps=2)
        ani.save(output_path, writer=writer)
        plt.close(fig)
        
        print(f"Saved multi-channel animation: {output_path}")
        return str(output_path)


def create_moore_reflectivity_animation():
    """
    Create reflectivity animation for Moore, OK 2013 tornado.
    
    This is a convenience function that loads the Moore event data
    and generates a reflectivity animation covering the past hour.
    """
    # Initialize
    data_dir = "data/nexrad/events/KTLX_20130520"
    output_dir = "output/animations"
    
    print("Loading Moore, OK 2013 temporal dataset...")
    dataset = NEXRADTemporalDataset(
        data_dir=data_dir,
        sequence_length=12,  # Last 12 scans (~1 hour)
        features=['reflectivity', 'velocity', 'velocity_abs'],
        grid_size=256
    )
    
    print(f"Found {len(dataset)} sequences")
    
    # Get the most recent sequence (closest to tornado time)
    sequence = dataset[-1]  # Last sequence
    print(f"Sequence timestamps: {sequence['timestamps'][0]} to {sequence['timestamps'][-1]}")
    
    # Generate animation
    generator = RadarAnimationGenerator(output_dir=output_dir)
    
    # Create reflectivity animation
    output_file = "moore_ok_2013_reflectivity.gif"
    animation_path = generator.animate_reflectivity(
        sequence['sequence'],
        sequence['timestamps'],
        output_file,
        cmap='Nipy_spectral',
        vmin=0,
        vmax=75,
        figsize=(12, 10)
    )
    
    # Create velocity animation
    velocity_file = "moore_ok_2013_velocity.gif"
    velocity_path = generator.animate_velocity(
        sequence['sequence'],
        sequence['timestamps'],
        velocity_file,
        cmap='RdBu_r',
        vmin=-50,
        vmax=50,
        figsize=(12, 10)
    )
    
    # Create multi-channel animation
    multi_file = "moore_ok_2013_multi_channel.gif"
    multi_path = generator.animate_multiple_channels(
        sequence['sequence'],
        sequence['timestamps'],
        multi_file,
        channels=[0, 1],  # Reflectivity and velocity
        channel_names=['Reflectivity (dBZ)', 'Velocity (m/s)'],
        colormaps=['Nipy_spectral', 'RdBu_r'],
        vmin_max=[(0, 75), (-50, 50)],
        figsize=(18, 8)
    )
    
    print(f"\n✓ All animations generated successfully!")
    print(f"  Reflectivity: {animation_path}")
    print(f"  Velocity: {velocity_path}")
    print(f"  Multi-channel: {multi_path}")
    
    return {
        'reflectivity': animation_path,
        'velocity': velocity_path,
        'multi_channel': multi_path
    }


if __name__ == "__main__":
    # Generate Moore, OK 2013 animations
    create_moore_reflectivity_animation()
