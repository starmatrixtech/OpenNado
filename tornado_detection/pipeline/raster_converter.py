"""
NEXRAD Polar to Raster Converter

Converts polar coordinate radar data (azimuth, range gates) to Cartesian raster format
for use in neural network training and inference.

This module provides utilities to:
- Interpolate polar data onto a regular grid
- Stack multiple radar products (reflectivity, velocity, derived features)
- Generate standardized 256x256 input tensors for CNN models
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
import torch


class PolarToRasterConverter:
    """
    Converts polar coordinate radar data to Cartesian raster format.
    
    The converter takes azimuth angles and range gate values from NEXRAD data
    and interpolates them onto a regular Cartesian grid suitable for CNN processing.
    """
    
    def __init__(
        self,
        grid_size: int = 256,
        max_range_km: float = 230,
        resolution_km: float = 1.0,
        fill_value: float = np.nan
    ):
        """
        Initialize the converter.
        
        Args:
            grid_size: Output grid size (grid_size x grid_size)
            max_range_km: Maximum range to include (km)
            resolution_km: Grid resolution in km
            fill_value: Value for missing data points
        """
        self.grid_size = grid_size
        self.max_range_km = max_range_km
        self.resolution_km = resolution_km
        self.fill_value = fill_value
        
        # Calculate grid bounds
        self.grid_extent = max_range_km * 2  # Full diameter
        self.center = grid_size // 2
        
        # Create Cartesian coordinate grids
        self.x_coords = np.linspace(-max_range_km, max_range_km, grid_size)
        self.y_coords = np.linspace(-max_range_km, max_range_km, grid_size)
        self.X, self.Y = np.meshgrid(self.x_coords, self.y_coords)
        
        # Convert to polar coordinates for interpolation
        self.R_grid = np.sqrt(self.X**2 + self.Y**2)
        self.theta_grid = np.arctan2(self.Y, self.X)  # radians, -pi to pi
        self.theta_grid_deg = np.degrees(self.theta_grid)  # -180 to 180
    
    def convert_single_channel(
        self,
        azimuths: np.ndarray,
        velocities: np.ndarray,
        range_gates: np.ndarray,
        fill_value: Optional[float] = None
    ) -> np.ndarray:
        """
        Convert a single channel of polar data to raster format.
        
        Args:
            azimuths: Array of azimuth angles in degrees (0-360)
            velocities: 2D array of shape (num_azimuths, num_range_gates)
            range_gates: Array of range gate distances in km
            fill_value: Value for missing data (default: self.fill_value)
        
        Returns:
            2D raster array of shape (grid_size, grid_size)
        """
        if fill_value is None:
            fill_value = self.fill_value
        
        # Normalize azimuths to 0-360
        azimuths = azimuths % 360
        
        # Create polar coordinate arrays for interpolation
        # R: range (km), Theta: azimuth (degrees)
        R_polar, Theta_polar = np.meshgrid(range_gates, azimuths)
        
        # Flatten for interpolation
        R_flat = R_polar.flatten()
        Theta_flat = Theta_polar.flatten()
        V_flat = velocities.flatten()
        
        # Create output raster
        raster = np.full((self.grid_size, self.grid_size), fill_value, dtype=np.float32)
        
        # For each grid point, find nearest polar data point
        # This is a simple nearest-neighbor interpolation
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # Get grid point polar coordinates
                r_target = self.R_grid[i, j]
                theta_target = self.theta_grid_deg[i, j]
                
                # Handle angle wrap-around
                if theta_target < 0:
                    theta_target += 360
                
                # Skip if outside max range
                if r_target > self.max_range_km:
                    continue
                
                # Find nearest azimuth
                nearest_az_idx = np.argmin(np.abs(azimuths - theta_target))
                nearest_az = azimuths[nearest_az_idx]
                
                # Handle angle wrap-around for nearest azimuth
                az_diff = abs(nearest_az - theta_target)
                if az_diff > 180:
                    az_diff = 360 - az_diff
                
                # Only interpolate if within reasonable angular distance
                if az_diff < 2.0:  # Within 2 degrees
                    # Find nearest range gate
                    nearest_range_idx = int(np.argmin(np.abs(range_gates - r_target)))
                    nearest_range = float(range_gates[nearest_range_idx])
                    
                    # Check if range is valid
                    if abs(nearest_range - r_target) < self.resolution_km * 2:
                        # Get value from nearest point
                        value = velocities[nearest_az_idx, nearest_range_idx]
                        
                        # Handle masked values
                        if np.ma.is_masked(value) or np.isnan(value):
                            raster[i, j] = fill_value
                        else:
                            raster[i, j] = value
                else:
                    raster[i, j] = fill_value
        
        return raster
    
    def convert_with_bilinear_interpolation(
        self,
        azimuths: np.ndarray,
        data: np.ndarray,
        range_gates: np.ndarray,
        fill_value: Optional[float] = None
    ) -> np.ndarray:
        """
        Convert polar data to raster using bilinear interpolation for smoother results.
        
        Args:
            azimuths: Array of azimuth angles in degrees (0-360)
            data: 2D array of shape (num_azimuths, num_range_gates)
            range_gates: Array of range gate distances in km
            fill_value: Value for missing data
        
        Returns:
            2D raster array
        """
        if fill_value is None:
            fill_value = self.fill_value
        
        # Normalize azimuths to 0-360 and ensure they're sorted
        azimuths = azimuths % 360
        
        raster = np.full((self.grid_size, self.grid_size), fill_value, dtype=np.float32)
        
        # Vectorized interpolation using scipy
        try:
            from scipy.interpolate import RegularGridInterpolator
            
            # Ensure azimuths are strictly ascending for interpolation
            # Sort azimuths and corresponding data if needed
            sorted_indices = np.argsort(azimuths)
            azimuths_sorted = azimuths[sorted_indices]
            data_sorted = data[sorted_indices] if data.ndim == 2 else data
            
            # Create interpolator
            interpolator = RegularGridInterpolator(
                (azimuths_sorted, range_gates),
                data_sorted,
                method='linear',
                bounds_error=False,
                fill_value=fill_value
            )
            
            # Create query points for valid grid cells only
            query_points = []
            valid_indices = []
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    r_target = self.R_grid[i, j]
                    theta_target = self.theta_grid_deg[i, j]
                    
                    if theta_target < 0:
                        theta_target += 360
                    
                    if r_target <= self.max_range_km:
                        query_points.append([theta_target, r_target])
                        valid_indices.append((i, j))
            
            if len(query_points) > 0:
                query_points = np.array(query_points)
                interpolated_values = interpolator(query_points)
                
                # Place interpolated values back into raster
                for idx, (i, j) in enumerate(valid_indices):
                    if np.isfinite(interpolated_values[idx]):
                        raster[i, j] = interpolated_values[idx]
        
        except ImportError:
            # Fallback to nearest neighbor if scipy not available
            raster = self.convert_single_channel(azimuths, data, range_gates, fill_value)
        
        return raster
    
    def create_feature_stack(
        self,
        loader_result: Dict,
        features: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Create a multi-channel feature stack from StandardNEXRADLoader output.
        
        NOTE: The StandardNEXRADLoader.load() method already extracts a single sweep,
        so the returned data arrays are already sliced to the best sweep. No further
        slicing is needed.
        
        Args:
            loader_result: Output from StandardNEXRADLoader.load()
            features: List of features to include. Options:
                     - 'reflectivity': Reflectivity in dBZ
                     - 'velocity': Radial velocity in m/s
                     - 'velocity_abs': Absolute velocity
                     - 'velocity_gradient': Velocity gradient (shear)
        
        Returns:
            3D array of shape (num_features, grid_size, grid_size)
        """
        if features is None:
            features = ['reflectivity', 'velocity', 'velocity_abs']
        
        # Get data from loader result
        # NOTE: The loader already extracts a single sweep, so data is already sliced
        azimuths = loader_result['azimuths']
        range_gates = loader_result['ranges']
        
        # Check what data is available
        has_reflectivity = 'reflectivity' in loader_result and loader_result['reflectivity'] is not None
        has_velocity = 'velocity' in loader_result and loader_result['velocity'] is not None
        
        # Build feature stack
        feature_channels = []
        
        for feature in features:
            if feature == 'reflectivity':
                if has_reflectivity:
                    data = loader_result['reflectivity']
                    channel = self.convert_with_bilinear_interpolation(
                        azimuths, data, range_gates
                    )
                    feature_channels.append(channel)
                else:
                    # Create empty channel if reflectivity not available
                    feature_channels.append(np.full((self.grid_size, self.grid_size), self.fill_value))
            
            elif feature == 'velocity':
                if has_velocity:
                    data = loader_result['velocity']
                    channel = self.convert_with_bilinear_interpolation(
                        azimuths, data, range_gates
                    )
                    feature_channels.append(channel)
                else:
                    feature_channels.append(np.full((self.grid_size, self.grid_size), self.fill_value))
            
            elif feature == 'velocity_abs':
                if has_velocity:
                    data = np.abs(loader_result['velocity'])
                    channel = self.convert_with_bilinear_interpolation(
                        azimuths, data, range_gates
                    )
                    feature_channels.append(channel)
                else:
                    feature_channels.append(np.full((self.grid_size, self.grid_size), self.fill_value))
            
            elif feature == 'velocity_gradient':
                if has_velocity:
                    data = loader_result['velocity']
                    # Compute gradient (shear)
                    grad_x = np.gradient(data, axis=1)
                    grad_y = np.gradient(data, axis=0)
                    gradient = np.sqrt(grad_x**2 + grad_y**2)
                    channel = self.convert_with_bilinear_interpolation(
                        azimuths, gradient, range_gates
                    )
                    feature_channels.append(channel)
                else:
                    feature_channels.append(np.full((self.grid_size, self.grid_size), self.fill_value))
        
        # Stack into 3D array
        feature_stack = np.stack(feature_channels, axis=0)
        
        return feature_stack
    
    def normalize_channel(
        self,
        channel: np.ndarray,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        clip: bool = True
    ) -> np.ndarray:
        """
        Normalize a channel to [0, 1] range.
        
        Args:
            channel: Input channel array
            min_val: Minimum value for normalization (default: 5th percentile)
            max_val: Maximum value for normalization (default: 95th percentile)
            clip: Whether to clip values outside [min, max]
        
        Returns:
            Normalized channel
        """
        # Handle NaN values
        valid_mask = np.isfinite(channel)
        if not np.any(valid_mask):
            return channel
        
        if min_val is None:
            min_val = np.nanpercentile(channel[valid_mask], 5)
        if max_val is None:
            max_val = np.nanpercentile(channel[valid_mask], 95)
        
        # Clip if requested
        if clip:
            channel = np.clip(channel, min_val, max_val)
        
        # Normalize
        normalized = (channel - min_val) / (max_val - min_val + 1e-8)
        
        # Restore NaN
        normalized[~valid_mask] = np.nan
        
        return normalized
    
    def to_tensor(
        self,
        feature_stack: np.ndarray,
        normalize: bool = True,
        device: Optional[str] = None
    ) -> torch.Tensor:
        """
        Convert feature stack to PyTorch tensor.
        
        Args:
            feature_stack: 3D array of shape (num_channels, height, width)
            normalize: Whether to normalize each channel
            device: Target device ('cpu', 'cuda', etc.)
        
        Returns:
            PyTorch tensor of shape (num_channels, height, width)
        """
        # Handle NaN values
        feature_stack = np.nan_to_num(feature_stack, nan=0.0)
        
        # Normalize if requested
        if normalize:
            for i in range(feature_stack.shape[0]):
                feature_stack[i] = self.normalize_channel(feature_stack[i])
        
        # Convert to tensor
        tensor = torch.from_numpy(feature_stack).float()
        
        # Move to device if specified
        if device:
            tensor = tensor.to(device)
        
        return tensor


def create_radar_raster(
    loader_result: Dict,
    grid_size: int = 256,
    features: Optional[List[str]] = None
) -> Dict[str, np.ndarray]:
    """
    Convenience function to create a radar raster from StandardNEXRADLoader output.
    
    Args:
        loader_result: Output from StandardNEXRADLoader.load()
        grid_size: Output grid size
        features: List of features to include
    
    Returns:
        Dictionary with:
            - 'features': Multi-channel feature stack (num_features, grid_size, grid_size)
            - 'metadata': Conversion metadata
    """
    converter = PolarToRasterConverter(grid_size=grid_size)
    
    feature_stack = converter.create_feature_stack(loader_result, features)
    
    return {
        'features': feature_stack,
        'metadata': {
            'grid_size': grid_size,
            'features': features or ['reflectivity', 'velocity', 'velocity_abs'],
            'max_range_km': converter.max_range_km,
            'resolution_km': converter.resolution_km
        }
    }
