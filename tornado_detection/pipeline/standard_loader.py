"""
Standardized NEXRAD Data Loader

This module provides a robust, standardized interface for loading and processing
NEXRAD Level 2 radar data. It handles common issues like:
- Masked velocity data in sweep 0
- Multiple sweeps with varying data availability
- Different file formats (compressed/uncompressed)
- Missing fields or invalid data

Usage:
    from tornado_detection.pipeline.nexrad_loader import StandardNEXRADLoader
    
    loader = StandardNEXRADLoader()
    data = loader.load('path/to/radar/file.V06')
    
    # Access standardized data
    reflectivity = data['reflectivity']  # Shape: (rays, ranges)
    velocity = data['velocity']          # Shape: (rays, ranges)
    metadata = data['metadata']
"""

import numpy as np
import pyart
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class RadarMetadata:
    """Standardized radar metadata"""
    radar_id: str
    latitude: float
    longitude: float
    elevation: float
    num_sweeps: int
    num_ranges: int
    range_meters: np.ndarray
    sweep_info: list  # List of (start_ray, end_ray, num_rays) tuples
    timestamp: Optional[str] = None


class StandardNEXRADLoader:
    """
    Standardized loader for NEXRAD Level 2 radar data.
    
    This loader handles common issues and provides a consistent interface
    for accessing radar data across different files and formats.
    """
    
    def __init__(self, min_velocity_coverage: float = 0.01):
        """
        Initialize the loader.
        
        Args:
            min_velocity_coverage: Minimum fraction of unmasked velocity data
                                  required to consider a sweep valid (default 1%)
        """
        self.min_velocity_coverage = min_velocity_coverage
    
    def load(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Load a NEXRAD file and return standardized data.
        
        Args:
            file_path: Path to the NEXRAD file (.V06 or .gz)
            
        Returns:
            Dictionary containing:
            - 'reflectivity': numpy array (rays, ranges)
            - 'velocity': numpy array (rays, ranges) 
            - 'metadata': RadarMetadata object
            - 'best_sweep_idx': Index of sweep with best velocity coverage
            - 'raw_radar': Original Py-ART radar object (for advanced use)
            
            Returns None if file cannot be loaded.
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return None
        
        try:
            # Load the file
            radar = pyart.io.read_nexrad_archive(str(file_path))
            
            # Extract metadata
            metadata = self._extract_metadata(radar)
            
            # Find the best sweep for analysis (usually sweep 1, not sweep 0)
            best_sweep_idx = self._find_best_velocity_sweep(radar)
            
            # Extract data from best sweep
            sweep_data = self._extract_sweep_data(radar, best_sweep_idx)
            
            if sweep_data is None:
                logger.error(f"No valid data found in file: {file_path}")
                return None
            
            # Compile standardized result
            # Convert range gates from meters to kilometers
            ranges_km = radar.range['data'] / 1000.0
            
            result = {
                'reflectivity': sweep_data['reflectivity'],
                'velocity': sweep_data['velocity'],
                'azimuths': sweep_data['azimuths'],
                'ranges': ranges_km,
                'metadata': metadata,
                'best_sweep_idx': best_sweep_idx,
                'raw_radar': radar,  # Keep for advanced use
                'file_path': str(file_path)
            }
            
            logger.info(f"Loaded {file_path.name}: sweep {best_sweep_idx}, "
                       f"{sweep_data['num_rays']} rays, {len(radar.range['data'])} ranges")
            
            return result
            
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _extract_metadata(self, radar) -> RadarMetadata:
        """Extract standardized metadata from Py-ART radar object"""
        
        # Get radar location
        lat = radar.latitude['data'][0] if 'data' in radar.latitude else 0.0
        lon = radar.longitude['data'][0] if 'data' in radar.longitude else 0.0
        elev = radar.elevation['data'][0] if 'data' in radar.elevation else 0.0
        
        # Get radar ID from site name if available
        radar_id = 'UNKNOWN'
        if 'site_name' in radar.metadata:
            site_name = radar.metadata['site_name']['data']
            if isinstance(site_name, str):
                # Try to extract radar ID (e.g., "KTLX" from "KTLX Norman, OK")
                parts = site_name.split()
                if parts and len(parts[0]) == 4 and parts[0].startswith('K') or parts[0].startswith('W'):
                    radar_id = parts[0]
        
        # Build sweep info
        sweep_info = []
        for i in range(len(radar.sweep_number['data'])):
            start = int(radar.sweep_start_ray_index['data'][i])
            end = int(radar.sweep_end_ray_index['data'][i])
            sweep_info.append((start, end, end - start + 1))
        
        return RadarMetadata(
            radar_id=radar_id,
            latitude=lat,
            longitude=lon,
            elevation=elev,
            num_sweeps=len(radar.sweep_number['data']),
            num_ranges=len(radar.range['data']),
            range_meters=radar.range['data'],
            sweep_info=sweep_info
        )
    
    def _find_best_velocity_sweep(self, radar) -> int:
        """
        Find the sweep with the best velocity data coverage.
        
        Strategy: Skip sweep 0 if it has no valid velocity data (common issue).
        Return the sweep with highest unmasked velocity coverage.
        """
        best_idx = 0
        best_coverage = 0.0
        
        for sweep_idx in range(len(radar.sweep_number['data'])):
            start = int(radar.sweep_start_ray_index['data'][sweep_idx])
            end = int(radar.sweep_end_ray_index['data'][sweep_idx])
            
            vel_data = radar.fields['velocity']['data'][start:end+1]
            
            # Calculate coverage
            if hasattr(vel_data, 'mask'):
                unmasked = np.sum(~vel_data.mask)
            else:
                unmasked = np.sum(~np.isnan(vel_data))
            
            total = vel_data.size
            coverage = unmasked / total if total > 0 else 0.0
            
            if coverage > best_coverage:
                best_coverage = coverage
                best_idx = sweep_idx
            
            logger.debug(f"Sweep {sweep_idx}: {coverage*100:.1f}% velocity coverage")
        
        # If best coverage is very low, warn the user
        if best_coverage < self.min_velocity_coverage:
            logger.warning(f"Low velocity coverage ({best_coverage*100:.1f}%) in best sweep {best_idx}")
        
        return best_idx
    
    def _extract_sweep_data(self, radar, sweep_idx: int) -> Optional[Dict[str, np.ndarray]]:
        """Extract data from a specific sweep"""
        
        start = int(radar.sweep_start_ray_index['data'][sweep_idx])
        end = int(radar.sweep_end_ray_index['data'][sweep_idx])
        
        # Extract reflectivity
        if 'reflectivity' not in radar.fields:
            logger.error("No reflectivity field found")
            return None
        
        reflectivity = radar.fields['reflectivity']['data'][start:end+1]
        
        # Extract velocity (handle masked arrays)
        if 'velocity' not in radar.fields:
            logger.warning("No velocity field found, using zeros")
            velocity = np.zeros_like(reflectivity)
        else:
            velocity = radar.fields['velocity']['data'][start:end+1]
            
            # Convert masked array to regular array with NaN for masked values
            if hasattr(velocity, 'mask'):
                velocity = np.ma.masked_array(velocity, mask=velocity.mask)
                velocity = np.where(velocity.mask, np.nan, velocity)
        
        # Extract azimuths
        azimuths = radar.azimuth['data'][start:end+1]
        
        return {
            'reflectivity': reflectivity,
            'velocity': velocity,
            'azimuths': azimuths,
            'num_rays': end - start + 1
        }
    
    def analyze_velocity_couplets(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze velocity field for couplets (rotation signatures).
        
        Args:
            data: Standardized radar data from load()
            
        Returns:
            Dictionary with velocity couplet analysis
        """
        velocity = data['velocity']
        ranges = data['ranges']
        
        # Find max positive and negative velocities
        # Exclude invalid values (NaN)
        valid_mask = ~np.isnan(velocity)
        
        if not np.any(valid_mask):
            return {
                'max_positive': 0.0,
                'min_negative': 0.0,
                'velocity_difference': 0.0,
                'rotation_detected': False,
                'rotation_strength': 'NONE'
            }
        
        max_positive = np.max(velocity[valid_mask])
        min_negative = np.min(velocity[valid_mask])
        
        velocity_difference = max_positive - min_negative
        
        # Determine rotation strength
        if velocity_difference > 30:
            strength = 'STRONG'
        elif velocity_difference > 20:
            strength = 'MODERATE'
        elif velocity_difference > 10:
            strength = 'WEAK'
        else:
            strength = 'NONE'
        
        return {
            'max_positive': max_positive,
            'min_negative': min_negative,
            'velocity_difference': velocity_difference,
            'rotation_detected': velocity_difference > 20,
            'rotation_strength': strength
        }

    def load_and_analyze(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Load a NEXRAD file and perform basic analysis (convenience method).
        
        Args:
            file_path: Path to NEXRAD file
            
        Returns:
            Dictionary with loaded data and analysis results, or None if failed
        """
        data = self.load(file_path)
        if data is None:
            return None
        couplet_analysis = self.analyze_velocity_couplets(data)
        data['couplet_analysis'] = couplet_analysis
        return data


def load_and_analyze(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Convenience function to load a NEXRAD file and perform basic analysis.
    
    Args:
        file_path: Path to NEXRAD file
        
    Returns:
        Dictionary with loaded data and analysis results, or None if failed
    """
    loader = StandardNEXRADLoader()
    data = loader.load(file_path)
    
    if data is None:
        return None
    
    # Perform velocity couplet analysis
    couplet_analysis = loader.analyze_velocity_couplets(data)
    data['couplet_analysis'] = couplet_analysis
    
    return data


# Backward compatibility: expose as module-level function
def load_nexrad_file(file_path: str) -> Optional[Dict[str, Any]]:
    """Legacy function name for backward compatibility"""
    return load_and_analyze(file_path)
