"""
GeoJSON to Binary Mask Converter for U-Net Training

Converts storm polygon GeoJSON files into 256x256 binary masks
for pixel-level segmentation training.
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List


class GeoJSONToMaskConverter:
    """
    Converts GeoJSON storm polygons to binary segmentation masks.
    
    Each GeoJSON file contains multiple storm polygons. The converter
    creates a binary mask where storm regions are set to 1 and
    background is set to 0.
    """
    
    def __init__(self, grid_size: int = 256):
        """
        Initialize converter.
        
        Args:
            grid_size: Target raster grid size (default 256)
        """
        self.grid_size = grid_size
    
    def load_geojson(self, geojson_path: str) -> dict:
        """Load GeoJSON file and return parsed data."""
        with open(geojson_path, 'r') as f:
            return json.load(f)
    
    def polygon_to_mask(
        self, 
        polygon_coords: List[List[float]], 
        grid_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Convert polygon coordinates to binary mask.
        
        Args:
            polygon_coords: List of [x, y] coordinates defining polygon
            grid_size: Grid size (uses self.grid_size if None)
            
        Returns:
            Binary mask of shape (grid_size, grid_size)
        """
        if grid_size is None:
            grid_size = self.grid_size
        
        # Create empty mask
        mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
        
        # Extract x, y coordinates
        x_coords = [coord[0] for coord in polygon_coords]
        y_coords = [coord[1] for coord in polygon_coords]
        
        # Use polygon filling algorithm
        from matplotlib.path import Path
        from matplotlib import patches
        
        # Create polygon path
        path = Path(polygon_coords)
        
        # Generate grid points
        y_grid, x_grid = np.meshgrid(
            np.arange(grid_size), 
            np.arange(grid_size), 
            indexing='ij'
        )
        
        # Test which points are inside polygon
        points = np.column_stack([x_grid.flatten(), y_grid.flatten()])
        inside = path.contains_points(points)
        
        # Reshape and set mask
        mask_flat = inside.reshape(grid_size, grid_size)
        mask[mask_flat] = 1
        
        return mask
    
    def convert(
        self, 
        geojson_path: str,
        multi_label: bool = False
    ) -> np.ndarray:
        """
        Convert GeoJSON file to binary segmentation mask.
        
        Args:
            geojson_path: Path to GeoJSON file
            multi_label: If True, return separate mask per storm (N, H, W)
                        If False, return combined mask (H, W)
                        
        Returns:
            Binary mask(s) for segmentation
        """
        geojson_data = self.load_geojson(geojson_path)
        
        if multi_label:
            # Return separate mask for each storm
            masks = []
            for feature in geojson_data.get('features', []):
                geom = feature.get('geometry', {})
                coords = geom.get('coordinates', [[]])
                
                if coords and len(coords) > 0:
                    # GeoJSON coordinates are [lon, lat] or [x, y]
                    # For our raster, they're already in pixel coordinates
                    polygon_coords = coords[0]  # Exterior ring
                    mask = self.polygon_to_mask(polygon_coords)
                    masks.append(mask)
            
            if masks:
                return np.stack(masks, axis=0)  # Shape: (num_storms, H, W)
            else:
                return np.zeros((0, self.grid_size, self.grid_size), dtype=np.uint8)
        else:
            # Combine all storms into single mask
            combined_mask = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
            
            for feature in geojson_data.get('features', []):
                geom = feature.get('geometry', {})
                coords = geom.get('coordinates', [[]])
                
                if coords and len(coords) > 0:
                    polygon_coords = coords[0]  # Exterior ring
                    storm_mask = self.polygon_to_mask(polygon_coords)
                    combined_mask = np.maximum(combined_mask, storm_mask)
            
            return combined_mask
    
    def convert_batch(
        self, 
        geojson_dir: str,
        output_dir: Optional[str] = None,
        multi_label: bool = False
    ) -> dict:
        """
        Convert all GeoJSON files in directory to masks.
        
        Args:
            geojson_dir: Directory containing GeoJSON files
            output_dir: Directory to save mask files (optional)
            multi_label: Multi-storm label format
            
        Returns:
            Dictionary with conversion statistics
        """
        geojson_path = Path(geojson_dir)
        geojson_files = list(geojson_path.glob('*.geojson'))
        
        stats = {
            'total_files': len(geojson_files),
            'converted': 0,
            'skipped': 0,
            'total_storms': 0
        }
        
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
        
        for geojson_file in geojson_files:
            try:
                # Convert
                mask = self.convert(str(geojson_file), multi_label=multi_label)
                
                # Count storms
                if multi_label and len(mask.shape) == 3:
                    stats['total_storms'] += mask.shape[0]
                else:
                    stats['total_storms'] += 1
                
                # Save if output_dir specified
                if output_dir:
                    mask_filename = geojson_file.stem + '_mask.npy'
                    np.save(output_path / mask_filename, mask)
                
                stats['converted'] += 1
                
            except Exception as e:
                print(f"Error converting {geojson_file}: {e}")
                stats['skipped'] += 1
        
        return stats


def test_converter():
    """Test GeoJSON to mask conversion on Moore 2013 data."""
    converter = GeoJSONToMaskConverter(grid_size=256)
    
    # Test single file
    test_file = '/mnt/shared/radar/radar_2.0/experiments/training_data/geojson/MOORE_OK_2013/KTLX_20130520_195527.geojson'
    
    print(f"Testing conversion on: {test_file}")
    
    # Single label mode
    mask = converter.convert(test_file, multi_label=False)
    print(f"Single label mask shape: {mask.shape}")
    print(f"Mask dtype: {mask.dtype}")
    print(f"Storm pixels: {np.sum(mask)}")
    print(f"Background pixels: {np.sum(mask == 0)}")
    
    # Multi label mode
    multi_mask = converter.convert(test_file, multi_label=True)
    print(f"\nMulti label mask shape: {multi_mask.shape}")
    print(f"Number of storms: {multi_mask.shape[0]}")
    
    # Test batch conversion
    geojson_dir = '/mnt/shared/radar/radar_2.0/experiments/training_data/geojson/MOORE_OK_2013'
    output_dir = '/mnt/shared/radar/radar_2.0/experiments/training_data/masks/MOORE_OK_2013'
    
    stats = converter.convert_batch(geojson_dir, output_dir, multi_label=False)
    print(f"\nBatch conversion stats: {stats}")
    
    return mask, multi_mask, stats


if __name__ == '__main__':
    mask, multi_mask, stats = test_converter()
