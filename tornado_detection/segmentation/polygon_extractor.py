"""
Polygon extraction from U-Net segmentation masks.

Converts binary masks to GeoJSON with storm features:
- Geometry: storm boundary polygon (as list of coordinates)
- Properties: centroid, area, perimeter, velocity stats, reflectivity stats

Uses only numpy/scipy to avoid dependency issues.
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from scipy import ndimage


class PolygonExtractor:
    """Extract storm polygons from binary segmentation masks."""
    
    def __init__(
        self,
        min_area: int = 100,
        min_perimeter: float = 10.0,
        simplify_epsilon: float = 2.0,
        grid_resolution_km: float = 0.5
    ):
        self.min_area = min_area
        self.min_perimeter = min_perimeter
        self.simplify_epsilon = simplify_epsilon
        self.grid_resolution_km = grid_resolution_km
    
    def extract_polygons(
        self,
        mask: np.ndarray,
        velocity: Optional[np.ndarray] = None,
        reflectivity: Optional[np.ndarray] = None,
        mask_coords: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> List[Dict[str, Any]]:
        """Extract storm polygons from binary mask."""
        if mask.ndim != 2 or mask.shape != (256, 256):
            raise ValueError(f"Mask must be 256x256, got {mask.shape}")
        
        mask_binary = (mask > 0.5).astype(np.uint8)
        labeled_mask, num_features = ndimage.label(mask_binary, structure=np.ones((3, 3)))
        
        storms = []
        for i in range(1, num_features + 1):
            component_mask = (labeled_mask == i)
            area = np.sum(component_mask)
            
            eroded = ndimage.binary_erosion(component_mask)
            perimeter_pixels = np.sum(component_mask) - np.sum(eroded)
            perimeter = perimeter_pixels * 2
            
            if area < self.min_area or perimeter < self.min_perimeter:
                continue
            
            coords = np.column_stack(np.where(component_mask))
            y_coords = coords[:, 0]
            x_coords = coords[:, 1]
            
            centroid_x = float(np.mean(x_coords))
            centroid_y = float(np.mean(y_coords))
            
            minx, maxx = int(np.min(x_coords)), int(np.max(x_coords))
            miny, maxy = int(np.min(y_coords)), int(np.max(y_coords))
            
            boundary = self._extract_boundary_simple(component_mask)
            
            if len(boundary) < 4:
                boundary = [
                    (float(minx), float(miny)), (float(maxx), float(miny)),
                    (float(maxx), float(maxy)), (float(minx), float(maxy))
                ]
            
            boundary = self._simplify_polygon(boundary, self.simplify_epsilon)
            
            if len(boundary) > 0:
                boundary_x = [p[0] for p in boundary]
                boundary_y = [p[1] for p in boundary]
                centroid_x = float(np.mean(boundary_x))
                centroid_y = float(np.mean(boundary_y))
            
            minx = min(float(p[0]) for p in boundary)
            miny = min(float(p[1]) for p in boundary)
            maxx = max(float(p[0]) for p in boundary)
            maxy = max(float(p[1]) for p in boundary)
            
            features = {
                'storm_id': f'storm_{i}',
                'area_pixels': int(area),
                'perimeter_pixels': float(perimeter),
                'centroid_x': centroid_x,
                'centroid_y': centroid_y,
                'bbox_min_x': minx,
                'bbox_min_y': miny,
                'bbox_max_x': maxx,
                'bbox_max_y': maxy,
                'is_tornado_signature': False,
            }
            
            if velocity is not None:
                velocity_values = velocity[component_mask]
                if len(velocity_values) > 0:
                    features['velocity_mean'] = float(np.nanmean(velocity_values))
                    features['velocity_std'] = float(np.nanstd(velocity_values))
                    features['velocity_max'] = float(np.nanmax(velocity_values))
                    features['velocity_min'] = float(np.nanmin(velocity_values))
                    features['velocity_range'] = float(features['velocity_max'] - features['velocity_min'])
                    
                    positive_vel = velocity_values[velocity_values > 0]
                    negative_vel = velocity_values[velocity_values < 0]
                    
                    if len(positive_vel) > 0 and len(negative_vel) > 0:
                        features['has_rotation'] = True
                        features['max_positive_velocity'] = float(np.nanmax(positive_vel))
                        features['min_negative_velocity'] = float(np.nanmin(negative_vel))
                        features['velocity_difference'] = float(
                            features['max_positive_velocity'] - features['min_negative_velocity']
                        )
                    else:
                        features['has_rotation'] = False
                        features['max_positive_velocity'] = 0.0
                        features['min_negative_velocity'] = 0.0
                        features['velocity_difference'] = 0.0
            
            if reflectivity is not None:
                reflectivity_values = reflectivity[component_mask]
                if len(reflectivity_values) > 0:
                    features['reflectivity_mean'] = float(np.nanmean(reflectivity_values))
                    features['reflectivity_std'] = float(np.nanstd(reflectivity_values))
                    features['reflectivity_max'] = float(np.nanmax(reflectivity_values))
                    features['reflectivity_min'] = float(np.nanmin(reflectivity_values))
                    
                    high_reflectivity = reflectivity_values[reflectivity_values > 40]
                    if len(high_reflectivity) > 0:
                        features['has_high_reflectivity'] = True
                        features['high_reflectivity_area'] = float(len(high_reflectivity))
                    else:
                        features['has_high_reflectivity'] = False
                        features['high_reflectivity_area'] = 0.0
            
            features['boundary'] = boundary
            
            storm_data = {
                'type': 'Feature',
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [boundary]
                },
                'properties': features
            }
            
            storms.append(storm_data)
        
        return storms
    
    def _extract_boundary_simple(self, mask: np.ndarray) -> List[Tuple[float, float]]:
        """Extract boundary using simple edge detection and tracing."""
        from scipy.ndimage import sobel
        
        edges = sobel(mask.astype(float)) > 0.5
        edge_coords = np.column_stack(np.where(edges))
        
        if len(edge_coords) == 0:
            return []
        
        y_coords = edge_coords[:, 0]
        x_coords = edge_coords[:, 1]
        
        centroid_y = np.mean(y_coords)
        centroid_x = np.mean(x_coords)
        
        angles = np.arctan2(y_coords - centroid_y, x_coords - centroid_x)
        sorted_indices = np.argsort(angles)
        sorted_coords = edge_coords[sorted_indices]
        
        step = max(1, len(sorted_coords) // 100)
        sampled = sorted_coords[::step]
        
        boundary = [(float(coord[1]), float(coord[0])) for coord in sampled]
        
        return boundary
    
    def _simplify_polygon(self, boundary: List[Tuple[float, float]], epsilon: float) -> List[Tuple[float, float]]:
        """Simplify polygon by removing nearby points."""
        if len(boundary) < 4:
            return boundary
        
        simplified = [boundary[0]]
        
        for point in boundary[1:]:
            last_point = simplified[-1]
            dist = np.sqrt((point[0] - last_point[0])**2 + (point[1] - last_point[1])**2)
            
            if dist >= epsilon:
                simplified.append(point)
        
        if len(simplified) > 1:
            first_point = simplified[0]
            last_point = simplified[-1]
            dist = np.sqrt((first_point[0] - last_point[0])**2 + (first_point[1] - last_point[1])**2)
            
            if dist < epsilon:
                simplified[-1] = first_point
            else:
                simplified.append(first_point)
        
        return simplified
    
    def mask_to_geojson(
        self,
        mask: np.ndarray,
        output_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Save mask as GeoJSON file."""
        storms = self.extract_polygons(mask)
        
        geojson = {
            'type': 'FeatureCollection',
            'features': storms,
            'metadata': metadata or {}
        }
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(geojson, f, indent=2)
        
        return output_path
    
    def extract_polygons_from_raster_result(
        self,
        raster_result: Dict[str, Any],
        loader_result: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Extract polygons from raster conversion result."""
        velocity = raster_result.get('samples', [{}])[0].get('velocity', np.zeros((256, 256)))
        mask = np.abs(velocity) > 10
        
        velocity_raw = loader_result.get('velocities', None)
        reflectivity_raw = loader_result.get('reflectivities', None)
        
        if velocity_raw is not None and velocity_raw.shape != (256, 256):
            velocity_raw = velocity
        
        return self.extract_polygons(
            mask.astype(float),
            velocity=velocity_raw,
            reflectivity=reflectivity_raw
        )


def mask_to_geojson_simple(
    mask: np.ndarray,
    output_path: str,
    metadata: Optional[Dict[str, Any]] = None
) -> str:
    """Simple convenience function to convert mask to GeoJSON."""
    extractor = PolygonExtractor()
    return extractor.mask_to_geojson(mask, output_path, metadata)


if __name__ == "__main__":
    sample_mask = np.zeros((256, 256), dtype=np.float32)
    sample_mask[100:150, 100:150] = 1.0
    sample_mask[180:220, 60:100] = 1.0
    
    extractor = PolygonExtractor()
    storms = extractor.extract_polygons(sample_mask)
    
    print(f"Extracted {len(storms)} storms:")
    for storm in storms:
        props = storm['properties']
        print(f"  - {props['storm_id']}: area={props['area_pixels']}, "
              f"centroid=({props['centroid_x']:.1f}, {props['centroid_y']:.1f})")
    
    output_path = "experiments/segmentation_training/test_output.geojson"
    extractor.mask_to_geojson(sample_mask, output_path, {
        'test': True,
        'timestamp': '2026-05-26'
    })
    
    print(f"\nSaved to: {output_path}")
