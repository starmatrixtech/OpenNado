"""
GeoJSON Export Module for Storm Polygon Training Labels

Converts storm segmentation results to GeoJSON format for ML training data.
Outputs storm polygons with masks, centroids, and computed features.

Output structure: experiments/training_data/geojson/{EVENT}/{SCAN_ID}.geojson
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from datetime import datetime

from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader, load_and_analyze
from tornado_detection.segmentation.storm_segmenter import StormSegmenter
from tornado_detection.segmentation.polygon_extractor import PolygonFeatureExtractor


class GeoJSONExporter:
    """
    Export storm segmentation results to GeoJSON format.
    
    Integrates with StandardNEXRADLoader, StormSegmenter, and PolygonExtractor
    to produce GeoJSON files with storm polygons, centroids, and features.
    """
    
    def __init__(
        self,
        output_base: str = "experiments/training_data/geojson",
        feature_version: str = "1.0.0",
        coordinate_system: str = "radar_polar"
    ):
        """
        Initialize GeoJSON exporter.
        
        Args:
            output_base: Base directory for GeoJSON output files
            feature_version: Processing version for metadata
            coordinate_system: Coordinate system used (radar_polar, latlon, etc.)
        """
        self.output_base = Path(output_base)
        self.feature_version = feature_version
        self.coordinate_system = coordinate_system
        self.output_count = 0
        
    def export(
        self,
        radar_file: str,
        event_id: str,
        scan_id: Optional[str] = None,
        velocity_threshold: float = 5.0,
        reflectivity_threshold: float = 20.0,
        min_storm_area: int = 50,
        include_mask: bool = False
    ) -> Dict[str, Any]:
        """
        Process a single NEXRAD scan and export storm polygons as GeoJSON.
        
        Args:
            radar_file: Path to NEXRAD radar file (.V06)
            event_id: Event identifier (e.g., "KTLX_20130520")
            scan_id: Scan identifier (defaults to filename without extension)
            velocity_threshold: Minimum velocity for storm detection (m/s)
            reflectivity_threshold: Minimum reflectivity for precipitation (dBZ)
            min_storm_area: Minimum storm area in pixels
            include_mask: Whether to include binary storm mask in output
            
        Returns:
            Dict with export results (success, output_path, storm_count, etc.)
        """
        # Generate scan_id from filename if not provided
        if scan_id is None:
            scan_id = Path(radar_file).stem
        
        # Create output directory
        event_output_dir = self.output_base / event_id
        event_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Load radar data
        try:
            loader_result = load_and_analyze(radar_file)
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to load radar file: {str(e)}",
                "radar_file": radar_file,
                "event_id": event_id
            }
        
        # Step 2: Segment storms
        segmenter = StormSegmenter()
        try:
            # Get raw data from loader result
            velocities = loader_result['velocity']
            azimuths = loader_result['azimuths']
            range_gates = loader_result['ranges']
            
            # Get raw reflectivity (not boolean mask) - segmenter creates its own mask
            if 'reflectivity' in loader_result:
                reflectivity = loader_result['reflectivity']
            else:
                # Fallback: use velocity as proxy if reflectivity not available
                reflectivity = np.zeros_like(velocities)
            
            # Segment storms using raw data (segmenter creates activation mask internally)
            segmentation_result = segmenter.segment(
                reflectivity=reflectivity,
                velocity=velocities,
                radar_file=radar_file
            )
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to segment storms: {str(e)}",
                "radar_file": radar_file,
                "event_id": event_id
            }
        
        # Step 3: Extract polygons and features
        # segmentation_result is a List[StormSegment] directly
        storm_polygons = []
        
        if segmentation_result and len(segmentation_result) > 0:
            # Convert each StormSegment to GeoJSON feature
            for storm in segmentation_result:
                try:
                    storm_geojson = self._storm_segment_to_geojson(
                        storm=storm,
                        event_id=event_id,
                        scan_id=scan_id,
                        include_mask=include_mask
                    )
                    storm_polygons.append(storm_geojson)
                except Exception as e:
                    # Log error but continue with other storms
                    print(f"Warning: Failed to convert storm {storm.storm_id}: {str(e)}")
                    continue
            
            # Create GeoJSON output
            geojson_output = self._create_geojson(
                event_id=event_id,
                scan_id=scan_id,
                radar_file=radar_file,
                loader_result=loader_result,
                storm_polygons=storm_polygons,
                segmentation_result=segmentation_result
            )
        else:
            # No storms detected - create empty GeoJSON
            geojson_output = self._create_empty_geojson(
                event_id=event_id,
                scan_id=scan_id,
                radar_file=radar_file,
                loader_result=loader_result
            )
        
        # Write GeoJSON file
        output_path = event_output_dir / f"{scan_id}.geojson"
        try:
            with open(output_path, 'w') as f:
                json.dump(geojson_output, f, indent=2)
            
            self.output_count += 1
            
            return {
                "success": True,
                "output_path": str(output_path),
                "event_id": event_id,
                "scan_id": scan_id,
                "storm_count": len(storm_polygons),
                "file_size_kb": os.path.getsize(output_path) / 1024,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to write GeoJSON file: {str(e)}",
                "output_path": str(output_path),
                "event_id": event_id,
                "scan_id": scan_id
            }
    
    def _create_geojson(
        self,
        event_id: str,
        scan_id: str,
        radar_file: str,
        loader_result: Dict[str, Any],
        storm_polygons: List[Dict[str, Any]],
        segmentation_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create complete GeoJSON output structure."""
        
        # Extract metadata from loader result
        timestamp = loader_result.get('timestamp', 'unknown')
        radar_id = loader_result.get('radar_id', event_id.split('_')[0] if '_' in event_id else 'unknown')
        range_resolution = loader_result.get('range_resolution', 1.0)
        
        # Compute summary statistics
        total_area = sum(polygon.get('area_km2', 0) for polygon in storm_polygons)
        avg_velocity = np.mean([
            polygon.get('velocity_stats', {}).get('mean', 0)
            for polygon in storm_polygons
            if polygon.get('velocity_stats', {}).get('mean') is not None
        ]) if storm_polygons else 0
        
        # Create GeoJSON structure matching schema
        geojson = {
            "type": "FeatureCollection",
            "features": storm_polygons,
            "metadata": {
                "tornado_id": f"{event_id}_{scan_id}",
                "event_id": event_id,
                "scan_id": scan_id,
                "scan_timestamp": timestamp,
                "radar_id": radar_id,
                "processing_version": self.feature_version,
                "coordinate_system": self.coordinate_system,
                "summary": {
                    "total_storms": len(storm_polygons),
                    "total_area_km2": round(total_area, 2),
                    "avg_velocity_ms": round(avg_velocity, 2),
                    "max_velocity_ms": round(
                        max((p.get('properties', {}).get('max_velocity_ms', 0) for p in storm_polygons), default=0),
                        2
                    ),
                    "processing_timestamp": datetime.now().isoformat()
                }
            }
        }
        
        return geojson
    
    def _create_empty_geojson(
        self,
        event_id: str,
        scan_id: str,
        radar_file: str,
        loader_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create GeoJSON with no storm features (empty scan)."""
        
        radar_id = loader_result.get('radar_id', event_id.split('_')[0] if '_' in event_id else 'unknown')
        timestamp = loader_result.get('timestamp', 'unknown')
        
        return {
            "type": "FeatureCollection",
            "features": [],
            "metadata": {
                "tornado_id": f"{event_id}_{scan_id}",
                "event_id": event_id,
                "scan_id": scan_id,
                "scan_timestamp": timestamp,
                "radar_id": radar_id,
                "processing_version": self.feature_version,
                "coordinate_system": self.coordinate_system,
                "summary": {
                    "total_storms": 0,
                    "total_area_km2": 0,
                    "avg_velocity_ms": 0,
                    "max_velocity_ms": 0,
                    "processing_timestamp": datetime.now().isoformat(),
                    "note": "No storms detected - scan may be clear or below detection thresholds"
                }
            }
        }
    
    def _storm_to_geojson(
        self,
        polygon_result: Dict[str, Any],
        storm_idx: int,
        include_mask: bool = False,
        storm_mask: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Convert polygon extraction result to GeoJSON feature format."""
        
        # Extract polygon coordinates
        coordinates = polygon_result.get('polygon_coordinates', [])
        
        # Compute centroid
        centroid = polygon_result.get('centroid', {'lat': 0, 'lon': 0})
        
        # Extract features
        features = polygon_result.get('features', {})
        
        # Velocity statistics
        velocity_stats = polygon_result.get('velocity_stats', {})
        
        # Create GeoJSON feature
        feature = {
            "type": "Feature",
            "id": f"storm_{storm_idx}",
            "geometry": {
                "type": "Polygon",
                "coordinates": [coordinates]  # GeoJSON requires coordinates as array of arrays
            },
            "properties": {
                "polygon_id": f"storm_{storm_idx}",
                "area_km2": features.get('area_km2', 0),
                "perimeter_km": features.get('perimeter_km', 0),
                "circularity": features.get('circularity', 0),
                "centroid": {
                    "azimuth_deg": centroid.get('azimuth', 0),
                    "range_km": centroid.get('range', 0)
                },
                "bounding_box": features.get('bounding_box', {}),
                "extent_ratio": features.get('extent_ratio', 0),
                "velocity_stats": {
                    "mean": velocity_stats.get('mean', 0),
                    "max": velocity_stats.get('max', 0),
                    "min": velocity_stats.get('min', 0),
                    "std": velocity_stats.get('std', 0)
                },
                "reflectivity_stats": features.get('reflectivity_stats', {}),
                "risk_score": features.get('risk_score', 0),
                "confidence": features.get('confidence', 0)
            }
        }
        
        # Optionally include binary mask (base64 encoded for GeoJSON compatibility)
        if include_mask and storm_mask is not None:
            import base64
            mask_encoded = base64.b64encode(storm_mask.tobytes()).decode('utf-8')
            feature['properties']['storm_mask_b64'] = mask_encoded
            feature['properties']['mask_shape'] = list(storm_mask.shape)
        
        return feature
    
    def _storm_segment_to_geojson(
        self,
        storm: 'StormSegment',
        event_id: str,
        scan_id: str,
        include_mask: bool = False
    ) -> Dict[str, Any]:
        """Convert a StormSegment object directly to GeoJSON feature."""
        
        # Extract centroid and bbox
        centroid_y, centroid_x = storm.centroid
        y_min, x_min, y_max, x_max = storm.bbox
        
        # Extract polygon from mask using convex hull
        if storm.mask is not None:
            # Find all active pixels in storm mask
            active_pixels = np.argwhere(storm.mask)
            if len(active_pixels) > 0:
                # Get bounding box coordinates
                y_coords = active_pixels[:, 0]
                x_coords = active_pixels[:, 1]
                
                # Create a simple polygon from the bounding box
                # For more accurate polygon, use convex hull
                from scipy.spatial import ConvexHull
                hull = ConvexHull(active_pixels)
                hull_points = active_pixels[hull.vertices]
                
                # Convert to GeoJSON coordinates (close the polygon)
                coordinates = []
                for point in hull_points:
                    coordinates.append([float(point[1]), float(point[0])])  # [lon, lat] format
                coordinates.append(coordinates[0])  # Close the polygon
            else:
                coordinates = [[0, 0], [0, 0], [0, 0], [0, 0]]
        else:
            coordinates = [[0, 0], [0, 0], [0, 0], [0, 0]]
        
        # Compute features
        features = {
            'area_km2': round(storm.area * 0.001, 2),  # Convert pixels to km² (approximate)
            'perimeter_km': round(storm.area * 0.001, 2),  # Approximate
            'circularity': 0.0,
            'area_pixels': storm.area,
            'max_reflectivity_dbz': storm.max_reflectivity,
            'max_velocity_ms': storm.max_velocity,
            'velocity_vector': storm.velocity_vector
        }
        
        # Create GeoJSON feature
        feature = {
            "type": "Feature",
            "id": f"storm_{storm.storm_id}",
            "geometry": {
                "type": "Polygon",
                "coordinates": [coordinates]
            },
            "properties": {
                "polygon_id": f"storm_{storm.storm_id}",
                "storm_index": storm.storm_id,
                "area_km2": features['area_km2'],
                "perimeter_km": features['perimeter_km'],
                "circularity": features['circularity'],
                "centroid": {
                    "pixel_y": float(centroid_y),
                    "pixel_x": float(centroid_x)
                },
                "bounding_box": {
                    "y_min": int(y_min),
                    "x_min": int(x_min),
                    "y_max": int(y_max),
                    "x_max": int(x_max)
                },
                "max_reflectivity_dbz": round(storm.max_reflectivity, 1),
                "max_velocity_ms": round(storm.max_velocity, 1),
                "velocity_vector": storm.velocity_vector,
                "features": features,
                "area_pixels": storm.area
            }
        }
        
        # Optionally include binary mask
        if include_mask and storm.mask is not None:
            import base64
            mask_encoded = base64.b64encode(storm.mask.tobytes()).decode('utf-8')
            feature['properties']['storm_mask_b64'] = mask_encoded
            feature['properties']['mask_shape'] = list(storm.mask.shape)
        
        return feature
    
    def export_batch(
        self,
        events_config: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Export GeoJSON for multiple events from configuration.
        
        Args:
            events_config: Dictionary with 'events' list containing event definitions
            **kwargs: Additional arguments passed to individual export calls
            
        Returns:
            Batch export results summary
        """
        events = events_config.get('events', [])
        
        results = {
            "total": len(events),
            "success": 0,
            "failed": 0,
            "outputs": [],
            "errors": []
        }
        
        for event in events:
            radar_file = event.get('file')
            event_id = event.get('event_id', Path(radar_file).parent.name)
            
            if not radar_file or not os.path.exists(radar_file):
                results["failed"] += 1
                results["errors"].append({
                    "event_id": event_id,
                    "error": f"File not found: {radar_file}"
                })
                continue
            
            result = self.export(radar_file=radar_file, event_id=event_id, **kwargs)
            
            if result['success']:
                results["success"] += 1
                results["outputs"].append(result)
            else:
                results["failed"] += 1
                results["errors"].append(result)
        
        return results


def export_geojson_from_events_inventory(
    inventory_path: str = "experiments/training_data/events_inventory.json",
    output_base: str = "experiments/training_data/geojson",
    **kwargs
) -> Dict[str, Any]:
    """
    Convenience function to export GeoJSON for all events in inventory.
    
    Args:
        inventory_path: Path to events_inventory.json
        output_base: Base directory for GeoJSON output
        **kwargs: Additional arguments for GeoJSONExporter.export_batch()
        
    Returns:
        Batch export results
    """
    # Load events inventory
    with open(inventory_path, 'r') as f:
        inventory = json.load(f)
    
    # Create exporter
    exporter = GeoJSONExporter(output_base=output_base)
    
    # Export all events
    return exporter.export_batch(inventory, **kwargs)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Export storm polygons as GeoJSON")
    parser.add_argument("--file", type=str, help="Single radar file to process")
    parser.add_argument("--event-id", type=str, help="Event ID (e.g., KTLX_20130520)")
    parser.add_argument("--batch", action="store_true", help="Process all events from inventory")
    parser.add_argument("--output", type=str, default="experiments/training_data/geojson",
                       help="Output directory")
    parser.add_argument("--velocity-threshold", type=float, default=5.0,
                       help="Velocity threshold for storm detection (m/s)")
    parser.add_argument("--reflectivity-threshold", type=float, default=20.0,
                       help="Reflectivity threshold for precipitation (dBZ)")
    parser.add_argument("--min-storm-area", type=int, default=50,
                       help="Minimum storm area in pixels")
    
    args = parser.parse_args()
    
    if args.batch:
        # Batch mode: process all events from inventory
        print("Processing all events from inventory...")
        results = export_geojson_from_events_inventory(
            inventory_path="experiments/training_data/events_inventory.json",
            output_base=args.output,
            velocity_threshold=args.velocity_threshold,
            reflectivity_threshold=args.reflectivity_threshold,
            min_storm_area=args.min_storm_area
        )
        
        print(f"\nBatch Export Summary:")
        print(f"  Total events: {results['total']}")
        print(f"  Successful: {results['success']}")
        print(f"  Failed: {results['failed']}")
        
        if results['errors']:
            print(f"\nErrors:")
            for error in results['errors'][:10]:  # Show first 10 errors
                print(f"  - {error.get('event_id', 'unknown')}: {error.get('error', 'unknown')}")
    
    elif args.file and args.event_id:
        # Single file mode
        print(f"Processing {args.file}...")
        exporter = GeoJSONExporter(output_base=args.output)
        result = exporter.export(
            radar_file=args.file,
            event_id=args.event_id,
            velocity_threshold=args.velocity_threshold,
            reflectivity_threshold=args.reflectivity_threshold,
            min_storm_area=args.min_storm_area
        )
        
        if result['success']:
            print(f"✓ Exported to: {result['output_path']}")
            print(f"  Storms detected: {result['storm_count']}")
            print(f"  File size: {result['file_size_kb']:.1f} KB")
        else:
            print(f"✗ Failed: {result.get('error', 'unknown error')}")
    
    else:
        parser.print_help()
