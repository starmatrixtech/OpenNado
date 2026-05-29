"""
GeoJSON Pipeline Runner for Storm Polygon Training Data Generation

Orchestrates end-to-end GeoJSON export from NEXRAD scans.
Processes events from inventory, manages progress, and generates reports.

Usage:
    python tornado_detection/pipeline/geojson_pipeline.py --batch
    python tornado_detection/pipeline/geojson_pipeline.py --file <radar_file> --event-id <event_id>
"""

import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

from tornado_detection.segmentation.geojson_exporter import GeoJSONExporter


class GeoJSONPipelineRunner:
    """
    Orchestrates GeoJSON export pipeline for storm segmentation training data.
    
    Handles batch processing, progress tracking, error recovery, and report generation.
    """
    
    def __init__(
        self,
        inventory_path: str = "experiments/training_data/events_inventory.json",
        output_base: str = "experiments/training_data/geojson",
        log_file: Optional[str] = None
    ):
        """
        Initialize pipeline runner.
        
        Args:
            inventory_path: Path to events_inventory.json
            output_base: Base directory for GeoJSON output
            log_file: Optional path for detailed processing log
        """
        self.inventory_path = Path(inventory_path)
        self.output_base = Path(output_base)
        self.log_file = Path(log_file) if log_file else None
        self.exporter = GeoJSONExporter(output_base=str(output_base))
        
        # Statistics
        self.stats = {
            "total": 0,
            "processed": 0,
            "success": 0,
            "failed": 0,
            "skipped": 0,
            "start_time": None,
            "end_time": None,
            "total_storms": 0,
            "total_output_size_mb": 0
        }
        
    def load_inventory(self) -> Dict[str, Any]:
        """Load events inventory from JSON file."""
        if not self.inventory_path.exists():
            raise FileNotFoundError(f"Inventory file not found: {self.inventory_path}")
        
        with open(self.inventory_path, 'r') as f:
            inventory = json.load(f)
        
        return inventory
    
    def run_single(
        self,
        radar_file: str,
        event_id: str,
        scan_id: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Process a single NEXRAD scan.
        
        Args:
            radar_file: Path to radar file
            event_id: Event identifier
            scan_id: Scan identifier (optional)
            **kwargs: Additional arguments for GeoJSONExporter.export()
            
        Returns:
            Export result dictionary
        """
        # Validate file exists
        if not os.path.exists(radar_file):
            return {
                "success": False,
                "error": f"File not found: {radar_file}",
                "radar_file": radar_file,
                "event_id": event_id
            }
        
        # Log start
        self._log(f"Processing: {event_id}/{scan_id or Path(radar_file).stem}")
        
        # Process
        start = time.time()
        result = self.exporter.export(
            radar_file=radar_file,
            event_id=event_id,
            scan_id=scan_id,
            **kwargs
        )
        result['processing_time_sec'] = round(time.time() - start, 2)
        
        # Update stats
        self.stats["processed"] += 1
        if result['success']:
            self.stats["success"] += 1
            self.stats["total_storms"] += result.get('storm_count', 0)
            self.stats["total_output_size_mb"] += result.get('file_size_kb', 0) / 1024
        else:
            self.stats["failed"] += 1
        
        # Log result
        if result['success']:
            self._log(f"  ✓ Success: {result['storm_count']} storms, {result['file_size_kb']:.1f} KB")
        else:
            self._log(f"  ✗ Failed: {result.get('error', 'unknown')}")
        
        return result
    
    def run_batch(
        self,
        events: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Process multiple events from inventory or provided list.
        
        Args:
            events: Optional list of event dictionaries (defaults to inventory)
            **kwargs: Additional arguments for GeoJSONExporter.export()
            
        Returns:
            Batch processing results summary
        """
        # Load inventory if events not provided
        if events is None:
            inventory = self.load_inventory()
            events = inventory.get('events', [])
        
        # Initialize stats
        self.stats["total"] = len(events)
        self.stats["start_time"] = datetime.now().isoformat()
        self.stats["processed"] = 0
        self.stats["success"] = 0
        self.stats["failed"] = 0
        self.stats["skipped"] = 0
        self.stats["total_storms"] = 0
        self.stats["total_output_size_mb"] = 0
        
        self._log(f"\n{'='*60}")
        self._log(f"GeoJSON Pipeline Batch Processing")
        self._log(f"{'='*60}")
        self._log(f"Total events: {self.stats['total']}")
        self._log(f"Output directory: {self.output_base}")
        self._log(f"{'='*60}\n")
        
        # Create output directory
        self.output_base.mkdir(parents=True, exist_ok=True)
        
        # Process each event
        results = []
        for idx, event in enumerate(events):
            event_id = event.get('event_id', f"event_{idx}")
            radar_file = event.get('file')
            scan_id = event.get('scan_id')
            
            # Skip if no file specified
            if not radar_file:
                self._log(f"⊘ Skipped {event_id}: No file specified")
                self.stats["skipped"] += 1
                continue
            
            # Process
            result = self.run_single(
                radar_file=radar_file,
                event_id=event_id,
                scan_id=scan_id,
                **kwargs
            )
            result['event_index'] = idx
            results.append(result)
        
        # Finalize stats
        self.stats["end_time"] = datetime.now().isoformat()
        self.stats["total_output_size_mb"] = round(self.stats["total_output_size_mb"], 2)
        
        # Generate report
        report = self._generate_batch_report(results)
        
        return report
    
    def _generate_batch_report(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate batch processing report."""
        
        # Calculate success rate
        success_rate = (self.stats["success"] / self.stats["total"] * 100) if self.stats["total"] > 0 else 0
        
        # Build report
        report = {
            "summary": {
                "total_events": self.stats["total"],
                "processed": self.stats["processed"],
                "successful": self.stats["success"],
                "failed": self.stats["failed"],
                "skipped": self.stats["skipped"],
                "success_rate_pct": round(success_rate, 1),
                "total_storms_detected": self.stats["total_storms"],
                "total_output_size_mb": self.stats["total_output_size_mb"],
                "start_time": self.stats["start_time"],
                "end_time": self.stats["end_time"]
            },
            "outputs": [r for r in results if r.get('success')],
            "errors": [r for r in results if not r.get('success')],
            "output_directory": str(self.output_base),
            "timestamp": datetime.now().isoformat()
        }
        
        # Save report
        report_path = self.output_base / "batch_processing_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Print summary
        self._log(f"\n{'='*60}")
        self._log(f"BATCH PROCESSING COMPLETE")
        self._log(f"{'='*60}")
        self._log(f"Total: {self.stats['total']} | "
                 f"Success: {self.stats['success']} | "
                 f"Failed: {self.stats['failed']} | "
                 f"Skipped: {self.stats['skipped']}")
        self._log(f"Success rate: {success_rate:.1f}%")
        self._log(f"Storms detected: {self.stats['total_storms']}")
        self._log(f"Output size: {self.stats['total_output_size_mb']:.2f} MB")
        self._log(f"Report saved: {report_path}")
        self._log(f"{'='*60}\n")
        
        return report
    
    def _log(self, message: str):
        """Log message to console and optionally to file."""
        print(message)
        
        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(message + "\n")


def main():
    """Main entry point for CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="GeoJSON Pipeline - Export storm polygons as GeoJSON training data"
    )
    parser.add_argument("--file", type=str, help="Single radar file to process")
    parser.add_argument("--event-id", type=str, help="Event ID (e.g., KTLX_20130520)")
    parser.add_argument("--scan-id", type=str, help="Scan ID (optional)")
    parser.add_argument("--batch", action="store_true", help="Process all events from inventory")
    parser.add_argument("--inventory", type=str,
                       default="experiments/training_data/events_inventory.json",
                       help="Path to events inventory JSON")
    parser.add_argument("--output", type=str,
                       default="experiments/training_data/geojson",
                       help="Output directory")
    parser.add_argument("--velocity-threshold", type=float, default=5.0,
                       help="Velocity threshold for storm detection (m/s)")
    parser.add_argument("--reflectivity-threshold", type=float, default=20.0,
                       help="Reflectivity threshold for precipitation (dBZ)")
    parser.add_argument("--min-storm-area", type=int, default=50,
                       help="Minimum storm area in pixels")
    parser.add_argument("--log", type=str, help="Optional log file path")
    
    args = parser.parse_args()
    
    # Create runner
    runner = GeoJSONPipelineRunner(
        inventory_path=args.inventory,
        output_base=args.output,
        log_file=args.log
    )
    
    if args.batch:
        # Batch mode
        report = runner.run_batch(
            velocity_threshold=args.velocity_threshold,
            reflectivity_threshold=args.reflectivity_threshold,
            min_storm_area=args.min_storm_area
        )
        
        # Exit with error if any failures
        sys.exit(0 if report['summary']['failed'] == 0 else 1)
    
    elif args.file and args.event_id:
        # Single file mode
        result = runner.run_single(
            radar_file=args.file,
            event_id=args.event_id,
            scan_id=args.scan_id,
            velocity_threshold=args.velocity_threshold,
            reflectivity_threshold=args.reflectivity_threshold,
            min_storm_area=args.min_storm_area
        )
        
        if result['success']:
            print(f"\n✓ Output: {result['output_path']}")
            sys.exit(0)
        else:
            print(f"\n✗ Error: {result.get('error', 'unknown')}")
            sys.exit(1)
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
