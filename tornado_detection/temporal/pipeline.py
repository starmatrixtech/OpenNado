"""
Temporal radar processing pipeline.

Unified pipeline for:
1. Storm segmentation (identifying individual storm cells)
2. Temporal tracking (following storms across scans)
3. Risk assessment (identifying pre-tornado patterns)
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
from datetime import datetime

from ..segmentation import StormSegmenter, StormTracker, StormSegment, StormTrack
from ..risk_detection import RiskAssessor
from ..pipeline.standard_loader import StandardNEXRADLoader
from ..pipeline.raster_converter import PolarToRasterConverter


class TemporalRadarPipeline:
    """
    Unified pipeline for temporal storm analysis.
    
    Processes sequential radar scans to:
    1. Segment storms in each scan
    2. Track storms across time
    3. Assess tornado risk based on evolution patterns
    """
    
    def __init__(
        self,
        segmenter: Optional[StormSegmenter] = None,
        tracker: Optional[StormTracker] = None,
        risk_assessor: Optional[RiskAssessor] = None
    ):
        """
        Initialize temporal pipeline.
        
        Args:
            segmenter: Storm segmenter (creates default if None)
            tracker: Storm tracker (creates default if None)
            risk_assessor: Risk assessor (creates default if None)
        """
        self.segmenter = segmenter or StormSegmenter()
        self.tracker = tracker or StormTracker()
        self.risk_assessor = risk_assessor or RiskAssessor()
        
        # Pipeline state
        self._scan_index = 0
        self._all_tracks: List[StormTrack] = []
    
    def process_scan(
        self,
        radar_file: str,
        reflectivity: np.ndarray,
        velocity: np.ndarray,
        timestamp: Optional[float] = None
    ) -> Dict:
        """
        Process a single radar scan through the pipeline.
        
        Args:
            radar_file: Path to radar file
            reflectivity: 2D array (256×256) of reflectivity values
            velocity: 2D array (256×256) of velocity values
            timestamp: Scan timestamp
            
        Returns:
            Dictionary with:
            - 'segments': List of StormSegment objects
            - 'tracks': List of StormTrack objects
            - 'risk_assessments': Risk scores for each track
        """
        # Step 1: Segment storms in current scan
        segments = self.segmenter.segment(
            reflectivity=reflectivity,
            velocity=velocity,
            timestamp=timestamp,
            radar_file=radar_file
        )
        
        # Step 2: Track storms across time
        tracks = self.tracker.track(segments, timestamp=timestamp)
        
        # Step 3: Assess risk for each track
        risk_assessments = {}
        for track in tracks:
            risk = self.risk_assessor.assess_risk(track)
            risk_assessments[track.track_id] = risk
        
        self._scan_index += 1
        
        return {
            'segments': segments,
            'tracks': tracks,
            'risk_assessments': risk_assessments,
            'scan_index': self._scan_index,
        }
    
    def process_sequence(
        self,
        radar_files: List[str],
        timestamps: Optional[List[float]] = None
    ) -> Dict:
        """
        Process a sequence of radar scans.
        
        Args:
            radar_files: List of radar file paths
            timestamps: Optional list of timestamps
            
        Returns:
            Dictionary with:
            - 'all_segments': List of all segments across all scans
            - 'all_tracks': List of all storm tracks
            - 'risk_timeline': Risk assessments over time
        """
        all_segments = []
        all_tracks = []
        risk_timeline = []
        
        for i, radar_file in enumerate(radar_files):
            timestamp = timestamps[i] if timestamps else None
            
            # Load radar data
            loader = StandardNEXRADLoader()
            result = loader.load_and_analyze(radar_file)
            
            # Get reflectivity and velocity from best sweep
            # Note: This assumes raster data is available
            # For now, we'll use the velocity field directly
            velocities = result['velocities']
            
            # Create dummy reflectivity (using velocity magnitude as proxy)
            reflectivity = np.abs(velocities) + 20  # Approximate conversion
            
            # Process scan
            scan_result = self.process_scan(
                radar_file=radar_file,
                reflectivity=reflectivity,
                velocity=velocities,
                timestamp=timestamp
            )
            
            all_segments.extend(scan_result['segments'])
            all_tracks.extend(scan_result['tracks'])
            risk_timeline.append({
                'scan_index': self._scan_index,
                'timestamp': timestamp,
                'risk_assessments': scan_result['risk_assessments'],
            })
        
        return {
            'all_segments': all_segments,
            'all_tracks': all_tracks,
            'risk_timeline': risk_timeline,
            'num_scans': len(radar_files),
        }
    
    def load_and_process_sequence(
        self,
        radar_files: List[str],
        use_standard_loader: bool = True
    ) -> Dict:
        """
        Load radar files and process as sequence.
        
        Args:
            radar_files: List of radar file paths
            use_standard_loader: Use StandardNEXRADLoader (recommended)
            
        Returns:
            Processed sequence results
        """
        if use_standard_loader:
            return self._process_with_standard_loader(radar_files)
        else:
            return self.process_sequence(radar_files)
    
    def _process_with_standard_loader(self, radar_files: List[str]) -> Dict:
        """
        Process sequence using StandardNEXRADLoader.
        """
        all_segments = []
        all_tracks = []
        risk_timeline = []
        
        loader = StandardNEXRADLoader()
        converter = PolarToRasterConverter(target_size=256)
        
        for radar_file in radar_files:
            # Load radar data
            result = loader.load_and_analyze(radar_file)
            
            # Get velocity field
            velocities = result['velocities']
            azimuths = result['azimuths']
            range_gates = result['range_gates']
            
            # Convert to raster if needed
            if velocities.ndim == 2:
                velocity_raster = velocities
            else:
                raster_result = converter.convert(
                    azimuths=azimuths,
                    velocities=velocities,
                    range_gates=range_gates,
                    features=['velocity']
                )
                velocity_raster = raster_result['samples'][0][0]
            
            # Create dummy reflectivity
            reflectivity = np.abs(velocity_raster) + 20
            
            # Process scan
            scan_result = self.process_scan(
                radar_file=radar_file,
                reflectivity=reflectivity,
                velocity=velocity_raster,
                timestamp=None  # Would need to extract from file
            )
            
            all_segments.extend(scan_result['segments'])
            all_tracks.extend(scan_result['tracks'])
            risk_timeline.append({
                'scan_index': self._scan_index,
                'risk_assessments': scan_result['risk_assessments'],
            })
        
        return {
            'all_segments': all_segments,
            'all_tracks': all_tracks,
            'risk_timeline': risk_timeline,
            'num_scans': len(radar_files),
        }
    
    def get_high_risk_tracks(self, threshold: float = 0.7) -> List[Tuple[StormTrack, float]]:
        """
        Get all tracks with risk score above threshold.
        
        Args:
            threshold: Minimum risk score (default 0.7 = HIGH risk)
            
        Returns:
            List of (track, risk_score) tuples
        """
        high_risk = []
        
        for track in self.tracker.get_all_tracks():
            risk = self.risk_assessor.assess_risk(track)
            if risk['total_risk'] >= threshold:
                high_risk.append((track, risk['total_risk']))
        
        return sorted(high_risk, key=lambda x: x[1], reverse=True)
    
    def reset(self) -> None:
        """Reset pipeline state for new sequence."""
        self.segmenter = StormSegmenter()
        self.tracker = StormTracker()
        self.risk_assessor = RiskAssessor()
        self._scan_index = 0
        self._all_tracks = []
