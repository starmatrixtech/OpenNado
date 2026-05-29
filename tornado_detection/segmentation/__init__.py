"""
Storm segmentation and tracking module.

Provides tools for:
1. Segmenting radar imagery into individual storm cells (DBSCAN clustering)
2. Tracking storms across sequential radar scans (Hungarian matching)
3. Maintaining storm identity and motion history over time
"""

from .models import StormSegment, StormTrack
from .storm_segmenter import StormSegmenter
from .storm_tracker import StormTracker

__all__ = [
    'StormSegment',
    'StormTrack', 
    'StormSegmenter',
    'StormTracker',
]
