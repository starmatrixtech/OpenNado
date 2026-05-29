#!/usr/bin/env python3
"""
Unified NEXRAD Download Manager

This script consolidates all NEXRAD download logic into a single script that:
1. Uses S3 list_objects_v2 with UNSIGNED signature (no sign request)
2. Maintains a unified index of available files
3. Provides intelligent timestamp matching within a time window
4. Handles both compressed (.gz) and uncompressed (.V06) files
5. Auto-decompresses .gz files when requested

S3 Bucket: unidata-nexrad-level2 (public, no authentication required)
URL: https://unidata-nexrad-level2.s3.amazonaws.com/index.html#YYYY/MM/DD/RADAR_ID/

Usage:
    # Download specific timestamp
    python nexrad_manager.py --radar KTLX --year 2013 --month 5 --day 20 --hour 19 --minute 55 --decompress
    
    # Download and build index
    python nexrad_manager.py --build-index --year 2013
    
    # Check availability
    python nexrad_manager.py --radar KTLX --year 2013 --month 5 --day 20 --hour 19 --minute 55 --check
"""

import argparse
import boto3
import gzip
import json
import os
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from botocore.config import Config
from botocore import UNSIGNED


# Constants
S3_BUCKET = "unidata-nexrad-level2"
S3_REGION = "us-east-1"
DEFAULT_DATA_DIR = "data/nexrad"
INDEX_FILE = "nexrad_index.json"
TIME_WINDOW_MINUTES = 15  # Search within 15 minutes of target timestamp


def create_s3_client():
    """Create S3 client with UNSIGNED signature (no sign request)."""
    return boto3.client(
        "s3",
        config=Config(signature_version=UNSIGNED),
        region_name=S3_REGION,
    )


def build_s3_index(
    year: Optional[int] = None,
    month: Optional[int] = None,
    radar: Optional[str] = None,
    data_dir: str = DEFAULT_DATA_DIR,
) -> Dict:
    """
    Build or update the S3 index by listing available files.
    
    Args:
        year: Filter by year (optional)
        month: Filter by month (optional)
        radar: Filter by radar ID (optional)
        data_dir: Base data directory
    
    Returns:
        Index dictionary with metadata and file list
    """
    s3 = create_s3_client()
    index = {
        "metadata": {
            "created": datetime.now().isoformat(),
            "bucket": S3_BUCKET,
            "total_keys": 0,
        },
        "files": [],
    }
    
    prefix = ""
    if year:
        prefix += f"{year:04d}/"
        if month:
            prefix += f"{month:02d}/"
            if radar:
                prefix += f"{radar}/"
    
    print(f"Building index with prefix: {prefix or '(root)'}")
    
    # Use list_objects_v2 with pagination
    paginator = s3.get_paginator("list_objects_v2")
    page_count = 0
    
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
        page_count += 1
        if page_count % 10 == 0:
            print(f"  Processed {page_count} pages...")
        
        if "Contents" in page:
            for obj in page["Contents"]:
                key = obj["Key"]
                # Only include NEXRAD files
                if key.endswith((".V06", ".gz")) and "/" in key:
                    parts = key.split("/")
                    if len(parts) >= 4:
                        file_year = int(parts[0])
                        file_month = int(parts[1])
                        file_radar = parts[3]
                        
                        # Apply filters
                        if year and file_year != year:
                            continue
                        if month and file_month != month:
                            continue
                        if radar and file_radar != radar:
                            continue
                        
                        index["files"].append({
                            "key": key,
                            "year": file_year,
                            "month": file_month,
                            "radar": file_radar,
                            "size": obj["Size"],
                            "last_modified": obj["LastModified"].isoformat(),
                        })
    
    index["metadata"]["total_keys"] = len(index["files"])
    index["metadata"]["pages_scanned"] = page_count
    
    # Save index
    index_path = Path(data_dir) / INDEX_FILE
    index_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    
    print(f"✓ Index saved to {index_path}")
    print(f"  Total files: {index['metadata']['total_keys']}")
    print(f"  Pages scanned: {page_count}")
    
    return index


def load_s3_index(data_dir: str = DEFAULT_DATA_DIR) -> Dict:
    """Load the S3 index from disk."""
    index_path = Path(data_dir) / INDEX_FILE
    
    if not index_path.exists():
        print(f"Index not found at {index_path}. Building new index...")
        return build_s3_index(data_dir=data_dir)
    
    with open(index_path, "r") as f:
        index = json.load(f)
    
    # Check if index is older than 7 days
    created = datetime.fromisoformat(index["metadata"]["created"])
    if datetime.now() - created > timedelta(days=7):
        print(f"Index is {datetime.now() - created} old. Consider rebuilding with --build-index")
    
    return index


def find_closest_file(
    s3: boto3.client,
    radar: str,
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    max_window_minutes: int = TIME_WINDOW_MINUTES,
) -> Optional[str]:
    """
    Find the closest file to the target timestamp using list_objects_v2.
    
    Args:
        s3: S3 client
        radar: Radar ID (e.g., KTLX)
        year, month, day, hour, minute: Target timestamp
        max_window_minutes: Maximum time difference to consider
    
    Returns:
        S3 key of closest file, or None if not found
    """
    target_dt = datetime(year, month, day, hour, minute)
    prefix = f"{year:04d}/{month:02d}/{day:02d}/{radar}/"
    
    print(f"Searching for files with prefix: {prefix}")
    
    # List all files for this date/radar
    response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix, MaxKeys=1000)
    
    if "Contents" not in response:
        print(f"No files found for {radar} on {year}-{month:02d}-{day:02d}")
        return None
    
    # Parse timestamps and find closest
    candidates = []
    for obj in response["Contents"]:
        key = obj["Key"]
        # Extract timestamp from filename: RADAXYYYYMMDD_HHMMSS_V06[.gz]
        try:
            filename = key.split("/")[-1]
            # Parse: KTLX20130520_195527_V06 or KTLX20130520_195527_V06.gz
            parts = filename.replace(".gz", "").split("_")
            if len(parts) >= 2:
                date_part = parts[0][-8:]  # YYYYMMDD
                time_part = parts[1][:6]    # HHMMSS
                
                file_dt = datetime(
                    int(date_part[:4]),
                    int(date_part[4:6]),
                    int(date_part[6:8]),
                    int(time_part[:2]),
                    int(time_part[2:4]),
                    int(time_part[4:6]),
                )
                
                diff_minutes = abs((file_dt - target_dt).total_seconds()) / 60
                if diff_minutes <= max_window_minutes:
                    candidates.append((key, file_dt, diff_minutes))
        except (ValueError, IndexError):
            continue
    
    if not candidates:
        print(f"No files found within {max_window_minutes} minutes of {target_dt}")
        return None
    
    # Sort by time difference
    candidates.sort(key=lambda x: x[2])
    closest = candidates[0]
    
    print(f"Found {len(candidates)} candidates within {max_window_minutes} minutes")
    print(f"Closest: {closest[0]} (difference: {closest[2]:.1f} minutes)")
    
    return closest[0]


def download_file(
    s3: boto3.client,
    key: str,
    dest_path: Path,
    decompress: bool = False,
) -> Path:
    """
    Download a file from S3.
    
    Args:
        s3: S3 client
        key: S3 object key
        dest_path: Local destination path (should include .gz if downloading .gz file)
        decompress: Whether to decompress .gz files
    
    Returns:
        Path to downloaded file (decompressed path if decompress=True)
    """
    try:
        # Create destination directory
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Download
        print(f"Downloading {key} to {dest_path}")
        s3.download_file(S3_BUCKET, key, str(dest_path))
        
        # Decompress if requested and file is .gz
        if decompress and key.endswith(".gz"):
            print(f"Decompressing {dest_path}")
            decompressed_path = dest_path.with_suffix("")  # Remove .gz extension
            
            with gzip.open(dest_path, "rb") as f_in:
                with open(decompressed_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            
            # Remove compressed file
            dest_path.unlink()
            print(f"✓ Decompressed to {decompressed_path}")
            return decompressed_path
        
        print(f"✓ Download complete: {dest_path}")
        return dest_path
        
    except Exception as e:
        print(f"✗ Error downloading {key}: {e}")
        raise


def download_nexrad(
    radar: str,
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    data_dir: str = DEFAULT_DATA_DIR,
    decompress: bool = False,
    check_only: bool = False,
) -> Optional[Path]:
    """
    Download a NEXRAD file closest to the specified timestamp.
    
    Args:
        radar: Radar ID (e.g., KTLX)
        year, month, day, hour, minute: Target timestamp (UTC)
        data_dir: Base data directory
        decompress: Whether to decompress .gz files
        check_only: Only check availability, don't download
    
    Returns:
        Path to downloaded file, or None if not found
    """
    s3 = create_s3_client()
    
    # Find closest file
    key = find_closest_file(s3, radar, year, month, day, hour, minute)
    
    if not key:
        return None
    
    # Check only mode
    if check_only:
        print(f"\n✓ File available: {key}")
        return None
    
    # Create destination path
    # Use the actual S3 key filename
    s3_filename = key.split("/")[-1]
    dest_dir = Path(data_dir) / "events" / f"{radar}_{year}{month:02d}{day:02d}"
    
    # Download to temporary path with .gz if we'll decompress
    if decompress and key.endswith(".gz"):
        dest_path = dest_dir / s3_filename  # Keep .gz for download
    else:
        dest_path = dest_dir / s3_filename.replace(".gz", "")
    
    # Download
    try:
        final_path = download_file(s3, key, dest_path, decompress)
        return final_path
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Unified NEXRAD Download Manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download Moore, OK tornado (May 20, 2013, 19:55 UTC)
    python nexrad_manager.py --radar KTLX --year 2013 --month 5 --day 20 --hour 19 --minute 55 --decompress
    
    # Download El Reno tornado (May 31, 2013, 23:00 UTC)
    python nexrad_manager.py --radar KTLX --year 2013 --month 5 --day 31 --hour 23 --minute 0 --decompress
    
    # Check availability without downloading
    python nexrad_manager.py --radar KTLX --year 2013 --month 5 --day 20 --hour 19 --minute 55 --check
    
    # Build index for year 2013
    python nexrad_manager.py --build-index --year 2013
    
    # Build full index
    python nexrad_manager.py --build-index
        """,
    )
    
    # Download arguments
    parser.add_argument("--radar", type=str, help="Radar ID (e.g., KTLX)")
    parser.add_argument("--year", type=int, help="Year (UTC)")
    parser.add_argument("--month", type=int, help="Month (UTC)")
    parser.add_argument("--day", type=int, help="Day (UTC)")
    parser.add_argument("--hour", type=int, help="Hour (UTC)")
    parser.add_argument("--minute", type=int, help="Minute (UTC)")
    parser.add_argument("--decompress", action="store_true", help="Decompress .gz files")
    parser.add_argument("--check", action="store_true", help="Check availability only")
    
    # Index arguments
    parser.add_argument("--build-index", action="store_true", help="Build/update S3 index")
    parser.add_argument("--index-year", type=int, help="Filter index by year")
    parser.add_argument("--index-month", type=int, help="Filter index by month")
    parser.add_argument("--index-radar", type=str, help="Filter index by radar")
    
    # Other arguments
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="Data directory")
    
    args = parser.parse_args()
    
    # Build index
    if args.build_index:
        index = build_s3_index(
            year=args.index_year,
            month=args.index_month,
            radar=args.index_radar,
            data_dir=args.data_dir,
        )
        return
    
    # Download or check
    if args.radar is not None and args.year is not None and args.month is not None and args.day is not None and args.hour is not None and args.minute is not None:
        result = download_nexrad(
            radar=args.radar,
            year=args.year,
            month=args.month,
            day=args.day,
            hour=args.hour,
            minute=args.minute,
            data_dir=args.data_dir,
            decompress=args.decompress,
            check_only=args.check,
        )
        
        if result:
            print(f"\n✓ Downloaded to: {result}")
        elif not args.check:
            print("\n✗ Download failed")
            sys.exit(1)
        return
    
    # Show help if no arguments
    parser.print_help()


if __name__ == "__main__":
    main()
