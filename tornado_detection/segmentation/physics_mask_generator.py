"""
Physics-Based Mask Generator for U-Net Segmentation.

Generates spatial 256x256 masks from physics-based tornado detection
algorithms that operate directly on raster grids. Replaces the old
reflectivity-threshold masks with physically meaningful rotation/storm
structure masks.

Mask types:
  - velocity_couplet: Rotation zone from inbound/outbound velocity pair
  - hook_echo: Hook-shaped reflectivity region
  - bwer: Bounded weak echo region (updraft)
  - combined: Weighted blend of all three signatures

For tornado events: masks highlight rotation zones.
For non-tornado events: near-zero masks (no physics signatures detected).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

# Sentinel for invalid/missing data
_INVALID = -9999.0
_FILL_NAN = float('nan')


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PhysicsMaskConfig:
    """Configuration for physics-based mask generation."""

    # --- Grid geometry ---
    grid_size: int = 256
    range_max_km: float = 100.0

    # --- Velocity couplet ---
    couplet_vel_threshold: float = 20.0       # min |v_in - v_out| in m/s
    couplet_max_sep_pixels: int = 12           # max separation between extrema
    couplet_min_sep_pixels: int = 3            # min separation (avoid noise)
    couplet_search_window: int = 40            # sliding window size
    couplet_sigma_pixels: float = 8.0          # Gaussian width
    couplet_elongation: float = 1.8            # anisotropic ratio
    couplet_weight: float = 0.55

    # --- Hook echo ---
    hook_reflectivity_threshold: float = 40.0  # storm core min dBZ
    hook_wrap_angle_min: float = 30.0          # min hook wrap (degrees)
    hook_rdb_min: float = 10.0                # min reflectivity contrast
    hook_sigma_pixels: float = 12.0
    hook_weight: float = 0.25

    # --- BWER ---
    bwer_weak_max_dbz: float = 20.0           # max reflectivity in weak region
    bwer_strong_min_dbz: float = 35.0         # min reflectivity in surrounding
    bwer_contrast_min: float = 15.0           # min contrast
    bwer_sigma_pixels: float = 10.0
    bwer_weight: float = 0.20

    # --- General ---
    background_noise_std: float = 0.002


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PhysicsMaskResult:
    """Result of physics-based mask generation."""

    velocity_couplet_mask: np.ndarray  # (256, 256), 0-1
    hook_echo_mask: np.ndarray         # (256, 256), 0-1
    bwer_mask: np.ndarray              # (256, 256), 0-1
    combined_mask: np.ndarray          # (256, 256), 0-1

    couplet_detected: bool = False
    hook_detected: bool = False
    bwer_detected: bool = False

    couplet_center: Optional[tuple] = None  # (row, col)
    hook_center: Optional[tuple] = None
    bwer_center: Optional[tuple] = None

    couplet_strength: float = 0.0
    hook_strength: float = 0.0
    bwer_strength: float = 0.0

    def to_dict(self) -> dict:
        return {
            "couplet_detected": self.couplet_detected,
            "hook_detected": self.hook_detected,
            "bwer_detected": self.bwer_detected,
            "couplet_center": self.couplet_center,
            "hook_center": self.hook_center,
            "bwer_center": self.bwer_center,
            "couplet_strength": self.couplet_strength,
            "hook_strength": self.hook_strength,
            "bwer_strength": self.bwer_strength,
        }


# ---------------------------------------------------------------------------
# Helper: Gaussian masks
# ---------------------------------------------------------------------------

def _gaussian_2d(size: int, center: tuple, sigma: float) -> np.ndarray:
    """Isotropic 2D Gaussian heatmap."""
    y, x = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    cy, cx = center
    dist_sq = (x - cx) ** 2 + (y - cy) ** 2
    return np.exp(-dist_sq / (2 * sigma ** 2))


def _anisotropic_gaussian_2d(
    size: int, center: tuple, sigma: float,
    angle_rad: float, elongation: float
) -> np.ndarray:
    """
    Anisotropic Gaussian elongated along `angle_rad` (radians, 0 = east,
    CCW). `elongation` > 1 stretches along the angle direction.
    """
    y, x = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    dy = y - center[0]
    dx = x - center[1]

    # Rotate into (parallel, perp) frame
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    r_par = dx * cos_a + dy * sin_a
    r_perp = -dx * sin_a + dy * cos_a

    sigma_par = sigma * elongation
    sigma_perp = sigma / elongation

    return np.exp(
        -(r_par ** 2) / (2 * sigma_par ** 2)
        - (r_perp ** 2) / (2 * sigma_perp ** 2)
    )


def _pixel_to_km_offset(pixel: int, grid_size: int, range_max_km: float) -> float:
    """Convert a pixel coordinate to km offset from radar center."""
    return (pixel - grid_size / 2) * (2 * range_max_km) / grid_size


# ---------------------------------------------------------------------------
# Velocity Couplet Detection
# ---------------------------------------------------------------------------

def _detect_velocity_couplet(
    velocity: np.ndarray, cfg: PhysicsMaskConfig
) -> tuple[np.ndarray, tuple, float]:
    """
    Detect velocity couplets on a 256x256 velocity grid.

    Algorithm:
    1. Mask out invalid data (NaN or sentinel values)
    2. Sliding window search for adjacent positive/negative maxima
    3. Score by velocity difference and separation
    4. Return Gaussian mask centered on best couplet

    Returns:
        (mask, center_pixel, strength)
    """
    n = cfg.grid_size
    # Handle both NaN and sentinel (-9999) as invalid
    valid = (~np.isnan(velocity)) & (velocity > _INVALID / 2)
    vel = np.where(valid, velocity, 0.0)

    best_score = 0.0
    best_center = None
    best_angle = 0.0

    # Sliding window search
    window = cfg.couplet_search_window
    step = max(window // 4, 8)

    for r_start in range(0, n - window, step):
        for c_start in range(0, n - window, step):
            patch = vel[r_start:r_start + window, c_start:c_start + window]
            valid_patch = valid[r_start:r_start + window, c_start:c_start + window]

            if not np.any(valid_patch):
                continue

            # Find max positive and max negative in the patch
            pos_vals = np.where(valid_patch & (patch > 3.0), patch, -np.inf)
            neg_vals = np.where(valid_patch & (patch < -3.0), patch, np.inf)

            max_pos = np.max(pos_vals)
            min_neg = np.min(neg_vals)

            if np.isinf(max_pos) or np.isinf(min_neg):
                continue

            vel_diff = max_pos - min_neg

            if vel_diff < cfg.couplet_vel_threshold:
                continue

            # Find locations of extrema
            pos_loc = np.unravel_index(np.argmax(pos_vals), pos_vals.shape)
            neg_loc = np.unravel_index(np.argmin(neg_vals), neg_vals.shape)

            # Global coordinates
            pos_r, pos_c = pos_loc[0] + r_start, pos_loc[1] + c_start
            neg_r, neg_c = neg_loc[0] + r_start, neg_loc[1] + c_start

            # Check separation
            sep = np.sqrt((pos_r - neg_r) ** 2 + (pos_c - neg_c) ** 2)
            if sep < cfg.couplet_min_sep_pixels or sep > cfg.couplet_max_sep_pixels:
                continue

            # Score: velocity difference / separation (closer + stronger = better)
            score = vel_diff / (sep + 1.0)

            if score > best_score:
                best_score = score
                best_center = ((pos_r + neg_r) // 2, (pos_c + neg_c) // 2)
                # Angle from negative to positive (rotation axis)
                best_angle = np.arctan2(neg_r - pos_r, neg_c - pos_c)

    if best_center is None or best_score < 1.0:
        return np.zeros((n, n)), None, 0.0

    # Normalized strength: 0-1 based on velocity difference
    vel_diff = best_score * (
        np.sqrt(
            (best_center[0] - best_center[0]) ** 2
            + (best_center[1] - best_center[1]) ** 2
        ) + 1.0
    )
    strength = min(vel_diff / 50.0, 1.0)  # normalize: 50 m/s = max strength

    # Create anisotropic mask elongated along the rotation axis
    mask = _anisotropic_gaussian_2d(
        size=n,
        center=best_center,
        sigma=cfg.couplet_sigma_pixels,
        angle_rad=best_angle,
        elongation=cfg.couplet_elongation,
    )
    mask *= strength

    return mask, best_center, strength


# ---------------------------------------------------------------------------
# Hook Echo Detection
# ---------------------------------------------------------------------------

def _detect_hook_echo(
    reflectivity: np.ndarray, cfg: PhysicsMaskConfig
) -> tuple[np.ndarray, tuple, float]:
    """
    Detect hook echo patterns on a 256x256 reflectivity grid.

    Algorithm:
    1. Find storm cores (reflectivity > threshold)
    2. For each core, analyze azimuthal reflectivity distribution
    3. Look for a sector with high reflectivity wrapping around the core
    4. Score by wrap angle and reflectivity contrast

    Returns:
        (mask, center_pixel, strength)
    """
    n = cfg.grid_size
    # Handle both NaN and sentinel (-9999) as invalid
    valid = (~np.isnan(reflectivity)) & (reflectivity > _INVALID / 2)
    refl = np.where(valid, reflectivity, 0.0)

    # Threshold for storm detection
    storm_mask = refl > cfg.hook_reflectivity_threshold

    if not np.any(storm_mask):
        return np.zeros((n, n)), None, 0.0

    # Label connected storm regions
    labeled, n_features = ndimage.label(storm_mask)

    best_score = 0.0
    best_center = None
    best_hook_center = None

    for region_id in range(1, n_features + 1):
        region_mask = labeled == region_id
        region_pixels = np.argwhere(region_mask)

        if len(region_pixels) < 50:
            continue  # too small

        # Region centroid
        centroid_r = np.mean(region_pixels[:, 0])
        centroid_c = np.mean(region_pixels[:, 1])

        # Define analysis ring around centroid
        inner_r = 10
        outer_r = 35

        # Create polar grid around centroid
        y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        dx = x - centroid_c
        dy = -(y - centroid_r)  # flip y so angle increases CCW from north
        dist = np.sqrt(dx ** 2 + dy ** 2)
        angle = np.arctan2(dy, dx)  # -pi to pi

        # Analysis ring mask
        ring_mask = (dist >= inner_r) & (dist <= outer_r) & valid

        if not np.any(ring_mask):
            continue

        # Divide ring into azimuthal sectors (12 sectors = 30 degrees each)
        n_sectors = 12
        sector_means = np.zeros(n_sectors)
        sector_counts = np.zeros(n_sectors)

        for s in range(n_sectors):
            angle_start = -np.pi + s * 2 * np.pi / n_sectors
            angle_end = angle_start + 2 * np.pi / n_sectors
            sector_mask = ring_mask & (angle >= angle_start) & (angle < angle_end)
            if np.any(sector_mask):
                sector_means[s] = np.mean(refl[sector_mask])
                sector_counts[s] = np.sum(sector_mask)

        # Normalize counts (need at least some data in each sector)
        sector_counts = np.maximum(sector_counts, 1)
        sector_means = sector_means * sector_counts / np.mean(sector_counts)

        # Look for hook pattern: one sector significantly higher than opposite
        # A hook echo creates an azimuthal asymmetry
        max_sector = np.argmax(sector_means)
        max_val = sector_means[max_sector]

        # Opposite sector
        opp_sector = (max_sector + n_sectors // 2) % n_sectors
        opp_val = sector_means[opp_sector]

        rdb = max_val - opp_val  # reflectivity difference

        if rdb < cfg.hook_rdb_min:
            continue

        # Check for wrap: adjacent sectors should also have elevated reflectivity
        adj1 = (max_sector + 1) % n_sectors
        adj2 = (max_sector - 1) % n_sectors
        adj_mean = (sector_means[adj1] + sector_means[adj2]) / 2

        # Wrap score: how much the hook wraps around
        wrap_score = adj_mean / max(max_val, 1.0)

        # Total score
        score = rdb * (0.5 + 0.5 * wrap_score)

        if score > best_score:
            best_score = score

            # Hook center is offset from centroid in the direction of the hook
            hook_angle = -np.pi + max_sector * 2 * np.pi / n_sectors + np.pi / n_sectors
            hook_dist = (inner_r + outer_r) / 2
            hook_r = int(centroid_r - hook_dist * np.sin(hook_angle))
            hook_c = int(centroid_c + hook_dist * np.cos(hook_angle))

            # Clamp to grid
            hook_r = max(0, min(n - 1, hook_r))
            hook_c = max(0, min(n - 1, hook_c))

            best_center = (int(centroid_r), int(centroid_c))
            best_hook_center = (hook_r, hook_c)

    if best_hook_center is None or best_score < 5.0:
        return np.zeros((n, n)), None, 0.0

    strength = min(best_score / 30.0, 1.0)

    mask = _gaussian_2d(n, best_hook_center, cfg.hook_sigma_pixels)
    mask *= strength

    return mask, best_hook_center, strength


# ---------------------------------------------------------------------------
# BWER Detection
# ---------------------------------------------------------------------------

def _detect_bwer(
    reflectivity: np.ndarray,
    velocity: np.ndarray,
    cfg: PhysicsMaskConfig
) -> tuple[np.ndarray, tuple, float]:
    """
    Detect Bounded Weak Echo Regions on reflectivity + velocity grids.

    Algorithm:
    1. Find weak reflectivity regions (< bwer_weak_max_dbz)
    2. Check if surrounded by strong reflectivity ring (> bwer_strong_min_dbz)
    3. Verify contrast between weak region and surrounding
    4. Optionally check for strong velocity above (updraft indicator)

    Returns:
        (mask, center_pixel, strength)
    """
    n = cfg.grid_size
    # Handle both NaN and sentinel (-9999) as invalid
    refl_valid = (~np.isnan(reflectivity)) & (reflectivity > _INVALID / 2)
    vel_valid = (~np.isnan(velocity)) & (velocity > _INVALID / 2)
    refl = np.where(refl_valid, reflectivity, 0.0)
    vel = np.where(vel_valid, velocity, 0.0)

    # First find strong reflectivity regions (the bounding ring)
    strong_mask = refl > cfg.bwer_strong_min_dbz

    if not np.any(strong_mask):
        return np.zeros((n, n)), None, 0.0

    # Dilate the strong mask to find enclosed regions
    struct = ndimage.generate_binary_structure(2, 1)
    dilated_strong = ndimage.binary_dilation(strong_mask, structure=struct, iterations=8)

    # BWER candidate: weak echo inside strong region but not part of it
    weak_mask = (refl < cfg.bwer_weak_max_dbz) & refl_valid
    candidate_mask = weak_mask & dilated_strong & ~strong_mask

    if not np.any(candidate_mask):
        return np.zeros((n, n)), None, 0.0

    # Label candidate regions
    labeled, n_features = ndimage.label(candidate_mask)

    best_score = 0.0
    best_center = None

    for region_id in range(1, n_features + 1):
        region = labeled == region_id
        pixels = np.argwhere(region)

        area = len(pixels)
        if area < 20 or area > 2000:
            continue  # too small or too large

        # Region centroid
        centroid_r = int(np.mean(pixels[:, 0]))
        centroid_c = int(np.mean(pixels[:, 1]))

        # Check surrounding ring for strong reflectivity
        ring_inner = max(0, min(n - 1, centroid_r + 10))
        ring_outer = max(0, min(n - 1, centroid_r - 10))
        ring_left = max(0, min(n - 1, centroid_c - 10))
        ring_right = max(0, min(n - 1, centroid_c + 10))

        # Define annular ring around region
        y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        dist = np.sqrt((x - centroid_c) ** 2 + (y - centroid_r) ** 2)
        ring = (dist > 8) & (dist < 20) & refl_valid

        if not np.any(ring):
            continue

        # Contrast: mean reflectivity in ring vs mean in weak region
        ring_reflectivity = np.mean(refl[ring])
        weak_reflectivity = np.mean(refl[region])
        contrast = ring_reflectivity - weak_reflectivity

        if contrast < cfg.bwer_contrast_min:
            continue

        # Check velocity above weak region (updraft indicator)
        # Look at velocity in a region above the BWER
        vel_above = vel[max(0, centroid_r - 15):centroid_r,
                        max(0, centroid_c - 10):min(n, centroid_c + 10)]
        vel_valid_above = vel_valid[max(0, centroid_r - 15):centroid_r,
                                    max(0, centroid_c - 10):min(n, centroid_c + 10)]
        if np.any(vel_valid_above):
            vel_strength = np.max(np.abs(vel_above[vel_valid_above]))
        else:
            vel_strength = 0.0

        # Score: contrast * area factor * velocity bonus
        area_factor = min(area / 100.0, 1.0)
        vel_bonus = min(vel_strength / 30.0, 0.5)
        score = contrast * area_factor * (1.0 + vel_bonus)

        if score > best_score:
            best_score = score
            best_center = (centroid_r, centroid_c)

    if best_center is None or best_score < 10.0:
        return np.zeros((n, n)), None, 0.0

    strength = min(best_score / 40.0, 1.0)

    mask = _gaussian_2d(n, best_center, cfg.bwer_sigma_pixels)
    mask *= strength

    return mask, best_center, strength


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

class PhysicsMaskGenerator:
    """
    Generates spatial 256x256 masks from physics-based tornado detection.

    Usage:
        generator = PhysicsMaskGenerator()
        result = generator.generate(
            reflectivity=refl_grid,    # (256, 256) dBZ
            velocity=vel_grid,          # (256, 256) m/s
            velocity_abs=vel_abs_grid,  # (256, 256) m/s (optional)
        )
        combined_mask = result.combined_mask  # (256, 256), 0-1
    """

    def __init__(self, config: Optional[PhysicsMaskConfig] = None):
        self.cfg = config or PhysicsMaskConfig()

    def generate(
        self,
        reflectivity: np.ndarray,
        velocity: np.ndarray,
        velocity_abs: Optional[np.ndarray] = None,
    ) -> PhysicsMaskResult:
        """
        Generate physics-based masks from radar raster grids.

        Args:
            reflectivity: (256, 256) grid in dBZ. Invalid = -9999.
            velocity: (256, 256) grid in m/s. Invalid = -9999.
            velocity_abs: (256, 256) grid in m/s. Invalid = -9999. (optional)

        Returns:
            PhysicsMaskResult with individual and combined masks.
        """
        n = self.cfg.grid_size

        # Ensure shapes
        if reflectivity.shape != (n, n):
            logger.warning(
                f"Reflectivity shape {reflectivity.shape} != ({n}, {n})"
            )
        if velocity.shape != (n, n):
            logger.warning(f"Velocity shape {velocity.shape} != ({n}, {n})")

        # Run detectors
        couplet_mask, couplet_center, couplet_strength = _detect_velocity_couplet(
            velocity, self.cfg
        )
        hook_mask, hook_center, hook_strength = _detect_hook_echo(
            reflectivity, self.cfg
        )
        bwer_mask, bwer_center, bwer_strength = _detect_bwer(
            reflectivity, velocity, self.cfg
        )

        # Combined mask with weighted blending
        combined = (
            self.cfg.couplet_weight * couplet_mask
            + self.cfg.hook_weight * hook_mask
            + self.cfg.bwer_weight * bwer_mask
        )
        combined = np.clip(combined, 0, 1)

        # Any detection at all?
        any_detection = couplet_center is not None or hook_center is not None or bwer_center is not None

        # Add tiny background noise for non-detection cases to prevent
        # the model from learning "all zeros = non-tornado" trivially
        if not any_detection:
            noise = np.random.normal(0, self.cfg.background_noise_std, (n, n))
            combined = np.clip(combined + noise, 0, 1)
            couplet_mask = couplet_mask + noise
            hook_mask = hook_mask + noise
            bwer_mask = bwer_mask + noise

        # Log summary
        detection_count = sum([
            couplet_center is not None,
            hook_center is not None,
            bwer_center is not None,
        ])
        logger.info(
            f"Physics masks: {detection_count}/3 signatures. "
            f"Couplet={couplet_strength:.2f}, Hook={hook_strength:.2f}, "
            f"BWER={bwer_strength:.2f}, Combined max={combined.max():.4f}"
        )

        return PhysicsMaskResult(
            velocity_couplet_mask=couplet_mask,
            hook_echo_mask=hook_mask,
            bwer_mask=bwer_mask,
            combined_mask=combined,
            couplet_detected=couplet_center is not None,
            hook_detected=hook_center is not None,
            bwer_detected=bwer_center is not None,
            couplet_center=couplet_center,
            hook_center=hook_center,
            bwer_center=bwer_center,
            couplet_strength=couplet_strength,
            hook_strength=hook_strength,
            bwer_strength=bwer_strength,
        )

    def generate_multi_channel(
        self,
        reflectivity: np.ndarray,
        velocity: np.ndarray,
        velocity_abs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Generate a 4-channel mask stack: (couplet, hook, bwer, combined).

        Returns:
            np.ndarray of shape (4, 256, 256) with values 0-1.
        """
        result = self.generate(reflectivity, velocity, velocity_abs)
        return np.stack([
            result.velocity_couplet_mask,
            result.hook_echo_mask,
            result.bwer_mask,
            result.combined_mask,
        ], axis=0)
