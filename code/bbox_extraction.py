"""
Step 0 -> Step 1 handoff: turn nnU-Net's predicted vessel mask (mask_0) into one or more
bounding boxes to use as MedSAM3 geometric prompts.

Design:
- Real vessel masks are ~1 connected component (94-99% of foreground pixels), so a
  connected-component bbox degenerates to the same near-whole-image box that performed
  badly in B0. Grid tiling is used instead: split the image into a fixed NxN grid and
  extract a bbox only from the vessel pixels within each tile. This forces spatially
  local boxes regardless of pixel connectivity.
- If the overall mask covers too large a fraction of the image (predicted mask is
  degenerate/over-segmented), skip bbox prompting entirely and signal the caller to
  fall back to text-only ("Vessel") prompting.
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class BBoxResult:
    boxes: List[Tuple[int, int, int, int]]  # (x_min, y_min, x_max, y_max), pixel space
    skipped_area_ratio: float | None  # set if bbox was skipped due to area ratio rule


def extract_grid_bboxes(
    mask: np.ndarray,
    grid_size: int = 4,
    min_tile_pixel_frac: float = 0.01,
    area_ratio_skip_threshold: float = 0.15,
) -> BBoxResult:
    """
    mask: (H, W) boolean/binary array, nnU-Net's predicted vessel mask (mask_0).
    grid_size: split the image into grid_size x grid_size tiles.
    min_tile_pixel_frac: a tile is skipped if fewer than this fraction of its own
        pixels are foreground (filters near-empty tiles / noise).
    area_ratio_skip_threshold: if mask covers more than this fraction of the whole
        image, bbox prompting is skipped entirely (predicted mask is likely degenerate)
        and the caller should fall back to text-only prompting.

    Returns BBoxResult with one tight bbox per qualifying tile, in absolute pixel coords.
    """
    mask = mask.astype(bool)
    h, w = mask.shape
    total_area_ratio = mask.sum() / (h * w)

    if total_area_ratio > area_ratio_skip_threshold:
        return BBoxResult(boxes=[], skipped_area_ratio=total_area_ratio)

    tile_h = h // grid_size
    tile_w = w // grid_size
    boxes = []

    for row in range(grid_size):
        for col in range(grid_size):
            y0 = row * tile_h
            y1 = (row + 1) * tile_h if row < grid_size - 1 else h
            x0 = col * tile_w
            x1 = (col + 1) * tile_w if col < grid_size - 1 else w

            tile = mask[y0:y1, x0:x1]
            tile_area = tile.shape[0] * tile.shape[1]
            if tile.sum() / tile_area < min_tile_pixel_frac:
                continue

            rows = np.any(tile, axis=1)
            cols = np.any(tile, axis=0)
            ry = np.where(rows)[0]
            rx = np.where(cols)[0]

            # convert tile-local coords back to absolute image coords
            box = (int(x0 + rx[0]), int(y0 + ry[0]), int(x0 + rx[-1]), int(y0 + ry[-1]))
            boxes.append(box)

    return BBoxResult(boxes=boxes, skipped_area_ratio=None)
