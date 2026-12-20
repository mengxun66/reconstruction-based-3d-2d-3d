"""Estimate aligned footprint, site and plaza masks for RGB height maps."""

from dataclasses import dataclass
import heapq

import cv2
import numpy as np

from legacy_metrics import clean_small_components, decode_height


@dataclass(frozen=True)
class AutoSettings:
    background_tolerance: int = 24
    sparse_axis_fraction: float = 0.0025
    site_padding_px_at_512: int = 6
    exterior_plaza_weight: float = 0.7
    plaza_aspect_weight: float = 0.35
    plaza_bridge_px_at_512: int = 0
    minimum_building_height: float = 3.0
    minimum_component_px_at_512: int = 50


def pixel_scale(shape):
    return min(shape) / 512


def foreground(rgb, step, cfg):
    height = decode_height(rgb, step)
    building = height >= cfg.minimum_building_height
    if cfg.background_tolerance > 0:
        h, w = building.shape
        s = max(3, round(min(h, w) * 0.035))
        corners = (rgb[:s, :s], rgb[:s, -s:], rgb[-s:, :s], rgb[-s:, -s:])
        colors = np.asarray([np.median(a.reshape(-1, 3), axis=0) for a in corners], dtype=np.int16)
        agree = np.max(np.abs(colors[:, None, :] - colors[None, :, :]), axis=2) <= cfg.background_tolerance
        cluster = agree[agree.sum(axis=1).argmax()]
        if cluster.sum() >= 3:
            background = np.median(colors[cluster], axis=0).astype(np.int16)
            # Remove a repeated corner color only when it could survive the height cutoff.
            # A bright corner color is indistinguishable from a tall roof in RGB.
            if (background.max() <= 195 and int(np.ptp(background)) >= 20
                    and background.sum() * step / 255 >= cfg.minimum_building_height * 0.8):
                close = np.max(np.abs(rgb.astype(np.int16) - background), axis=2) <= cfg.background_tolerance
                if np.count_nonzero(building & close) >= building.size * 0.03:
                    building &= ~close
    minimum_area = max(1, round(cfg.minimum_component_px_at_512 * pixel_scale(building.shape) ** 2))
    return clean_small_components(building, minimum_area), height


def rectangular_site(building, cfg):
    if not building.any():
        return np.zeros_like(building)
    h, w = building.shape
    pad = round(cfg.site_padding_px_at_512 * pixel_scale(building.shape))
    bounds = []
    for axis, size in ((1, h), (0, w)):
        # Ignore very thin disconnected strokes when taking the bounding frame.
        extent = building.sum(axis=axis)
        cumulative = extent.cumsum()
        tail = cumulative[-1] * cfg.sparse_axis_fraction
        lo, hi = np.searchsorted(cumulative, [tail, cumulative[-1] - tail], side="right")
        bounds.append((max(0, lo - pad), min(size, hi + pad + 1)))
    (top, bottom), (left, right) = bounds
    site = np.zeros_like(building)
    site[top:bottom, left:right] = True
    return site


def candidate_rectangles(free):
    """Return the largest empty rectangles in a binary raster, in grid coordinates."""
    height = np.zeros(free.shape[1] + 1, dtype=int)
    found = []
    for y, row in enumerate(free):
        height[:-1] = np.where(row, height[:-1] + 1, 0)
        stack = []
        for x, bar in enumerate(height.tolist()):
            start = x
            while stack and stack[-1][1] > bar:
                lo, run = stack.pop()
                start = lo
                if min(run, x - lo) >= 3:
                    item = (run * (x - lo), y + 1 - run, y + 1, lo, x)
                    if len(found) < 180:
                        heapq.heappush(found, item)
                    elif item > found[0]:
                        heapq.heapreplace(found, item)
            if not stack or stack[-1][1] < bar:
                stack.append((start, bar))
    return found


def automatic_plaza(building, site, cfg):
    shape = building.shape
    free = site & ~building
    if not building.any() or not free.any():
        return np.zeros_like(site)
    grid_h, grid_w = (min(n, 128) for n in shape)
    dims = grid_w, grid_h
    # Ignore narrow links when proposing an open-space region. The final mask
    # still excludes every building pixel, including those links.
    radius = round(cfg.plaza_bridge_px_at_512 * pixel_scale(shape))
    if radius:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        simplified = cv2.morphologyEx(building.astype(np.uint8), cv2.MORPH_OPEN, kernel,
                                       borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    else:
        simplified = building
    free_grid = cv2.resize((site & ~simplified).astype(np.float32), dims, interpolation=cv2.INTER_AREA) > 0.95
    built = cv2.resize(simplified.astype(np.float32), dims, interpolation=cv2.INTER_AREA) > 0.15
    open_space = np.pad(~simplified, 1, constant_values=True).astype(np.uint8)
    cv2.floodFill(open_space, None, (0, 0), 2, flags=4)
    enclosed_grid = cv2.resize((open_space[1:-1, 1:-1] == 1).astype(np.uint8), dims,
                               interpolation=cv2.INTER_NEAREST).astype(bool)
    best_rank, best = 0., None
    for area, y0, y1, x0, x1 in candidate_rectangles(free_grid):
        enclosure = enclosed_grid[(y0 + y1) // 2, (x0 + x1) // 2]
        edges = (built[max(0, y0-3):y0, x0:x1], built[y1:y1+3, x0:x1],
                 built[y0:y1, max(0, x0-3):x0], built[y0:y1, x1:x1+3])
        contact = [float(edge.mean()) if edge.size else 0. for edge in edges]
        second = sorted(contact)[-2]
        if not enclosure and (cfg.exterior_plaza_weight <= 0 or second < 0.12):
            continue
        rank = area * (0.65 + 0.35 * second)
        rank *= (min(y1 - y0, x1 - x0) / max(y1 - y0, x1 - x0)) ** cfg.plaza_aspect_weight
        rank *= 1 if enclosure else cfg.exterior_plaza_weight
        if rank > best_rank:
            best_rank, best = rank, (y0, y1, x0, x1)
    result = np.zeros(dims[::-1], dtype=np.uint8)
    if best:
        y0, y1, x0, x1 = best
        result[y0:y1, x0:x1] = 1
    return (cv2.resize(result, shape[::-1], interpolation=cv2.INTER_NEAREST) > 0) & free


def estimate_masks(rgb, step, cfg, *, site=None, plaza=None):
    building, height = foreground(rgb, step, cfg)
    site = rectangular_site(building, cfg) if site is None else site
    building &= site
    plaza = automatic_plaza(building, site, cfg) if plaza is None else (plaza & site)
    return building, site, plaza, height


def encode_masks(site, plaza):
    labels = np.zeros((*site.shape, 3), dtype=np.uint8)
    labels[site] = (0, 255, 0)
    labels[plaza & site] = (0, 0, 255)
    return labels
