#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproducible LOW/HIGH building morphology metrics from paired RGB + mask images.

Method version: building-metrics 1.0.0

The implementation consolidates the historical LOW/HIGH mass3 programs and applies
Robust MaxH = (P85 + P95) / 2 as specified in the LOW/HIGH method documents.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import PIL
from PIL import Image
import scipy
from scipy.ndimage import distance_transform_edt

VERSION = "1.0.0"
IMAGE_EXTENSIONS = {".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class MethodSettings:
    floor_height: float = 3.0
    min_building_height: float = 3.0
    min_component_area: int = 50
    neck_ratio_threshold: float = 0.20
    min_body_area_ratio: float = 0.05
    max_neck_radius: int = 60
    max_split_depth: int = 4
    maxh_mode: str = "robust"  # robust=(P85+P95)/2; absolute=raw maximum
    output_decimals: int = 6


DEFAULT_SETTINGS = {
    "method_version": VERSION,
    "LOW": {"height_step": 8.0, "sample_heights_m": [8, 16, 24]},
    "HIGH": {"height_step": 20.0, "sample_heights_m": [20, 40, 60]},
    "shared": asdict(MethodSettings()),
    "mask_thresholds": {
        "plaza_blue_min": 140,
        "plaza_blue_over_green": 1.25,
        "plaza_blue_over_red": 1.25,
        "site_green_min": 100,
        "site_green_over_red": 1.5,
        "site_green_over_blue": 1.10,
    },
    "connectivity": 8,
    "percentile_method": "linear",
}


@dataclass
class CaseInput:
    case_id: str
    case_type: str
    rgb_path: Path
    mask_path: Path
    height_step: float


def load_settings(path: Path | None) -> dict[str, Any]:
    if path is None:
        return DEFAULT_SETTINGS
    with path.open("r", encoding="utf-8-sig") as f:
        user_settings = json.load(f)
    # A settings file is a complete, explicit record rather than a partial patch.
    for key in ("LOW", "HIGH", "shared", "mask_thresholds"):
        if key not in user_settings:
            raise ValueError(f"Settings file is missing required section: {key}")
    return user_settings


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def decode_height(rgb: np.ndarray, height_step: float) -> np.ndarray:
    """H = height_step * (R + G + B) / 255, with RGB in 0..255."""
    arr = rgb.astype(np.float32)
    return height_step * (arr[..., 0] + arr[..., 1] + arr[..., 2]) / 255.0


def parse_mask(mask_rgb: np.ndarray, thresholds: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Return site_mask (green OR blue) and plaza_mask (blue), using legacy thresholds."""
    arr = mask_rgb.astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    plaza = (
        (b > thresholds["plaza_blue_min"])
        & (b > thresholds["plaza_blue_over_green"] * g)
        & (b > thresholds["plaza_blue_over_red"] * r)
    )
    site_green = (
        (g > thresholds["site_green_min"])
        & (g > thresholds["site_green_over_red"] * r)
        & (g > thresholds["site_green_over_blue"] * b)
        & (~plaza)
    )
    site = site_green | plaza
    return site.astype(bool), plaza.astype(bool)


def clean_small_components(mask: np.ndarray, min_area: int, connectivity: int = 8) -> np.ndarray:
    if min_area <= 1:
        return mask.astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity)
    out = np.zeros_like(mask, dtype=bool)
    for lab in range(1, n):
        if int(stats[lab, cv2.CC_STAT_AREA]) >= min_area:
            out[labels == lab] = True
    return out


def rotated_rect_ratio(mask: np.ndarray) -> float:
    pts = cv2.findNonZero(mask.astype(np.uint8))
    if pts is None or len(pts) < 3:
        return float("nan")
    rect = cv2.minAreaRect(pts)
    w, h = rect[1]
    if w <= 1e-9 or h <= 1e-9:
        return float("nan")
    return float(max(w, h) / min(w, h))


def rotated_rect_short_side(mask: np.ndarray) -> float:
    pts = cv2.findNonZero(mask.astype(np.uint8))
    if pts is None or len(pts) < 3:
        return 0.0
    rect = cv2.minAreaRect(pts)
    w, h = rect[1]
    if w <= 1e-9 or h <= 1e-9:
        return 0.0
    return float(min(w, h))


def label_valid_components(mask: np.ndarray, min_area: int, connectivity: int = 8):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity)
    out = np.zeros_like(labels, dtype=np.int32)
    areas: list[int] = []
    new_lab = 0
    for lab in range(1, n):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area >= min_area:
            new_lab += 1
            out[labels == lab] = new_lab
            areas.append(area)
    return new_lab, out, areas


def assign_removed_pixels_to_nearest_core(original_mask: np.ndarray, core_labels: np.ndarray) -> np.ndarray:
    if core_labels.max() == 0:
        return np.zeros_like(core_labels, dtype=np.int32)
    core = core_labels > 0
    _, indices = distance_transform_edt(~core, return_indices=True)
    nearest_labels = core_labels[indices[0], indices[1]]
    assigned = np.zeros_like(core_labels, dtype=np.int32)
    assigned[original_mask] = nearest_labels[original_mask]
    return assigned


def crop_to_bbox(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return mask, (0, 0, 0, 0)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    return mask[y0:y1, x0:x1], (y0, y1, x0, x1)


def try_split_component_neck(
    comp_mask_full: np.ndarray,
    neck_ratio_threshold: float,
    min_body_area_ratio: float,
    max_radius: int,
    min_component_area: int,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Try the historical morphological-opening neck split on one connected component."""
    comp_mask, bbox = crop_to_bbox(comp_mask_full)
    comp_area = int(comp_mask.sum())
    if comp_area == 0:
        return None, {"split": False, "reason": "empty"}

    min_body_area = max(10, int(comp_area * min_body_area_ratio))
    h, w = comp_mask.shape
    max_r = min(int(max_radius), max(1, min(h, w) // 3))

    for r in range(1, max_r + 1):
        k = 2 * r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        opened = cv2.morphologyEx(comp_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
        if opened.sum() < min_body_area * 2:
            continue
        n, core_labels, areas = label_valid_components(opened, min_body_area, connectivity=8)
        if n < 2:
            continue

        area_pairs = sorted([(a, lab) for lab, a in enumerate(areas, start=1)], reverse=True)
        largest_labs = [lab for _, lab in area_pairs[:2]]
        widths = [rotated_rect_short_side(core_labels == lab) for lab in largest_labs]
        min_body_width = min(widths) if widths else 0.0
        if min_body_width <= 1e-6:
            continue

        neck_width = 2.0 * r
        ratio = neck_width / min_body_width
        info = {
            "split": False,
            "radius": int(r),
            "neck_width": float(neck_width),
            "body_widths": [float(x) for x in widths],
            "neck_ratio": float(ratio),
            "n_cores": int(n),
        }
        if ratio <= neck_ratio_threshold:
            assigned_crop = assign_removed_pixels_to_nearest_core(comp_mask, core_labels)
            assigned_full = np.zeros_like(comp_mask_full, dtype=np.int32)
            y0, y1, x0, x1 = bbox
            assigned_full[y0:y1, x0:x1] = assigned_crop
            info["split"] = True
            return assigned_full, info

        # Keep historical behavior: stop at the first plausible split if it is too wide.
        info["reason"] = "neck_ratio_above_threshold"
        return None, info

    return None, {"split": False, "reason": "no_valid_split"}


def recursive_neck_split(
    component_mask: np.ndarray,
    settings: MethodSettings,
    depth: int = 0,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    if depth >= settings.max_split_depth or component_mask.sum() < settings.min_component_area:
        return [component_mask], []
    labels, info = try_split_component_neck(
        component_mask,
        neck_ratio_threshold=settings.neck_ratio_threshold,
        min_body_area_ratio=settings.min_body_area_ratio,
        max_radius=settings.max_neck_radius,
        min_component_area=settings.min_component_area,
    )
    if labels is None or labels.max() < 2:
        return [component_mask], [info]

    pieces: list[np.ndarray] = []
    infos = [info]
    for lab in range(1, int(labels.max()) + 1):
        piece = labels == lab
        if piece.sum() >= settings.min_component_area:
            subpieces, subinfos = recursive_neck_split(piece, settings, depth + 1)
            pieces.extend(subpieces)
            infos.extend(subinfos)
    return (pieces if pieces else [component_mask]), infos


def split_building_components(
    building_mask: np.ndarray,
    settings: MethodSettings,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    n0, cc_labels, stats, _ = cv2.connectedComponentsWithStats(building_mask.astype(np.uint8), 8)
    final_labels = np.zeros_like(cc_labels, dtype=np.int32)
    next_label = 0
    all_infos: list[dict[str, Any]] = []
    for lab in range(1, n0):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area < settings.min_component_area:
            continue
        comp = cc_labels == lab
        pieces, infos = recursive_neck_split(comp, settings)
        all_infos.extend(infos)
        for piece in pieces:
            if piece.sum() >= settings.min_component_area:
                next_label += 1
                final_labels[piece] = next_label
    return final_labels, all_infos


def compute_metrics_from_arrays(
    rgb: np.ndarray,
    mask_rgb: np.ndarray,
    case_id: str,
    case_type: str,
    height_step: float,
    settings: MethodSettings,
    mask_thresholds: dict[str, float],
    percentile_method: str = "linear",
    rgb_path: str = "",
    mask_path: str = "",
    *,
    roof: np.ndarray | None = None,
    thickness: np.ndarray | None = None,
    footprint: np.ndarray | None = None,
    clip_to_site: bool = True,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    if rgb.shape[:2] != mask_rgb.shape[:2]:
        raise ValueError(f"Image/mask size mismatch for {case_id}: {rgb.shape[:2]} vs {mask_rgb.shape[:2]}")

    H = decode_height(rgb, height_step) if roof is None else roof
    volume_height = H if thickness is None else thickness
    site_mask, plaza_mask = parse_mask(mask_rgb, mask_thresholds)
    building_mask = (H >= settings.min_building_height) if footprint is None else footprint
    if clip_to_site:
        building_mask = building_mask & site_mask
    building_mask = clean_small_components(building_mask, settings.min_component_area, connectivity=8)

    site_pixels = int(site_mask.sum())
    plaza_pixels = int((plaza_mask & site_mask).sum())
    building_pixels = int(building_mask.sum())
    common: dict[str, Any] = {
        "Case": case_id,
        "Type": case_type,
        "height_step": float(height_step),
        "floor_height": float(settings.floor_height),
        "min_building_height": float(settings.min_building_height),
        "min_component_area": int(settings.min_component_area),
        "neck_ratio_threshold": float(settings.neck_ratio_threshold),
        "min_body_area_ratio": float(settings.min_body_area_ratio),
        "max_neck_radius": int(settings.max_neck_radius),
        "max_split_depth": int(settings.max_split_depth),
        "maxh_mode": settings.maxh_mode,
        "site_pixels": site_pixels,
        "plaza_pixels": plaza_pixels,
        "building_pixels": building_pixels,
        "rgb_file": rgb_path,
        "mask_file": mask_path,
    }

    if site_pixels == 0 or building_pixels == 0:
        result = {
            **common,
            "MaxH": 0.0, "AveH": 0.0, "StdH": 0.0, "FAR": 0.0, "BCR": 0.0,
            "LEI": float("nan"), "CPR": 0.0, "VCI": 0.0, "TPI": 0.0,
            "MaxH_abs": 0.0, "P85": 0.0, "P95": 0.0,
            "component_count": 0, "split_count": 0,
        }
        return result, np.zeros_like(building_mask, dtype=np.int32), site_mask, plaza_mask, building_mask, []

    H_b = H[building_mask]
    maxh_abs = float(np.max(H_b))
    p85 = float(np.percentile(H_b, 85, method=percentile_method))
    p95 = float(np.percentile(H_b, 95, method=percentile_method))
    maxh_robust = float((p85 + p95) / 2.0)
    maxh = maxh_robust if settings.maxh_mode == "robust" else maxh_abs
    aveh = float(np.mean(H_b))
    stdh = float(np.std(H_b, ddof=0))
    V_b = volume_height[building_mask]
    far = float(np.sum(V_b / settings.floor_height) / site_pixels)
    bcr = float(building_pixels / site_pixels)
    lei = rotated_rect_ratio(building_mask)
    cpr = float(plaza_pixels / site_pixels) if site_pixels > 0 else 0.0
    tpi = float(1.0 - aveh / maxh) if maxh > 0 else 0.0

    comp_labels, split_infos = split_building_components(building_mask, settings)
    total_volume_proxy = float(np.sum(V_b))
    comp_sums = [
        float(np.sum(volume_height[comp_labels == lab]))
        for lab in range(1, int(comp_labels.max()) + 1)
    ]
    comp_sums = [s for s in comp_sums if s > 0]
    vci = float(max(comp_sums) / total_volume_proxy) if total_volume_proxy > 0 and comp_sums else 0.0
    split_count = sum(1 for info in split_infos if isinstance(info, dict) and info.get("split"))

    result = {
        **common,
        "MaxH": maxh,
        "AveH": aveh,
        "StdH": stdh,
        "FAR": far,
        "BCR": bcr,
        "LEI": lei,
        "CPR": cpr,
        "VCI": vci,
        "TPI": tpi,
        "MaxH_abs": maxh_abs,
        "P85": p85,
        "P95": p95,
        "component_count": int(comp_labels.max()),
        "split_count": int(split_count),
    }
    return result, comp_labels, site_mask, plaza_mask, building_mask, split_infos


def save_check_image(
    out_path: Path,
    rgb: np.ndarray,
    site_mask: np.ndarray,
    plaza_mask: np.ndarray,
    building_mask: np.ndarray,
    comp_labels: np.ndarray,
) -> None:
    vis = (rgb.astype(np.float32) * 0.62).clip(0, 255)
    n = int(comp_labels.max())
    rng = np.random.default_rng(12345)
    colors = rng.integers(60, 255, size=(max(n, 1) + 1, 3), dtype=np.uint8)
    for lab in range(1, n + 1):
        m = comp_labels == lab
        if np.any(m):
            vis[m] = 0.38 * vis[m] + 0.62 * colors[lab].astype(np.float32)

    def boundary(mask: np.ndarray, color: tuple[int, int, int], thickness: int = 2) -> None:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, thickness)

    boundary(site_mask, (0, 255, 0), 2)
    if plaza_mask.any():
        boundary(plaza_mask, (0, 0, 255), 2)
    boundary(building_mask, (255, 255, 255), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8)).save(out_path)


def save_mask_images(out_dir: Path, case_id: str, site: np.ndarray, plaza: np.ndarray, building: np.ndarray, labels: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray((site.astype(np.uint8) * 255)).save(out_dir / f"{case_id}_site_mask.png")
    Image.fromarray((plaza.astype(np.uint8) * 255)).save(out_dir / f"{case_id}_plaza_mask.png")
    Image.fromarray((building.astype(np.uint8) * 255)).save(out_dir / f"{case_id}_building_mask.png")
    if labels.max() > 0:
        # Deterministic categorical colors; label 0 remains black.
        rng = np.random.default_rng(12345)
        palette = rng.integers(40, 256, size=(int(labels.max()) + 1, 3), dtype=np.uint8)
        palette[0] = 0
        colored = palette[labels]
    else:
        colored = np.zeros((*labels.shape, 3), dtype=np.uint8)
    Image.fromarray(colored).save(out_dir / f"{case_id}_components.png")


def normalize_case_stem(stem: str) -> tuple[str, bool]:
    """Return (case_id, is_mask); supports name.png + name(mask).png and *_mask.*."""
    s = stem.strip()
    # Remove common export duplicate suffixes such as (1), but preserve them in config mode.
    s = re.sub(r"\(\d+\)$", "", s)
    is_mask = bool(re.search(r"(?i)(?:\s*[_-]?\(?mask\)?)$", s))
    if is_mask:
        s = re.sub(r"(?i)(?:\s*[_-]?\(?mask\)?)$", "", s)
    else:
        s = re.sub(r"(?i)(?:\s*[_-]?\(?rgb\)?)$", "", s)
    return s.strip("_- "), is_mask


def infer_type(case_id: str) -> str:
    s = case_id.upper()
    if s.startswith(("LOW", "L_", "L-")):
        return "LOW"
    if s.startswith(("HIGH", "H_", "H-")):
        return "HIGH"
    raise ValueError(
        f"Cannot infer LOW/HIGH from case name '{case_id}'. Use --type LOW/HIGH or a config CSV with a Type column."
    )


def discover_pairs(input_dir: Path, forced_type: str, settings_data: dict[str, Any]) -> list[CaseInput]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    rgb_files: dict[str, Path] = {}
    mask_files: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in sorted(input_dir.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        cid, is_mask = normalize_case_stem(path.stem)
        target = mask_files if is_mask else rgb_files
        if cid in target:
            duplicates.append(f"{cid}: {target[cid].name} / {path.name}")
        else:
            target[cid] = path
    if duplicates:
        raise ValueError("Duplicate case names detected; use a config CSV to choose exact files:\n" + "\n".join(duplicates))

    missing_masks = sorted(set(rgb_files) - set(mask_files))
    missing_rgbs = sorted(set(mask_files) - set(rgb_files))
    if missing_masks or missing_rgbs:
        raise ValueError(f"Unpaired files. Missing masks for: {missing_masks}; missing RGB for: {missing_rgbs}")
    if not rgb_files:
        raise ValueError(f"No PNG/TIF image pairs found in {input_dir}")

    items = []
    for cid in sorted(rgb_files, key=str.casefold):
        case_type = infer_type(cid) if forced_type == "AUTO" else forced_type
        height_step = float(settings_data[case_type]["height_step"])
        items.append(CaseInput(cid, case_type, rgb_files[cid], mask_files[cid], height_step))
    return items


def read_config(config_path: Path, settings_data: dict[str, Any]) -> list[CaseInput]:
    rows: list[CaseInput] = []
    base = config_path.parent
    with config_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"case_id", "type", "rgb_file", "mask_file"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Config must include columns: {sorted(required)}")
        seen: set[str] = set()
        for row in reader:
            cid = (row.get("case_id") or "").strip()
            case_type = (row.get("type") or "").strip().upper()
            if not cid:
                raise ValueError("Config contains an empty case_id")
            if cid in seen:
                raise ValueError(f"Duplicate case_id in config: {cid}")
            seen.add(cid)
            if case_type not in {"LOW", "HIGH"}:
                raise ValueError(f"Invalid type for {cid}: {case_type!r}; use LOW or HIGH")
            rgb_text = (row.get("rgb_file") or "").strip()
            mask_text = (row.get("mask_file") or "").strip()
            if not rgb_text or not mask_text:
                raise ValueError(f"Missing rgb_file or mask_file for {cid}")
            rgb_file = Path(rgb_text)
            mask_file = Path(mask_text)
            if not rgb_file.is_absolute():
                rgb_file = (base / rgb_file).resolve()
            if not mask_file.is_absolute():
                mask_file = (base / mask_file).resolve()
            if not rgb_file.exists():
                raise FileNotFoundError(f"RGB image for {cid} not found: {rgb_file}")
            if not mask_file.exists():
                raise FileNotFoundError(f"Mask image for {cid} not found: {mask_file}")
            step_text = (row.get("height_step") or "").strip()
            height_step = float(step_text) if step_text else float(settings_data[case_type]["height_step"])
            rows.append(CaseInput(cid, case_type, rgb_file, mask_file, height_step))
    if not rows:
        raise ValueError("Config contains no cases")
    return rows


def write_csv(rows: list[dict[str, Any]], out_path: Path, decimals: int) -> None:
    fields = [
        "Case", "Type", "MaxH", "AveH", "StdH", "FAR", "BCR", "LEI", "CPR", "VCI", "TPI",
        "MaxH_abs", "P85", "P95", "component_count", "split_count",
        "height_step", "floor_height", "min_building_height", "min_component_area",
        "neck_ratio_threshold", "min_body_area_ratio", "max_neck_radius", "max_split_depth",
        "site_pixels", "plaza_pixels", "building_pixels", "maxh_mode", "rgb_file", "mask_file",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            formatted: dict[str, Any] = {}
            for key in fields:
                value = row.get(key, "")
                if isinstance(value, (float, np.floating)):
                    formatted[key] = "" if math.isnan(float(value)) else f"{float(value):.{decimals}f}"
                else:
                    formatted[key] = value
            writer.writerow(formatted)


def write_split_details(split_rows: list[dict[str, Any]], out_path: Path) -> None:
    fields = ["Case", "Type", "event_index", "split", "reason", "radius", "neck_width", "body_widths", "neck_ratio", "n_cores"]
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in split_rows:
            r = dict(row)
            if isinstance(r.get("body_widths"), list):
                r["body_widths"] = json.dumps(r["body_widths"], ensure_ascii=False)
            writer.writerow(r)


def build_settings(settings_data: dict[str, Any], args: argparse.Namespace) -> MethodSettings:
    shared = dict(settings_data["shared"])
    for arg_name in (
        "floor_height", "min_building_height", "min_component_area", "neck_ratio_threshold",
        "min_body_area_ratio", "max_neck_radius", "max_split_depth", "maxh_mode", "output_decimals",
    ):
        value = getattr(args, arg_name, None)
        if value is not None:
            shared[arg_name] = value
    return MethodSettings(**shared)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible building morphology metrics from paired RGB height maps and semantic masks."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dir", type=Path, help="Folder containing paired RGB and (mask) images")
    source.add_argument("--config", type=Path, help="CSV with case_id,type,rgb_file,mask_file[,height_step]")
    parser.add_argument("--type", choices=["LOW", "HIGH", "AUTO"], default="AUTO", help="Type for --input-dir; AUTO infers from LOW/HIGH/H_/L_ case names")
    parser.add_argument("--settings", type=Path, default=Path(__file__).with_name("settings.json"), help="JSON settings file")
    parser.add_argument("--out", type=Path, default=Path("results/metrics.csv"), help="Output metrics CSV")
    parser.add_argument("--check-dir", type=Path, default=None, help="Visual QC image directory (default: <out parent>/checks)")
    parser.add_argument("--mask-dir", type=Path, default=None, help="Optional output directory for parsed site/plaza/building/component masks")
    parser.add_argument("--no-check-images", action="store_true", help="Do not write visual QC images")
    parser.add_argument("--floor-height", type=float, default=None)
    parser.add_argument("--min-building-height", type=float, default=None)
    parser.add_argument("--min-component-area", type=int, default=None)
    parser.add_argument("--neck-ratio-threshold", type=float, default=None)
    parser.add_argument("--min-body-area-ratio", type=float, default=None)
    parser.add_argument("--max-neck-radius", type=int, default=None)
    parser.add_argument("--max-split-depth", type=int, default=None)
    parser.add_argument("--maxh-mode", choices=["robust", "absolute"], default=None)
    parser.add_argument("--output-decimals", type=int, default=None)
    args = parser.parse_args()

    settings_data = load_settings(args.settings)
    if int(settings_data.get("connectivity", 8)) != 8:
        raise ValueError("This method version fixes connected-component connectivity at 8.")
    if settings_data.get("percentile_method", "linear") != "linear":
        raise ValueError("This method version fixes percentile interpolation to NumPy 'linear'.")
    settings = build_settings(settings_data, args)
    if settings.maxh_mode not in {"robust", "absolute"}:
        raise ValueError("shared.maxh_mode must be 'robust' or 'absolute'")

    if args.config:
        items = read_config(args.config.resolve(), settings_data)
    else:
        items = discover_pairs(args.input_dir.resolve(), args.type, settings_data)

    check_dir = args.check_dir or (args.out.parent / "checks")
    rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    manifest_cases: list[dict[str, Any]] = []

    for item in items:
        rgb = read_rgb(item.rgb_path)
        mask_rgb = read_rgb(item.mask_path)
        result, comp_labels, site_mask, plaza_mask, building_mask, split_infos = compute_metrics_from_arrays(
            rgb=rgb,
            mask_rgb=mask_rgb,
            case_id=item.case_id,
            case_type=item.case_type,
            height_step=item.height_step,
            settings=settings,
            mask_thresholds=settings_data["mask_thresholds"],
            percentile_method=settings_data.get("percentile_method", "linear"),
            rgb_path=str(item.rgb_path.resolve()),
            mask_path=str(item.mask_path.resolve()),
        )
        rows.append(result)

        for i, info in enumerate(split_infos, start=1):
            split_rows.append({"Case": item.case_id, "Type": item.case_type, "event_index": i, **info})

        if not args.no_check_images:
            save_check_image(check_dir / f"{item.case_id}_check.png", rgb, site_mask, plaza_mask, building_mask, comp_labels)
        if args.mask_dir:
            save_mask_images(args.mask_dir, item.case_id, site_mask, plaza_mask, building_mask, comp_labels)

        manifest_cases.append({
            "case_id": item.case_id,
            "type": item.case_type,
            "height_step": item.height_step,
            "rgb_file": str(item.rgb_path.resolve()),
            "mask_file": str(item.mask_path.resolve()),
            "rgb_sha256": sha256_file(item.rgb_path),
            "mask_sha256": sha256_file(item.mask_path),
            "image_shape": list(rgb.shape),
        })
        print(
            f"Done: {item.case_id} [{item.case_type}] | MaxH={result['MaxH']:.3f}m "
            f"| VCI={result['VCI']:.4f} | components={result['component_count']}"
        )

    write_csv(rows, args.out, settings.output_decimals)
    split_path = args.out.with_name(args.out.stem + "_split_details.csv")
    write_split_details(split_rows, split_path)

    manifest = {
        "method": "RGB Building Morphology Metrics",
        "method_version": VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "libraries": {"numpy": np.__version__, "pillow": PIL.__version__, "opencv": cv2.__version__, "scipy": scipy.__version__},
        "settings": settings_data,
        "effective_parameters": asdict(settings),
        "input_cases": manifest_cases,
        "outputs": {
            "metrics_csv": str(args.out.resolve()),
            "split_details_csv": str(split_path.resolve()),
            "check_images_dir": None if args.no_check_images else str(check_dir.resolve()),
            "mask_images_dir": None if args.mask_dir is None else str(args.mask_dir.resolve()),
        },
        "notes": [
            "MaxH defaults to Robust MaxH=(P85+P95)/2; MaxH_abs is also reported.",
            "The default min_component_area=50 follows the mass3 script implementation used for the recent pixel-count results; an older LOW method document lists <20 px, see METHOD_NOTES.md.",
        ],
    }
    manifest_path = args.out.with_name(args.out.stem + "_run_manifest.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved metrics: {args.out}")
    print(f"Saved split details: {split_path}")
    print(f"Saved run manifest: {manifest_path}")
    if not args.no_check_images:
        print(f"Saved QC images: {check_dir}")


if __name__ == "__main__":
    main()
