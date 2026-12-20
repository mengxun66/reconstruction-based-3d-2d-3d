"""Batch legacy-compatible building metrics with explicit or estimated masks."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image

from auto_masks import AutoSettings, encode_masks, estimate_masks, pixel_scale
from cpr_calibration import adjust_cpr
from legacy_metrics import (MethodSettings, compute_metrics_from_arrays, load_settings, parse_mask,
                            read_rgb, save_check_image, sha256_file)


METRICS = ("MaxH", "AveH", "StdH", "FAR", "BCR", "LEI", "CPR", "VCI", "TPI")
STEPS = {"HIGH": 20, "LOW": 8}
SETTINGS_FILE = Path(__file__).with_name("calibration.json")
LEGACY_SETTINGS = load_settings(Path(__file__).with_name("legacy_settings.json"))
CPR_SETTINGS = json.loads(Path(__file__).with_name("cpr_calibration.json").read_text(encoding="utf-8"))


def load_profile():
    return AutoSettings(**json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))["settings"])


def resolve_masks(rgb, domain, cfg, *, historical=None, site=None, plaza=None, footprint=None):
    if historical is not None:
        marked_site, marked_plaza = parse_mask(historical, LEGACY_SETTINGS["mask_thresholds"])
        site = marked_site if site is None else site
        plaza = marked_plaza if plaza is None else plaza
    if footprint is not None:
        rgb = np.where(footprint[..., None], rgb, 0).astype(np.uint8)
        cfg = replace(cfg, background_tolerance=0)
    building, site, plaza, _ = estimate_masks(rgb, STEPS[domain], cfg, site=site, plaza=plaza)
    return building, site, plaza


def analyze(rgb, domain, cfg, *, historical=None, site=None, plaza=None, footprint=None, legacy=False):
    step = STEPS[domain]
    thresholds = LEGACY_SETTINGS["mask_thresholds"]
    settings = MethodSettings(**LEGACY_SETTINGS["shared"])
    if legacy:
        if historical is None or any(mask is not None for mask in (footprint, site, plaza)):
            raise ValueError("Legacy reproduction accepts only the original RGB and color mask")
        return compute_metrics_from_arrays(rgb, historical, "", domain, step, settings, thresholds)
    building, site, plaza = resolve_masks(rgb, domain, cfg, historical=historical,
                                         site=site, plaza=plaza, footprint=footprint)
    prepared = np.where(building[..., None], rgb, 0).astype(np.uint8)
    # Retain historical scale for old marked inputs. Normalize thresholds for new image sizes.
    scale = 1.0 if historical is not None else pixel_scale(building.shape)
    settings = replace(settings, min_building_height=cfg.minimum_building_height,
                       min_component_area=max(1, round(cfg.minimum_component_px_at_512 * scale**2)),
                       max_neck_radius=max(1, round(settings.max_neck_radius * scale)))
    return compute_metrics_from_arrays(prepared, encode_masks(site, plaza), "", domain, step, settings, thresholds)


def png_parameters(path):
    with Image.open(path) as image:
        params = str(image.info.get("parameters", ""))
    match = re.search(r"(?:^|[,\n])\s*Seed:\s*(\d+)(?=\s*(?:,|$))", params)
    tags = [tag for tag in STEPS if re.search(rf"(?i)\b{tag}(?:[-_ ]rise|_ep\d+)\b", params)]
    return (tags[0] if len(tags) == 1 else None), (int(match[1]) if match else None)


def binary_mask(path, shape):
    pixels = read_rgb(path)
    if pixels.shape[:2] != shape or not np.isin(pixels, [0, 255]).all() or not (pixels == pixels[..., :1]).all():
        raise ValueError(f"Expected a co-registered black and white PNG: {path}")
    return pixels[..., 0] == 255


def directory_rows(root, domain, site):
    def natural_key(path):
        return tuple(int(part) if i % 2 else part.lower() for i, part in enumerate(re.split(r"(\d+)", path.name)))

    for path in sorted(root.glob("*.png"), key=lambda item: (natural_key(item), item.name.casefold(), item.name)):
        if re.search(r"(?i)(\(mask\)|[-_]mask)$", path.stem):
            continue
        color_mask = next((p for p in (path.with_stem(path.stem + s) for s in ("(mask)", "_mask", "-mask"))
                           if p.is_file()), None)
        if site and site.resolve() == path.resolve():
            continue
        yield {"case": path.stem, "image": str(path.resolve()), "domain": domain,
               "historical_mask": str(color_mask.resolve()) if color_mask else "",
               "site_mask": str(site.resolve()) if site else ""}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", delete=False, dir=path.parent) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(file.name)
    temporary.replace(path)


@dataclass
class CaseInput:
    case: str
    image_path: Path
    domain: str
    seed: str | int | None
    rgb: np.ndarray
    historical: np.ndarray | None
    masks: dict[str, np.ndarray]
    mask_paths: dict[str, Path]


def load_case(entry, base):
    path = base / entry["image"]
    case = (entry.get("case") or "").strip() or path.stem
    detected, embedded_seed = png_parameters(path)
    domain = (entry.get("domain") or "AUTO").strip().upper()
    domain = detected if domain == "AUTO" else domain
    if domain not in STEPS:
        raise ValueError(f"Set HIGH or LOW for {path.name}")
    if detected is not None and domain != detected:
        raise ValueError(f"Input height domain disagrees with PNG parameters for {path.name}")
    if entry.get("seed") and embedded_seed is not None and int(entry["seed"]) != embedded_seed:
        raise ValueError(f"Input seed disagrees with PNG parameters for {path.name}")
    rgb = read_rgb(path)
    mask_paths = {name: base / entry[name] for name in ("historical_mask", "site_mask", "plaza_mask", "footprint_mask")
                  if entry.get(name)}
    historical = read_rgb(mask_paths["historical_mask"]) if "historical_mask" in mask_paths else None
    if historical is not None and historical.shape != rgb.shape:
        raise ValueError(f"Use a registered historical color mask: {case}")
    masks = {key.removesuffix("_mask"): binary_mask(mask_path, rgb.shape[:2])
             for key, mask_path in mask_paths.items() if key != "historical_mask"}
    if "site" in masks and not masks["site"].any():
        raise ValueError(f"Site has no valid pixels: {case}")
    if "plaza" in masks and "site" in masks and np.any(masks["plaza"] & ~masks["site"]):
        raise ValueError(f"Plaza extends beyond supplied site: {case}")
    return CaseInput(case, path, domain, entry.get("seed") or embedded_seed, rgb, historical, masks, mask_paths)


def batch(entries, base, out, overlays, cfg, *, legacy=False):
    result_rows, provenance = [], []
    ids = set()
    for entry in entries:
        item = load_case(entry, base)
        case, historical, masks = item.case, item.historical, item.masks
        if case in ids:
            raise ValueError(f"Duplicate case ID: {case}")
        ids.add(case)
        values, labels, site, plaza, building, _ = analyze(item.rgb, item.domain, cfg, historical=historical,
                                                          legacy=legacy, **masks)
        status = "ok" if building.any() else "empty_footprint"
        maximums = {name: values[name] if status == "ok" and math.isfinite(values[name]) else "" for name in METRICS}
        if status != "ok" and site.any():
            maximums.update(BCR=0.0, FAR=0.0, CPR=values["CPR"])
        review = "high_site_coverage" if values["BCR"] >= 0.85 else ""
        cpr_calibrated = ""
        if status == "ok" and not legacy and historical is None and "plaza" not in masks and "footprint" not in masks:
            mode = "known_site_auto_plaza" if "site" in masks else "image_only"
            cpr_calibrated = adjust_cpr(values["CPR"], values["BCR"], CPR_SETTINGS["offsets"][mode])
        result_rows.append({"case": case, "seed": item.seed,
                            "height_domain": item.domain, **maximums,
                            "site_source": "supplied" if "site" in masks else "historical" if historical is not None else "estimated_rectangle",
                            "plaza_source": "supplied" if "plaza" in masks else "historical" if historical is not None else "estimated_open_space",
                            "footprint_source": "supplied" if "footprint" in masks else "rgb_in_site",
                            "status": status, "review_hint": review, "CPR_calibrated": cpr_calibrated,
                            "plaza_review": entry.get("review_action") or "",
                            "image_filename": item.image_path.name})
        provenance.append({"case": case, "rgb": str(item.image_path), "sha256": sha256_file(item.image_path),
                           "masks": {name: {"file": str(p), "sha256": sha256_file(p)} for name, p in item.mask_paths.items()}})
        if overlays is not None:
            overlays.mkdir(parents=True, exist_ok=True)
            safe_case = re.sub(r"[^\w.-]", "_", case)
            overlay_name = f"{len(result_rows):04d}_{safe_case}.png"
            save_check_image(overlays / overlay_name, item.rgb, site, plaza, building, labels)
    if not result_rows:
        raise ValueError("No PNG inputs found")
    write_csv(out, result_rows)
    manifest = {"profile": "legacy" if legacy else "calibrated", "settings": asdict(cfg),
                "legacy_settings": LEGACY_SETTINGS,
                "cpr_calibration": CPR_SETTINGS,
                "input_cases": provenance}
    out.with_name(out.stem + "_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input", type=Path)
    input_group.add_argument("--cases", type=Path)
    parser.add_argument("--domain", choices=["AUTO", "HIGH", "LOW"], default="AUTO")
    parser.add_argument("--site-mask", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overlays", type=Path)
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.cases and args.site_mask:
        parser.error("Provide site masks in the case manifest")
    if args.cases and args.out.resolve() == args.cases.resolve():
        parser.error("Use a different path for the CSV output")
    if args.cases:
        with args.cases.open(encoding="utf-8-sig", newline="") as file:
            batch(csv.DictReader(file), args.cases.parent, args.out, args.overlays, load_profile(), legacy=args.legacy)
    else:
        if not args.input.is_dir():
            parser.error("The input directory is missing")
        batch(directory_rows(args.input, args.domain, args.site_mask), Path.cwd(), args.out, args.overlays,
              load_profile(), legacy=args.legacy)


if __name__ == "__main__":
    main()
