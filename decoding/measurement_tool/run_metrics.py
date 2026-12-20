"""Run v1.1 metrics using case-matched D1 raw reference sites."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from legacy_metrics import DEFAULT_SETTINGS, parse_mask, save_check_image, sha256_file
from metrics_v11 import ENCODINGS, MAXH_MODES, METRICS, analyze, prepare, quantize_raw, reference_site, validate_settings
from run_metrics_v10 import CaseInput, binary_mask, directory_rows, load_case, write_csv


DEFAULT = Path(__file__).with_name('settings_v1.1.json')
THRESHOLDS = (10, 15, 25, 35, 50)


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def load_profile(path=DEFAULT):
    settings = json.loads(path.read_text(encoding='utf-8-sig'))
    validate_settings(settings)
    return settings


def case_and_masks(entry, base, settings, encoding, site_mode):
    domain = (entry.get('domain') or '').strip().upper()
    if domain not in ('LOW', 'HIGH'):
        raise ValueError(f"Explicit LOW or HIGH required for {entry.get('case', entry.get('image'))}")
    image_path = (base / entry['image']).resolve()
    raw_path = (base / entry['raw']).resolve() if entry.get('raw') else None
    if encoding == 'raw_layers':
        if raw_path and image_path != raw_path:
            raise ValueError('A raw_layers input and its D1 raw reference must point to the same file')
        raw_path = image_path
    raw = np.load(raw_path, allow_pickle=False) if raw_path else None
    if encoding == 'raw_layers':
        rgb = quantize_raw(raw, domain, settings)
        item = CaseInput(entry.get('case') or image_path.stem, image_path, domain, entry.get('seed'),
                         rgb, None, {}, {})
        data = raw
    else:
        item = load_case({key: entry[key] for key in ('image', 'case', 'domain', 'seed') if key in entry}, base)
        data = item.rgb
    if site_mode == 'D1_bbox':
        if raw is None:
            raise ValueError(f'{item.case} requires a matching D1 raw .npy file')
        site = reference_site(raw, domain, settings, item.rgb.shape[:2])
    elif entry.get('site_mask'):
        path = (base / entry['site_mask']).resolve()
        site = binary_mask(path, item.rgb.shape[:2])
        item.mask_paths['site_mask'] = path
    elif entry.get('historical_mask'):
        path = (base / entry['historical_mask']).resolve()
        with Image.open(path) as image:
            historical = np.asarray(image.convert('RGB'))
        if historical.shape != item.rgb.shape:
            raise ValueError(f'{item.case} supplied site and input must share the pixel grid')
        site, _ = parse_mask(historical, DEFAULT_SETTINGS['mask_thresholds'])
        item.mask_paths['historical_mask'] = path
    else:
        site = None
    if site is None or not site.any():
        raise ValueError(f'{item.case} requires a nonempty site mask')
    return item, data, site, raw_path


def preview_case(entry, base, settings):
    encoding = entry.get('encoding') or 'rgb_layered'
    item, data, site, _ = case_and_masks(entry, base, settings, encoding, 'D1_bbox')
    _, _, result, _ = prepare(data, item.domain, encoding, settings, site, None)
    return item, site, result, False


def read_manual(path):
    masks = {}
    for row in read_rows(path):
        key = (row['case'].strip(), row['version'].strip())
        if not all(key) or key in masks or not row['mask_path'].strip():
            raise ValueError('Manual masks require unique nonempty case, version and mask_path')
        masks[key] = (path.parent / row['mask_path']).resolve()
    return masks


def side_output(path, name):
    return path.with_name(f'{path.stem}_{name}{path.suffix}')


def folder_cases(path, domain, encoding, raw_dir=None, site_mask=None):
    if encoding == 'raw_layers':
        rows = [dict(case=file.stem, domain=domain, image=str(file.resolve())) for file in sorted(path.glob('*.npy'))]
    else:
        rows = list(directory_rows(path, domain, site_mask))
    for row in rows:
        row['encoding'] = encoding
        if raw_dir and encoding != 'raw_layers':
            row['raw'] = str((raw_dir / (row['case'] + '.npy')).resolve())
        if site_mask:
            row['site_mask'] = str(site_mask.resolve())
    return rows


def batch(entries, base, out, overlays, settings, *, encoding='rgb_layered', site_mode='D1_bbox',
          version='', manual=None,
          threshold_sensitivity=False, background_sensitivity=False, reference=None, verified_metrics=None,
          settings_path=DEFAULT):
    from recovery import reconcile_reference, recovery_rows

    manual = {} if manual is None else manual
    rows, provenance, thresholds_out, backgrounds, manual_rows = [], [], [], [], []
    ids = set()
    plaza_dir = out.with_name(out.stem + '_auto_plaza')
    plaza_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        if any((base / entry[key]).resolve() == out.resolve() for key in ('image', 'raw', 'site_mask', 'historical_mask')
               if entry.get(key)):
            raise ValueError('Choose an output path different from an input path')
        case_encoding = entry.get('encoding') or encoding
        if case_encoding not in ENCODINGS:
            raise ValueError(f'Invalid encoding {case_encoding}')
        item, data, site, raw_path = case_and_masks(entry, base, settings, case_encoding, site_mode)
        if item.case in ids:
            raise ValueError(f'Duplicate case ID: {item.case}')
        ids.add(item.case)
        args = (data, item.domain, case_encoding, settings, site, None)
        values, labels, building, chosen_plaza, diagnostic = analyze(*args)
        diagnostic['void_type_counts'] = json.dumps(diagnostic['void_type_counts'], separators=(',', ':'))
        case_version = (entry.get('version') or version).strip()
        ys, xs = np.nonzero(site)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        safe_id = ''.join(c if c.isalnum() or c in '._-' else '_' for c in item.case)
        file_stem = f'{len(rows) + 1:04d}_{safe_id}'
        auto_path = plaza_dir / (file_stem + '.png')
        Image.fromarray(chosen_plaza.astype(np.uint8) * 255).save(auto_path)
        site_px = int(site.sum())
        manual_path = manual.get((item.case, case_version))
        manual_cpr = None
        if manual_path:
            mask = binary_mask(manual_path, site.shape)
            if np.any(mask & ~site):
                raise ValueError(f'{item.case} manual plaza extends outside fixed site')
            union = int((chosen_plaza | mask).sum())
            manual_cpr = int(mask.sum()) / site_px
            manual_rows.append(dict(case=item.case, version=case_version, CPR_auto=values['CPR'],
                                    CPR_manual=manual_cpr,
                                    IoU_auto_manual=int((chosen_plaza & mask).sum()) / union if union else 1.0))
        record = dict(case=item.case, version=case_version, seed=item.seed, height_domain=item.domain, encoding=case_encoding,
                      **{name: values[name] for name in METRICS}, **diagnostic,
                      CPR_auto=values['CPR'], CPR_manual=manual_cpr,
                      site_px=site_px, site_bbox=json.dumps(bbox, separators=(',', ':')), building_pixels=int(building.sum()),
                      site_source=site_mode, plaza_source='auto',
                      status='ok' if building.any() else 'empty_footprint',
                      image_filename=item.image_path.name)
        rows.append(record)
        masks = dict(item.mask_paths, auto_plaza=auto_path)
        if manual_path:
            masks['manual_plaza'] = manual_path
        if raw_path:
            masks['D1_raw'] = raw_path
        provenance.append(dict(case=item.case, version=case_version, image=str(item.image_path), image_sha256=sha256_file(item.image_path),
                               site_source=site_mode, plaza_source='auto', encoding=case_encoding,
                               plaza_protocol='automatic', site_bbox=bbox,
                               grid_shape=list(site.shape), site_grid_sha256=sha256(site.tobytes()).hexdigest(),
                               masks={name: {'file': str(path.resolve()), 'sha256': sha256_file(path)} for name, path in masks.items()}))
        if overlays is not None:
            save_check_image(overlays / (file_stem + '.png'), item.rgb, site, chosen_plaza, building, labels)

        if threshold_sensitivity and case_encoding == 'rgb_layered':
            original = np.asarray(settings[item.domain]['thresholds_8bit'])
            for target, channels in (('R', [0]), ('G', [1]), ('B', [2]), ('all', [0, 1, 2])):
                for level in THRESHOLDS:
                    levels = original.copy()
                    levels[channels] = level
                    band = data[..., channels]
                    cutoff_low = np.minimum(levels[channels], original[channels])
                    cutoff_high = np.maximum(levels[channels], original[channels])
                    activation_changes = np.any((band > 0) & (band >= cutoff_low) & (band < cutoff_high))
                    changed = analyze(*args, thresholds=levels)[0] if activation_changes else values
                    thresholds_out.append(sensitivity_row(record, changed, target, level, levels))
        if background_sensitivity:
            changed = analyze(*args, background=True)[0]
            backgrounds.append(sensitivity_row(record, changed, 'background', 1, (None, None, None)))

    if not rows:
        raise ValueError('No cases found')
    if threshold_sensitivity and not thresholds_out:
        raise ValueError('Threshold sensitivity requires at least one rgb_layered case')
    elapsed_settings = {k: np.asarray(settings[k]['thresholds_8bit']).tolist() for k in ('LOW', 'HIGH')}
    settings_hash = sha256_file(settings_path)
    if reference is not None:
        reference_rows, verified = reconcile_reference(reference, rows, provenance, verified_metrics, settings_hash)
        result = recovery_rows(reference_rows, rows, verified, full=True)
        write_csv(side_output(out, 'recovery'), result)
        if any(row.get('CPR_manual') not in (None, '') for row in reference_rows.values()) and manual_rows:
            paired_ids = {row['case'] for row in manual_rows
                          if reference_rows[row['case']].get('CPR_manual') not in (None, '')}
            if paired_ids:
                paired = [row for row in rows if row['case'] in paired_ids]
                paired_ref = {case: reference_rows[case] for case in paired_ids}
                comparisons = [
                    dict(plaza_source=source, **row)
                    for source, metric in (('auto', 'CPR'), ('manual', 'CPR_manual'))
                    for row in recovery_rows(paired_ref, paired, (metric,), full=True)
                ]
                write_csv(side_output(out, 'plaza_manual_recovery'), comparisons)
        if thresholds_out:
            stats = []
            layered_ids = {row['case'] for row in rows if row['encoding'] == 'rgb_layered'}
            layered_ref = {case: row for case, row in reference_rows.items() if case in layered_ids}
            for target in ('R', 'G', 'B', 'all'):
                for level in THRESHOLDS:
                    group = [row for row in thresholds_out if row['target'] == target and row['threshold_8bit'] == level]
                    stats.extend(dict(target=target, threshold_8bit=level, **row) for row in recovery_rows(layered_ref, group, verified))
            write_csv(side_output(out, 'threshold_recovery'), stats)
    write_csv(out, rows)
    if thresholds_out:
        write_csv(side_output(out, 'threshold_sensitivity'), thresholds_out)
    if backgrounds:
        write_csv(side_output(out, 'background_sensitivity'), backgrounds)
    if manual_rows:
        write_csv(side_output(out, 'plaza_manual_iou'), manual_rows)
        auto = np.array([row['CPR_auto'] for row in manual_rows])
        human = np.array([row['CPR_manual'] for row in manual_rows])
        rho = float(spearmanr(auto, human).statistic) if np.ptp(auto) and np.ptp(human) else None
        write_csv(side_output(out, 'plaza_manual_agreement'),
                  [dict(n=len(auto), spearman_rho=rho, mean_auto_minus_manual=float((auto - human).mean()))])
    receipt = dict(method_version='1.1.0', settings=settings, settings_sha256=settings_hash,
                   threshold_source=settings['threshold_source'], thresholds_8bit=elapsed_settings,
                   encoding=sorted({row['encoding'] for row in rows}), maxh_mode=list(MAXH_MODES),
                   site_mode=site_mode, site_bbox_endpoint='right and bottom exclusive',
                   primary_background_tolerance=0, threshold_sensitivity=threshold_sensitivity,
                   background_sensitivity=background_sensitivity,
                   reference=str(reference) if reference is not None else None,
                   reference_verified_metrics=list(verified) if reference is not None else [], input_cases=provenance)
    out.with_name(out.stem + '_manifest.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"{len(rows)} cases | {settings['threshold_source']} | {elapsed_settings}")
    return rows


def sensitivity_row(baseline, values, target, level, levels):
    return dict(case=baseline['case'], height_domain=baseline['height_domain'], target=target, threshold_8bit=level,
                t_R=levels[0], t_G=levels[1], t_B=levels[2],
                **{name: values[name] for name in METRICS},
                **{f'delta_{name}': None if baseline[name] is None or values[name] is None else values[name]-baseline[name]
                   for name in METRICS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input', type=Path)
    group.add_argument('--cases', type=Path)
    parser.add_argument('--domain', choices=('HIGH', 'LOW'))
    parser.add_argument('--site-mask', type=Path)
    parser.add_argument('--raw-dir', type=Path, help='Same-stem D1 .npy reference files for folder input')
    parser.add_argument('--site-mode', choices=('D1_bbox', 'supplied'), default='D1_bbox')
    parser.add_argument('--encoding', choices=ENCODINGS, default='rgb_layered')
    parser.add_argument('--settings', type=Path, default=DEFAULT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--overlays', type=Path)
    parser.add_argument('--version', default='', help='Version label used to join manual plaza annotations')
    parser.add_argument('--plaza-manual', type=Path)
    parser.add_argument('--threshold-sensitivity', action='store_true')
    parser.add_argument('--background-sensitivity', action='store_true')
    parser.add_argument('--reference-metrics', type=Path)
    parser.add_argument('--verified-metrics', nargs='+', choices=METRICS,
                        help='Explicitly verify the listed definitions when using an external D1 table')
    parser.add_argument('--v10-regression', action='store_true', help='Archived behavior, for exact regression only')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.cases and (args.site_mask or args.raw_dir):
        parser.error('Put site_mask and raw paths in the case manifest')
    if any(inp and args.out.resolve() == inp.resolve() for inp in (args.cases, args.plaza_manual, args.reference_metrics, args.settings)):
        parser.error('Use a different output path from the input manifest, annotations or settings')
    if args.v10_regression:
        if not args.cases or args.encoding != 'rgb_sum_v1.0' or args.threshold_sensitivity or args.background_sensitivity or args.reference_metrics:
            parser.error('Archived regression requires --cases and --encoding rgb_sum_v1.0 without v1.1 analyses')
        import run_metrics_v10 as old
        old.batch(read_rows(args.cases), args.cases.parent, args.out, args.overlays, old.load_profile())
        return
    if args.input and (not args.input.is_dir() or not args.domain):
        parser.error('Folder input requires an existing input directory and --domain')
    if args.input and args.site_mode == 'D1_bbox' and args.encoding != 'raw_layers' and not args.raw_dir:
        parser.error('Folder input with D1_bbox requires a --raw-dir of matched reference files')
    if args.input and args.site_mode == 'supplied' and not args.site_mask:
        parser.error('Folder input with supplied site requires --site-mask')
    if args.cases:
        rows, base = read_rows(args.cases), args.cases.parent
    else:
        rows, base = folder_cases(args.input, args.domain, args.encoding, args.raw_dir, args.site_mask), Path.cwd()
    batch(rows, base, args.out, args.overlays, load_profile(args.settings), encoding=args.encoding,
          site_mode=args.site_mode, version=args.version,
          manual=read_manual(args.plaza_manual) if args.plaza_manual else None,
          threshold_sensitivity=args.threshold_sensitivity, background_sensitivity=args.background_sensitivity,
          reference=args.reference_metrics, verified_metrics=args.verified_metrics, settings_path=args.settings)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))
