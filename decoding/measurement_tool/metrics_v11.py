"""Decode absolute height bands and measure geometry on a fixed reference site."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from auto_masks import AutoSettings, automatic_plaza, encode_masks, pixel_scale
from legacy_metrics import MethodSettings, clean_small_components, compute_metrics_from_arrays, decode_height, DEFAULT_SETTINGS


ENCODINGS = ('rgb_layered', 'raw_layers', 'gray', 'rgb_sum_v1.0')
MAXH_MODES = ('abs', 'p8595', 'area')
METRICS = ('AveH', 'StdH', 'FAR', 'BCR', 'LEI', 'CPR', 'VCI',
           *(f'{metric}_{mode}' for metric in ('MaxH', 'TPI') for mode in MAXH_MODES))


@dataclass(frozen=True)
class Decoded:
    roof: np.ndarray
    thickness: np.ndarray
    footprint: np.ndarray
    missing_bottom: np.ndarray
    missing_middle: np.ndarray
    transition: np.ndarray


def validate_settings(settings):
    if settings.get('method_version') != '1.1.0' or not settings.get('threshold_source'):
        raise ValueError('The v1.1 settings require method_version 1.1.0 and threshold_source')
    if settings.get('D1_bbox_padding_px') != 0:
        raise ValueError('The D1 raw footprint rectangle has zero padding')
    if settings['auto_masks']['background_tolerance'] != 0 or settings['connectivity'] != 8 or settings['percentile_method'] != 'linear':
        raise ValueError('Formal v1.1 settings require background tolerance 0, 8 connectivity and linear percentiles')
    for domain in ('LOW', 'HIGH'):
        layer = settings[domain]
        base, step, cutoffs = (np.asarray(layer[k], dtype=float) for k in ('base_m', 'layer_thickness_m', 'thresholds_8bit'))
        if any(a.shape != (3,) or not np.isfinite(a).all() for a in (base, step, cutoffs)):
            raise ValueError(f'{domain} requires three finite bases, thicknesses and thresholds')
        if np.any(step <= 0) or not np.allclose(base, np.r_[0, np.cumsum(step)[:2]]):
            raise ValueError(f'{domain} layer bases must match cumulative layer thicknesses')
        if np.any((cutoffs < 0) | (cutoffs > 200)):
            raise ValueError(f'{domain} channel threshold outside the documented range 0–200')
        if not math.isfinite(layer['gray_max_m']) or layer['gray_max_m'] <= 0:
            raise ValueError(f'{domain} gray_max_m must be positive')
        if settings['threshold_source'] == 'spec_default_author_approved':
            expected = [25, 25, 25]
            if not np.allclose(cutoffs, expected):
                raise ValueError(f'{domain} thresholds disagree with the selected specification defaults')


def raw_thickness(raw, layer):
    bases = np.asarray(layer['base_m'], dtype=float)
    widths = np.asarray(layer['layer_thickness_m'], dtype=float)
    if (not isinstance(raw, np.ndarray) or raw.ndim != 3 or raw.shape[-1] != 3
            or min(raw.shape[:2]) == 0 or raw.dtype.kind != 'f' or raw.dtype.itemsize != 4):
        raise ValueError('Raw tops must be a float32 array of shape (height, width, 3)')
    active = np.isfinite(raw) & (raw != 0)
    local = np.where(active, raw - bases, 0)
    if np.isinf(raw).any() or np.any(active & ((local < 0) | (local > widths))):
        raise ValueError('Raw tops exceed the band limits')
    return local


def quantize_raw(raw, domain, settings):
    layer = settings[domain]
    local = raw_thickness(raw, layer)
    return np.floor(local * (255 / np.asarray(layer['layer_thickness_m'])) + .5).astype(np.uint8)


def decode(rgb, domain, encoding, settings, thresholds=None):
    layer = settings[domain]
    minimum = settings['shared']['min_building_height']
    blank = np.zeros(rgb.shape[:2], dtype=bool)
    if encoding == 'gray':
        roof = layer['gray_max_m'] * rgb.mean(axis=-1) / 255.0
        return Decoded(roof, roof, roof >= minimum, blank, blank, blank)
    if encoding == 'rgb_sum_v1.0':
        roof = decode_height(rgb, layer['layer_thickness_m'][0])
        return Decoded(roof, roof, roof >= minimum, blank, blank, blank)
    if encoding not in ('rgb_layered', 'raw_layers'):
        raise ValueError(f'Unknown encoding: {encoding}')
    levels = np.array(layer['thresholds_8bit'] if thresholds is None else thresholds)
    widths = np.asarray(layer['layer_thickness_m'])
    if encoding == 'raw_layers':
        local = raw_thickness(rgb, layer)
        values = local * 255 / widths
        active = (local > 0) & (local >= levels * widths / 255)
    else:
        values = rgb.astype(float)
        local = values * widths / 255
        active = (values > 0) & (values >= levels)
    occupied = local * active
    roof = np.max(np.where(active, occupied + np.array(layer['base_m']), 0), axis=-1)
    footprint = active.any(axis=-1) & (roof >= minimum)
    missing_bottom = ~active[..., 0] & (active[..., 1] | active[..., 2])
    missing_middle = ~active[..., 1] & active[..., 2]
    return Decoded(roof, occupied.sum(axis=-1), footprint, missing_bottom, missing_middle,
                   (abs(values - levels) <= 15).any(axis=-1))


def minimum_pixels(settings, shape):
    return max(1, round(settings['shared']['min_component_area'] * pixel_scale(shape)**2))


def reference_site(raw, domain, settings, shape):
    if raw.shape[:2] != shape:
        raise ValueError('D1 raw and input must share the same pixel grid')
    candidate = decode(raw, domain, 'raw_layers', settings).footprint
    footprint = clean_small_components(candidate, minimum_pixels(settings, shape), connectivity=8)
    y, x = np.nonzero(footprint)
    if not x.size:
        raise ValueError('D1 raw has no valid footprint for a fixed reference site')
    site = np.zeros(shape, dtype=bool)
    site[y.min():y.max() + 1, x.min():x.max() + 1] = True
    return site


def void_diagnostics(decoded, building, minimum):
    region = void_region(decoded, building, minimum)
    count, _ = cv2.connectedComponents(region.astype(np.uint8), connectivity=8)
    bottom, middle = decoded.missing_bottom, decoded.missing_middle
    n = int(building.sum())
    return dict(void_px_frac=int(region.sum()) / n if n else 0.0, void_regions=count - 1,
                void_type_counts=dict(missing_bottom_only=int((region & bottom & ~middle).sum()),
                                      missing_middle_only=int((region & middle & ~bottom).sum()),
                                      missing_bottom_and_middle=int((region & bottom & middle).sum())))


def void_region(decoded, building, minimum):
    candidate = building & (decoded.missing_bottom | decoded.missing_middle)
    return clean_small_components(candidate, minimum, connectivity=8)


def symmetric_background(rgb, footprint, tolerance):
    """Sensitivity only: remove matching corner-connected background in either encoding."""
    side = max(1, round(min(footprint.shape) * 0.035))
    corners = [rgb[:side, :side], rgb[:side, -side:], rgb[-side:, :side], rgb[-side:, -side:]]
    colors = np.array([np.median(patch.reshape(-1, 3), axis=0) for patch in corners])
    agree = abs(colors[:, None] - colors[None, :]).max(axis=-1) <= tolerance
    group = agree[agree.sum(axis=1).argmax()]
    if group.sum() < 3:
        return footprint
    close = (abs(rgb - np.median(colors[group], axis=0)).max(axis=-1) <= tolerance)
    _, labels = cv2.connectedComponents(close.astype(np.uint8), connectivity=8)
    edges = [labels[0, :side], labels[0, -side:], labels[-1, :side], labels[-1, -side:]]
    region = np.unique(np.concatenate([edge for edge, chosen in zip(edges, group) if chosen]))
    background = np.isin(labels, region[region != 0]) & footprint
    return footprint & ~background if background.sum() >= 0.03 * footprint.size else footprint


def prepare(rgb, domain, encoding, settings, site, plaza, footprint=None, thresholds=None, background=False):
    if site is None or not site.any():
        raise ValueError('v1.1 requires a nonempty site')
    decoded = decode(rgb, domain, encoding, settings, thresholds)
    candidates = decoded.footprint
    if background:
        candidates = symmetric_background(rgb, candidates, settings['background_sensitivity_tolerance'])
    if footprint is not None:
        candidates = candidates & footprint
    minimum = minimum_pixels(settings, candidates.shape)
    building = clean_small_components(candidates, minimum, connectivity=8)
    if plaza is None:
        plaza = automatic_plaza(building, site, AutoSettings())
    return decoded, building, plaza, minimum


def analyze(rgb, domain, encoding, settings, site, plaza, footprint=None, thresholds=None, background=False):
    decoded, building, plaza, minimum = prepare(rgb, domain, encoding, settings, site, plaza, footprint, thresholds, background)
    options = dict(settings['shared'], min_component_area=minimum)
    options['max_neck_radius'] = max(1, round(options['max_neck_radius'] * pixel_scale(building.shape)))
    values, labels, *_ = compute_metrics_from_arrays(
        rgb, encode_masks(site, plaza), '', domain, 0, MethodSettings(**options), DEFAULT_SETTINGS['mask_thresholds'],
        roof=decoded.roof, thickness=decoded.thickness, footprint=building, clip_to_site=True)
    if building.any():
        roof = decoded.roof[building]
        maximum = dict(abs=values['MaxH_abs'], p8595=(values['P85'] + values['P95']) / 2,
                       area=float(np.partition(roof, roof.size - minimum)[roof.size - minimum]))
        for mode, height in maximum.items():
            values[f'MaxH_{mode}'] = height
            values[f'TPI_{mode}'] = 1 - values['AveH'] / height
    else:
        values.update({key: (0.0 if key in ('FAR', 'BCR', 'CPR') else None) for key in METRICS})
        values['CPR'] = int(plaza.sum()) / int(site.sum())
    h, w = building.shape
    band = max(1, round(min(h, w) * .04))
    border = np.ones_like(building)
    border[band:-band, band:-band] = False
    border_fraction = float(building[border].mean())
    outside = int((building & ~site).sum())
    legacy_height = (raw_thickness(rgb, settings[domain]).sum(axis=-1) if encoding == 'raw_layers'
                     else decode_height(rgb, settings[domain]['layer_thickness_m'][0]))
    diagnostic = void_diagnostics(decoded, building, minimum)
    diagnostic.update(transition_px_frac=float(decoded.transition[building].mean()) if building.any() and encoding in ('rgb_layered', 'raw_layers') else None,
                      border_building_frac=border_fraction, background_failure=border_fraction > .5,
                      roof_minus_sum_mean=float((decoded.roof[building] - legacy_height[building]).mean())
                      if building.any() else None, outside_site_px=outside,
                      outside_site_frac=outside / int(building.sum()) if building.any() else 0.0)
    return values, labels, building, plaza, diagnostic
