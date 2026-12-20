"""Quantize band heights into the stratified RGB image (Eq. 1) and the grayscale baseline image.

Input: the 512 x 512 x 3 float32 output of ProjectBands (little-endian, C order, channels R, G, B),
holding for every pixel the height of the highest solid point within each band above the band base
(0 = empty band or background). Band width dH = 8 m (low-rise, bands 0-8, 8-16, 16-24 m) or 20 m
(high-rise, bands 0-20, 20-40, 40-60 m).

  RGB:        C_k = round(255 * h_k / dH)                       (k = R, G, B; 0 if the band is empty)
  grayscale:  V   = round(255 * z_roof / H3),  z_roof = max over occupied bands of (H_{k-1} + h_k)

Rounding is half-up (floor(x + 0.5)). The decoder in decoding/measurement_tool reads both images.

Usage:
  python quantize.py CASE.f32 --band 8 --rgb CASE.png [--gray CASE_gray.png]
  python quantize.py CASE.npy --band 20 --absolute --rgb CASE.png    # absolute band-top elevations
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 512


def load(path, absolute, band):
    path = Path(path)
    if path.suffix == ".npy":
        heights = np.load(path).astype(np.float64)
    else:
        heights = np.fromfile(path, dtype="<f4").reshape(SIZE, SIZE, 3).astype(np.float64)
    assert heights.shape == (SIZE, SIZE, 3) and np.isfinite(heights).all()
    if absolute:   # band-top elevations above ground -> heights above each band base
        base = np.arange(3) * band
        heights = np.where(heights > 0, heights - base, 0.0)
    assert heights.min() >= 0 and heights.max() <= band + 1e-6
    return heights


def to_rgb(local, band):
    rgb = np.floor(local * (255 / band) + 0.5).astype(np.uint8)
    decoded = rgb * (band / 255)
    assert np.abs(decoded - local).max() <= band / 510 + 1e-7   # half a quantization step
    return rgb


def to_gray(local, band):
    base = np.arange(3) * band
    roof = np.max(np.where(local > 0, local + base, 0.0), axis=-1)
    value = np.floor(roof * (255 / (3 * band)) + 0.5).astype(np.uint8)
    return np.repeat(value[..., None], 3, axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("heights", help="ProjectBands output (.f32) or a .npy array of shape 512 x 512 x 3")
    parser.add_argument("--band", type=float, required=True, choices=(8.0, 20.0), help="band width dH in metres")
    parser.add_argument("--absolute", action="store_true", help="input holds band-top elevations above ground")
    parser.add_argument("--rgb", type=Path, help="output stratified RGB PNG")
    parser.add_argument("--gray", type=Path, help="output grayscale PNG")
    args = parser.parse_args()
    local = load(args.heights, args.absolute, args.band)
    if args.rgb:
        Image.fromarray(to_rgb(local, args.band)).save(args.rgb)
    if args.gray:
        Image.fromarray(to_gray(local, args.band)).save(args.gray)


if __name__ == "__main__":
    main()
