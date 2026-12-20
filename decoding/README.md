# Decoding and measurement

`measurement_tool/` is the Python program (method version 1.1.0) that decodes height images and measures the nine parameters. All results in the manuscript, Data S2 and the tables in `evaluation/` were produced with this code; running it on the files of this repository reproduces the archived case-level values (differences below 10⁻¹³).

## Requirements

Python 3.10 or later with the packages in `measurement_tool/requirements.txt` (the archived run used Python 3.12, NumPy 2.2.6, SciPy 1.16.3, OpenCV 4.12, Pillow 11.3; reproduction was also checked with NumPy 2.5, SciPy 1.18, OpenCV 5.0, Pillow 13).

```
pip install -r decoding/measurement_tool/requirements.txt
```

## Usage

The program reads one case list per version (one row per case) and writes one CSV row per case. Case lists for every published version are in `evaluation/geometric_recovery/`, with paths relative to that folder:

```
cd evaluation/geometric_recovery
python ../../decoding/measurement_tool/run_metrics.py \
    --cases cases_D4_rgb.csv --site-mode supplied \
    --plaza-manual plaza_manual.csv --out results/D4_rgb.csv
```

Case-list columns: `case`, `domain` (`LOW` or `HIGH`), `image`, `raw` (left empty: the unquantized band-height arrays of D1 are not redistributed), `encoding` (`rgb_layered` or `gray`), `version`, `site_mask`. Each run also writes `<out>_manifest.json` (settings, thresholds and SHA-256 of every input), automatic plaza masks for diagnosis (`<out>_auto_plaza/`) and agreement tables between manual and automatic plaza masks.

Options used for the published results: `--site-mode supplied` and `--plaza-manual`. `--threshold-sensitivity` adds the decoding-threshold analysis (thresholds 10, 15, 25, 35 and 50, varied per channel and for all channels).

## Decoding rules (`settings_v1.1.json`)

| | Low-rise | High-rise |
|---|---|---|
| Band bases (m) | 0, 8, 16 | 0, 20, 40 |
| Band thickness ΔH (m) | 8 | 20 |
| Grayscale full scale (m) | 24 | 60 |

- A channel is active when its value is ≥ 25 (all three channels). Within an active band, height above the band base is C·ΔH/255.
- Roof height is the absolute top of the highest active band; occupied thickness is the sum over active bands (each band is assumed solid from its base up to the encoded top).
- Grayscale images are decoded from the mean of the three channels, z = V·H₃/255; occupied thickness equals roof height.
- Building footprint: roof height ≥ 3 m; 8-connected components smaller than 50 pixels are removed.
- Parameters are measured inside the hand-drawn site mask of each case (`data/site_masks/`), which is shared by all versions of the case. Building pixels outside the site are excluded and reported as `outside_site_px` / `outside_site_frac`.
- The central plaza ratio (`CPR_manual`) uses the manual plaza masks in `data/plaza_masks/`. The `CPR` column is the automatic plaza estimate, reported for diagnosis only.

Diagnostic columns include `void_px_frac`, `transition_px_frac`, `border_building_frac`, `background_failure` and `roof_minus_sum_mean`.

## Files

| File | Role |
|---|---|
| `run_metrics.py` | Command-line entry point |
| `metrics_v11.py` | Decoding and the nine parameters |
| `auto_masks.py` | Automatic plaza masks (diagnostic) |
| `recovery.py` | Summary statistics helpers |
| `legacy_metrics.py`, `run_metrics_v10.py`, `cpr_calibration.py`, `legacy_settings.json`, `calibration.json`, `cpr_calibration.json` | Shared geometry routines and the archived v1.0 behaviour of the initial submission (`--v10-regression`), kept because v1.1 imports them; not used for the revised results |
| `settings_v1.1.json` | Fixed settings of method version 1.1.0 |

The Grasshopper decoding definition of the initial submission, which used channel-specific thresholds, is superseded.
