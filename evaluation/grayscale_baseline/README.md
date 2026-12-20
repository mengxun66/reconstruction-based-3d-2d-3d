# Grayscale baseline

Comparison of the grayscale encoding with stratified RGB on the held-out set (n = 40), measured within the same site and plaza masks.

| File | Content |
|---|---|
| `gray_recovery.csv`, `rgb_recovery.csv` | MAE, NMAE and CCC with 95 % bootstrap intervals, Wilcoxon signed-rank test (Holm-adjusted) and error direction, per parameter |
| `gray_vs_rgb.csv` | Paired differences grayscale − RGB in NMAE (percentage points) and CCC, with intervals and Wilcoxon tests |
| `gray_group.csv`, `rgb_group.csv` | Vertical vs planar parameter group comparison (floor area ratio excluded) |
| `representation.csv` | Round-trip error and background-failure diagnosis of each representation |
| `kid.csv`, `kid_subsets.csv` | Image-domain KID (InceptionV3, DINOv2) of grayscale and RGB generations against their own references, 50 subsets of 16 cases (same subsets and functions as `../image_domain/`) |
| `sensitivity_bgfail.csv` | Errors after excluding images with background failure (five seeds, grayscale, RGB, and the cases without failure in either representation) |

All tables except `kid*.csv` are written by `../robustness/seed_grayscale_stats.py` from Data S2; the central plaza ratio excludes plaza pixels that overlap the decoded building footprint (Table A.1).

NMAE is in percent; differences are grayscale minus RGB. Bootstrap intervals use 10,000 paired case resamples with `numpy.random.default_rng(20261213)`. KID values are ×10³.
