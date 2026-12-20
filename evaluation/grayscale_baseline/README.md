# Grayscale baseline

Comparison of the grayscale encoding with stratified RGB on the held-out set (n = 40), measured within the same site and plaza masks.

| File | Content |
|---|---|
| `gray_recovery.csv`, `rgb_recovery.csv` | MAE, NMAE and CCC with 95 % bootstrap intervals, Wilcoxon signed-rank test (Holm-adjusted) and error direction, per parameter |
| `gray_vs_rgb.csv` | Paired differences grayscale − RGB in NMAE (percentage points) and CCC, with intervals and Wilcoxon tests |
| `gray_group.csv`, `rgb_group.csv` | Vertical vs planar parameter group comparison (floor area ratio excluded) |
| `representation.csv` | Round-trip error and background-failure diagnosis of each representation |
| `kid.csv`, `kid_subsets.csv` | Image-domain KID (InceptionV3, DINOv2) of grayscale and RGB generations against their references, 50 subsets of 16 cases |
| `rgb_overlap_check.csv` | Overlap between manual plaza masks and decoded buildings, RGB |
| `sensitivity_bgfail.csv` | Errors after excluding images with background failure (grayscale and the five seeds) |
| `sensitivity_cpr_overlap.csv` | Central plaza ratio with and without plaza–building overlap pixels (grayscale and the five seeds) |

NMAE is in percent; differences are grayscale minus RGB. Bootstrap intervals use 10,000 paired case resamples with `numpy.random.default_rng(20261213)`. KID values are ×10³.
