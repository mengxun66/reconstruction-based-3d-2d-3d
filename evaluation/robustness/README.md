# Robustness

| File | Content |
|---|---|
| `roundtrip_summary.csv` | Round-trip error of the encoding (D1′ − D1): mean and maximum absolute difference per parameter, RGB (development and held-out) and grayscale (held-out) |
| `threshold_summary.csv` | NMAE and CCC of each parameter at decoding thresholds 10, 15, 25, 35 and 50 (all channels) |
| `threshold_delta.csv` | Change in NMAE (percentage points) and CCC relative to threshold 25, and median change of the D4 values |
| `threshold_ranking.csv` | Rank of the parameters by NMAE at each threshold |
| `seeds_per_seed.csv` | Five-seed analysis (held-out subset, n = 20 per seed): MAE, NMAE, CCC and Wilcoxon signed-rank test of each parameter per seed, Holm-adjusted |
| `seeds_group.csv` | Vertical vs planar parameter group comparison per seed, with rank-biserial correlation and 95 % bootstrap interval |
| `seeds_kendall.csv` | Kendall's W for the agreement of parameter rankings across seeds |
| `seeds_direction.csv` | Consistency of the error direction across seeds |
| `seeds_decomposition.csv` | Decomposition of the error into seed-invariant and seed-induced parts |

The five `seeds_*` tables are written by `seed_grayscale_stats.py` from Data S2 (together with the grayscale tables in `../grayscale_baseline/`). The central plaza ratio excludes plaza pixels that overlap the decoded building footprint.

Manual site and plaza masks are fixed and do not change with the threshold. Bootstrap intervals use 10,000 case resamples with `numpy.random.default_rng(20261213)`.
