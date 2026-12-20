# Geometric recovery

| File | Content |
|---|---|
| `main_summary.csv` | NMAE (%) and Lin's CCC of the nine parameters, D4 RGB against D1, for the development (n = 100) and held-out (n = 40) sets; the IQR of D1 is the normalization denominator. Case-level values are in Data S2 |
| `cases_<version>.csv` | Case lists for the measurement program, one per version: `D1_eval` (D1′, RGB round trip), `D1_gray_eval` (grayscale round trip), `D4_rgb`, `D4_gray`, `D4_rgb_seed<value>` |
| `plaza_manual.csv` | Manual plaza mask of each case and version |
| `recovery_stats.py` | Paired recovery statistics from Data S2 (writes the five tables below) |
| `recovery_main.csv` | NMAE and CCC with 95 % bootstrap intervals, Wilcoxon signed-rank test (Holm-adjusted), matched-pairs rank-biserial correlation, direction of shift |
| `w1_main.csv` | Wasserstein distance normalized by the D1 IQR (95 % interval), paired label-swap permutation test (Holm-adjusted) |
| `group_comparison.csv` | Height-related vs planar parameter groups (FAR excluded) |
| `sensitivity_bgfail_excluded.csv` | NMAE and CCC after excluding images with background failure |
| `sensitivity_error_metrics.csv` | MAE, range-normalized NMAE, median relative error and the parameter rankings under each |

To recompute the statistics: `python recovery_stats.py` (numpy, scipy, openpyxl; 10,000 bootstrap resamples and permutations with `numpy.random.default_rng(20261208)`).

To recompute the case-level parameters (paths are relative to this folder):

```
for f in cases_*.csv; do
  v=${f#cases_}; v=${v%.csv}
  python ../../decoding/measurement_tool/run_metrics.py --cases $f --site-mode supplied \
      --plaza-manual plaza_manual.csv --out results/$v.csv
done
```

D1 itself is measured from the unquantized band-height arrays, which are not redistributed; its values are in Data S2 (sheet `D1`).
