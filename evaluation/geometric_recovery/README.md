# Geometric recovery

| File | Content |
|---|---|
| `main_summary.csv` | NMAE (%) and Lin's CCC of the nine parameters, D4 RGB against D1, for the development (n = 100) and held-out (n = 40) sets; the IQR of D1 is the normalization denominator. Case-level values are in Data S2 |
| `cases_<version>.csv` | Case lists for the measurement program, one per version: `D1_eval` (D1′, RGB round trip), `D1_gray_eval` (grayscale round trip), `D4_rgb`, `D4_gray`, `D4_rgb_seed<value>` |
| `plaza_manual.csv` | Manual plaza mask of each case and version |

To recompute the case-level parameters (paths are relative to this folder):

```
for f in cases_*.csv; do
  v=${f#cases_}; v=${v%.csv}
  python ../../decoding/measurement_tool/run_metrics.py --cases $f --site-mode supplied \
      --plaza-manual plaza_manual.csv --out results/$v.csv
done
```

D1 itself is measured from the unquantized band-height arrays, which are not redistributed; its values are in Data S2 (sheet `D1`).
