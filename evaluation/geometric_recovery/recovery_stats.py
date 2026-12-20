"""Paired recovery statistics of D4 (stratified RGB) against D1 (Sections 3.6.2, 4.4 and 4.5).

Reads the case-level parameters from metadata/Data_S2_geometric_parameters.xlsx and writes
five tables to this folder:

  recovery_main.csv                 NMAE, CCC (95% bootstrap CI), Wilcoxon signed-rank test with Holm
                                    adjustment, matched-pairs rank-biserial correlation (95% CI)
  w1_main.csv                       Wasserstein distance normalized by the D1 IQR (95% CI),
                                    paired label-swap permutation test with Holm adjustment
  group_comparison.csv              height-related vs planar parameter groups (FAR excluded)
  sensitivity_bgfail_excluded.csv   NMAE and CCC after excluding images with background failure
  sensitivity_error_metrics.csv     MAE, range-normalized NMAE, median relative error and rankings

The normalization denominator is the IQR of D1 within each dataset (development n = 100,
held-out n = 40), fixed across all resamples. Every bootstrap (10,000 pair-preserving resamples)
and permutation (10,000) uses numpy.random.default_rng(20261208); cases are ordered LOW-01..52,
HIGH-01..48 (development) and EXT-HIGH-01..20, EXT-LOW-01..20 (held-out).

Usage:  python recovery_stats.py [--data-s2 PATH] [--out-dir DIR]
Requires numpy, scipy and openpyxl.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.stats import rankdata, wilcoxon


SEED = 20261208
DRAWS = 10_000
COHORTS = {"development": (100, 24), "held-out": (40, 12)}
METRICS = ("MaxH_abs", "AveH", "StdH", "TPI_abs", "FAR", "BCR", "LEI", "CPR_manual", "VCI")
COLUMNS = ("MaxH", "AveH", "StdH", "TPI", "FAR", "BCR", "LEI", "CPR", "VCI")   # names in Data S2
VERTICAL = ("AveH", "MaxH_abs", "StdH", "TPI_abs")
PLANAR = ("BCR", "LEI", "CPR_manual", "VCI")
OUTPUTS = (
    "recovery_main.csv",
    "w1_main.csv",
    "group_comparison.csv",
    "sensitivity_bgfail_excluded.csv",
    "sensitivity_error_metrics.csv",
)
ORDER = ("LOW-", "HIGH-", "EXT-HIGH-", "EXT-LOW-")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sheet_rows(workbook, name):
    rows = workbook[name].iter_rows(values_only=True)
    header = next(rows)
    return {row[0]: dict(zip(header, row)) for row in rows if row[0]}


def case_key(case):
    prefix = next(p for p in ORDER if case.startswith(p) and not (p == "HIGH-" and case.startswith("EXT")))
    return ORDER.index(prefix), int(case.rsplit("-", 1)[1])


def load_cohorts(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    raw, generated = sheet_rows(workbook, "D1"), sheet_rows(workbook, "D4_RGB")
    require(set(raw) == set(generated) and len(raw) == 140, "D1 and D4_RGB must hold the same 140 cases")
    cohorts = {}
    for dataset, (n, excluded) in COHORTS.items():
        ids = sorted((case for case in raw if raw[case]["set"] == dataset), key=case_key)
        x = np.array([[float(raw[case][c]) for c in COLUMNS] for case in ids])
        y = np.array([[float(generated[case][c]) for c in COLUMNS] for case in ids])
        fail = np.array([str(generated[case]["background_failure"]) == "True" for case in ids])
        iqr = np.diff(np.quantile(x, (0.25, 0.75), axis=0), axis=0)[0]
        require(len(ids) == n and fail.sum() == excluded, f"{dataset}: expected {n} cases, {excluded} failures")
        require(np.isfinite(x).all() and np.isfinite(y).all() and (iqr > 0).all(), f"{dataset}: invalid values")
        cohorts[dataset] = (x, y, fail, iqr)
    return cohorts


def ccc(x, y):
    mx = x.mean(axis=-1, keepdims=True)
    my = y.mean(axis=-1, keepdims=True)
    covariance = ((x - mx) * (y - my)).mean(axis=-1)
    denominator = x.var(axis=-1) + y.var(axis=-1) + np.square(mx - my)[..., 0]
    require(np.all(denominator > 0), "CCC is undefined for at least one constant identical pair")
    return 2 * covariance / denominator


def mae(x, y):
    return np.mean(np.abs(y - x), axis=-1)


def wasserstein(x, y):
    return mae(np.sort(x, axis=-1), np.sort(y, axis=-1))


def rank_biserial(d):
    ranks = rankdata(np.abs(d), axis=-1, method="average")
    ranks = ranks - np.count_nonzero(d == 0, axis=-1, keepdims=True)
    sign = np.sign(d)
    signed_sum = (ranks * sign).sum(axis=-1)
    total = (ranks * np.abs(sign)).sum(axis=-1)
    return np.divide(signed_sum, total, out=np.zeros_like(signed_sum), where=total > 0)


def bootstrap_interval(n, statistic):
    indices = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    values = statistic(indices)
    require(values.shape == (DRAWS,) and np.isfinite(values).all(), "Invalid bootstrap statistic")
    return tuple(np.percentile(values, (2.5, 97.5)))


def signed_rank(d):
    nonzero = d[d != 0]
    if nonzero.size:
        result = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
        return nonzero.size, float(result.statistic), float(result.pvalue)
    return 0, 0.0, 1.0


def holm(p):
    p = np.array(p, dtype=float)
    order = np.argsort(p, kind="stable")
    sorted_adjusted = np.minimum(1, np.maximum.accumulate((p.size - np.arange(p.size)) * p[order]))
    adjusted = np.empty_like(p)
    adjusted[order] = sorted_adjusted
    return adjusted


def verify_holm():
    example = [0.04, 0.01, 0.03, 0.002]
    require(np.allclose(holm(example), [0.06, 0.03, 0.06, 0.008], rtol=0, atol=1e-15),
            "Known Holm example failed")
    try:
        from statsmodels.stats.multitest import multipletests
    except ModuleNotFoundError:
        multipletests = None
    require(np.isclose(rank_biserial(np.array([0, 0, 1, -1, 4])), 0.5),
            "Signed ranks with ties/zeros failed the known example")
    return multipletests


def adjust_rows(rows, p_key, multipletests):
    p = [row[p_key] for row in rows]
    adjusted = holm(p)
    if multipletests:
        expected = multipletests(p, method="holm")[1]
    else:
        order = sorted(range(len(p)), key=p.__getitem__)
        expected = np.empty(len(p))
        for rank, original_index in enumerate(order):
            expected[original_index] = min(1, max((len(p) - j) * p[order[j]] for j in range(rank + 1)))
    require(np.allclose(adjusted, expected, rtol=0, atol=1e-15), "Holm cross-check failed")
    for row, value in zip(rows, adjusted):
        row["p_holm"] = value


def paired_recovery(dataset, metric, x, y, iqr):
    d = y - x
    n = len(d)
    nmae_lo, nmae_hi = bootstrap_interval(n, lambda idx: mae(x[idx], y[idx]) / iqr * 100)
    ccc_lo, ccc_hi = bootstrap_interval(n, lambda idx: ccc(x[idx], y[idx]))
    rb_lo, rb_hi = bootstrap_interval(n, lambda idx: rank_biserial(d[idx]))
    nonzero, w, p = signed_rank(d)
    return dict(dataset=dataset, metric=metric, n=n, IQR=iqr, MAE=mae(x, y),
                NMAE=mae(x, y) / iqr * 100, NMAE_lo=nmae_lo, NMAE_hi=nmae_hi,
                CCC=ccc(x, y), CCC_lo=ccc_lo, CCC_hi=ccc_hi,
                n_nonzero=nonzero, median_d=np.median(d), W=w, p=p,
                r_rb=rank_biserial(d).item(), r_rb_lo=rb_lo, r_rb_hi=rb_hi)


def distribution_difference(dataset, metric, x, y, iqr):
    n = len(x)
    w1 = wasserstein(x, y)
    nw1 = w1 / iqr
    lo, hi = bootstrap_interval(n, lambda idx: wasserstein(x[idx], y[idx]) / iqr)
    swap = np.random.default_rng(SEED).random((DRAWS, n)) < 0.5
    null = wasserstein(np.where(swap, y, x), np.where(swap, x, y)) / iqr
    p = (1 + np.count_nonzero(null >= nw1)) / (DRAWS + 1)
    return dict(dataset=dataset, metric=metric, W1=w1, NW1=nw1, NW1_lo=lo, NW1_hi=hi, p_perm=p)


def compare_groups(dataset, standardized_error):
    v = standardized_error[:, [METRICS.index(metric) for metric in VERTICAL]].mean(axis=1)
    p = standardized_error[:, [METRICS.index(metric) for metric in PLANAR]].mean(axis=1)
    d = v - p
    _, w, p_value = signed_rank(d)
    lo, hi = bootstrap_interval(len(d), lambda idx: rank_biserial(d[idx]))
    return dict(dataset=dataset, n=len(d), median_E_V=np.median(v), median_E_P=np.median(p),
                median_diff=np.median(d), W=w, p=p_value, r_rb=rank_biserial(d).item(), r_rb_lo=lo, r_rb_hi=hi)


def sensitivities(main, x, y, iqr, fail):
    common = dict(dataset=main["dataset"], metric=main["metric"])
    kept = ~fail
    nmae = mae(x[kept], y[kept]) / iqr * 100
    agreement = ccc(x[kept], y[kept])
    bg = dict(**common, n=int(kept.sum()), NMAE=nmae, CCC=agreement,
              dNMAE_vs_full=nmae-main["NMAE"], dCCC_vs_full=agreement-main["CCC"])
    span = np.ptp(x)
    positive = x > 0
    require(span > 0 and positive.any(), f"Range/relative-error analysis undefined: {common}")
    relative = np.median(np.abs(y[positive] - x[positive]) / x[positive])
    error = dict(**common, MAE=main["MAE"], D1_range=span, NMAE_range=main["MAE"] / span * 100,
                 median_rel_err=relative, n_positive=int(positive.sum()), NMAE_IQR=main["NMAE"])
    return bg, error


def analyze(cohorts, multipletests):
    all_main, all_w1, groups, all_bg, all_errors = [], [], [], [], []
    for dataset, (x, y, fail, iqr) in cohorts.items():
        main, w1, bg, errors = [], [], [], []
        for j, metric in enumerate(METRICS):
            row = paired_recovery(dataset, metric, x[:, j], y[:, j], iqr[j])
            main.append(row)
            w1.append(distribution_difference(dataset, metric, x[:, j], y[:, j], iqr[j]))
            b, e = sensitivities(row, x[:, j], y[:, j], iqr[j], fail)
            bg.append(b)
            errors.append(e)
        adjust_rows(main, "p", multipletests)
        adjust_rows(w1, "p_perm", multipletests)
        for row in main:
            row["direction"] = "ns"
            if row["p_holm"] < 0.05 and row["r_rb"] != 0:
                row["direction"] = "over" if row["r_rb"] > 0 else "under"
        for key, name in (("NMAE_IQR", "rank_IQR"), ("NMAE_range", "rank_range"),
                          ("median_rel_err", "rank_relerr")):
            ranks = rankdata([row[key] for row in errors], method="min")
            for row, rank in zip(errors, ranks):
                row[name] = int(rank)
        groups.append(compare_groups(dataset, np.abs(y - x) / iqr))
        all_main.extend(main)
        all_w1.extend(w1)
        all_bg.extend(bg)
        all_errors.extend(errors)
    return all_main, all_w1, groups, all_bg, all_errors


def write_table(path, rows, columns=None):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-s2", type=Path, default=here.parents[1] / "metadata" / "Data_S2_geometric_parameters.xlsx")
    parser.add_argument("--out-dir", type=Path, default=here)
    args = parser.parse_args()
    multipletests = verify_holm()
    results = analyze(load_cohorts(args.data_s2), multipletests)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    main_columns = ["dataset", "metric", "n", "IQR", "MAE", "NMAE", "NMAE_lo", "NMAE_hi", "CCC",
                    "CCC_lo", "CCC_hi", "n_nonzero", "median_d", "W", "p", "p_holm", "r_rb",
                    "r_rb_lo", "r_rb_hi", "direction"]
    for filename, rows in zip(OUTPUTS, results):
        write_table(args.out_dir / filename, rows, main_columns if filename == "recovery_main.csv" else None)
    print(f"Wrote {len(OUTPUTS)} tables to {args.out_dir}")


if __name__ == "__main__":
    main()
