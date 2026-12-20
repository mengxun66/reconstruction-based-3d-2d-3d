"""Five-seed analysis and grayscale-vs-RGB comparison on the held-out set (Sections 4.6 and 4.7, Tables S6 and S7).

Reads the case-level parameters from metadata/Data_S2_geometric_parameters.xlsx (sheets D1, D4_RGB,
D4_gray and D4_seeds) and the grayscale images in data/D3_gray_heldout_40, and writes

  evaluation/robustness/          seeds_per_seed.csv, seeds_group.csv, seeds_kendall.csv,
                                  seeds_direction.csv, seeds_decomposition.csv
  evaluation/grayscale_baseline/  rgb_recovery.csv, gray_recovery.csv, gray_vs_rgb.csv, rgb_group.csv,
                                  gray_group.csv, sensitivity_bgfail.csv, representation.csv

The statistical functions are those of evaluation/geometric_recovery/recovery_stats.py. NMAE uses the
IQR of the 40 held-out D1 cases. Bootstrap intervals use 10,000 pair-preserving resamples with
numpy.random.default_rng(20261213); the RGB rows are those of the main analysis (seed 20261208).
The central plaza ratio excludes plaza pixels that overlap the decoded building footprint, as in Data S2.

Usage:  python seed_grayscale_stats.py [--data-s2 PATH]
Requires numpy, scipy, openpyxl and Pillow.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from PIL import Image
from scipy.stats import friedmanchisquare, rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "geometric_recovery"))
import recovery_stats as rs  # noqa: E402

SEEDS = (1214680439, 2570413463, 3815504307, 4033192386, 4138152119)
M = rs.METRICS
GRAY_DIR = ROOT / "data" / "D3_gray_heldout_40"
ROUNDTRIP = HERE / "roundtrip_summary.csv"


def read_sheet(workbook, name):
    rows = workbook[name].iter_rows(values_only=True)
    header = next(rows)
    return [dict(zip(header, row)) for row in rows if row[0]]


def values(rows, cases):
    by_case = {row["case_id"]: row for row in rows}
    return np.array([[float(by_case[c][col]) for col in rs.COLUMNS] for c in cases])


def flags(rows, cases):
    by_case = {row["case_id"]: row for row in rows}
    return np.array([str(by_case[c]["background_failure"]) == "True" for c in cases])


def holm_rows(rows, multipletests, direction=True):
    rs.adjust_rows(rows, "p", multipletests)
    if direction:
        for row in rows:
            row["direction"] = "ns"
            if row["p_holm"] < 0.05 and row["r_rb"] != 0:
                row["direction"] = "over" if row["r_rb"] > 0 else "under"


def ccc_or_na(x, y):
    if len(x) and x.var() + y.var() + (x.mean() - y.mean()) ** 2 > 0:
        return rs.ccc(x, y)
    return "NA"


def seeds(d1, rgb, seed_rows, iq, multipletests, out):
    cases = sorted({r["case_id"] for r in seed_rows}, key=rs.case_key)
    x = values(d1, cases)
    ys = {s: values([r for r in seed_rows if int(r["seed"]) == s], cases) for s in SEEDS}
    ys["main20"] = values(rgb, cases)
    per, groups, scores = [], [], []
    for s, y in ys.items():
        block = []
        for j, metric in enumerate(M):
            d = (y - x)[:, j]
            n, w, p = rs.signed_rank(d)
            block.append(dict(group=s, metric=metric, n=len(cases), MAE=np.abs(d).mean(),
                              NMAE=np.abs(d).mean() * 100 / iq[j], CCC=rs.ccc(x[:, j], y[:, j]),
                              n_nonzero=n, median_d=np.median(d), W=w, p=p, r_rb=float(rs.rank_biserial(d))))
        holm_rows(block, multipletests)
        per.extend(block)
        group = rs.compare_groups(s, np.abs(y - x) / iq)
        group.pop("dataset")
        groups.append(dict(group=s, **group))
        if s != "main20":
            scores.append([row["NMAE"] for row in block])
    ranks = rankdata(scores, axis=1)
    chi2, p = friedmanchisquare(*np.array(scores).T)
    kendall_w = chi2 / (len(SEEDS) * (len(M) - 1))
    kendall = [dict(W=kendall_w, chi2=chi2, df=len(M) - 1, p=p, seed=s, **dict(zip(M, r))) for s, r in zip(SEEDS, ranks)]
    e = (np.stack([ys[s] for s in SEEDS]) - x) / iq
    total, invariant, induced = (e ** 2).mean((0, 1)), (e.mean(0) ** 2).mean(0), e.var(0).mean(0)
    decomposition, direction = [], []
    for j, metric in enumerate(M):
        decomposition.append(dict(metric=metric, total=total[j], seed_invariant=invariant[j],
                                  seed_induced=induced[j], seed_induced_share=induced[j] / total[j]))
        *five, base = per[j::len(M)]
        direction.append(dict(metric=metric, r_rb_main20=base["r_rb"],
                              n_same_sign=sum(np.sign(r["r_rb"]) == np.sign(base["r_rb"]) for r in five),
                              **{"n_" + k: sum(r["direction"] == k for r in five) for k in ("over", "under", "ns")}))
    for name, rows in [("seeds_per_seed", per), ("seeds_group", groups), ("seeds_kendall", kendall),
                       ("seeds_decomposition", decomposition), ("seeds_direction", direction)]:
        rs.write_table(out / f"{name}.csv", rows)
    return cases, ys


def grayscale(d1, rgb, gray, seed_rows, seed_cases, seed_values, iq, multipletests, out):
    cases = sorted((r["case_id"] for r in gray), key=rs.case_key)
    x, y, g = values(d1, cases), values(rgb, cases), values(gray, cases)

    rs.SEED = 20261208                                   # RGB rows: identical to the main analysis
    rgb_rows = [rs.paired_recovery("held-out", m, x[:, j], y[:, j], iq[j]) for j, m in enumerate(M)]
    holm_rows(rgb_rows, multipletests)
    rgb_group = rs.compare_groups("held-out", np.abs(y - x) / iq)
    rs.SEED = 20261213

    gray_rows, comparison = [], []
    for j, metric in enumerate(M):
        a, b, c = x[:, j], y[:, j], g[:, j]
        row = rs.paired_recovery("held-out", metric, a, c, iq[j])
        gray_rows.append(row)
        d = np.abs(c - a) / iq[j] - np.abs(b - a) / iq[j]
        _, w, p = rs.signed_rank(d)
        lo, hi = rs.bootstrap_interval(len(d), lambda i: d[i].mean(1) * 100)
        cl, ch = rs.bootstrap_interval(len(d), lambda i: rs.ccc(a[i], c[i]) - rs.ccc(a[i], b[i]))
        rl, rh = rs.bootstrap_interval(len(d), lambda i: rs.rank_biserial(d[i]))
        base = rgb_rows[j]
        comparison.append(dict(metric=metric, NMAE_rgb=base["NMAE"], NMAE_gray=row["NMAE"], dNMAE=row["NMAE"] - base["NMAE"],
                               dNMAE_lo=lo, dNMAE_hi=hi, CCC_rgb=base["CCC"], CCC_gray=row["CCC"],
                               dCCC=row["CCC"] - base["CCC"], dCCC_lo=cl, dCCC_hi=ch, W=w, p=p, p_holm=None,
                               r_rb=float(rs.rank_biserial(d)), r_rb_lo=rl, r_rb_hi=rh))
    holm_rows(gray_rows, multipletests)
    holm_rows(comparison, multipletests, direction=False)
    gray_group = rs.compare_groups("held-out", np.abs(g - x) / iq)

    fail_gray, fail_rgb = flags(gray, cases), flags(rgb, cases)
    sensitivity = []
    seed_x = values(d1, seed_cases)
    for s in SEEDS:
        keep = ~flags([r for r in seed_rows if int(r["seed"]) == s], seed_cases)
        a, b = seed_x[keep], seed_values[s][keep]
        for k, metric in enumerate(M):
            sensitivity.append(dict(group=s, n=int(keep.sum()), metric=metric,
                                    NMAE=np.abs(a - b).mean(0)[k] * 100 / iq[k] if keep.any() else "NA",
                                    CCC=ccc_or_na(a[:, k], b[:, k]) if keep.sum() > 1 else "NA",
                                    CCC_formula_n1=ccc_or_na(a[:, k], b[:, k]) if keep.sum() == 1 else ""))
    for name, b, fail in (("gray", g, fail_gray), ("rgb", y, fail_rgb)):
        keep = ~fail
        for k, metric in enumerate(M):
            sensitivity.append(dict(group=name, n=int(keep.sum()), metric=metric,
                                    NMAE=np.abs(x[keep] - b[keep]).mean(0)[k] * 100 / iq[k],
                                    CCC=ccc_or_na(x[keep][:, k], b[keep][:, k]), CCC_formula_n1=""))
    both = ~(fail_gray | fail_rgb)
    for k, metric in enumerate(M):
        ng = np.abs(x[both] - g[both]).mean(0)[k] * 100 / iq[k]
        nr = np.abs(x[both] - y[both]).mean(0)[k] * 100 / iq[k]
        sensitivity.append(dict(group="common", n=int(both.sum()), metric=metric, NMAE_gray=ng, NMAE_rgb=nr, dNMAE=ng - nr))

    import csv
    with ROUNDTRIP.open(encoding="utf-8") as handle:
        representation = [dict(kind="roundtrip", **r) for r in csv.DictReader(handle) if r["dataset"] == "held-out"]
    domains = {r["case_id"]: r["height_domain"] for r in gray}
    lights = []
    for case, fail in zip(cases, fail_gray):
        image = np.asarray(Image.open(GRAY_DIR / f"{case}.png").convert("RGB")).mean(2)
        edge = np.ones(image.shape, bool)
        edge[12:-12, 12:-12] = False
        v = float(np.median(image[edge]))
        h = v * {"high": 60, "low": 24}[domains[case].lower()] / 255
        lights.append(dict(kind="border", encoding="gray", case=case, domain=domains[case].upper(),
                           V_bg=v, bg_m=h, ge3=h >= 3, background_failure=bool(fail)))
    representation += [dict(kind="summary", encoding="gray", n=len(cases), n_bgfail=int(fail_gray.sum()),
                            n_ge3=sum(r["ge3"] for r in lights)),
                       dict(kind="summary", encoding="RGB", n=len(cases), n_bgfail=int(fail_rgb.sum()))]
    representation += lights
    columns = list(dict.fromkeys(k for row in representation for k in row))
    main_columns = ["dataset", "metric", "n", "IQR", "MAE", "NMAE", "NMAE_lo", "NMAE_hi", "CCC", "CCC_lo", "CCC_hi",
                    "n_nonzero", "median_d", "W", "p", "p_holm", "r_rb", "r_rb_lo", "r_rb_hi", "direction"]
    rs.write_table(out / "rgb_recovery.csv", rgb_rows, main_columns)
    rs.write_table(out / "gray_recovery.csv", gray_rows, main_columns)
    rs.write_table(out / "gray_vs_rgb.csv", comparison)
    rs.write_table(out / "rgb_group.csv", [rgb_group])
    rs.write_table(out / "gray_group.csv", [gray_group])
    rs.write_table(out / "sensitivity_bgfail.csv", sensitivity,
                   ["group", "n", "metric", "NMAE", "CCC", "CCC_formula_n1", "NMAE_gray", "NMAE_rgb", "dNMAE"])
    rs.write_table(out / "representation.csv", representation, columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-s2", type=Path, default=ROOT / "metadata" / "Data_S2_geometric_parameters.xlsx")
    parser.add_argument("--out-root", type=Path, default=ROOT / "evaluation")
    args = parser.parse_args()
    workbook = load_workbook(args.data_s2, read_only=True, data_only=True)
    d1, rgb, gray, seed_rows = (read_sheet(workbook, s) for s in ("D1", "D4_RGB", "D4_gray", "D4_seeds"))
    held_out = sorted((r["case_id"] for r in d1 if r["set"] == "held-out"), key=rs.case_key)
    iq = np.diff(np.quantile(values(d1, held_out), (0.25, 0.75), axis=0), axis=0)[0]
    multipletests = rs.verify_holm()
    rs.SEED = 20261213
    (args.out_root / "robustness").mkdir(parents=True, exist_ok=True)
    (args.out_root / "grayscale_baseline").mkdir(parents=True, exist_ok=True)
    seed_cases, seed_values = seeds(d1, rgb, seed_rows, iq, multipletests, args.out_root / "robustness")
    grayscale(d1, rgb, gray, seed_rows, seed_cases, seed_values, iq, multipletests, args.out_root / "grayscale_baseline")
    print("Wrote seed and grayscale tables to", args.out_root)


if __name__ == "__main__":
    main()
