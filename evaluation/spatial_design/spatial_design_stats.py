"""Spatial conditioning and design application (Sections 3.7 and 4.8, Tables 2 and 3).

Reads image_metrics.csv (parameters of the 120 generated images, measured within the site) and the
D1 references and held-out IQR from metadata/Data_S2_geometric_parameters.xlsx, and writes

  outside_site.csv           share of the decoded footprint outside the site, per case and condition
  controlnet_vs_mask.csv     Table 2: pairs (same case and seed) in which adding the ControlNet outline
                             reduced (better) or increased (worse) |D4 - D1| / IQR by more than 0.05 IQR,
                             and the mean errors of both conditions
  design_means.csv           Table 3: mean BCR, FAR, CPR and number of building blocks per brief and variant
  design_responses.csv       response of each label change in the expected direction, the opposite
                             direction or tied (0.05 IQR; zero change for block counts)

Usage:  python spatial_design_stats.py      (requires pandas and openpyxl)
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_S2 = HERE.parents[1] / "metadata" / "Data_S2_geometric_parameters.xlsx"
PARAMETERS = ["MaxH", "AveH", "StdH", "TPI", "FAR", "BCR", "LEI", "CPR", "VCI"]
TIE = 0.05
LAYOUT = {"EXT-HIGH-03": "courtyard", "EXT-HIGH-08": "spine-branch", "EXT-LOW-16": "spine-branch", "EXT-LOW-19": "courtyard"}
CONCENTRATION = {"EXT-HIGH-03": "scattered", "EXT-HIGH-08": "scattered", "EXT-LOW-16": "centralized", "EXT-LOW-19": "centralized"}


def main():
    images = pd.read_csv(HERE / "image_metrics.csv")
    d1 = pd.read_excel(DATA_S2, sheet_name="D1").set_index("case_id")
    iqr = pd.read_excel(DATA_S2, sheet_name="IQR").query("set == 'held-out'").set_index("parameter")["IQR_of_D1"]

    spatial = images[images.experiment == "spatial conditioning"]
    spatial.groupby(["case_id", "condition"]).outside_site_frac.agg(["mean", "min", "max"]).reset_index() \
        .to_csv(HERE / "outside_site.csv", index=False)

    mask = spatial[spatial.condition == "site mask"].set_index(["case_id", "seed"])
    control = spatial[spatial.condition == "site mask + ControlNet"].set_index(["case_id", "seed"]).loc[mask.index]
    rows = []
    for p in PARAMETERS:
        ref = d1.loc[mask.index.get_level_values(0), p].to_numpy()
        e_mask = np.abs(mask[p].to_numpy() - ref) / iqr[p]
        e_control = np.abs(control[p].to_numpy() - ref) / iqr[p]
        d = e_control - e_mask
        rows.append(dict(parameter=p, better=int((d < -TIE).sum()), worse=int((d > TIE).sum()),
                         tied=int((np.abs(d) <= TIE).sum()), mean_error_site_mask=e_mask.mean(),
                         mean_error_mask_controlnet=e_control.mean()))
    pd.DataFrame(rows).to_csv(HERE / "controlnet_vs_mask.csv", index=False)

    design = images[images.experiment == "design application"]
    design.groupby(["case_id", "site", "condition"])[["BCR", "FAR", "CPR", "n_blocks"]].mean().reset_index() \
        .to_csv(HERE / "design_means.csv", index=False)

    base = design[design.condition == "base brief"].set_index(["case_id", "seed"])
    layout = design[design.condition == "layout variant"].set_index(["case_id", "seed"]).loc[base.index]
    concentration = design[design.condition == "concentration variant"].set_index(["case_id", "seed"]).loc[base.index]
    cases = base.index.get_level_values(0)
    responses = []

    def score(name, parameter, difference, tie):
        expected = int((difference > tie).sum()); opposite = int((difference < -tie).sum())
        responses.append(dict(label_change=name, parameter=parameter, expected=expected, opposite=opposite,
                              tied=len(difference) - expected - opposite, mean_difference=float(np.mean(difference))))

    courtyard_first = np.array([LAYOUT[c] == "courtyard" for c in cases])
    for p in ("BCR", "CPR"):       # courtyard minus spine-branch: expected to be positive
        diff = np.where(courtyard_first, base[p] - layout[p], layout[p] - base[p])
        score("courtyard vs spine-branch", p, diff, TIE * iqr[p])
    centralized_first = np.array([CONCENTRATION[c] == "centralized" for c in cases])
    diff = np.where(centralized_first, base.VCI - concentration.VCI, concentration.VCI - base.VCI)
    score("centralized vs scattered", "VCI", diff, TIE * iqr["VCI"])
    diff = np.where(centralized_first, concentration.n_blocks - base.n_blocks, base.n_blocks - concentration.n_blocks)
    score("centralized vs scattered", "n_blocks (fewer expected)", diff, 0)
    pd.DataFrame(responses).to_csv(HERE / "design_responses.csv", index=False)
    print("Wrote outside_site.csv, controlnet_vs_mask.csv, design_means.csv and design_responses.csv")


if __name__ == "__main__":
    main()
