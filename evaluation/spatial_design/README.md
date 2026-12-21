# Spatial conditioning and design application

| File | Content |
|---|---|
| `image_metrics.csv` | Parameters of the 120 generated images, measured within the site (case rectangle in Experiment 1, design site in Experiment 2), share of the decoded footprint outside the site, number of 8-connected building blocks |
| `spatial_design_stats.py` | Recomputes the tables below from `image_metrics.csv` and Data S2 |
| `controlnet_vs_mask.csv` | Table 2: effect of adding the ControlNet outline to the site mask |
| `design_means.csv` | Table 3: mean parameters per design brief and prompt variant |
| `design_responses.csv` | Responses to the layout and concentration label changes (expected, opposite, tied) |
| `connection_swap_pairs.csv` | Table S8: 40 connected/separated pairs, measured within the design site: building blocks (8-connected components), major components (at least 10% of the footprint), minimum gap between major components, VCI, responses (expected, opposite, tied) and whether the pair met the example criteria fixed before generation |
| `outside_site.csv` | Share of the decoded footprint outside the site per case and condition |
| `cases_<condition>.csv`, `plaza_manual.csv` | Case lists and plaza masks for re-measuring the images with `decoding/measurement_tool` |

`CPR` excludes plaza pixels that overlap the decoded building footprint (Table A.1); `CPR_including_overlap` is the value returned by the measurement program (`CPR_manual`). Plaza masks were drawn for the site-mask, ControlNet, base-brief and layout-variant images (`data/plaza_masks/`). Errors are |D4 − D1| / IQR with the held-out IQR, and differences within 0.05 IQR count as ties. Re-measuring the images with the measurement program reproduces `image_metrics.csv` (differences below 10⁻¹³).
