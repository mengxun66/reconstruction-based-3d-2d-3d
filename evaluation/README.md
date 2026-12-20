# Evaluation

Scripts and result tables, one folder per analysis. Case-level parameters can be recomputed with `decoding/measurement_tool/` and the case lists in `geometric_recovery/`; all statistics are recomputed from Data S2 by `geometric_recovery/recovery_stats.py` and `robustness/seed_grayscale_stats.py`, and the image-domain results from cached features by `image_domain/image_domain.py`.

| Folder | Analysis | Manuscript |
|---|---|---|
| `checkpoint_selection/` | Result tables: piecewise-linear fit of the training loss, diagnostic KID of every checkpoint, fitting-specification sensitivity | Section 3.4.2, Section 4.1, Table A.4 |
| `image_domain/` | KID (InceptionV3, DINOv2), SOM projection, cluster transition, K = 3–7 sensitivity | Sections 3.6.1, 4.2, 4.3, Table S1 |
| `geometric_recovery/` | NMAE, CCC, Wasserstein distance, permutation and Wilcoxon tests with Holm adjustment, group comparison | Sections 3.6.2, 4.4, 4.5 |
| `robustness/` | Round trip (D1′), decoding-threshold sensitivity, five-seed analysis | Section 4.4.3, Tables S2–S4 |
| `spatial_design/` | Spatial conditioning (site mask, ControlNet) and design application on fixed sites | Sections 3.7, 4.8, Tables 2–3 |
| `grayscale_baseline/` | Grayscale vs stratified RGB comparison, background-failure and plaza-overlap sensitivity | Sections 3.5, 4.7, Table S7 |

Case-level results of the seed analysis are in Data S2 (sheet `D4_seeds`); the spatial-conditioning comparison and the design application are in `spatial_design/`.
