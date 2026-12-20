# Evaluation

Scripts and result tables, one folder per analysis:

| Folder | Analysis | Manuscript |
|---|---|---|
| `checkpoint_selection/` | Result tables: piecewise-linear fit of the training loss, diagnostic KID of every checkpoint, fitting-specification sensitivity | Section 3.4.2, Section 4.1, Table A.4 |
| `image_domain/` | KID (InceptionV3, DINOv2), SOM projection, cluster transition, K = 3–7 sensitivity | Sections 3.6.1, 4.2, 4.3, Table S1 |
| `geometric_recovery/` | NMAE, CCC, Wasserstein distance, permutation and Wilcoxon tests with Holm adjustment, group comparison | Sections 3.6.2, 4.4, 4.5 |
| `robustness/` | Round trip (D1′), decoding-threshold sensitivity, background failures, alternative error normalizations | Section 4.4.3, Tables S2–S4 |
| `grayscale_baseline/` | Grayscale vs stratified RGB comparison | Sections 3.5, 4.7, Table S7 |

Case-level results of the seed analysis are in Data S2 (sheet `D4_seeds`); summaries of the spatial-conditioning comparison and the design application are given in Tables 3–4 of the manuscript.
