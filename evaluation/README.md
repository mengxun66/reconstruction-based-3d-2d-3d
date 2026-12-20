# Evaluation

Scripts and results, one folder per analysis:

| Folder | Analysis | Manuscript |
|---|---|---|
| `checkpoint_selection/` | Piecewise-linear change point of the training loss, diagnostic KID per checkpoint, fitting-specification sensitivity | Section 3.4.2, Section 4.1, Table A.4 |
| `image_domain/` | KID (InceptionV3, DINOv2), SOM projection and cluster transition, K = 3–7 sensitivity | Sections 3.6.1, 4.2, 4.3, Table S1 |
| `geometric_recovery/` | NMAE, CCC, Wasserstein distance, permutation and Wilcoxon tests, Holm adjustment, group comparison | Sections 3.6.2, 4.4, 4.5 |
| `robustness/` | Round trip (D1′), threshold sensitivity, background failures, alternative error normalizations, transition-zone fraction | Section 4.4.3, Tables S2–S4 |
| `seed_analysis/` | 20 cases × 5 seeds, error decomposition | Sections 3.6.3, 4.6 |
| `grayscale_baseline/` | Grayscale vs RGB comparison | Sections 3.5, 4.7, Table S7 |
| `spatial_and_design/` | Spatial conditioning and design application summaries | Sections 3.7, 4.8, Tables 3–4 |
