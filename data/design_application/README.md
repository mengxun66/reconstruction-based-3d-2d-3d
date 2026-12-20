# design_application

Design application on fixed sites (Experiment 2; Sections 3.7 and 4.8.2, Table 3): four design briefs, each pairing one held-out case with a design site, × five shared seeds, files named `<case>_seed<seed>.png`.

| Folder | Content | Images |
|---|---|---:|
| `base_brief/` | Case prompt | 20 |
| `layout_variant/` | Layout label replaced (courtyard_layout ↔ spine_branch_layout) | 20 |
| `concentration_variant/` | Concentration label replaced (centralized_layout ↔ scattered_layout) | 20 |
| `sites/` | Design sites: `L_shaped.png` and `pentagonal.png` (equal area, 150,528 pixels) | 2 |

Briefs: EXT-HIGH-03 and EXT-LOW-16 on the pentagonal site, EXT-HIGH-08 and EXT-LOW-19 on the L-shaped site. Each site was imposed by masked inpainting (black initial canvas, denoising strength 1.0, no mask blur). Prompts, seeds and settings are in Data S3 (sheet `design_application`) and in each PNG.
