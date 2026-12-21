# design_application

Design application on fixed sites (Experiment 2; Sections 3.7 and 4.8.2, Table 3): four design briefs, each pairing one held-out case with a design site, × five shared seeds, files named `<case>_seed<seed>.png`.

| Folder | Content | Images |
|---|---|---:|
| `base_brief/` | Case prompt | 20 |
| `layout_variant/` | Layout label replaced (courtyard_layout ↔ spine_branch_layout) | 20 |
| `concentration_variant/` | Concentration label replaced (centralized_layout ↔ scattered_layout) | 20 |
| `sites/` | Design sites: `L_shaped.png` and `pentagonal.png` (equal area, 150,528 pixels) | 2 |

Briefs: EXT-HIGH-03 and EXT-LOW-16 on the pentagonal site, EXT-HIGH-08 and EXT-LOW-19 on the L-shaped site. Each site was imposed by masked inpainting (black initial canvas, denoising strength 1.0, no mask blur). Prompts, seeds and settings are in Data S3 (sheet `design_application`) and in each PNG.

## connection_swap

Volume-connection swap (supplementary test for Section 4.8.2; Table S8, Figure A.2): four other held-out cases on the same two design sites × five shared seeds, files named `<case>_seed<seed>.png`. Each pair keeps the case, site, seed, LoRA model and settings and differs only in the volume-connection label (label only) or in the label and an added spatial description.

| Folder | Content | Images |
|---|---|---:|
| `connection_swap/label_connected/` | Case prompt with connected_volume | 20 |
| `connection_swap/label_separated/` | Case prompt with separated_volume | 20 |
| `connection_swap/description_connected/` | connected_volume + "building masses joined by a continuous built connector, one uninterrupted building footprint" | 20 |
| `connection_swap/description_separated/` | separated_volume + "freestanding building masses, distinct building footprints with clear open gaps between them" | 20 |

Cases: EXT-HIGH-11 and EXT-LOW-13 on the L-shaped site, EXT-HIGH-13 and EXT-LOW-08 on the pentagonal site. Seeds 2507520879, 3153023241, 1892975520, 4144013579 and 1205715212 were drawn before generation. Prompts and seeds are in Data S3 (sheet `connection_swap`); per-pair results are in `evaluation/spatial_design/connection_swap_pairs.csv`.
