# Images

All images are 512 × 512 PNG files named by the case identifier in Data S1 (for example `LOW-13.png`, `EXT-HIGH-06.png`); seed-analysis images add the seed (for example `EXT-HIGH-03_seed1214680439.png`, with the seed value as in Data S3). Prompts and seeds for every image are in Data S3.

| Folder | Content | Images |
|---|---|---:|
| `D2_dev_100/` | Reference stratified RGB images, development set | 100 |
| `D2_heldout_40/` | Reference stratified RGB images, held-out set | 40 |
| `D2_gray_heldout_40/` | Reference grayscale height maps, held-out set | 40 |
| `D3_dev_100/` | Generated images, structured prompts, RGB LoRA epoch 18 | 100 |
| `D3_heldout_40/` | Generated images, held-out set | 40 |
| `D3_simplified_dev_100/` | Simplified-prompt ablation | 100 |
| `D3_plainSD_dev_100/` | Stable Diffusion v1.5 without LoRA | 100 |
| `D3_seeds_heldout_20x5/` | 20 held-out cases × 5 shared seeds | 100 |
| `D3_gray_heldout_40/` | Grayscale baseline, held-out set | 40 |
| `spatial_conditioning/` | Spatial-conditioning comparison: unconstrained, site mask, site mask + ControlNet | 60 |
| `design_application/` | Design application on an L-shaped and a pentagonal site: base brief, layout and concentration variants | 60 |
| `design_application/connection_swap/` | Volume-connection swap on the same sites: connected_volume and separated_volume, label only and label with spatial description (Table S8, Figure A.2) | 80 |
| `site_masks/` | Hand-drawn site masks, one per case, shared by all versions | 140 |
| `plaza_masks/` | Manual central-plaza masks used for the central plaza ratio | 500 |

Images of the checkpoint diagnostic are not included; its results are reported in Section 4.1 and the settings are listed in Data S3.

License: CC BY-NC 4.0 (see `LICENSE` in the repository root); commercial use is not permitted.
