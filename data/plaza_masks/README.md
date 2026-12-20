# plaza_masks

Manual central-plaza masks (512 × 512 PNG, white = plaza), drawn under rules fixed before annotation: one plaza per image, the largest open space enclosed or partly enclosed by buildings (courtyards included), inside the site, excluding building pixels; gaps under 50 pixels in area or under 10 pixels wide are not counted. Images without such a space have an all-black mask.

Subfolders mirror the image folders in `data/`, and each mask carries the name of its image:

| Folder | Masks for | n |
|---|---|---|
| `D2_dev_100/`, `D2_heldout_40/` | Reference images; used for D1 and D1′ (RGB and grayscale) | 100 + 40 |
| `D3_dev_100/`, `D3_heldout_40/` | Generated RGB images (D4 RGB) | 100 + 40 |
| `D3_gray_heldout_40/` | Generated grayscale images | 40 |
| `D3_seeds_heldout_20x5/` | Five-seed images (`<case>_seed<value>.png`) | 100 |

`plaza_masks.csv` links each case and version (`D1_raw` = D1, `D1_eval` = D1′, `D1_gray_eval`, `D4_rgb`, `D4_gray`, `D4_rgb_seed<value>`) to its mask.

The D4 RGB mask of HIGH-05 was clipped to the site before measurement (4,325 of 23,371 pixels lay outside the site). The effect of plaza–building overlap on the central plaza ratio of the grayscale and seed images is reported in `evaluation/grayscale_baseline/sensitivity_cpr_overlap.csv`.
