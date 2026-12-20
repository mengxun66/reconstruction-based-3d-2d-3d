# plaza_masks

Manual central-plaza masks (512 × 512 PNG, white = plaza), drawn under rules fixed before annotation: one plaza per image, the largest open space enclosed or partly enclosed by buildings (courtyards included), inside the site, excluding building pixels; gaps under 50 pixels in area or under 10 pixels wide are not counted. Images without such a space have an all-black mask.

Subfolders mirror the image folders in `data/`, and each mask carries the name of its image:

| Folder | Masks for | n |
|---|---|---|
| `D2_dev_100/`, `D2_heldout_40/` | Reference images; used for D1 and D1′ (RGB and grayscale) | 100 + 40 |
| `D3_dev_100/`, `D3_heldout_40/` | Generated RGB images (D4 RGB) | 100 + 40 |
| `D3_gray_heldout_40/` | Generated grayscale images | 40 |
| `D3_seeds_heldout_20x5/` | Five-seed images (`<case>_seed<value>.png`) | 100 |
| `spatial_site_mask/`, `spatial_site_mask_controlnet/` | Spatial-conditioning images with a site mask, without and with ControlNet | 20 + 20 |
| `design_base_brief/`, `design_layout_variant/` | Design-application images, base brief and layout variant | 20 + 20 |

`plaza_masks.csv` links each case and version (`D1_raw` = D1, `D1_eval` = D1′, `D1_gray_eval`, `D4_rgb`, `D4_gray`, `D4_rgb_seed<value>`) to its mask.

The central plaza ratio counts only plaza pixels outside the decoded building footprint (Table A.1). The D4 RGB masks contain no such pixels (the mask of HIGH-05 was also clipped to the site: 4,325 of 23,371 pixels lay outside it). The grayscale and seed masks are kept as drawn; the measurement program reports their ratio including overlap pixels (`CPR_manual`), and the values in Data S2 and Tables S6–S7 subtract the pixels that overlap the decoded footprint.
