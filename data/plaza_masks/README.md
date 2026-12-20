# plaza_masks

Manual central-plaza masks (512 × 512 PNG, white = plaza) drawn under rules fixed before annotation: one plaza per image, the largest open space enclosed or partly enclosed by buildings (courtyards included), inside the site rectangle, excluding building pixels, gaps under 50 pixels in area or under 10 pixels wide not counted; images without such a space have no mask.

Subfolders mirror the image folders (for example `D2_dev_100/`, `D3_heldout_40/`), and each mask carries the name of its image. The central plaza ratio is computed from the mask after removing plaza pixels decoded as building footprint.
