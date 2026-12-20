# spatial_conditioning

Spatial-conditioning comparison (Experiment 1; Sections 3.7 and 4.8.1, Table 2): four held-out cases (EXT-HIGH-03, EXT-HIGH-08, EXT-LOW-16, EXT-LOW-19) × five shared seeds, files named `<case>_seed<seed>.png`.

| Folder | Condition | Images |
|---|---|---:|
| `unconstrained/` | Case prompt, no spatial constraint | 20 |
| `site_mask/` | Site rectangle of the case (`data/site_masks/`) imposed by masked inpainting: black initial canvas, denoising strength 1.0, no mask blur | 20 |
| `site_mask_controlnet/` | Site mask plus ControlNet `control_v11p_sd15_canny_fp16` (weight 0.7, all steps, no preprocessor) on the outer outline of the reference footprint | 20 |
| `controlnet_outlines/` | ControlNet input images | 4 |

Prompts, seeds and settings are in Data S3 (sheet `spatial_conditioning`); the generation parameters are also stored in each PNG. The unconstrained images were generated again in the same session as the constrained ones, with the prompts and seeds of `D3_seeds_heldout_20x5`; they differ from those images only in the last bits of the GPU computation (mean absolute pixel difference 4.7/255, decoded footprint IoU 0.97).
