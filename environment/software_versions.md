# Software versions and settings

## Encoding

- Rhino and Grasshopper: meshing and framing of the reference massing models on a 512 × 512 grid
- C#: vertical ray casting through pixel centres, top of solid geometry in each height band
- Python: quantization of band heights into RGB channel values (Eq. 1)

## LoRA training

- Base model: Stable Diffusion v1.5 (`v1-5-pruned-emaonly`)
- Framework: sd-scripts `train_network.py`, `networks.lora`
- GPU: NVIDIA RTX 3080 Ti; fp16; xformers enabled
- Settings: see `models/README.md`

## Image generation

| Item | Setting |
|---|---|
| Interface | AUTOMATIC1111 Stable Diffusion WebUI 1.7.0, batch API |
| Base model hash | `6ce0161689` |
| Sampler / steps / CFG | Euler a / 20 / 7.0 |
| Image size | 512 × 512 |
| CLIP skip | 2 |
| ENSD | 31337; random number source GPU |
| Negative prompt / hires fix | none / off |
| LoRA strength | 1.0 |
| RGB LoRA | epoch 18 (low-rise and high-rise) |
| Grayscale LoRA | epoch 20 (low-rise), epoch 16 (high-rise) |

Checkpoint diagnostic images were generated with Diffusers (FP16, EulerAncestralDiscrete, 20 steps, CFG 7.0, `clip_skip=1`, equivalent to CLIP skip 2 in the WebUI; no ENSD; no negative prompt).

Spatial conditioning and design application used masked inpainting (black initial canvas, denoising strength 1.0, mask blur 0, latent noise fill) and, where stated, ControlNet `control_v11p_sd15_canny_fp16` (weight 0.7, all steps, no preprocessor). All settings per experiment are listed in Data S3, sheet `generation_settings`.

## Decoding and measurement

- Python decoder and measurement program (`decoding/`), method version 1.1.0
- Channel threshold t = 25; minimum roof height 3 m; minimum 8-connected component 50 pixels

## Image-domain evaluation

- KID: clean-fid (clean mode), InceptionV3 2048-dimensional features, cubic polynomial kernel, unbiased MMD²; 50 case-matched subsets of 16 cases, subset-sampling seed 42
- DINOv2 ViT-L/14, CLS-token embedding, L2-normalized, 224 × 224 input; used for a second KID and for the SOM
- SOM fitted to D2 features only; K-means on SOM node weights for K = 3–7 (random_state 42, n_init 10)

## Statistics

Lin's CCC; two-sided Wilcoxon signed-rank tests with Holm adjustment across the nine parameters; matched-pairs rank-biserial correlation; 10,000 pair-preserving bootstrap resamples; paired label-swap permutation tests (10,000 permutations).
