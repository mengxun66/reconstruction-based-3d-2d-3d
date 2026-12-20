# Beyond Image Fidelity: Evaluating Geometric Recoverability in Diffusion-Generated Building Forms through a 3D–2D–3D Workflow

Reproducibility materials for the manuscript of the same title (manuscript under review).

The workflow encodes reference building massing models as stratified RGB height images, generates new images with Stable Diffusion adapted by height-domain-specific LoRA models, decodes the generated images back into 3D massing, and compares nine geometric parameters with those of the reference cases.

## Versions

| Version | Content |
|---|---|
| `main` (this version) | Revised manuscript: recalibrated height encoding, epoch-18 LoRA models, Python decoder and measurement program, statistics and image-domain scripts, revised Data S1–S3 |
| Release `v1.1` | LoRA weights of the revised manuscript (see `models/README.md`) |
| Branch `archive/initial-submission`, release `v1.0.0` | Repository state and LoRA weights at initial submission; an earlier encoding and other checkpoints, superseded by the current version |

## Datasets

| Name | Content |
|---|---|
| D1 | Reference geometry, measured within the hand-drawn site rectangle of each case at full height precision |
| D1′ | Reference image decoded without generation (round trip) |
| D2 | Reference stratified RGB height image |
| D3 | Generated image |
| D4 | Geometry decoded from D3 |
| D1_model | Measurements taken on the original 3D models; used only for dataset description, height classification, vertical calibration and layout clustering |

The 140 cases comprise 100 development cases (52 low-rise, 48 high-rise), used for LoRA training and in-sample evaluation, and 40 held-out cases (20 per height domain), excluded from training, checkpoint selection and clustering. Case identifiers (`LOW-01`, `HIGH-01`, `EXT-LOW-01`, `EXT-HIGH-01`, …) and the corresponding image file names are listed in Data S1.

## Stratified RGB height encoding

Each height domain is divided into three bands of equal thickness ΔH, one per channel:

| Domain | Band boundaries H₀–H₃ | ΔH | Step per code |
|---|---|---:|---:|
| Low-rise | 0, 8, 16, 24 m | 8 m | 0.031 m |
| High-rise | 0, 20, 40, 60 m | 20 m | 0.078 m |

For each pixel, vertical ray casting records the highest solid elevation within band *k*, z_k^top. The channel value is

C_k = round(255 · (z_k^top − H_{k−1}) / ΔH) if band *k* contains solid geometry, and 0 otherwise.

A channel is therefore 255 only where solid geometry reaches the top of its band, and an empty lower band beneath an occupied upper band is preserved.

## Decoding and measurement

- A channel is active when C_k ≥ 25 (the same threshold for R, G and B).
- Roof height z_roof is taken from the highest active band; occupied height z_occ is the sum of the active band thicknesses, each assumed continuous from its band base.
- Footprint pixels require z_roof ≥ 3 m, in 8-connected components of at least 50 pixels.
- Parameters are measured within the hand-drawn site mask of each case (`data/site_masks/`), shared by all versions of the case. The central plaza ratio uses manually annotated plaza masks (`data/plaza_masks/`).
- Nine parameters: maximum height, average height, height standard deviation, tower–podium index, floor area ratio, building coverage ratio, linear extension index, central plaza ratio and volume concentration index (definitions in Table A.1 of the manuscript).

Grayscale baseline: V = round(255 · z_roof / H₃), replicated in three channels, decoded with z_roof = H₃ · V / 255 and z_occ = z_roof.

## Repository structure

```text
encoding/        Framing in Rhino/Grasshopper, vertical ray casting (C#), quantization (Python)
decoding/        Python decoder and nine-parameter measurement program
models/          Checksums of the LoRA weights (RGB weights as release assets)
evaluation/      Checkpoint selection, image-domain metrics, geometric recovery, robustness, baselines
data/            Reference and generated images (D2, D3), site masks and manual plaza masks
metadata/        Data S1–S3 and Supplementary Tables S1–S7
environment/     Software versions and generation settings
```

## Supplementary data

| File | Content |
|---|---|
| `metadata/Data_S1_case_metadata.xlsx` | Case metadata, dataset role, height domain, layout label, image file names, experiment membership |
| `metadata/Data_S2_geometric_parameters.xlsx` | Case-level parameters: D1, D1′ (RGB and grayscale), D4 (RGB, grayscale, five seeds), D1_model, IQR denominators |
| `metadata/Data_S3_prompts_seeds_settings.xlsx` | Prompts as run, seeds and generation settings for every experiment |
| `metadata/Supplementary_Tables_S1-S7.xlsx` | Supplementary Tables S1–S7 |

Source architectural drawings, the reference 3D models and the unquantized band-height arrays are not redistributed because of copyright restrictions and may be obtained from the corresponding author upon reasonable request.

## License

- Code, data, images, masks and tables: [CC BY-NC 4.0](LICENSE). Commercial use is not permitted.
- LoRA weights: non-commercial research use only, no redistribution of the weights or of modified versions, subject also to the CreativeML Open RAIL-M use restrictions of the Stable Diffusion v1.5 base model ([models/LICENSE](models/LICENSE)).

For any other use, contact the corresponding author.

## Citation

Liu, M., Zheng, H., Tan, B., Zhu, Y., Li, Z. Beyond Image Fidelity: Evaluating Geometric Recoverability in Diffusion-Generated Building Forms through a 3D–2D–3D Workflow. Manuscript under review.

## Contact

Mengxun Liu (mxliu66@tongji.edu.cn)
