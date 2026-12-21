# Metadata

| File | Content |
|---|---|
| `Data_S1_case_metadata.xlsx` | 140 cases: case identifier, image file name, dataset role (development or held-out), height domain, source type, and membership of the checkpoint-diagnostic, grayscale, seed-analysis, spatial-experiment and connection-swap subsets |
| `Data_S2_geometric_parameters.xlsx` | Case-level geometric parameters. Sheets: `D1` (reference, with site rectangle), `D1prime_RGB`, `D1prime_gray` (round trip), `D4_RGB`, `D4_gray`, `D4_seeds`, `D1_model_dev100`, `D1_model_heldout40`, `IQR` (normalization denominators) |
| `Data_S3_prompts_seeds_settings.xlsx` | Prompts as run and generation seeds for the main, simplified-prompt, seed, grayscale, checkpoint-diagnostic, spatial-conditioning, design-application and connection-swap experiments, and all generation settings |
| `Supplementary_Tables_S1-S8.xlsx` | Supplementary Tables S1–S8 |

The development set (100 cases) was used for LoRA training, prompt construction and clustering; the 20-case checkpoint-diagnostic subsets of each domain were drawn from it and are not independent test cases. The held-out set (40 cases) was used only after checkpoint selection.

`D1_model` values were measured on the original 3D models with earlier definitions and are not the evaluation reference; D1 is.

License: CC BY-NC 4.0 (see `LICENSE` in the repository root); commercial use is not permitted.
