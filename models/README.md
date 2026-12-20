# LoRA weights

**License:** non-commercial research use only; the weights and any modified versions may not be redistributed. See [LICENSE](LICENSE) and, for the use restrictions inherited from Stable Diffusion v1.5, [LICENSE-CreativeML-OpenRAIL-M.txt](LICENSE-CreativeML-OpenRAIL-M.txt).

The two stratified RGB LoRA weights are distributed as assets of the GitHub release `v1.1` (LoRA Weights v1.1); the grayscale baseline weights are listed for reference and are available from the corresponding author on request. The Stable Diffusion v1.5 base model is not redistributed.

Base model: `v1-5-pruned-emaonly.safetensors`, SHA-256 `6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa`.

| File | Representation | Height domain | Training cases | Selected epoch | SHA-256 / hash |
|---|---|---|---:|---:|---|
| `rgb_calibrated_low-000018.safetensors` | Stratified RGB | Low-rise (0–24 m) | 52 | 18 | `a107494ce99b3546f57e3d90dafc036006d9cc8b12b568b140ff746b14cc9d73` |
| `rgb_calibrated_high-000018.safetensors` | Stratified RGB | High-rise (0–60 m) | 48 | 18 | `d80a02f4036bb9cc6573fcf2800c50c370c20d2a986366ba6d5f27c195aaae41` |
| `gray_low.safetensors` | Grayscale baseline | Low-rise | 52 | 20 | WebUI hash `7fe7fe95d27c` |
| `gray_high-000016.safetensors` | Grayscale baseline | High-rise | 48 | 16 | WebUI hash `ae8adbc5b254` |

## Training

sd-scripts `train_network.py` with `networks.lora`; rank 32, alpha 32; learning rate 1e-4 (U-Net 1e-4, text encoder 1e-5); AdamW8bit; batch size 1; 512 × 512; 20 epochs with a checkpoint every two epochs; training seed 1337; fp16; xformers.

## Checkpoint selection

A continuous three-segment piecewise-linear model was fitted to the mean training loss per epoch; checkpoints at or after the terminal change point were eligible, and the eligible checkpoint with the lowest mean KID on a 20-case diagnostic subset of the training cases (50 subsets of 16 cases) was selected. This is an in-sample diagnostic; the held-out cases were not used. Scripts and results are in `evaluation/checkpoint_selection/`.

The weights from the initial submission (`low_ep16.safetensors`, `high_ep20.safetensors`; earlier encoding) remain attached to the release `v1.0.0` (LoRA Weights v1.0.0) and are superseded.
