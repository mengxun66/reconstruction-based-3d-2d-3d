# Image domain

Paired KID and DINOv2 self-organizing-map analysis of the reference images (D2) and the generated images (D3).

| File | Content |
|---|---|
| `image_domain.py` | Recomputes every table below from the cached features (CPU, about 1 min) |
| `extract_features.py` | Re-extracts the features from the images in `data/` (GPU recommended; downloads the InceptionV3 and DINOv2 weights) |
| `features/` | Cached InceptionV3 (2,048-d) and DINOv2 ViT-L/14 (1,024-d, L2-normalized) features of the 480 images; `index.csv` lists the image, case and SHA-256 of every row |
| `kid_results.csv` | KID mean and SD over 50 paired subsets: Full, Simplified and Plain SD against D2 (development), held-out D3 against held-out D2 |
| `kid_per_subset.csv`, `kid_subsets.csv` | KID of every subset and the cases in each subset |
| `kid_ordering.csv` | Subsets in which KID(Full) < KID(Simplified) < KID(Plain SD) |
| `som_main_K5.json` | SOM trained on D2 with Full D3 projected (K = 5): cluster counts, transition matrix, node occupancy, retention |
| `som_main_K3_7.csv` | K = 3–7 sensitivity: retention, chance agreement, Cohen's κ with 95 % bootstrap interval (Table S1) |
| `som_simplified_K5.json` | SOM trained on Full D3 with Simplified D3 projected (K = 5) |
| `case_assignments.csv` | Best-matching unit and cluster of every case |

```
pip install numpy scikit-learn clean-fid minisom==2.3.5
python image_domain.py
```

KID values are in raw units (× 10³ in the manuscript). Recomputation from the cached features reproduces the SOM results exactly and the KID values to within 2 × 10⁻⁷ (floating-point summation order). The cached features were extracted with Python 3.10, torch 2.1.2 (CUDA 11.8), torchvision 0.16.2, clean-fid 0.1.35 and Pillow 11.0; re-extraction on other hardware may differ in the last digits.
