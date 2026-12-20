"""Extract the InceptionV3 and DINOv2 image features used by image_domain.py.

Reads the images listed in features/index.csv (paths relative to the repository root), checks their
SHA-256, and writes features/<backbone>_<group>.npy with one row per image in index order:

  InceptionV3  clean-fid "clean" mode (299 x 299, antialiased PIL bicubic), 2,048-d pool features
  DINOv2       ViT-L/14 (torch.hub facebookresearch/dinov2, dinov2_vitl14), 224 x 224 PIL bilinear resize,
               ImageNet normalization, CLS token, L2-normalized, 1,024-d

The cached features in features/ were produced with Python 3.10, torch 2.1.2 (CUDA 11.8), torchvision
0.16.2, clean-fid 0.1.35 and Pillow 11.0; weight files: InceptionV3 SHA-256 f58cb9b6...e958f4,
DINOv2 ViT-L/14 SHA-256 d5383ea8...cbf428. Re-extraction on other hardware or library versions can
differ in the last digits.

Usage:  python extract_features.py [--device cuda|cpu]
Requires torch, torchvision, clean-fid and Pillow.
"""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from cleanfid import fid
from PIL import Image
from torchvision import transforms as T

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FEATURES = HERE / "features"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def inception_features(paths, device):
    model = fid.build_feature_extractor("clean", device)
    return fid.get_files_features([str(p) for p in paths], model=model, num_workers=0, batch_size=16,
                                  verbose=False, device=device, mode="clean")


def dino_features(paths, device):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(device).eval()
    preprocess = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225))])
    rows = []
    with torch.no_grad():
        for path in paths:
            with Image.open(path) as image:
                tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
            raw = model(tensor).cpu().numpy().flatten()
            rows.append(raw / np.linalg.norm(raw))
    return np.asarray(rows, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=FEATURES)
    args = parser.parse_args()
    device = torch.device(args.device)
    with (FEATURES / "index.csv").open(encoding="utf-8") as handle:
        index = list(csv.DictReader(handle))
    groups = {}
    for row in index:
        path = ROOT / row["image"]
        assert digest(path) == row["sha256"], f"Image differs from the analysed file: {path}"
        groups.setdefault(row["group"], []).append(path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for backbone, extract in (("InceptionV3", inception_features), ("DINOv2", dino_features)):
        for group, paths in groups.items():
            array = extract(paths, device)
            np.save(args.out_dir / f"{backbone}_{group}.npy", array, allow_pickle=False)
            print(backbone, group, array.shape)


if __name__ == "__main__":
    main()
