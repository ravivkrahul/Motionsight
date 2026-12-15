"""Step 5: image features for the appearance model (the slow step, cached).

Every crop from step 4 is darkened to each light level L0..L5 with degrade.py (deterministic seed per
crop and level), letterboxed to 128 px and passed through a frozen ImageNet ResNet-18 -> 512 numbers.
No model is trained here; step 6 trains the appearance model on these features.

Run from the project folder:
    python step5_image_features.py              # skips levels whose cache matches meta/crops.parquet
    python step5_image_features.py --workers 8
Writes:
    meta/app_feats_s128_L<k>.npy   one row per crop (same row order as meta/crops.parquet), float16
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

from degrade import LEVELS, crop_seed, degrade

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ------------------------------------------------------------------ features
def letterbox(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    im = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 3), np.uint8)
    y, x = (size - im.shape[0]) // 2, (size - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


class CropSet:
    def __init__(self, C, level, size):
        self.C, self.level, self.size = C.reset_index(drop=True), level, size

    def __len__(self):
        return len(self.C)

    def __getitem__(self, i):
        r = self.C.iloc[i]
        img = cv2.imread(r.path)
        px_scale = img.shape[1] / max(r.x1 - r.x0, 1)       # crop px per original-image px
        img = degrade(img, self.level, crop_seed(r.path, self.level), px_scale=px_scale)
        img = letterbox(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), self.size).astype(np.float32) / 255
        return ((img - MEAN) / STD).transpose(2, 0, 1)


def _collate(batch):
    import torch
    return torch.from_numpy(np.stack(batch))


def extract(C, level, size, workers, pretrained=True):
    import torch
    import torchvision
    torch.set_num_threads(max(1, os.cpu_count() - workers))
    w = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    net = torchvision.models.resnet18(weights=w)
    net.fc = torch.nn.Identity()
    net.eval()
    dl = torch.utils.data.DataLoader(CropSet(C, level, size), batch_size=64, num_workers=workers,
                                     collate_fn=_collate)
    out, t0 = [], time.time()
    with torch.no_grad():
        for i, x in enumerate(dl):
            out.append(net(x).numpy().astype(np.float16))
            if i % 50 == 0:
                done = min((i + 1) * 64, len(C))
                print(f"    L{level}: {done}/{len(C)}  {done / (time.time() - t0 + 1e-9):.0f} img/s", flush=True)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="meta")
    ap.add_argument("--size", type=int, default=128, help="network input size (px)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true", help="(testing only) random weights")
    a = ap.parse_args()

    C = pd.read_parquet(f"{a.meta}/crops.parquet").reset_index(drop=True)
    print(f"{len(C)} crops; extracting ResNet-18 features at {a.size}px for {len(LEVELS)} light levels")
    F = {}
    for lv in range(len(LEVELS)):
        f = f"{a.meta}/app_feats_s{a.size}_L{lv}.npy"
        cached = np.load(f) if os.path.exists(f) else None
        if cached is not None and len(cached) == len(C):
            F[lv] = cached
            print(f"  L{lv}: cached")
        else:
            if cached is not None:
                print(f"  L{lv}: cache has {len(cached)} rows but there are {len(C)} crops -> recomputing")
            t0 = time.time()
            F[lv] = extract(C, lv, a.size, a.workers, not a.no_pretrained)
            np.save(f, F[lv])
            print(f"  L{lv}: done in {(time.time() - t0) / 60:.1f} min")

    print(f"\nImage features ready: {len(C)} crops x 6 levels -> {a.meta}/app_feats_s{a.size}_L*.npy")


if __name__ == "__main__":
    main()
