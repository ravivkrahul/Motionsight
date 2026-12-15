"""Step 7: darken the TEST set and predict with the 3 saved models (no retraining).

For each chosen light level:
  1. every test crop (meta/crops.parquet, split == test) is darkened with degrade.py
     (optionally saved to disk so you can look at it)
  2. appearance: ResNet-18 features -> results/models/appearance.pt -> per-track probabilities
  3. dynamics:   results/models/dynamics.joblib on the track's motion windows (independent of light)
  4. fusion:     score = w * log p_appearance + (1 - w) * log p_dynamics, w from results/models/fusion.json
  5. compared with the AV2 labels: accuracy, macro-F1, confusion table, per-track CSV

It reproduces the step-6 test numbers from the saved models; use it to check the models or to save
darkened examples.

Run from the project folder after step6_train.py:
    python step7_predict_dark.py --levels 5                  # darkest level only
    python step7_predict_dark.py --levels 0 1 2 3 4 5
    python step7_predict_dark.py --levels 5 --save-crops     # also write darkened test crops to data/test_dark/
    python step7_predict_dark.py --levels 5 --save-frames 2  # + darkened full frames of 2 test scenes
Writes:
    results/step7/predictions_L<k>.csv   one row per test track: true class, 3 predictions, confidences
    results/step7/summary.txt            accuracy + macro-F1 + confusion tables
"""
import argparse
import os

import cv2
import joblib
import numpy as np
import pandas as pd
import torch

from degrade import LEVEL_NAMES, crop_seed, degrade
from models import (KEY, accuracy, appearance_inputs, confusion, crop_weights, dynamics_tracks, fuse,
                    load_appearance, load_fusion, macro_f1, predictions, probabilities, track_mean)
from step3_motion_features import GROUPS
from step5_image_features import extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[5])
    ap.add_argument("--meta", default="meta")
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--models", default="results/models")
    ap.add_argument("--out", default="results/step7")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-crops", action="store_true", help="write darkened test crops to data/test_dark/L<k>/")
    ap.add_argument("--save-frames", type=int, default=0, help="write darkened full frames for N test scenes")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    net, m_app = load_appearance(f"{a.models}/appearance.pt")
    classes = list(m_app["classes"])
    dyn = joblib.load(f"{a.models}/dynamics.joblib")
    w = load_fusion(f"{a.models}/fusion.json")
    print(f"Loaded appearance, dynamics and fusion (w = {w:.1f} appearance share)")

    C = pd.read_parquet(f"{a.meta}/crops.parquet")
    C = C[C.split == "test"].reset_index(drop=True)
    print(f"Test set: {len(C)} crops from {C.track_uuid.nunique()} tracks in {C.scene.nunique()} scenes")

    F = pd.read_parquet(f"{a.meta}/features.parquet")
    if "source" in F:
        F = F[F.source == "clean"]
    F = F[F.split == "test"]
    F = F.assign(group=F.label.map(GROUPS).fillna(F.label))
    Td = dynamics_tracks(dyn["model"], dyn["features"], F, classes)

    labels = pd.read_parquet(f"{a.meta}/tracks_merged.parquet")[KEY + ["label"]].drop_duplicates(KEY)
    report = []
    for lv in a.levels:
        print(f"\n=== {LEVEL_NAMES[lv]}: darkening {len(C)} test crops and predicting ===")
        if a.save_crops:
            od = f"data/test_dark/L{lv}/crops"
            os.makedirs(od, exist_ok=True)
            for r in C.itertuples():
                img = cv2.imread(r.path)
                dark = degrade(img, lv, crop_seed(r.path, lv), px_scale=img.shape[1] / max(r.x1 - r.x0, 1))
                cv2.imwrite(f"{od}/{os.path.basename(r.path)}", dark)
            print(f"  darkened crops -> {od}/")
        for sid in sorted(C.scene.unique())[:a.save_frames]:
            src = f"{a.data}/val/{sid}/sensors/cameras/ring_front_center"
            od = f"data/test_dark/L{lv}/frames/{sid}"
            os.makedirs(od, exist_ok=True)
            for k, f in enumerate(sorted(os.listdir(src))):
                cv2.imwrite(f"{od}/{f}", degrade(cv2.imread(f"{src}/{f}"), lv, seed=k))
            print(f"  darkened frames -> {od}/")

        feats = extract(C, lv, m_app["size"], a.workers).astype(np.float32)
        with torch.no_grad():
            Pa = torch.softmax(net(torch.from_numpy(appearance_inputs(feats, C, m_app))), 1).numpy()
        Ta = track_mean(Pa, C, classes, crop_weights(C))

        Tf = fuse(Ta, Td, classes, w)                       # tracks with both crops and motion windows
        T = {"appearance": Tf[KEY].merge(Ta, on=KEY), "dynamics": Tf[KEY].merge(Td, on=KEY), "fusion": Tf}
        out = Tf[KEY + ["group"]].rename(columns={"group": "true_group"}).merge(labels, on=KEY, how="left")
        lines = [f"\n===== {LEVEL_NAMES[lv]}  ({len(Tf)} test tracks) =====",
                 f"{'model':14s}{'accuracy':>10s}{'macro-F1':>10s}"]
        for nm, t in T.items():
            p = probabilities(t, classes, log_scores=(nm == "fusion"))
            out[f"pred_{nm}"] = predictions(t, classes).to_numpy()
            out[f"conf_{nm}"] = p.max(1).round(3)
            out[f"ok_{nm}"] = out[f"pred_{nm}"] == out.true_group
            lines.append(f"{nm:14s}{100 * accuracy(t, classes):9.1f}%{macro_f1(t, classes):10.3f}")
        lines += ["\nFusion confusion (rows = true class):", confusion(Tf, classes).to_string()]
        fixed = int((out.ok_fusion & ~out.ok_appearance).sum())
        broke = int((~out.ok_fusion & out.ok_appearance).sum())
        lines.append(f"\nFusion fixed {fixed} appearance mistakes and broke {broke} correct appearance predictions.")
        out.to_csv(f"{a.out}/predictions_L{lv}.csv", index=False)
        txt = "\n".join(lines)
        print(txt)
        report.append(txt)

    open(f"{a.out}/summary.txt", "w").write("STEP 7: saved models on the darkened test set\n" + "\n".join(report))
    print(f"\nPredictions -> {a.out}/predictions_L<k>.csv   summary -> {a.out}/summary.txt")


if __name__ == "__main__":
    main()
