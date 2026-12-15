"""Pick which AV2 scenes to download images for, using only the label files.

Reads every <split>/<scene>/annotations.feather (+ pose) already on disk, counts the
MOVING road users that are IN FRONT of the car (visible to the 3 front cameras),
and greedily picks scenes so rare classes (wheelchair, stroller, dog, bicyclist ...)
are covered first, then fills up with the most road-user-rich scenes.

Usage:
    python select_scenes.py --root data/sensor --n-train 200 --n-val 50
Outputs (in --out, default selection/):
    scene_stats.csv        per-scene counts for every class
    selected_train.txt     scene IDs to download (one per line)
    selected_val.txt
    summary.txt            class counts: all scenes vs selected
"""
import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

STATIC = {"BOLLARD", "CONSTRUCTION_CONE", "CONSTRUCTION_BARREL", "SIGN", "STOP_SIGN",
          "MOBILE_PEDESTRIAN_CROSSING_SIGN", "MESSAGE_BOARD_TRAILER", "TRAFFIC_LIGHT_TRAILER"}
FRONT_HALF_ANGLE = 70.0   # deg; front-left/center/right cameras together cover roughly +-70 deg
MAX_RANGE = 60.0          # m
MOVING_DISP = 2.0         # m of world-frame displacement over the track => "moving"
MIN_FRAMES = 10           # >= 1 s of track at 10 Hz


def scene_stats(scene_dir):
    ann = pd.read_feather(os.path.join(scene_dir, "annotations.feather"))
    ann = ann[~ann.category.isin(STATIC)]
    if ann.empty:
        return {}
    # in front of the car (ego frame: x forward, y left)
    ang = np.degrees(np.arctan2(ann.ty_m, ann.tx_m))
    rng = np.hypot(ann.tx_m, ann.ty_m)
    ann = ann.assign(front=(np.abs(ang) < FRONT_HALF_ANGLE) & (rng < MAX_RANGE))

    # world-frame positions to judge motion
    pose = pd.read_feather(os.path.join(scene_dir, "city_SE3_egovehicle.feather")).set_index("timestamp_ns")
    p = pose.reindex(ann.timestamp_ns.to_numpy())
    ok = p.qw.notna().to_numpy()
    ann, p = ann[ok], p[ok]
    rot = R.from_quat(np.array(p[["qx", "qy", "qz", "qw"]], dtype=float))   # copy: pyarrow arrays are read-only
    world = rot.apply(np.array(ann[["tx_m", "ty_m", "tz_m"]], dtype=float)) + np.array(p[["tx_m", "ty_m", "tz_m"]], dtype=float)
    ann = ann.assign(wx=world[:, 0], wy=world[:, 1])

    out = Counter()
    for _, tr in ann.groupby("track_uuid"):
        if len(tr) < MIN_FRAMES or tr.front.mean() < 0.3:   # mostly outside front view
            continue
        disp = np.hypot(tr.wx.max() - tr.wx.min(), tr.wy.max() - tr.wy.min())
        if disp >= MOVING_DISP:
            out[tr.category.iloc[0]] += 1
    return out


def select(stats, n, min_per_class=5):
    """Greedy: cover rare classes first (inverse-frequency score), then richest scenes."""
    df = stats.copy()
    total = df.sum(axis=0).replace(0, np.nan)
    weight = (1.0 / total).fillna(0)            # rare class => high weight
    chosen, have = [], pd.Series(0, index=df.columns)
    pool = df.copy()
    while len(chosen) < n and len(pool):
        need = (have < min_per_class).astype(float) * 10 + 1    # boost unmet classes
        score = (pool * weight * need).sum(axis=1) + 1e-3 * pool.sum(axis=1)
        best = score.idxmax()
        chosen.append(best)
        have += pool.loc[best]
        pool = pool.drop(best)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/sensor")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--out", default="selection")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = []
    for split in ("train", "val"):
        sdir = os.path.join(a.root, split)
        ids = sorted(os.listdir(sdir))
        for i, sid in enumerate(ids):
            try:
                c = scene_stats(os.path.join(sdir, sid))
            except Exception as e:  # missing/corrupt files
                print(f"skip {split}/{sid}: {e}")
                continue
            rows.append({"split": split, "scene": sid, **c})
            if i % 100 == 0:
                print(f"{split}: {i}/{len(ids)}")
    if not rows:
        raise SystemExit(f"No scenes could be read under {a.root}. Check --root and the errors above.")
    stats = pd.DataFrame(rows).fillna(0).set_index(["split", "scene"])
    stats = stats.astype(int)
    stats["TOTAL"] = stats.sum(axis=1)
    stats.to_csv(os.path.join(a.out, "scene_stats.csv"))

    cls = [c for c in stats.columns if c != "TOTAL"]
    lines = []
    for split, n in (("train", a.n_train), ("val", a.n_val)):
        s = stats.loc[split, cls]
        pick = select(s, n)
        with open(os.path.join(a.out, f"selected_{split}.txt"), "w") as f:
            f.write("\n".join(pick) + "\n")
        allc, selc = s.sum(), s.loc[pick].sum()
        lines.append(f"\n=== {split}: {len(pick)} of {len(s)} scenes selected ===")
        lines.append(f"{'class (moving, in front)':32s}{'all':>8s}{'selected':>10s}{'%':>6s}")
        for c in allc.sort_values(ascending=False).index:
            if allc[c] == 0:
                continue
            lines.append(f"{c:32s}{allc[c]:8d}{selc[c]:10d}{100 * selc[c] / allc[c]:6.0f}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
