"""Step 1: label list, scene splits and track index (no new labelling).

Keeps 21 AV2 road-user labels (drops OFFICIAL_SIGNALER + 8 static labels), splits the
scenes that have images into train / tune / test, and writes one row per track.

Run from the project folder:
    python step1_prepare.py
Writes to meta/:
    labels.json            the 21 kept labels
    split_train.txt        85% of the AV2 train scenes that have images
    split_tune.txt         the other 15% (used to pick the MLP epoch and the fusion weight)
    split_test.txt         the AV2 val scenes that have images
    tracks.parquet         one row per track (scene, split, label, length, motion, ...)
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

DROP = {"OFFICIAL_SIGNALER", "BOLLARD", "CONSTRUCTION_CONE", "CONSTRUCTION_BARREL", "SIGN", "STOP_SIGN",
        "MOBILE_PEDESTRIAN_CROSSING_SIGN", "MESSAGE_BOARD_TRAILER", "TRAFFIC_LIGHT_TRAILER"}
LABELS = ["PEDESTRIAN", "REGULAR_VEHICLE", "BICYCLE", "BICYCLIST", "BUS", "MOTORCYCLIST", "MOTORCYCLE",
          "DOG", "LARGE_VEHICLE", "TRUCK", "BOX_TRUCK", "VEHICULAR_TRAILER", "STROLLER", "ARTICULATED_BUS",
          "WHEELED_DEVICE", "WHEELED_RIDER", "TRUCK_CAB", "SCHOOL_BUS", "WHEELCHAIR", "ANIMAL", "RAILED_VEHICLE"]
FRONT_HALF_ANGLE, MAX_RANGE, MOVING_DISP = 70.0, 60.0, 2.0


def arr(df, cols):
    return np.array(df[cols], dtype=float)


def scene_tracks(d, sid, split):
    ann = pd.read_feather(f"{d}/annotations.feather")
    ann = ann[ann.category.isin(LABELS)]
    if ann.empty:
        return []
    pose = pd.read_feather(f"{d}/city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    pts = pose.timestamp_ns.to_numpy()
    idx = np.abs(pts[None, :] - ann.timestamp_ns.to_numpy()[:, None]).argmin(1)
    p = pose.iloc[idx]
    w = R.from_quat(arr(p, ["qx", "qy", "qz", "qw"])).apply(arr(ann, ["tx_m", "ty_m", "tz_m"])) \
        + arr(p, ["tx_m", "ty_m", "tz_m"])
    ang = np.degrees(np.arctan2(arr(ann, ["ty_m"]).ravel(), arr(ann, ["tx_m"]).ravel()))
    rng = np.hypot(arr(ann, ["tx_m"]).ravel(), arr(ann, ["ty_m"]).ravel())
    ann = ann.assign(wx=w[:, 0], wy=w[:, 1], front=(np.abs(ang) < FRONT_HALF_ANGLE) & (rng < MAX_RANGE), rng=rng)

    rows = []
    for tid, tr in ann.sort_values("timestamp_ns").groupby("track_uuid"):
        t = tr.timestamp_ns.to_numpy()
        disp = float(np.hypot(tr.wx.max() - tr.wx.min(), tr.wy.max() - tr.wy.min()))
        rows.append(dict(
            scene=sid, split=split, track_uuid=tid, label=tr.category.iloc[0],
            n_frames=len(tr), duration_s=(t[-1] - t[0]) / 1e9, t_start_ns=int(t[0]), t_end_ns=int(t[-1]),
            displacement_m=disp, moving=disp >= MOVING_DISP,
            front_frac=float(tr.front.mean()), mean_range_m=float(tr.rng.mean()),
            mean_lidar_pts=float(tr.num_interior_pts.mean()),
            length_m=float(tr.length_m.median()), width_m=float(tr.width_m.median()),
            height_m=float(tr.height_m.median())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--out", default="meta")
    ap.add_argument("--tune-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with_img = lambda sp: sorted(os.path.basename(os.path.dirname(os.path.dirname(p)))
                                 for p in glob.glob(f"{a.data}/{sp}/*/sensors/cameras"))
    train_all, test = with_img("train"), with_img("val")
    if not train_all or not test:
        raise SystemExit(f"No scenes with images found under {a.data}")
    rnd = random.Random(a.seed)
    shuffled = train_all[:]
    rnd.shuffle(shuffled)
    n_tune = round(len(shuffled) * a.tune_frac)
    splits = {"tune": sorted(shuffled[:n_tune]), "train": sorted(shuffled[n_tune:]), "test": test}

    json.dump(LABELS, open(f"{a.out}/labels.json", "w"), indent=1)
    for k, v in splits.items():
        open(f"{a.out}/split_{k}.txt", "w").write("\n".join(v) + "\n")

    rows = []
    for k, ids in splits.items():
        src = "val" if k == "test" else "train"
        for i, sid in enumerate(ids):
            rows += scene_tracks(f"{a.data}/{src}/{sid}", sid, k)
        print(f"{k}: {len(ids)} scenes")
    tracks = pd.DataFrame(rows)
    tracks.to_parquet(f"{a.out}/tracks.parquet", index=False)

    tab = tracks.pivot_table(index="label", columns="split", values="track_uuid", aggfunc="count", fill_value=0)
    mov = tracks[tracks.moving].pivot_table(index="label", columns="split", values="track_uuid",
                                            aggfunc="count", fill_value=0)
    tab = tab.reindex(LABELS, fill_value=0).reindex(columns=["train", "tune", "test"], fill_value=0)
    mov = mov.reindex(LABELS, fill_value=0).reindex(columns=["train", "tune", "test"], fill_value=0)
    out = tab.astype(str) + " (" + mov.astype(str) + " moving)"
    print(f"\n{len(tracks)} tracks. All tracks per label (moving in brackets):")
    print(out.to_string())
    print(f"\nSaved -> {a.out}/")


if __name__ == "__main__":
    main()
