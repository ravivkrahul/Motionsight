"""Step 2: pair duplicate boxes (rider + vehicle) and keep one track per real object.

Pairs (keep -> drop):
    BICYCLIST     <- BICYCLE            (centers within 1.0 m)
    MOTORCYCLIST  <- MOTORCYCLE         (1.0 m)
    WHEELED_RIDER <- WHEELED_DEVICE     (1.0 m)
    TRUCK_CAB     <- VEHICULAR_TRAILER  (12 m, trailer sits behind the cab)
A pair needs >= 10 shared frames with the distance under the threshold in >= 80% of them.
Each track is used in at most one pair. Unpaired tracks are kept with their own label.

Run from the project folder after step1_prepare.py:
    python step2_pair.py
Writes meta/tracks_merged.parquet = meta/tracks.parquet + columns:
    keep       False for the dropped twin (the bike / trailer box)
    paired_with  track_uuid of the twin ('' if unpaired)
"""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

PAIRS = [("BICYCLIST", "BICYCLE", 1.0), ("MOTORCYCLIST", "MOTORCYCLE", 1.0),
         ("WHEELED_RIDER", "WHEELED_DEVICE", 1.0), ("TRUCK_CAB", "VEHICULAR_TRAILER", 12.0)]
MIN_SHARED, MIN_FRAC = 10, 0.8


def arr(df, cols):
    return np.array(df[cols], dtype=float)


def world_positions(scene_dir, cats):
    ann = pd.read_feather(f"{scene_dir}/annotations.feather")
    ann = ann[ann.category.isin(cats)]
    if ann.empty:
        return ann
    pose = pd.read_feather(f"{scene_dir}/city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    idx = np.abs(pose.timestamp_ns.to_numpy()[None, :] - ann.timestamp_ns.to_numpy()[:, None]).argmin(1)
    p = pose.iloc[idx]
    w = R.from_quat(arr(p, ["qx", "qy", "qz", "qw"])).apply(arr(ann, ["tx_m", "ty_m", "tz_m"])) \
        + arr(p, ["tx_m", "ty_m", "tz_m"])
    return ann.assign(wx=w[:, 0], wy=w[:, 1])[["timestamp_ns", "track_uuid", "category", "wx", "wy"]]


def pair_scene(pos):
    """Return list of (keep_uuid, drop_uuid)."""
    out = []
    for keep_cat, drop_cat, thr in PAIRS:
        K = {t: g for t, g in pos[pos.category == keep_cat].groupby("track_uuid")}
        D = {t: g for t, g in pos[pos.category == drop_cat].groupby("track_uuid")}
        cands = []
        for kt, kg in K.items():
            for dt, dg in D.items():
                m = kg.merge(dg, on="timestamp_ns", suffixes=("_k", "_d"))
                if len(m) < MIN_SHARED:
                    continue
                dist = np.hypot(m.wx_k - m.wx_d, m.wy_k - m.wy_d)
                frac = float((dist < thr).mean())
                if frac >= MIN_FRAC:
                    cands.append((-frac, float(dist.mean()), kt, dt))
        used_k, used_d = set(), set()
        for _, _, kt, dt in sorted(cands):          # best matches first, one-to-one
            if kt in used_k or dt in used_d:
                continue
            used_k.add(kt); used_d.add(dt)
            out.append((kt, dt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--meta", default="meta")
    a = ap.parse_args()

    tr = pd.read_parquet(f"{a.meta}/tracks.parquet")
    tr["keep"], tr["paired_with"] = True, ""
    cats = {c for p in PAIRS for c in p[:2]}
    pairs = []
    for (scene, split), _ in tr.groupby(["scene", "split"]):
        src = "val" if split == "test" else "train"
        pos = world_positions(f"{a.data}/{src}/{scene}", cats)
        if not pos.empty:
            pairs += [(scene, k, d) for k, d in pair_scene(pos)]

    key = tr.set_index(["scene", "track_uuid"]).index
    for scene, k, d in pairs:
        ik, idd = key.get_loc((scene, k)), key.get_loc((scene, d))
        tr.iloc[ik, tr.columns.get_loc("paired_with")] = d
        tr.iloc[idd, tr.columns.get_loc("paired_with")] = k
        tr.iloc[idd, tr.columns.get_loc("keep")] = False
    tr.to_parquet(f"{a.meta}/tracks_merged.parquet", index=False)

    # report
    pr = tr[(tr.paired_with != "") & tr.keep]
    print("Pairs found (one track kept per pair):")
    print(pr.pivot_table(index="label", columns="split", values="track_uuid", aggfunc="count", fill_value=0)
          .reindex(columns=["train", "tune", "test"], fill_value=0).to_string())
    k = tr[tr.keep]
    tab = k.pivot_table(index="label", columns="split", values="track_uuid", aggfunc="count", fill_value=0)
    mov = k[k.moving].pivot_table(index="label", columns="split", values="track_uuid", aggfunc="count", fill_value=0)
    cols = ["train", "tune", "test"]
    tab, mov = tab.reindex(columns=cols, fill_value=0), mov.reindex(index=tab.index, columns=cols, fill_value=0)
    print(f"\nAfter merge: {len(k)} tracks kept ({(~tr.keep).sum()} twins dropped). Per label (moving in brackets):")
    print((tab.astype(str) + " (" + mov.astype(str) + ")").sort_values("train", key=lambda s: -tab["train"]).to_string())
    print(f"\nSaved -> {a.meta}/tracks_merged.parquet")


if __name__ == "__main__":
    main()
