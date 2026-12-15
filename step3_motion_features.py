"""Step 3: motion features for the dynamics model (no images needed).

Input : meta/tracks_merged.parquet (step 2) + the AV2 label and pose files
Uses  : kept, moving tracks with >= 3 s of labels
Sample: 3 s windows (30 frames at 10 Hz), sliding by 1 s
Per window: speed, longitudinal / lateral acceleration, jerk, turn rate, curvature, heading vs travel
direction (can it slide sideways?), sideways speed, speed periodicity (gait band), stop fraction.
The 3D box size is also stored but NOT used by the dynamics model (it would come from perfect labels).

Run from the project folder:
    python step3_motion_features.py            # uses the cache if it exists
    python step3_motion_features.py --rebuild  # recompute
Writes:
    meta/features.parquet    one row per window (features + label + split)
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R

WIN, STRIDE = 30, 10
ID_COLS = ("scene", "split", "track_uuid", "label", "group", "source", "win_start")
GROUPS = {  # the 6 classes used everywhere (21 AV2 labels -> 6 groups)
    "PEDESTRIAN": "pedestrian",
    "STROLLER": "ped_with_device", "WHEELCHAIR": "ped_with_device",
    "REGULAR_VEHICLE": "car",
    "BUS": "large_vehicle", "ARTICULATED_BUS": "large_vehicle", "SCHOOL_BUS": "large_vehicle",
    "TRUCK": "large_vehicle", "BOX_TRUCK": "large_vehicle", "TRUCK_CAB": "large_vehicle",
    "LARGE_VEHICLE": "large_vehicle", "VEHICULAR_TRAILER": "large_vehicle", "RAILED_VEHICLE": "large_vehicle",
    "BICYCLIST": "two_wheeler", "BICYCLE": "two_wheeler", "MOTORCYCLIST": "two_wheeler",
    "MOTORCYCLE": "two_wheeler", "WHEELED_RIDER": "two_wheeler", "WHEELED_DEVICE": "two_wheeler",
    "DOG": "animal", "ANIMAL": "animal",
}
SIZE_FEATS = ["len_m", "wid_m", "hgt_m"]


def arr(df, cols):
    return np.array(df[cols], dtype=float)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def scene_world(scene_dir, uuids):
    """World-frame x, y, yaw + box size for the requested tracks."""
    ann = pd.read_feather(f"{scene_dir}/annotations.feather")
    ann = ann[ann.track_uuid.isin(uuids)].sort_values(["track_uuid", "timestamp_ns"])
    pose = pd.read_feather(f"{scene_dir}/city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    idx = np.abs(pose.timestamp_ns.to_numpy()[None, :] - ann.timestamp_ns.to_numpy()[:, None]).argmin(1)
    p = pose.iloc[idx]
    rp = R.from_quat(arr(p, ["qx", "qy", "qz", "qw"]))
    rb = R.from_quat(arr(ann, ["qx", "qy", "qz", "qw"]))
    w = rp.apply(arr(ann, ["tx_m", "ty_m", "tz_m"])) + arr(p, ["tx_m", "ty_m", "tz_m"])
    yaw = (rp * rb).as_euler("zyx")[:, 0]
    return ann.assign(wx=w[:, 0], wy=w[:, 1], yaw=yaw)


def window_features(t, x, y, yaw, size):
    dt = float(np.median(np.diff(t)))
    sg = lambda s, d: savgol_filter(s, 9, 3, deriv=d, delta=dt)
    vx, vy = sg(x, 1), sg(y, 1)
    ax, ay = sg(x, 2), sg(y, 2)
    jx, jy = sg(x, 3), sg(y, 3)
    speed = np.hypot(vx, vy)
    mv = speed > 0.3
    vdir = np.arctan2(vy, vx)
    # along-track / lateral acceleration
    ux, uy = np.where(mv, vx / np.maximum(speed, 1e-6), 0), np.where(mv, vy / np.maximum(speed, 1e-6), 0)
    a_lon = ax * ux + ay * uy
    a_lat = -ax * uy + ay * ux
    jerk = np.hypot(jx, jy)
    yaw_u = np.unwrap(yaw)
    yaw_rate = sg(yaw_u, 1)
    curv = np.where(speed > 0.5, np.abs(yaw_rate) / np.maximum(speed, 0.5), 0)
    # nonholonomic check: angle between box heading and velocity direction (forward or reverse)
    mis = np.abs(wrap(vdir - yaw))
    mis = np.minimum(mis, np.pi - mis)
    mis_mv = mis[mv] if mv.any() else np.array([0.0])
    v_side = np.abs(-vx * np.sin(yaw) + vy * np.cos(yaw))  # velocity across the box
    # periodicity in speed (gait-like) 1.2-3.5 Hz vs total
    s = speed - speed.mean()
    f = np.fft.rfftfreq(len(s), dt)
    P = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    band = (f >= 1.2) & (f <= 3.5)
    tot = P[1:].sum() + 1e-9
    pct = lambda v, q: float(np.percentile(v, q))
    return dict(
        spd_mean=speed.mean(), spd_std=speed.std(), spd_max=speed.max(), spd_p10=pct(speed, 10),
        acc_lon_absmean=np.abs(a_lon).mean(), acc_lon_max=np.abs(a_lon).max(),
        acc_lat_absmean=np.abs(a_lat).mean(), acc_lat_max=np.abs(a_lat).max(),
        jerk_mean=jerk.mean(), jerk_p90=pct(jerk, 90),
        yawrate_absmean=np.abs(yaw_rate).mean(), yawrate_max=np.abs(yaw_rate).max(),
        curv_mean=curv.mean(), curv_max=curv.max(),
        misalign_mean=float(mis_mv.mean()), misalign_p90=pct(mis_mv, 90),
        vside_mean=v_side.mean(), vside_ratio=float(v_side.mean() / (speed.mean() + 1e-3)),
        gait_band_frac=float(P[band].sum() / tot), gait_peak_hz=float(f[band][P[band].argmax()]) if band.any() else 0.0,
        stop_frac=float((speed < 0.3).mean()),
        len_m=size[0], wid_m=size[1], hgt_m=size[2])


def build_features(tracks, data):
    rows = []
    for (scene, split), grp in tracks.groupby(["scene", "split"]):
        src = "val" if split == "test" else "train"
        lab = dict(zip(grp.track_uuid, grp.label))
        ann = scene_world(f"{data}/{src}/{scene}", set(lab))
        for tid, tr in ann.groupby("track_uuid"):
            t = tr.timestamp_ns.to_numpy() * 1e-9
            x, y, yaw = tr.wx.to_numpy(), tr.wy.to_numpy(), tr.yaw.to_numpy()
            size = (float(np.median(tr.length_m)), float(np.median(tr.width_m)), float(np.median(tr.height_m)))
            for s in range(0, len(t) - WIN + 1, STRIDE):
                sl = slice(s, s + WIN)
                f = window_features(t[sl], x[sl], y[sl], yaw[sl], size)
                rows.append(dict(scene=scene, split=split, track_uuid=tid, label=lab[tid], win_start=s, **f))
        print(f"  {split}/{scene[:8]}: {len(lab)} tracks", flush=True)
    return pd.DataFrame(rows)


def motion_features(F):
    """Feature columns the dynamics model uses: everything except ids, labels and the 3D box size."""
    return [c for c in F.columns if c not in ID_COLS and c not in SIZE_FEATS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--meta", default="meta")
    ap.add_argument("--rebuild", action="store_true", help="recompute features even if cached")
    a = ap.parse_args()

    fpath = f"{a.meta}/features.parquet"
    if os.path.exists(fpath) and not a.rebuild:
        F = pd.read_parquet(fpath)
        print(f"Cached features: {len(F)} windows ({fpath}); use --rebuild after changing the scene set")
        return
    T = pd.read_parquet(f"{a.meta}/tracks_merged.parquet")
    T = T[T.keep & T.moving & (T.n_frames >= WIN)]
    print(f"Building motion features for {len(T)} moving tracks ...")
    F = build_features(T, a.data)
    F.to_parquet(fpath, index=False)
    n = F.groupby("split").track_uuid.nunique()
    print(f"\n{len(F)} windows from {F.track_uuid.nunique()} tracks "
          f"(train {n.get('train', 0)}, tune {n.get('tune', 0)}, test {n.get('test', 0)}) -> {fpath}")


if __name__ == "__main__":
    main()
