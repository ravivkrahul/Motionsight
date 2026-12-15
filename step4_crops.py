"""Step 4: cut out an image crop of every road user, for the appearance classifier.

Uses the same tracks as step 3 (kept, moving, >= 3 s) so appearance and dynamics are
compared on the same objects. For each track it samples labelled frames at --hz (default 2 Hz),
projects the 3D box into the 3 front cameras, picks the camera where the object is largest
and fully visible, and saves a padded crop. For paired tracks (rider + bike, cab + trailer)
the crop covers both boxes.

Run from the project folder:
    python step4_crops.py                     # all splits
    python step4_crops.py --max-per-track 10 --min-px 24
Writes:
    data/crops/<split>/<scene8>_<track8>_<timestamp>.jpg
    meta/crops.parquet      one row per crop: path, split, scene, track, label, group, camera, box, distance
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

CAMS = ["ring_front_left", "ring_front_center", "ring_front_right"]
GROUPS = {
    "PEDESTRIAN": "pedestrian", "STROLLER": "ped_with_device", "WHEELCHAIR": "ped_with_device",
    "REGULAR_VEHICLE": "car",
    "BUS": "large_vehicle", "ARTICULATED_BUS": "large_vehicle", "SCHOOL_BUS": "large_vehicle",
    "TRUCK": "large_vehicle", "BOX_TRUCK": "large_vehicle", "TRUCK_CAB": "large_vehicle",
    "LARGE_VEHICLE": "large_vehicle", "VEHICULAR_TRAILER": "large_vehicle", "RAILED_VEHICLE": "large_vehicle",
    "BICYCLIST": "two_wheeler", "BICYCLE": "two_wheeler", "MOTORCYCLIST": "two_wheeler",
    "MOTORCYCLE": "two_wheeler", "WHEELED_RIDER": "two_wheeler", "WHEELED_DEVICE": "two_wheeler",
    "DOG": "animal", "ANIMAL": "animal",
}
WIN = 30  # same minimum track length as step 2


def arr(df, cols):
    return np.array(df[cols], dtype=float)


def se3(df):
    return R.from_quat(arr(df, ["qx", "qy", "qz", "qw"])), arr(df, ["tx_m", "ty_m", "tz_m"])


def corners(rows):
    l, w, h = (arr(rows, [c]).ravel() for c in ("length_m", "width_m", "height_m"))
    sx = np.array([1, 1, -1, -1, 1, 1, -1, -1]) / 2
    sy = np.array([1, -1, -1, 1, 1, -1, -1, 1]) / 2
    sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) / 2
    local = np.stack([l[:, None] * sx, w[:, None] * sy, h[:, None] * sz], -1)
    rot, t = se3(rows)
    return np.stack([rot.apply(local[:, k, :]) for k in range(8)], 1) + t[:, None, :]  # vectorised


def occluded_frac(box, depth, others, n=12):
    """Fraction of a 2D box covered by boxes of objects closer to the camera."""
    x0, y0, x1, y1 = box
    near = [b for b, d in others if d < depth - 0.5]
    if not near:
        return 0.0
    xs, ys = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    cov = np.zeros_like(xs, dtype=bool)
    for a0, b0, a1, b1 in near:
        cov |= (xs >= a0) & (xs <= a1) & (ys >= b0) & (ys <= b1)
    return float(cov.mean())


class SceneCams:
    def __init__(self, d):
        self.d = d
        self.pose = pd.read_feather(f"{d}/city_SE3_egovehicle.feather").sort_values("timestamp_ns")
        self.pose_ts = self.pose.timestamp_ns.to_numpy()
        intr = pd.read_feather(f"{d}/calibration/intrinsics.feather").set_index("sensor_name")
        ext = pd.read_feather(f"{d}/calibration/egovehicle_SE3_sensor.feather").set_index("sensor_name")
        self.cam = {}
        for c in CAMS:
            files = sorted(os.listdir(f"{d}/sensors/cameras/{c}")) if os.path.isdir(f"{d}/sensors/cameras/{c}") else []
            if not files:
                continue
            k = intr.loc[c]
            self.cam[c] = dict(ts=np.array([int(f[:-4]) for f in files]), files=files,
                               K=(k.fx_px, k.fy_px, k.cx_px, k.cy_px), W=int(k.width_px), H=int(k.height_px),
                               ext=se3(ext.loc[[c]]))

    def pose_at(self, ts):
        i = int(np.abs(self.pose_ts - ts).argmin())
        return se3(self.pose.iloc[[i]])

    def project_all(self, c_all, t_ann, cam):
        """(N,8,3) ego corners -> list of (2D box, mean depth) in cam; None where behind camera."""
        info = self.cam[cam]
        j = int(np.abs(info["ts"] - t_ann).argmin())
        t_img = int(info["ts"][j])
        r1, t1 = self.pose_at(t_ann)
        r2, t2 = self.pose_at(t_img)
        c = r2.inv().apply(r1.apply(c_all.reshape(-1, 3)) + t1 - t2)
        rc, tc = info["ext"]
        pc = rc.inv().apply(c - tc).reshape(-1, 8, 3)
        fx, fy, cx, cy = info["K"]
        out = []
        for q in pc:
            if (q[:, 2] < 0.5).any():
                out.append(None)
                continue
            u, v = fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy
            out.append(((u.min(), v.min(), u.max(), v.max()), float(q[:, 2].mean())))
        return out

    def project_box(self, c_ego, t_ann, cam):
        """8 ego-frame corners at t_ann -> 2D box in cam at nearest image time. Returns (box, file, frac_inside)."""
        info = self.cam[cam]
        j = int(np.abs(info["ts"] - t_ann).argmin())
        t_img = int(info["ts"][j])
        if abs(t_img - t_ann) > 60_000_000:   # no image within 60 ms
            return None
        r1, t1 = self.pose_at(t_ann)
        r2, t2 = self.pose_at(t_img)
        c = r2.inv().apply(r1.apply(c_ego) + t1 - t2)
        rc, tc = info["ext"]
        pc = rc.inv().apply(c - tc)
        if (pc[:, 2] < 0.5).any():
            return None
        fx, fy, cx, cy = info["K"]
        u, v = fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy
        x0, y0, x1, y1 = u.min(), v.min(), u.max(), v.max()
        area = (x1 - x0) * (y1 - y0)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, info["W"]), min(y1, info["H"])
        if cx1 <= cx0 or cy1 <= cy0:
            return None
        frac = (cx1 - cx0) * (cy1 - cy0) / max(area, 1e-6)
        return (cx0, cy0, cx1, cy1), f"{self.d}/sensors/cameras/{cam}/{info['files'][j]}", frac, t_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--meta", default="meta")
    ap.add_argument("--out", default="data/crops")
    ap.add_argument("--hz", type=float, default=2.0, help="crops per second of track")
    ap.add_argument("--max-per-track", type=int, default=10)
    ap.add_argument("--min-px", type=int, default=32, help="min crop width and height in pixels")
    ap.add_argument("--min-visible", type=float, default=0.8, help="min fraction of the box inside the image")
    ap.add_argument("--max-occluded", type=float, default=0.4,
                    help="drop a crop if more than this fraction is hidden behind closer labelled objects")
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--size", type=int, default=224, help="longest side of saved crop")
    a = ap.parse_args()

    T = pd.read_parquet(f"{a.meta}/tracks_merged.parquet")
    twins = T.set_index(["scene", "track_uuid"]).paired_with.to_dict()
    T = T[T.keep & T.moving & (T.n_frames >= WIN)]
    rows = []
    for (scene, split), grp in T.groupby(["scene", "split"]):
        src = "val" if split == "test" else "train"
        d = f"{a.data}/{src}/{scene}"
        if not os.path.isdir(f"{d}/sensors/cameras"):
            continue
        sc = SceneCams(d)
        ann = pd.read_feather(f"{d}/annotations.feather")
        all_by_ts = {ts: g for ts, g in ann.groupby("timestamp_ns")}
        occ_cache = {}
        want = set(grp.track_uuid) | {twins[(scene, t)] for t in grp.track_uuid if twins.get((scene, t))}
        ann = ann[ann.track_uuid.isin(want)].sort_values("timestamp_ns")
        by_track = {t: g for t, g in ann.groupby("track_uuid")}
        os.makedirs(f"{a.out}/{split}", exist_ok=True)
        jobs, n_scene = [], 0
        for _, tr in grp.iterrows():
            g = by_track.get(tr.track_uuid)
            if g is None:
                continue
            twin = by_track.get(twins.get((scene, tr.track_uuid)) or "")
            ts_all = g.timestamp_ns.to_numpy()
            step = max(1, int(round(10 / a.hz)))
            sel = ts_all[::step]
            if len(sel) > a.max_per_track:
                sel = sel[np.linspace(0, len(sel) - 1, a.max_per_track).round().astype(int)]
            for t_ann in sel:
                row = g[g.timestamp_ns == t_ann]
                c = corners(row)[0]
                if twin is not None:
                    tw = twin[twin.timestamp_ns == t_ann]
                    if len(tw):
                        c = np.vstack([c, corners(tw)[0]])   # union of rider + bike boxes
                best = None
                for cam in sc.cam:
                    r = sc.project_box(c, int(t_ann), cam)
                    if r is None or r[2] < a.min_visible:
                        continue
                    (x0, y0, x1, y1) = r[0]
                    if x1 - x0 < a.min_px or y1 - y0 < a.min_px:
                        continue
                    key = (int(t_ann), cam)
                    if key not in occ_cache:   # cached per scene: (timestamp, camera) -> projected boxes
                        g_all = all_by_ts[t_ann]
                        occ_cache[key] = (g_all.track_uuid.to_numpy(), sc.project_all(corners(g_all), int(t_ann), cam))
                    uu, proj = occ_cache[key]
                    me = {tr.track_uuid, twins.get((scene, tr.track_uuid)) or ""}
                    others = [p for u, p in zip(uu, proj) if p is not None and u not in me]
                    mine = [p for u, p in zip(uu, proj) if p is not None and u == tr.track_uuid]
                    depth = mine[0][1] if mine else 1e9
                    if occluded_frac((x0, y0, x1, y1), depth, others) > a.max_occluded:
                        continue
                    if best is None or (x1 - x0) * (y1 - y0) > best[1]:
                        best = (cam, (x1 - x0) * (y1 - y0), r)
                if best is None:
                    continue
                cam, _, ((x0, y0, x1, y1), fpath, frac, t_img) = best
                dist = float(np.hypot(*arr(row, ["tx_m", "ty_m"])[0]))
                jobs.append((fpath, (x0, y0, x1, y1), dict(
                    split=split, scene=scene, track_uuid=tr.track_uuid, label=tr.label,
                    group=GROUPS.get(tr.label, tr.label), camera=cam, t_ann_ns=int(t_ann), t_img_ns=t_img,
                    box_w=x1 - x0, box_h=y1 - y0, visible=frac, distance_m=dist, paired=twin is not None)))
        # read each image once, cut all its crops
        jobs.sort(key=lambda j: j[0])
        cur, img = None, None
        for fpath, (x0, y0, x1, y1), meta in jobs:
            if fpath != cur:
                cur, img = fpath, cv2.imread(fpath)
            H, W = img.shape[:2]
            pw, ph = (x1 - x0) * a.pad, (y1 - y0) * a.pad
            X0, Y0 = int(max(0, x0 - pw)), int(max(0, y0 - ph))
            X1, Y1 = int(min(W, x1 + pw)), int(min(H, y1 + ph))
            crop = img[Y0:Y1, X0:X1]
            s = a.size / max(crop.shape[:2])
            if s < 1:
                crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            name = f"{scene[:8]}_{meta['track_uuid'][:8]}_{meta['t_ann_ns']}.jpg"
            cv2.imwrite(f"{a.out}/{split}/{name}", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append(dict(path=f"{a.out}/{split}/{name}", x0=X0, y0=Y0, x1=X1, y1=Y1, **meta))
            n_scene += 1
        print(f"  {split}/{scene[:8]}: {n_scene} crops")

    C = pd.DataFrame(rows)
    C.to_parquet(f"{a.meta}/crops.parquet", index=False)
    print(f"\n{len(C)} crops from {C.track_uuid.nunique()} tracks")
    tab = C.pivot_table(index="group", columns="split", values="path", aggfunc="count", fill_value=0)
    trk = C.groupby(["group", "split"]).track_uuid.nunique().unstack(fill_value=0)
    cols = ["train", "tune", "test"]
    tab, trk = tab.reindex(columns=cols, fill_value=0), trk.reindex(index=tab.index, columns=cols, fill_value=0)
    print("Crops per group (tracks in brackets):")
    print((tab.astype(str) + " (" + trk.astype(str) + ")").to_string())
    print(f"\nSaved crops -> {a.out}/   index -> {a.meta}/crops.parquet")


if __name__ == "__main__":
    main()
