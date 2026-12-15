"""Live Argoverse 2 viewer: 3 front cameras with 3D boxes + labels. Writes no files.

Run from the project folder:
    python live_viewer.py                 # all scenes with images (val first)
    python live_viewer.py --split train
    python live_viewer.py --scene <scene_id>

Keys:
    space  play / pause          d / a   next / previous frame
    n / p  next / previous scene  l       labels on/off
    s      static objects on/off  v       speed in labels on/off
    + / -  window bigger/smaller  q / Esc quit
"""
import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

CAMS = ["ring_front_left", "ring_front_center", "ring_front_right"]
STATIC = {"BOLLARD", "CONSTRUCTION_CONE", "CONSTRUCTION_BARREL", "SIGN", "STOP_SIGN",
          "MOBILE_PEDESTRIAN_CROSSING_SIGN", "MESSAGE_BOARD_TRAILER", "TRAFFIC_LIGHT_TRAILER"}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
WIN = "AV2 live viewer"


def bgr(cat):
    c = cat.upper()
    if c in ("PEDESTRIAN", "STROLLER", "WHEELCHAIR", "OFFICIAL_SIGNALER"):
        return (79, 56, 232)
    if c in ("BICYCLIST", "MOTORCYCLIST", "WHEELED_RIDER", "BICYCLE", "MOTORCYCLE", "WHEELED_DEVICE"):
        return (28, 159, 255)
    if c in ("DOG", "ANIMAL"):
        return (229, 93, 155)
    if c in STATIC:
        return (166, 160, 154)
    return (244, 157, 42)  # vehicles


def arr(df, cols):
    return np.array(df[cols], dtype=float)  # copy: pyarrow-backed arrays are read-only


def se3(df):
    return R.from_quat(arr(df, ["qx", "qy", "qz", "qw"])), arr(df, ["tx_m", "ty_m", "tz_m"])


def box_corners(ann):
    l, w, h = (arr(ann, [c]).ravel() for c in ("length_m", "width_m", "height_m"))
    sx = np.array([1, 1, -1, -1, 1, 1, -1, -1]) / 2
    sy = np.array([1, -1, -1, 1, 1, -1, -1, 1]) / 2
    sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) / 2
    local = np.stack([l[:, None] * sx, w[:, None] * sy, h[:, None] * sz], -1)
    rot, t = se3(ann)
    return np.stack([rot[i].apply(local[i]) for i in range(len(ann))]) + t[:, None, :]


class Scene:
    def __init__(self, d):
        self.d, self.id = d, os.path.basename(d)
        self.split = os.path.basename(os.path.dirname(d))
        self.ann = pd.read_feather(f"{d}/annotations.feather")
        self.pose = pd.read_feather(f"{d}/city_SE3_egovehicle.feather").sort_values("timestamp_ns")
        self.pose_ts = self.pose.timestamp_ns.to_numpy()
        self.ann_ts = np.unique(self.ann.timestamp_ns.to_numpy())
        self.intr = pd.read_feather(f"{d}/calibration/intrinsics.feather").set_index("sensor_name")
        self.ext = pd.read_feather(f"{d}/calibration/egovehicle_SE3_sensor.feather").set_index("sensor_name")
        self.imgs = {c: sorted(glob.glob(f"{d}/sensors/cameras/{c}/*.jpg")) for c in CAMS}
        self.img_ts = {c: np.array([int(os.path.basename(f)[:-4]) for f in v]) for c, v in self.imgs.items()}
        self.master = "ring_front_center" if self.imgs["ring_front_center"] else next(c for c in CAMS if self.imgs[c])
        self.speed = self._speeds()
        self.by_ts = {t: g for t, g in self.ann.groupby("timestamp_ns")}
        self.corners = {t: box_corners(g) for t, g in self.by_ts.items()}

    def _speeds(self):
        """(track, timestamp) -> world-frame speed in m/s."""
        a = self.ann
        idx = np.abs(self.pose_ts[None, :] - a.timestamp_ns.to_numpy()[:, None]).argmin(1)
        rot, t = se3(self.pose.iloc[idx])
        w = rot.apply(arr(a, ["tx_m", "ty_m", "tz_m"])) + t
        a = a.assign(wx=w[:, 0], wy=w[:, 1])
        out = {}
        for tid, tr in a.sort_values("timestamp_ns").groupby("track_uuid"):
            if len(tr) < 2:
                continue
            ts = tr.timestamp_ns.to_numpy() * 1e-9
            v = np.hypot(np.gradient(tr.wx.to_numpy(), ts), np.gradient(tr.wy.to_numpy(), ts))
            out.update({(tid, k): s for k, s in zip(tr.timestamp_ns.to_numpy(), v)})
        return out

    def pose_at(self, ts):
        i = int(np.abs(self.pose_ts - ts).argmin())
        return se3(self.pose.iloc[[i]])

    def project(self, cam, img_ts):
        t_ann = self.ann_ts[np.abs(self.ann_ts - img_ts).argmin()]
        a, c = self.by_ts[t_ann], self.corners[t_ann].reshape(-1, 3)
        r1, t1 = self.pose_at(t_ann)
        r2, t2 = self.pose_at(img_ts)
        c = r2.inv().apply(r1.apply(c) + t1 - t2)          # motion-compensate to image time
        rc, tc = se3(self.ext.loc[[cam]])
        pc = rc.inv().apply(c - tc)                         # ego -> camera (z forward)
        k = self.intr.loc[cam]
        z = pc[:, 2]
        uv = np.stack([k.fx_px * pc[:, 0] / z + k.cx_px, k.fy_px * pc[:, 1] / z + k.cy_px], -1)
        uv[z < 0.5] = np.nan
        return a, uv.reshape(-1, 8, 2), t_ann


def draw(img, a, uv, t_ann, sc, opt):
    H, W = img.shape[:2]
    lw = max(2, W // 700)
    fs = max(0.5, W / 2400)
    n = 0
    for (_, row), pts in zip(a.iterrows(), uv):
        if np.isnan(pts).any() or (row.category in STATIC and not opt["static"]):
            continue
        if pts[:, 0].max() < 0 or pts[:, 0].min() > W or pts[:, 1].max() < 0 or pts[:, 1].min() > H:
            continue
        n += 1
        col = bgr(row.category)
        p = np.clip(pts, -1e4, 1e4).astype(int)
        for i, j in EDGES:
            cv2.line(img, tuple(p[i]), tuple(p[j]), col, lw, cv2.LINE_AA)
        if opt["labels"]:
            txt = row.category.lower()
            if opt["speed"]:
                s = sc.speed.get((row.track_uuid, t_ann))
                if s is not None:
                    txt += f" {s:.1f}m/s"
            x, y = int(np.clip(p[:, 0].min(), 0, W - 10)), int(np.clip(p[:, 1].min() - 6, 20, H))
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1 + lw // 2)
            cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + 2), col, -1)
            cv2.putText(img, txt, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1 + lw // 2, cv2.LINE_AA)
    return n


def render(sc, i, opt):
    ts = int(sc.img_ts[sc.master][i])
    tiles, total = [], 0
    for cam in CAMS:
        if not sc.imgs[cam]:
            continue
        j = int(np.abs(sc.img_ts[cam] - ts).argmin())
        img = cv2.imread(sc.imgs[cam][j])
        a, uv, t_ann = sc.project(cam, int(sc.img_ts[cam][j]))
        total += draw(img, a, uv, t_ann, sc, opt)
        h = opt["height"]
        img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
        cv2.putText(img, cam, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    frame = np.hstack(tiles)
    hud = (f"{sc.split}/{sc.id[:8]}  frame {i + 1}/{len(sc.imgs[sc.master])}  "
           f"t={(ts - sc.img_ts[sc.master][0]) / 1e9:5.2f}s  boxes={total}  "
           f"[{'PLAY' if opt['play'] else 'PAUSE'}]  space a/d n/p l s v +/- q")
    bar = np.zeros((34, frame.shape[1], 3), np.uint8)
    cv2.putText(bar, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, frame])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--split", choices=["train", "val", "all"], default="all")
    ap.add_argument("--scene")
    ap.add_argument("--height", type=int, default=520, help="display height per camera (px)")
    a = ap.parse_args()

    splits = ["val", "train"] if a.split == "all" else [a.split]
    dirs = [os.path.dirname(os.path.dirname(p)) for s in splits
            for p in sorted(glob.glob(f"{a.data}/{s}/*/sensors/cameras"))]
    if a.scene:
        dirs = [d for d in dirs if os.path.basename(d) == a.scene]
    if not dirs:
        raise SystemExit(f"No scenes with images found under {a.data}")
    print(f"{len(dirs)} scenes with images. Keys: space a/d n/p l s v +/- q")

    opt = dict(play=True, labels=True, static=False, speed=True, height=a.height)
    si, sc, i = 0, None, 0
    try:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    except cv2.error:
        raise SystemExit("OpenCV has no GUI support. Fix:\n  pip uninstall -y opencv-python-headless opencv-python\n"
                         "  pip install opencv-python")
    while True:
        if sc is None:
            print(f"Loading scene {si + 1}/{len(dirs)}: {dirs[si]}")
            sc, i = Scene(dirs[si]), 0
        n = len(sc.imgs[sc.master])
        cv2.imshow(WIN, render(sc, i, opt))
        k = cv2.waitKey(30 if opt["play"] else 0) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord(" "):
            opt["play"] = not opt["play"]
        elif k == ord("d"):
            i = min(i + 1, n - 1)
        elif k == ord("a"):
            i = max(i - 1, 0)
        elif k in (ord("n"), ord("p")):
            si = (si + (1 if k == ord("n") else -1)) % len(dirs)
            sc = None
            continue
        elif k == ord("l"):
            opt["labels"] = not opt["labels"]
        elif k == ord("s"):
            opt["static"] = not opt["static"]
        elif k == ord("v"):
            opt["speed"] = not opt["speed"]
        elif k in (ord("+"), ord("=")):
            opt["height"] = min(opt["height"] + 80, 1600)
        elif k == ord("-"):
            opt["height"] = max(opt["height"] - 80, 240)
        elif opt["play"]:
            i += 1
            if i >= n:  # end of scene -> next scene
                si, sc = (si + 1) % len(dirs), None
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
