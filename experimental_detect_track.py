"""Experimental: end-to-end test WITHOUT the test labels' boxes: detect + track on darkened video.

Steps 1-7 use the labelled (oracle) 3D tracks at test time. Here the test boxes come from a detector:
  1. darken each front-camera frame (10 Hz) to the light level with degrade.py
  2. YOLO (COCO-pretrained, ultralytics) detects road users; ByteTrack links them into tracks.
     YOLO's own class is NOT used by our models (only reported as an extra baseline: "detector class").
     A person on a bicycle/motorcycle is merged with it into one box (like the rider pairing in step 1b).
  3. 3D motion without lidar: bottom-centre of each 2D box -> camera ray -> flat ground plane -> world x, y
  4. dynamics expert: same motion features as step 3, but heading = travel direction (2D boxes give no yaw),
     so a position-only model is trained on GT train tracks with ground-plane-like range noise
  5. appearance expert: crops cut with the DETECTED box, darkened, saved appearance model (step 6)
  6. late fusion, w picked on the tune split if you ran it (--split tune), else the step-6 w
  7. scoring: detected tracks are matched to the projected AV2 test boxes (IoU >= 0.3) ONLY to get the
     true class for scoring; nothing from the test labels goes into the models.

Run from the project folder (pip install ultralytics). CPU only is fine but slow (~0.3 s per frame):
    python experimental_detect_track.py --levels 0 5 --max-scenes 3      # quick check
    python experimental_detect_track.py --split tune --levels 0 5         # optional: pick fusion w on tune
    python experimental_detect_track.py --levels 0 5                      # full test (50 scenes, centre camera)
    python experimental_detect_track.py --levels 0 5 --cams all           # all 3 front cameras (3x slower)
Writes:
    meta/detect/det_<split>_L<k>.parquet       cached detections (rerun skips YOLO; --redetect to redo)
    meta/detect/ground_z.txt                   ground height in the ego frame (from TRAIN labels)
    results/models/dynamics_posonly.joblib     position-only dynamics model
    data/det_crops/<split>/L<k>/*.jpg          crops cut with detected boxes (undarkened; darkened on the fly)
    results/detect/tracks_<split>_L<k>.parquet per detected track: probabilities of each expert
    results/detect/summary.txt                 coverage + accuracy per level
"""
import argparse
import os
import time
import zlib

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier

from degrade import LEVEL_NAMES, camera_settings, degrade, linear_to_srgb, srgb_to_linear
from step3_motion_features import GROUPS, WIN, scene_world, window_features
from step4_crops import CAMS, SceneCams, corners
from step5_image_features import extract
from models import appearance_inputs, load_appearance, load_fusion, track_mean

KEY = ["scene", "track_uuid"]
EPS = 1e-6
STRIDE = 10
# COCO ids kept as road-user candidates, and the group YOLO's own class would mean
COCO = {0: "pedestrian", 1: "two_wheeler", 2: "car", 3: "two_wheeler", 5: "large_vehicle",
        6: "large_vehicle", 7: "large_vehicle", 15: "animal", 16: "animal", 17: "animal", 18: "animal", 19: "animal"}
BIKES = (1, 3)
DROP_FEATS = {"misalign_mean", "misalign_p90", "vside_mean", "vside_ratio", "len_m", "wid_m", "hgt_m"}


# ------------------------------------------------------------------ geometry
def ground_z(meta, data, n_scenes=20):
    """Median ground height in the ego frame, from TRAIN labels (car box bottoms within 25 m)."""
    p = f"{meta}/detect/ground_z.txt"
    if os.path.exists(p):
        return float(open(p).read())
    T = pd.read_parquet(f"{meta}/tracks_merged.parquet")
    zs = []
    for sc in sorted(T[T.split == "train"].scene.unique())[:n_scenes]:
        a = pd.read_feather(f"{data}/train/{sc}/annotations.feather")
        a = a[(a.category == "REGULAR_VEHICLE") & (np.hypot(a.tx_m, a.ty_m) < 25)]
        zs.append((a.tz_m - a.height_m / 2).to_numpy())
    z = float(np.median(np.concatenate(zs)))
    os.makedirs(f"{meta}/detect", exist_ok=True)
    open(p, "w").write(f"{z:.4f}")
    return z


def lift(sc, cam, t_img, u, v, zg, max_range=80.0):
    """Pixel (u, v) on the ground -> world (x, y) and range from the ego car; None if the ray misses."""
    info = sc.cam[cam]
    fx, fy, cx, cy = info["K"]
    rc, tc = info["ext"]
    d = np.asarray(rc.apply(np.array([(u - cx) / fx, (v - cy) / fy, 1.0]))).ravel()
    o = np.asarray(tc).ravel()
    if d[2] > -1e-3:
        return None
    s = (zg - o[2]) / d[2]
    p_ego = o + s * d
    rng = float(np.hypot(p_ego[0], p_ego[1]))
    if rng > max_range:
        return None
    rp, tp = sc.pose_at(t_img)
    w = np.asarray(rp.apply(p_ego)).ravel() + np.asarray(tp).ravel()
    return float(w[0]), float(w[1]), rng


def iou(a, b):
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def merge_riders(D):
    """Per frame: a person standing on a detected bicycle/motorcycle -> one union box, flagged rider."""
    D = D.copy()
    D["rider"] = False
    drop = []
    for _, f in D.groupby(["cam", "t_img"]):
        bikes, peds = f[f.coco.isin(BIKES)], f[f.coco == 0]
        for bi, b in bikes.iterrows():
            for pi, p in peds.iterrows():
                pcx = (p.x0 + p.x1) / 2
                if b.x0 <= pcx <= b.x1 and b.y0 - 0.2 * (b.y1 - b.y0) <= p.y1 <= b.y1 + 0.1 * (b.y1 - b.y0):
                    D.loc[pi, ["x0", "y0", "x1", "y1"]] = [min(p.x0, b.x0), min(p.y0, b.y0),
                                                          max(p.x1, b.x1), max(p.y1, b.y1)]
                    D.loc[pi, "rider"] = True
                    drop.append(bi)
                    break
    return D.drop(index=drop)


# ------------------------------------------------------------------ detection + tracking
def enhance(img, level):
    """Camera-ISP-style digital gain: bring the frame back to daylight brightness (noise is amplified too)."""
    b = camera_settings(level)[2]
    if b >= 0.999:
        return img
    lin = srgb_to_linear(img.astype(np.float32) / 255.0) / b
    return (np.clip(linear_to_srgb(np.clip(lin, 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)


def detect_scene(sc, scene, cams, level, a):
    from ultralytics import YOLO
    rows = []
    step = max(1, round(20 / a.hz))
    for cam in cams:
        if cam not in sc.cam:
            continue
        model = YOLO(a.model)   # fresh tracker state per scene and camera
        info = sc.cam[cam]
        for k in range(0, len(info["files"]), step):
            f = info["files"][k]
            img = cv2.imread(f"{sc.d}/sensors/cameras/{cam}/{f}")
            s = a.work_px / max(img.shape[:2])
            small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            dark = degrade(small, level, zlib.crc32(f"{scene}|{cam}|{f}|{level}".encode()), px_scale=s)
            if a.enhance:
                dark = enhance(dark, level)
            r = model.track(dark, persist=True, tracker="bytetrack.yaml", classes=list(COCO), conf=a.conf,
                            imgsz=a.imgsz, verbose=False)[0]
            if r.boxes is None or r.boxes.id is None:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy() / s
            for bx, tid, cf, cl in zip(xyxy, r.boxes.id.cpu().numpy().astype(int),
                                       r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                rows.append(dict(scene=scene, cam=cam, t_img=int(info["ts"][k]), file=f, trk=int(tid),
                                 x0=bx[0], y0=bx[1], x1=bx[2], y1=bx[3], conf=float(cf), coco=int(cl),
                                 W=info["W"], H=info["H"]))
    return pd.DataFrame(rows)


def match_gt(sc, D, ann, twin_of):
    """Label each detection with the AV2 track it overlaps (IoU >= 0.3), for SCORING only."""
    D = D.copy()
    D["gt_uuid"] = None
    ann_ts = np.array(sorted(ann.timestamp_ns.unique()))
    by_ts = {t: g for t, g in ann.groupby("timestamp_ns")}
    for (cam, t_img), f in D.groupby(["cam", "t_img"]):
        t_ann = int(ann_ts[np.abs(ann_ts - t_img).argmin()])
        if abs(t_ann - t_img) > 60_000_000:
            continue
        g = by_ts[t_ann]
        proj = sc.project_all(corners(g), t_ann, cam)
        W, H = sc.cam[cam]["W"], sc.cam[cam]["H"]
        gb, gu = [], []
        for u, p in zip(g.track_uuid, proj):
            if p is None:
                continue
            x0, y0, x1, y1 = p[0]
            c = (max(x0, 0), max(y0, 0), min(x1, W), min(y1, H))
            if c[2] - c[0] < 4 or c[3] - c[1] < 4:
                continue
            gb.append(c)
            gu.append(twin_of.get(u, u))
        if not gb:
            continue
        M = iou(f[["x0", "y0", "x1", "y1"]].to_numpy(), np.array(gb))
        ri, ci = linear_sum_assignment(-M)
        for i, j in zip(ri, ci):
            if M[i, j] >= 0.3:
                D.loc[f.index[i], "gt_uuid"] = gu[j]
    return D


# ------------------------------------------------------------------ dynamics (position only)
def vel_heading(t, x, y):
    vx, vy = np.gradient(x, t), np.gradient(y, t)
    sp = np.hypot(vx, vy)
    yaw = np.arctan2(vy, vx)
    for i in range(1, len(yaw)):        # hold heading while (nearly) stopped
        if sp[i] < 0.3:
            yaw[i] = yaw[i - 1]
    return yaw


def windows(t, x, y):
    feats = []
    yaw = vel_heading(t, x, y)
    for s in range(0, len(t) - WIN + 1, STRIDE):
        sl = slice(s, s + WIN)
        f = window_features(t[sl], x[sl], y[sl], yaw[sl], (0.0, 0.0, 0.0))
        feats.append({k: v for k, v in f.items() if k not in DROP_FEATS})
    return feats


def train_posonly(meta, data, models, seed=0):
    p = f"{models}/dynamics_posonly.joblib"
    if os.path.exists(p):
        return joblib.load(p)
    print("Training position-only dynamics model on GT train tracks (+ ground-plane-like noise) ...")
    rng = np.random.default_rng(seed)
    T = pd.read_parquet(f"{meta}/tracks_merged.parquet")
    T = T[T.keep & T.moving & (T.n_frames >= WIN) & (T.split == "train")]
    rows = []
    for scene, grp in T.groupby("scene"):
        lab = dict(zip(grp.track_uuid, grp.label))
        A = scene_world(f"{data}/train/{scene}", set(lab))
        pose = pd.read_feather(f"{data}/train/{scene}/city_SE3_egovehicle.feather").sort_values("timestamp_ns")
        for tid, tr in A.groupby("track_uuid"):
            t = tr.timestamp_ns.to_numpy() * 1e-9
            x, y = tr.wx.to_numpy(), tr.wy.to_numpy()
            r = np.hypot(tr.tx_m.to_numpy(), tr.ty_m.to_numpy())
            i = np.abs(pose.timestamp_ns.to_numpy()[None] - tr.timestamp_ns.to_numpy()[:, None]).argmin(1)
            ex, ey = pose.tx_m.to_numpy()[i], pose.ty_m.to_numpy()[i]
            ux, uy = (x - ex) / np.maximum(r, 1), (y - ey) / np.maximum(r, 1)      # radial direction
            for src in ("clean", "noisy"):
                xx, yy = x, y
                if src == "noisy":   # depth error grows with range on a flat-ground lift
                    er, el = rng.normal(0, 0.03 * r + 0.1), rng.normal(0, 0.1, len(r))
                    xx, yy = x + er * ux - el * uy, y + er * uy + el * ux
                for f in windows(t, xx, yy):
                    rows.append(dict(scene=scene, track_uuid=tid, group=GROUPS.get(lab[tid], lab[tid]), src=src, **f))
        print(f"  train/{scene[:8]}: {len(lab)} tracks", flush=True)
    F = pd.DataFrame(rows)
    feats = [c for c in F.columns if c not in ("scene", "track_uuid", "group", "src")]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                         class_weight="balanced", early_stopping=False, random_state=seed)
    clf.fit(F[feats], F.group)
    out = dict(model=clf, features=feats)
    os.makedirs(models, exist_ok=True)
    joblib.dump(out, p)
    return out


def track_traj(tr, gap=0.6):
    """Detections of one track -> list of regular 10 Hz (t, x, y) segments, outliers removed."""
    tr = tr.dropna(subset=["wx"]).sort_values("t_img")
    if len(tr) < 5:
        return []
    t = tr.t_img.to_numpy() * 1e-9
    x, y = tr.wx.to_numpy(), tr.wy.to_numpy()
    mx = pd.Series(x).rolling(5, center=True, min_periods=1).median().to_numpy()
    my = pd.Series(y).rolling(5, center=True, min_periods=1).median().to_numpy()
    ok = np.hypot(x - mx, y - my) < 2.0
    t, x, y = t[ok], x[ok], y[ok]
    segs, start = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or t[i] - t[i - 1] > gap:
            if t[i - 1] - t[start] >= (WIN - 1) * 0.1:
                g = np.arange(t[start], t[i - 1] + 1e-6, 0.1)
                segs.append((g, np.interp(g, t[start:i], x[start:i]), np.interp(g, t[start:i], y[start:i])))
            start = i
    return segs


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 5])
    ap.add_argument("--split", choices=["test", "tune"], default="test")
    ap.add_argument("--cams", default="center", help="center | all")
    ap.add_argument("--model", default="yolov8s.pt", help="any ultralytics detector, e.g. yolov8n.pt, yolo11s.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--work-px", type=int, default=1280, help="frames resized to this long side before darkening")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--min-frames", type=int, default=5, help="ignore detected tracks shorter than this")
    ap.add_argument("--redetect", action="store_true")
    ap.add_argument("--enhance", action="store_true",
                    help="digital gain back to daylight brightness before the detector (like a camera ISP)")
    ap.add_argument("--w", type=float, default=None, help="force fusion weight (appearance share)")
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--meta", default="meta")
    ap.add_argument("--models", default="results/models")
    ap.add_argument("--out", default="results/detect")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(f"{a.meta}/detect", exist_ok=True)
    cams = CAMS if a.cams == "all" else ["ring_front_center"]

    T = pd.read_parquet(f"{a.meta}/tracks_merged.parquet")
    twin_of = {}
    for r in T[~T.keep & T.paired_with.notna()].itertuples():   # dropped twin -> the kept partner
        twin_of[r.track_uuid] = r.paired_with
    Cref = pd.read_parquet(f"{a.meta}/crops.parquet")
    Cref = Cref[(Cref.split == a.split)]
    ref = Cref[Cref.camera.isin(cams)].drop_duplicates(KEY)[KEY + ["group"]]   # oracle tracks seen by these cams
    scenes = sorted(Cref.scene.unique())
    if a.max_scenes:
        scenes = scenes[:a.max_scenes]
        ref = ref[ref.scene.isin(scenes)]
    src = "val" if a.split == "test" else "train"
    zg = ground_z(a.meta, a.data)
    print(f"{a.split}: {len(scenes)} scenes, cams {cams}, {len(ref)} labelled tracks to find; ground z = {zg:.2f} m")

    net, meta_app = load_appearance(f"{a.models}/appearance.pt")
    classes = list(meta_app["classes"])
    dyn = train_posonly(a.meta, a.data, a.models)
    w6 = load_fusion(f"{a.models}/fusion.json")

    report = []
    for lv in a.levels:
        t0 = time.time()
        # ---- 1-2 detect + track (cached)
        dpath = f"{a.meta}/detect/det_{a.split}_L{lv}_{a.cams}{'_enh' if a.enhance else ''}.parquet"
        if os.path.exists(dpath) and not a.redetect:
            D = pd.read_parquet(dpath)
            D = D[D.scene.isin(scenes)]
        else:
            parts = []
            for i, scene in enumerate(scenes):
                sc = SceneCams(f"{a.data}/{src}/{scene}")
                Ds = detect_scene(sc, scene, cams, lv, a)
                if len(Ds):
                    Ds = merge_riders(Ds)
                    ann = pd.read_feather(f"{sc.d}/annotations.feather")
                    Ds = match_gt(sc, Ds, ann, twin_of)
                    lifted = [lift(sc, r.cam, r.t_img, (r.x0 + r.x1) / 2, r.y1, zg) if r.y1 < r.H - 2 else None
                              for r in Ds.itertuples()]
                    Ds["wx"] = [p[0] if p else np.nan for p in lifted]
                    Ds["wy"] = [p[1] if p else np.nan for p in lifted]
                    Ds["range_m"] = [p[2] if p else np.nan for p in lifted]
                    parts.append(Ds)
                print(f"  {LEVEL_NAMES[lv]} {i + 1}/{len(scenes)} {scene[:8]}: {len(Ds)} detections "
                      f"({time.time() - t0:.0f} s)", flush=True)
            D = pd.concat(parts, ignore_index=True)
            D["gt_uuid"] = D.gt_uuid.astype(object)
            D.to_parquet(dpath, index=False)
        D["ptrack"] = D.cam.str.replace("ring_front_", "") + ":" + D.trk.astype(str)

        # ---- per detected track: true track (majority of matched frames), YOLO class
        trk = []
        for (scene, pt), g in D.groupby(["scene", "ptrack"]):
            if len(g) < a.min_frames:
                continue
            m = g.gt_uuid.dropna()
            gt = m.mode().iloc[0] if len(m) and (m == m.mode().iloc[0]).sum() >= 0.5 * len(g) else None
            yolo = "two_wheeler" if g.rider.mean() > 0.5 else COCO[int(g.coco.mode().iloc[0])]
            trk.append(dict(scene=scene, track_uuid=pt, gt_uuid=gt, n=len(g), yolo=yolo))
        P = pd.DataFrame(trk).merge(ref.rename(columns={"track_uuid": "gt_uuid"}), on=["scene", "gt_uuid"], how="left")
        P["group"] = P.group.fillna("none")

        # ---- 4 dynamics on lifted world tracks
        drow = []
        Dk = D.set_index(["scene", "ptrack"]).sort_index()
        for r in P.itertuples():
            feats = [f for s in track_traj(Dk.loc[(r.scene, r.track_uuid)].reset_index()) for f in windows(*s)]
            if feats:
                pr = dyn["model"].predict_proba(pd.DataFrame(feats)[dyn["features"]]).mean(0)
                d = dict(zip(dyn["model"].classes_, pr))
                drow.append(dict(scene=r.scene, track_uuid=r.track_uuid, **{c: d.get(c, 0.0) for c in classes}))
        Td = pd.DataFrame(drow, columns=KEY + classes)

        # ---- 5 appearance on crops cut with the detected box (2 Hz, <= 10 per track)
        od = f"data/det_crops/{a.split}/L{lv}{'_enh' if a.enhance else ''}"
        os.makedirs(od, exist_ok=True)
        keep = set(zip(P.scene, P.track_uuid))
        Dc = D[[k in keep for k in zip(D.scene, D.ptrack)]]
        sel = []
        for _, g in Dc.groupby(["scene", "ptrack"]):
            g = g.sort_values("t_img").iloc[::5]
            sel.append(g.iloc[np.linspace(0, len(g) - 1, min(10, len(g))).round().astype(int)])
        S = pd.concat(sel).sort_values(["scene", "cam", "file"])
        crows, cur, img = [], None, None
        for r in S.itertuples():
            fp = f"{a.data}/{src}/{r.scene}/sensors/cameras/{r.cam}/{r.file}"
            if fp != cur:
                cur, img = fp, cv2.imread(fp)
            bw, bh = r.x1 - r.x0, r.y1 - r.y0
            X0, Y0 = int(max(0, r.x0 - 0.15 * bw)), int(max(0, r.y0 - 0.15 * bh))
            X1, Y1 = int(min(r.W, r.x1 + 0.15 * bw)), int(min(r.H, r.y1 + 0.15 * bh))
            crop = img[Y0:Y1, X0:X1]
            if crop.size == 0:
                continue
            s = 224 / max(crop.shape[:2])
            if s < 1:
                crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            name = f"{od}/{r.scene[:8]}_{r.ptrack.replace(':', '-')}_{r.t_img}.jpg"
            cv2.imwrite(name, crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            edge = r.x0 < 2 or r.y0 < 2 or r.x1 > r.W - 2 or r.y1 > r.H - 2
            crows.append(dict(path=name, scene=r.scene, track_uuid=r.ptrack, x0=X0, x1=X1,
                              box_w=max(bw, 1), box_h=max(bh, 1), visible=0.5 if edge else 1.0))
        C = pd.DataFrame(crows).merge(P[KEY + ["group"]], on=KEY)
        feats = extract(C, lv, meta_app["size"], a.workers).astype(np.float32)
        X = appearance_inputs(feats, C, meta_app)
        with torch.no_grad():
            Pa = torch.softmax(net(torch.from_numpy(X)), 1).numpy()
        Ta = track_mean(Pa, C, classes, (np.sqrt(C.box_w * C.box_h) * C.visible).to_numpy())

        # ---- save per-track probabilities (tune files are used to pick w)
        R = P.merge(Ta[KEY + classes], on=KEY, how="left").merge(
            Td.rename(columns={c: c + "_d" for c in classes}), on=KEY, how="left")
        sfx = "_enh" if a.enhance else ""
        R.to_parquet(f"{a.out}/tracks_{a.split}_L{lv}{sfx}.parquet", index=False)
        if a.split == "tune":
            print(f"  saved tune probabilities ({len(R)} tracks)")
            continue

        # ---- 6 fusion
        w, w_src = (a.w, "--w") if a.w is not None else (w6, "step 6")
        tune_p = f"{a.out}/tracks_tune_L{lv}{sfx}.parquet"
        if a.w is None and os.path.exists(tune_p):
            Ru = pd.read_parquet(tune_p)
            Ru = Ru[(Ru.group != "none") & Ru[classes[0] + "_d"].notna() & Ru[classes[0]].notna()]
            if len(Ru) > 20:
                acc = {ww: (fuse_pred(Ru, classes, ww) == Ru.group).mean() for ww in np.round(np.arange(0, 1.01, 0.1), 1)}
                w, w_src = max(acc, key=acc.get), f"tune split ({len(Ru)} tracks)"
        R["pred_app"] = R[classes].idxmax(axis=1)
        has_d = R[classes[0] + "_d"].notna()
        R["pred_dyn"] = None
        R.loc[has_d, "pred_dyn"] = [classes[i] for i in R.loc[has_d, [c + "_d" for c in classes]].to_numpy().argmax(1)]
        R["pred_fusion"] = R.pred_app
        R.loc[has_d, "pred_fusion"] = fuse_pred(R[has_d], classes, w)
        R.to_csv(f"{a.out}/predictions_L{lv}{sfx}.csv", index=False)

        # ---- 7 scoring
        M = R[R.group != "none"]
        best = M.sort_values("n", ascending=False).drop_duplicates(["scene", "gt_uuid"])   # longest track per GT
        n_ref = len(ref)
        lines = [f"\n===== {LEVEL_NAMES[lv]}  (detector {a.model}, cams {a.cams}{', ISP gain' if a.enhance else ''}, fusion w = {w:.1f} from {w_src}) =====",
                 f"labelled moving tracks in view: {n_ref}",
                 f"found by a detected track:      {len(best)}  ({100 * len(best) / max(n_ref, 1):.1f}% recall)",
                 f"  with >= 3 s for dynamics:     {int(best[classes[0] + '_d'].notna().sum())}",
                 f"detected tracks: {len(R)}  matched to a moving labelled track: {len(M)}  "
                 f"(others = parked/static objects or false alarms)",
                 f"\n{'model':22s}{'acc on found':>14s}{'end-to-end':>12s}   (end-to-end = correct / all {n_ref})"]
        for nm, col in (("detector class (YOLO)", "yolo"), ("appearance", "pred_app"),
                        ("dynamics", "pred_dyn"), ("fusion", "pred_fusion")):
            ok = (best[col] == best.group)
            lines.append(f"{nm:22s}{100 * ok.mean():13.1f}%{100 * ok.sum() / max(n_ref, 1):11.1f}%")
        sub = best[best[classes[0] + "_d"].notna()]
        lines.append(f"\nOn the {len(sub)} found tracks that also have dynamics:")
        for nm, col in (("appearance", "pred_app"), ("dynamics", "pred_dyn"), ("fusion", "pred_fusion")):
            lines.append(f"  {nm:20s}{100 * (sub[col] == sub.group).mean():6.1f}%")
        cm = pd.crosstab(pd.Categorical(best.group, classes), pd.Categorical(best.pred_fusion, classes),
                         rownames=["true"], colnames=["fusion predicted"], dropna=False)
        lines += ["\nFusion confusion on found tracks (rows = true class):", cm.to_string(),
                  f"\n({time.time() - t0:.0f} s)"]
        txt = "\n".join(lines)
        print(txt)
        report.append(txt)

    if report:
        open(f"{a.out}/summary{'_enh' if a.enhance else ''}.txt", "w").write("EXPERIMENTAL: detector + tracker on darkened video, no test boxes used\n"
                                                + "\n".join(report))
        print(f"\nPer-track predictions -> {a.out}/predictions_L<k>.csv   summary -> {a.out}/summary.txt")


def fuse_pred(R, classes, w):
    la = np.log(R[classes].to_numpy(dtype=float) + EPS)
    ld = np.log(R[[c + "_d" for c in classes]].to_numpy(dtype=float) + EPS)
    return np.array(classes)[(w * la + (1 - w) * ld).argmax(1)]


if __name__ == "__main__":
    main()
