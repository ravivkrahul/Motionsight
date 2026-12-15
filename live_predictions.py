"""Live viewer of step-8 predictions on the test scenes (writes no files).

Plays the 3 front cameras of a test scene, darkened to the chosen light level, with each
scored track's box coloured GREEN (prediction correct) or RED (wrong) for the chosen model,
labelled "prediction (true class) confidence". Tracks that were not scored are thin grey.

Run from the project folder after step6_train.py:
    python live_predictions.py
    python live_predictions.py --scene <scene_id>

Keys:
    0-5    light level L0..L5              m      next model
    space  play / pause                    d / a  next / previous frame
    n / p  next / previous scene           w      show only wrong predictions on/off
    l      labels on/off                   + / -  bigger / smaller
    q / Esc quit
"""
import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd

from degrade import LEVEL_NAMES, degrade
from live_viewer import CAMS, EDGES, Scene

MODELS = [("fusion", "Fusion"),
          ("appearance", "Appearance (trained on all light levels)"),
          ("dynamics", "Dynamics (motion only)")]
GREEN, RED, GREY = (60, 200, 60), (50, 50, 230), (150, 150, 150)
WIN = "test predictions"


def render(sc, i, opt, preds):
    lv, (mkey, mname) = opt["level"], MODELS[opt["model"]]
    ts = int(sc.img_ts[sc.master][i])
    tiles, n_ok, n_all = [], 0, 0
    seen = set()
    for cam in CAMS:
        if not sc.imgs[cam]:
            continue
        j = int(np.abs(sc.img_ts[cam] - ts).argmin())
        img = cv2.imread(sc.imgs[cam][j])
        s = opt["height"] / img.shape[0]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        img = degrade(img, lv, seed=i * 7 + j, px_scale=s)
        a, uv, _ = sc.project(cam, int(sc.img_ts[cam][j]))
        H, W = img.shape[:2]
        for (_, row), pts in zip(a.iterrows(), uv):
            if np.isnan(pts).any():
                continue
            p = (pts * s).astype(int)
            if p[:, 0].max() < 0 or p[:, 0].min() > W or p[:, 1].max() < 0 or p[:, 1].min() > H:
                continue
            pr = preds.get((row.track_uuid, LEVEL_NAMES[lv]))
            if pr is None:
                if not opt["wrong_only"]:
                    for e0, e1 in EDGES:
                        cv2.line(img, tuple(p[e0]), tuple(p[e1]), GREY, 1, cv2.LINE_AA)
                continue
            ok = bool(pr[f"ok_{mkey}"])
            if row.track_uuid not in seen:
                seen.add(row.track_uuid)
                n_all += 1
                n_ok += ok
            if opt["wrong_only"] and ok:
                continue
            col = GREEN if ok else RED
            for e0, e1 in EDGES:
                cv2.line(img, tuple(p[e0]), tuple(p[e1]), col, 2, cv2.LINE_AA)
            if opt["labels"]:
                txt = f"{pr[f'pred_{mkey}']} ({pr['true_group']}) {pr[f'conf_{mkey}']:.2f}" if not ok \
                    else f"{pr[f'pred_{mkey}']} {pr[f'conf_{mkey}']:.2f}"
                x, y = int(np.clip(p[:, 0].min(), 0, W - 10)), int(np.clip(p[:, 1].min() - 5, 18, H))
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(img, (x, y - th - 5), (x + tw + 4, y + 2), col, -1)
                cv2.putText(img, txt, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, cam, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    frame = np.hstack(tiles)
    bar = np.zeros((52, frame.shape[1], 3), np.uint8)
    l1 = (f"{sc.id[:8]}  frame {i + 1}/{len(sc.imgs[sc.master])}   light {LEVEL_NAMES[lv]}   model: {mname}   "
          f"visible scored tracks correct: {n_ok}/{n_all}")
    l2 = ("green = correct, red = wrong: 'prediction (true) confidence', grey = not scored   "
          "0-5 light  m model  w wrong-only  l labels  space a/d n/p +/- q")
    cv2.putText(bar, l1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, l2, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
    return np.vstack([bar, frame])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--pred", default="results/step6_test_predictions.parquet")
    ap.add_argument("--scene")
    ap.add_argument("--height", type=int, default=420)
    a = ap.parse_args()

    P = pd.read_parquet(a.pred)
    scenes = sorted(P.scene.unique())
    if a.scene:
        scenes = [s for s in scenes if s == a.scene] or scenes
    # most interesting first: scenes where fusion fixes the most appearance errors at L5
    l5 = P[P.level == LEVEL_NAMES[5]]
    gain = (l5.ok_fusion & ~l5.ok_appearance).groupby(l5.scene).sum()
    scenes = sorted(scenes, key=lambda s: -gain.get(s, 0))
    print(f"{len(scenes)} test scenes (sorted by how many tracks fusion fixes at L5)")

    opt = dict(level=0, model=0, play=True, labels=True, wrong_only=False, height=a.height)
    si, sc, i = 0, None, 0
    try:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    except cv2.error:
        raise SystemExit("OpenCV has no GUI support: pip uninstall -y opencv-python-headless opencv-python && "
                         "pip install opencv-python")
    while True:
        if sc is None:
            d = f"{a.data}/val/{scenes[si]}"
            print(f"Loading {si + 1}/{len(scenes)}: {scenes[si]}")
            sc, i = Scene(d), 0
            sub = P[P.scene == scenes[si]]
            preds = {(r.track_uuid, r.level): r._asdict() for r in sub.itertuples(index=False)}
        n = len(sc.imgs[sc.master])
        cv2.imshow(WIN, render(sc, i, opt, preds))
        k = cv2.waitKey(30 if opt["play"] else 0) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord(" "):
            opt["play"] = not opt["play"]
        elif ord("0") <= k <= ord("5"):
            opt["level"] = k - ord("0")
        elif k == ord("m"):
            opt["model"] = (opt["model"] + 1) % len(MODELS)
        elif k == ord("w"):
            opt["wrong_only"] = not opt["wrong_only"]
        elif k == ord("l"):
            opt["labels"] = not opt["labels"]
        elif k == ord("d"):
            i = min(i + 1, n - 1)
        elif k == ord("a"):
            i = max(i - 1, 0)
        elif k in (ord("n"), ord("p")):
            si, sc = (si + (1 if k == ord("n") else -1)) % len(scenes), None
            continue
        elif k in (ord("+"), ord("=")):
            opt["height"] = min(opt["height"] + 60, 1200)
        elif k == ord("-"):
            opt["height"] = max(opt["height"] - 60, 240)
        elif opt["play"]:
            i += 1
            if i >= n:
                si, sc = (si + 1) % len(scenes), None
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
