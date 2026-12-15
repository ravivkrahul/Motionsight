"""Browse the step-4 crops in a window (writes no files).

Run from the project folder:
    python view_crops.py
    python view_crops.py --split test --group animal

Keys:
    n / p      next / previous page
    g          next group (all -> animal -> car -> ...)
    s          next split (all -> train -> tune -> test)
    r          shuffle order
    click      show that crop inside its full camera image (any key to go back)
    q / Esc    quit
"""
import argparse

import cv2
import numpy as np
import pandas as pd

WIN = "step 4 crops"
TILE, COLS, ROWS = 170, 8, 4
COLORS = {"pedestrian": (79, 56, 232), "ped_with_device": (140, 80, 255), "car": (244, 157, 42),
          "large_vehicle": (180, 100, 20), "two_wheeler": (28, 159, 255), "animal": (229, 93, 155)}


def tile(r):
    im = cv2.imread(r.path)
    can = np.full((TILE + 34, TILE, 3), 30, np.uint8)
    if im is not None:
        h, w = im.shape[:2]
        s = (TILE - 4) / max(h, w)
        im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))))
        y, x = (TILE - im.shape[0]) // 2, (TILE - im.shape[1]) // 2
        can[y:y + im.shape[0], x:x + im.shape[1]] = im
    col = COLORS.get(r.group, (200, 200, 200))
    cv2.rectangle(can, (0, TILE), (TILE, TILE + 34), col, -1)
    cv2.putText(can, r.label.lower()[:18], (3, TILE + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(can, f"{r.split} {r.distance_m:.0f}m {r.camera.replace('ring_front_', '')}", (3, TILE + 29),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return can


def context(r, data):
    src = "val" if r.split == "test" else "train"
    img = cv2.imread(f"{data}/{src}/{r.scene}/sensors/cameras/{r.camera}/{r.t_img_ns}.jpg")
    if img is None:
        return None
    col = COLORS.get(r.group, (0, 255, 0))
    cv2.rectangle(img, (int(r.x0), int(r.y0)), (int(r.x1), int(r.y1)), col, 4)
    cv2.putText(img, f"{r.label}  track {r.track_uuid[:8]}  scene {r.scene[:8]}  {r.distance_m:.1f} m",
                (int(r.x0), max(30, int(r.y0) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)
    s = 900 / img.shape[0]
    return cv2.resize(img, None, fx=s, fy=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="meta/crops.parquet")
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--split", default="all")
    ap.add_argument("--group", default="all")
    a = ap.parse_args()

    C = pd.read_parquet(a.meta)
    groups = ["all"] + sorted(C.group.unique())
    splits = ["all", "train", "tune", "test"]
    gi, si = groups.index(a.group), splits.index(a.split)
    page, seed, shown = 0, 0, []

    def subset():
        d = C
        if groups[gi] != "all":
            d = d[d.group == groups[gi]]
        if splits[si] != "all":
            d = d[d.split == splits[si]]
        return d.sample(frac=1, random_state=seed) if seed else d

    def on_click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            i = (y - 34) // (TILE + 34) * COLS + x // TILE
            if 0 <= y - 34 and 0 <= i < len(shown):
                v = context(shown[i], a.data)
                if v is not None:
                    cv2.imshow(WIN, v)
                    cv2.waitKey(0)
                    draw()

    def draw():
        nonlocal shown
        d = subset()
        per = COLS * ROWS
        n_pages = max(1, -(-len(d) // per))
        p = page % n_pages
        shown = list(d.iloc[p * per:(p + 1) * per].itertuples())
        tiles = [tile(r) for r in shown] + [np.full((TILE + 34, TILE, 3), 30, np.uint8)] * (per - len(shown))
        grid = np.vstack([np.hstack(tiles[i * COLS:(i + 1) * COLS]) for i in range(ROWS)])
        bar = np.zeros((34, grid.shape[1], 3), np.uint8)
        txt = (f"group={groups[gi]}  split={splits[si]}  crops={len(d)}  tracks={d.track_uuid.nunique()}  "
               f"page {p + 1}/{n_pages}   n/p page  g group  s split  r shuffle  click=context  q quit")
        cv2.putText(bar, txt, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WIN, np.vstack([bar, grid]))

    try:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    except cv2.error:
        raise SystemExit("OpenCV has no GUI support: pip uninstall -y opencv-python-headless opencv-python && "
                         "pip install opencv-python")
    cv2.setMouseCallback(WIN, on_click)
    print(C.pivot_table(index="group", columns="split", values="path", aggfunc="count", fill_value=0).to_string())
    draw()
    while True:
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("n"):
            page += 1
        elif k == ord("p"):
            page -= 1
        elif k == ord("g"):
            gi, page = (gi + 1) % len(groups), 0
        elif k == ord("s"):
            si, page = (si + 1) % len(splits), 0
        elif k == ord("r"):
            seed, page = seed + 1, 0
        else:
            continue
        draw()
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
