"""Pick EXTRA scenes to download, to add tracks of the rare groups (uses labels only, no images needed).

Reads scenes/scene_stats.csv (from select_scenes.py: moving, in-front road users per scene, all 850
labelled train + val scenes), skips scenes whose images are already on disk, and greedily picks scenes
with the most tracks of the groups we have least of (animal, pedestrian with device, two-wheeler, ...).

Run from the project folder:
    python select_more.py --gb 60                 # ~60 GB of front-camera images (~0.4 GB per scene)
    python select_more.py --n-train 100 --n-val 30
Then download:
    bash download_av2.sh list selection/extra_train.txt train
    bash download_av2.sh list selection/extra_val.txt val
Writes:
    selection/extra_train.txt, selection/extra_val.txt, selection/extra_summary.txt
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from step3_motion_features import GROUPS

GB_PER_SCENE = 0.4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="scenes/scene_stats.csv")
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--gb", type=float, default=None, help="disk budget for the new images")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--val-share", type=float, default=0.25, help="share of a --gb budget given to val (test) scenes")
    ap.add_argument("--out", default="selection")
    a = ap.parse_args()

    S = pd.read_csv(a.stats).set_index(["split", "scene"]).drop(columns="TOTAL", errors="ignore")
    G = S.T.groupby(lambda c: GROUPS.get(c, "other")).sum().T.drop(columns="other", errors="ignore")
    have = {(p.split("/")[-4], p.split("/")[-3]) for p in glob.glob(f"{a.data}/*/*/sensors/cameras")}
    on_disk = G.index.isin(list(have))
    n_tot = int(a.gb / GB_PER_SCENE) if a.gb else None
    n_split = {"train": a.n_train if a.n_train is not None else (round(n_tot * (1 - a.val_share)) if n_tot else 100),
               "val": a.n_val if a.n_val is not None else (round(n_tot * a.val_share) if n_tot else 30)}

    lines = [f"Scenes with images already on disk: {on_disk.sum()}"]
    for split in ("train", "val"):
        cur = G[on_disk & (G.index.get_level_values(0) == split)].sum()
        pool = G[~on_disk & (G.index.get_level_values(0) == split)].droplevel(0)
        chosen, gain = [], pd.Series(0, index=G.columns)
        while len(chosen) < n_split[split] and len(pool):
            w = 1.0 / (cur + gain + 1.0)                     # fewer tracks so far -> higher weight
            score = (pool * w).sum(axis=1) + 1e-4 * pool.sum(axis=1)
            best = score.idxmax()
            if score[best] <= 1e-3:
                break
            chosen.append(best)
            gain += pool.loc[best]
            pool = pool.drop(best)
        open(f"{a.out}/extra_{split}.txt", "w").write("\n".join(chosen) + "\n")
        lines += [f"\n=== {split}: {len(chosen)} extra scenes (~{len(chosen) * GB_PER_SCENE:.0f} GB) ===",
                  f"{'group (moving, in front)':26s}{'now':>8s}{'+extra':>8s}{'total':>8s}{'avail':>8s}"]
        avail = G[G.index.get_level_values(0) == split].sum()
        for g in cur.sort_values().index:
            lines.append(f"{g:26s}{int(cur[g]):8d}{int(gain[g]):8d}{int(cur[g] + gain[g]):8d}{int(avail[g]):8d}")
    txt = "\n".join(lines)
    print(txt)
    open(f"{a.out}/extra_summary.txt", "w").write(txt)
    print(f"\nLists -> {a.out}/extra_train.txt, {a.out}/extra_val.txt")


if __name__ == "__main__":
    main()
