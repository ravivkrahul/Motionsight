"""Step 6: train the 3 models and evaluate them on the test tracks at every light level.

    1. appearance  MLP on ResNet-18 features of crops darkened to ALL 6 light levels (step 5), + box aspect ratio
    2. dynamics    gradient boosting on the motion features of 3 s windows (step 3)
    3. fusion      score = w * log p_appearance + (1 - w) * log p_dynamics,
                   one weight w for all light levels, picked on the TUNE split (mean macro-F1 over levels)

Only tracks that have both crops and motion windows are scored, so all 3 models see the same tracks.
Nothing is tuned on the test split.

Run from the project folder after steps 3 and 5:
    python step6_train.py
Writes:
    results/models/appearance.pt, results/models/dynamics.joblib, results/models/fusion.json
    results/step6_results.txt          accuracy + macro-F1 per light level, per-class F1, confusion matrices
    results/step6_levels.csv           the same numbers as a table
    results/step6_accuracy.png         accuracy vs light level, 3 lines
    results/step6_test_predictions.parquet / .csv   every test track x light level: true class + 3 predictions
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from degrade import LEVEL_NAMES
from models import (KEY, MLP, SHAPE_SCALE, W_GRID, accuracy, confusion, crop_weights, dynamics_tracks, fuse,
                    group_f1, macro_f1, new_dynamics, predictions, probabilities, save_appearance, save_fusion,
                    track_mean)
from step3_motion_features import GROUPS, motion_features

MODELS = ["appearance", "dynamics", "fusion"]


def train_appearance(meta, size, models_dir, seed):
    C = pd.read_parquet(f"{meta}/crops.parquet").reset_index(drop=True)
    F = {lv: np.load(f"{meta}/app_feats_s{size}_L{lv}.npy").astype(np.float32) for lv in range(6)}
    if any(len(f) != len(C) for f in F.values()):
        raise SystemExit("Image features do not match meta/crops.parquet: rerun step5_image_features.py")
    sp = {s: (C.split == s).to_numpy() for s in ("train", "tune", "test")}
    y = C.group.to_numpy()
    scaler = StandardScaler().fit(np.vstack([F[lv][sp["train"]] for lv in F]))
    shape = np.log(C.box_w / C.box_h).to_numpy()
    mu, sd = shape[sp["train"]].mean(), shape[sp["train"]].std()
    Z = {lv: np.hstack([scaler.transform(F[lv]), ((shape - mu) / sd)[:, None] * SHAPE_SCALE]) for lv in F}
    Xtr = np.vstack([Z[lv][sp["train"]] for lv in range(6)])          # all 6 light levels
    ytr = np.concatenate([y[sp["train"]]] * 6)
    clf = MLP(seed=seed).fit(Xtr, ytr, [Z[lv][sp["tune"]] for lv in range(6)], y[sp["tune"]])
    save_appearance(f"{models_dir}/appearance.pt", clf, scaler, mu, sd, size)
    classes = list(clf.classes_)
    out = {}
    for split in ("tune", "test"):
        Cs = C[sp[split]].reset_index(drop=True)
        for lv in range(6):
            out[(split, lv)] = track_mean(clf.predict_proba(Z[lv][sp[split]]), Cs, classes, crop_weights(Cs))
    print(f"  appearance: trained on {sp['train'].sum()} crops x 6 levels (tune macro-F1 {clf.tune_f1:.3f})")
    return out, classes


def train_dynamics(meta, models_dir, classes, seed):
    F = pd.read_parquet(f"{meta}/features.parquet")
    if "source" in F:                                   # features from an older version of step 3
        F = F[F.source == "clean"]
    F = F.assign(group=F.label.map(GROUPS).fillna(F.label))
    feats = motion_features(F)
    tr = F[F.split == "train"]
    clf = new_dynamics(seed).fit(tr[feats], tr.group)
    joblib.dump(dict(model=clf, features=feats), f"{models_dir}/dynamics.joblib")
    out = {split: dynamics_tracks(clf, feats, F[F.split == split], classes) for split in ("tune", "test")}
    print(f"  dynamics: trained on {len(tr)} windows, {len(feats)} motion features")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="meta")
    ap.add_argument("--out", default="results")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    models_dir = f"{a.out}/models"
    os.makedirs(models_dir, exist_ok=True)

    print("Training the 3 models ...")
    APP, classes = train_appearance(a.meta, a.size, models_dir, a.seed)
    DYN = train_dynamics(a.meta, models_dir, classes, a.seed)

    # same tracks for all 3 models: the ones with crops AND motion windows
    common = {s: set(map(tuple, APP[(s, 0)][KEY].to_numpy())) & set(map(tuple, DYN[s][KEY].to_numpy()))
              for s in ("tune", "test")}
    keep = lambda T, s: T[[tuple(x) in common[s] for x in T[KEY].to_numpy()]].reset_index(drop=True)
    APP = {k: keep(v, k[0]) for k, v in APP.items()}
    DYN = {k: keep(v, k) for k, v in DYN.items()}

    # fusion weight on tune
    tune = {w: np.mean([macro_f1(fuse(APP[("tune", lv)], DYN["tune"], classes, w), classes) for lv in range(6)])
            for w in W_GRID}
    w = max(tune, key=tune.get)
    save_fusion(f"{models_dir}/fusion.json", w, tune[w])
    print(f"  fusion: w = {w:.1f} (appearance share), picked on {len(common['tune'])} tune tracks")

    # evaluate on test
    T = {}
    for lv in range(6):
        T[("appearance", lv)] = APP[("test", lv)]
        T[("dynamics", lv)] = DYN["test"]
        T[("fusion", lv)] = fuse(APP[("test", lv)], DYN["test"], classes, w)
    rows, grows = [], []
    for (m, lv), t in T.items():
        rows.append(dict(model=m, level=lv, level_name=LEVEL_NAMES[lv], accuracy=100 * accuracy(t, classes),
                         macro_f1=macro_f1(t, classes)))
        for g, f in group_f1(t, classes).items():
            grows.append(dict(model=m, level_name=LEVEL_NAMES[lv], group=g, f1=f))
    R = pd.DataFrame(rows)
    R.to_csv(f"{a.out}/step6_levels.csv", index=False)
    piv = lambda col: R.pivot(index="model", columns="level_name", values=col).loc[MODELS, LEVEL_NAMES]
    G = pd.DataFrame(grows).pivot_table(index=["group", "model"], columns="level_name", values="f1")[LEVEL_NAMES]
    n_test = len(common["test"])
    counts = APP[("test", 0)].group.value_counts()
    lines = [f"STEP 6 RESULTS: {n_test} test tracks ({', '.join(f'{g} {n}' for g, n in counts.items())})",
             f"Models: appearance (trained on all light levels), dynamics (motion only), fusion (w = {w:.1f})",
             "\nTRACK ACCURACY (%)", piv("accuracy").round(1).to_string(),
             "\nMACRO-F1 (every class counts equally; the rare classes have very few test tracks)",
             piv("macro_f1").round(3).to_string(),
             "\nPER-CLASS F1", G.round(2).to_string(),
             "\nCONFUSION MATRICES (rows = true class, columns = predicted)"]
    for m, lv in (("appearance", 0), ("appearance", 5), ("dynamics", 0), ("fusion", 0), ("fusion", 5)):
        tag = "any light level" if m == "dynamics" else LEVEL_NAMES[lv]
        lines += [f"\n{m}, {tag}:", confusion(T[(m, lv)], classes).to_string()]
    a5, f5 = T[("appearance", 5)], T[("fusion", 5)].merge(T[("appearance", 5)][KEY], on=KEY)
    ok_a = (predictions(a5, classes) == a5.group).to_numpy()
    ok_f = (predictions(f5, classes) == f5.group).to_numpy()
    lines.append(f"\nAt {LEVEL_NAMES[5]}: fusion fixed {int((ok_f & ~ok_a).sum())} appearance mistakes and "
                 f"broke {int((~ok_f & ok_a).sum())} correct appearance predictions.")
    txt = "\n".join(lines)
    open(f"{a.out}/step6_results.txt", "w").write(txt)
    print("\n" + txt)

    # per-track predictions
    lab = pd.read_parquet(f"{a.meta}/tracks_merged.parquet")[KEY + ["label"]].drop_duplicates(KEY)
    parts = []
    for lv in range(6):
        base = None
        for m in MODELS:
            t = T[(m, lv)]
            p = probabilities(t, classes, log_scores=(m == "fusion"))
            d = t[KEY + ["group"]].copy()
            d[f"pred_{m}"] = np.array(classes)[p.argmax(1)]
            d[f"conf_{m}"] = p.max(1).round(3)
            base = d if base is None else base.merge(d.drop(columns="group"), on=KEY)
        base.insert(2, "level", LEVEL_NAMES[lv])
        parts.append(base)
    PR = pd.concat(parts).merge(lab, on=KEY, how="left").rename(columns={"group": "true_group", "label": "true_label"})
    for m in MODELS:
        PR[f"ok_{m}"] = PR[f"pred_{m}"] == PR.true_group
    PR.to_parquet(f"{a.out}/step6_test_predictions.parquet", index=False)
    PR.to_csv(f"{a.out}/step6_test_predictions.csv", index=False)

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    acc = piv("accuracy")
    style = {"appearance": ("#257DE0", "-", "o", "Appearance (trained on all light levels)"),
             "dynamics": ("#00A383", "--", None, "Dynamics (motion only)"),
             "fusion": ("#F47230", "-", "s", f"Fusion (w = {w:.1f})")}
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for m in MODELS:
        col, ls, mk, label = style[m]
        ax.plot(range(6), acc.loc[m].to_numpy(), color=col, ls=ls, marker=mk, lw=2.5, ms=6, mec="white",
                mew=1.5, label=label)
    ax.set_xticks(range(6))
    ax.set_xticklabels([n.replace(" ", "\n") for n in LEVEL_NAMES], fontsize=8.5, color="#555555")
    ax.tick_params(length=0, colors="#555555")
    ax.set_ylabel("Test-track accuracy (%)", fontsize=9, color="#555555")
    ax.set_xlabel("Light level (fraction of daylight)", fontsize=9, color="#555555")
    ax.set_title(f"Accuracy on the same {n_test} test tracks", fontsize=10, color="#333333")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    plt.tight_layout()
    plt.savefig(f"{a.out}/step6_accuracy.png")
    print(f"\nModels -> {models_dir}/   report -> {a.out}/step6_results.txt   plot -> {a.out}/step6_accuracy.png")
    print(f"Per-track test predictions -> {a.out}/step6_test_predictions.csv ({len(PR)} rows = tracks x 6 levels)")


if __name__ == "__main__":
    main()
