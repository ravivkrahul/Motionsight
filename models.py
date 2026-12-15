"""The three models and the helpers shared by step 6 (train) and step 7 (predict).

    appearance  ResNet-18 features (+ box aspect ratio) -> 2-layer MLP, trained on all 6 light levels
    dynamics    motion features of 3 s windows -> gradient boosting (decision trees)
    fusion      score = w * log p_appearance + (1 - w) * log p_dynamics, w picked on the tune split

Every model outputs one probability per class for a whole TRACK:
    appearance  weighted mean over the track's crops (bigger, more visible crops count more)
    dynamics    mean over the track's 3 s windows
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

KEY = ["scene", "track_uuid"]
EPS = 1e-6
SHAPE_SCALE = 3.0          # box aspect ratio is one feature next to 512; scaled so it is not drowned out
W_GRID = np.round(np.arange(0, 1.01, 0.1), 2)


# ------------------------------------------------------------------ appearance
class MLP:
    """d_in -> 256 -> n_classes with dropout and class-weighted loss; the epoch is picked on the tune split."""

    def __init__(self, epochs=40, hidden=256, lr=1e-3, wd=1e-3, seed=0):
        self.epochs, self.hidden, self.lr, self.wd, self.seed = epochs, hidden, lr, wd, seed

    def fit(self, X, y, Xtu_list, ytu):
        torch.manual_seed(self.seed)
        self.classes_ = np.array(sorted(set(y)))
        idx = {c: i for i, c in enumerate(self.classes_)}
        yi = torch.tensor([idx[c] for c in y])
        cnt = torch.bincount(yi, minlength=len(self.classes_)).float()
        w = cnt.sum() / (len(cnt) * cnt.clamp(min=1))
        X = torch.tensor(X, dtype=torch.float32)
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.hidden), torch.nn.ReLU(),
                                       torch.nn.Dropout(0.3), torch.nn.Linear(self.hidden, len(self.classes_)))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)
        best = (-1, None)
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(X))
            for b in range(0, len(X), 512):
                j = perm[b:b + 512]
                opt.zero_grad()
                loss_fn(self.net(X[j]), yi[j]).backward()
                opt.step()
            f = np.mean([f1_score(ytu, self.predict(Xt), average="macro", labels=self.classes_, zero_division=0)
                         for Xt in Xtu_list])
            if f > best[0]:
                best = (f, {k: v.clone() for k, v in self.net.state_dict().items()})
        self.net.load_state_dict(best[1])
        self.tune_f1 = best[0]
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.net(torch.tensor(X, dtype=torch.float32)), 1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def save_appearance(path, clf, scaler, shape_mu, shape_sd, size):
    torch.save(dict(state=clf.net.state_dict(), classes=list(clf.classes_), scaler_mean=scaler.mean_,
                    scaler_scale=scaler.scale_, shape_mu=float(shape_mu), shape_sd=float(shape_sd), size=size), path)


def load_appearance(path):
    m = torch.load(path, weights_only=False)
    st = m["state"]
    d_in, hid, n_cls = st["0.weight"].shape[1], st["0.weight"].shape[0], st["3.weight"].shape[0]
    net = torch.nn.Sequential(torch.nn.Linear(d_in, hid), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                              torch.nn.Linear(hid, n_cls))
    net.load_state_dict(st)
    net.eval()
    return net, m


def appearance_inputs(feats, C, m):
    """ResNet features (n, 512) + crop boxes -> standardised model input (n, 513)."""
    shape = ((np.log(C.box_w / C.box_h).to_numpy() - m["shape_mu"]) / m["shape_sd"])[:, None] * SHAPE_SCALE
    return np.hstack([(feats - m["scaler_mean"]) / m["scaler_scale"], shape]).astype(np.float32)


def crop_weights(C):
    return (np.sqrt(C.box_w * C.box_h) * C.visible).to_numpy()


def track_mean(P, C, classes, weights):
    """Crop probabilities (n, k) -> one weighted-mean row per track (columns: scene, track_uuid, group, classes)."""
    P = pd.DataFrame(P * weights[:, None], columns=classes)
    P[KEY + ["group"]] = C[KEY + ["group"]].to_numpy()
    P["_w"] = weights
    g = P.groupby(KEY + ["group"])
    return g[classes].sum().div(g["_w"].sum(), axis=0).reset_index()


# ------------------------------------------------------------------ dynamics
def new_dynamics(seed=0):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                          class_weight="balanced", early_stopping=False, random_state=seed)


def dynamics_tracks(clf, feats, F, classes):
    """Window probabilities -> mean per track."""
    P = pd.DataFrame(clf.predict_proba(F[feats]), columns=clf.classes_, index=F.index)
    for c in classes:
        if c not in P:
            P[c] = 0.0
    P[KEY + ["group"]] = F[KEY + ["group"]]
    return P.groupby(KEY + ["group"])[classes].mean().reset_index()


# ------------------------------------------------------------------ fusion
def fuse(Ta, Td, classes, w):
    """Late fusion on the tracks both experts scored. Returns log-scores (argmax = prediction)."""
    m = Ta[KEY + ["group"] + classes].merge(Td[KEY + classes], on=KEY, suffixes=("_a", "_d"))
    la = np.log(m[[c + "_a" for c in classes]].to_numpy(dtype=float) + EPS)
    ld = np.log(m[[c + "_d" for c in classes]].to_numpy(dtype=float) + EPS)
    out = m[KEY + ["group"]].copy()
    out[classes] = w * la + (1 - w) * ld
    return out


def save_fusion(path, w, tune_score):
    json.dump(dict(w_appearance=float(w), w_dynamics=float(1 - w), tune_macro_f1=float(tune_score),
                   rule="score = w * log p_appearance + (1 - w) * log p_dynamics"), open(path, "w"), indent=2)


def load_fusion(path):
    return json.load(open(path))["w_appearance"]


# ------------------------------------------------------------------ scoring
def predictions(T, classes):
    return T[classes].idxmax(axis=1)


def probabilities(T, classes, log_scores=False):
    s = T[classes].to_numpy(dtype=float)
    if log_scores:
        s = np.exp(s - s.max(1, keepdims=True))
    return s / s.sum(1, keepdims=True)


def accuracy(T, classes):
    return float((predictions(T, classes) == T.group).mean())


def macro_f1(T, classes):
    present = [c for c in classes if c in set(T.group)]
    return f1_score(T.group, predictions(T, classes), average="macro", labels=present, zero_division=0)


def group_f1(T, classes):
    pred = predictions(T, classes)
    return {c: f1_score(T.group == c, pred == c, zero_division=0) for c in classes if c in set(T.group)}


def confusion(T, classes):
    return pd.crosstab(pd.Categorical(T.group, classes), pd.Categorical(predictions(T, classes), classes),
                       rownames=["true"], colnames=["predicted"], dropna=False)
