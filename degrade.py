"""Physics-based low-light degradation model (proposal section 4).

    sRGB image -> linear light -> scale scene irradiance (less light)
    -> camera auto-exposure: longer exposure (=> motion blur, capped) then analog gain (capped)
    -> photon shot noise (Poisson) + sensor read noise (Gaussian) -> gain -> gamma back to sRGB, 8-bit

Light levels (L0 = daylight, each step ~4x darker):
    L0  1      ~10,000 lux  daylight
    L1  1/8    ~1,000 lux   overcast / dusk
    L2  1/32   ~300 lux     dusk
    L3  1/128  ~80 lux      well-lit street at night
    L4  1/512  ~20 lux      street lighting
    L5  1/2048 ~5 lux       dim street
Use in code:
    from degrade import degrade, LEVELS
    out = degrade(img_bgr_uint8, level=3, seed=123, px_scale=crop_px / original_px)
Preview (window, writes no files), run from the project folder:
    python degrade.py                 # random crops from each group at all 6 levels
    python degrade.py --full          # whole camera frames instead of crops
Keys: n new sample, f toggle crops/full frame, q quit
"""
import argparse
import zlib

import cv2
import numpy as np

LEVELS = [1.0, 1 / 8, 1 / 32, 1 / 128, 1 / 512, 1 / 2048]
LEVEL_NAMES = ["L0 day", "L1 1/8", "L2 1/32", "L3 1/128", "L4 1/512", "L5 1/2048"]

FULL_WELL_E = 1000.0   # electrons collected for a white pixel in daylight at base exposure
READ_NOISE_E = 3.0     # sensor read noise (electrons, std)
MAX_EXPOSURE = 16.0    # auto-exposure can lengthen exposure up to 16x the daylight value
MAX_GAIN = 16.0        # then raise analog gain up to 16x
BLUR_PX_PER_EXP = 0.6  # motion blur length (original-image px) per unit of exposure multiplier


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


def camera_settings(level):
    """Auto-exposure response to a light level: (exposure multiplier, gain, remaining brightness)."""
    k = LEVELS[level]
    exp_mult = min(1 / k, MAX_EXPOSURE)
    gain = min(1 / (k * exp_mult), MAX_GAIN)
    return exp_mult, gain, k * exp_mult * gain   # last value < 1 => image ends up darker


def motion_blur(img, length_px, angle_deg):
    if length_px < 1.0:
        return img
    L = int(np.ceil(length_px)) | 1
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (L, L))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def degrade(img, level, seed=0, px_scale=1.0, blur_angle=None):
    """img: HxWx3 uint8 (BGR or RGB). level: 0..5. px_scale: crop pixels per original-image pixel.
    Deterministic for a given seed."""
    if level == 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    exp_mult, gain, _ = camera_settings(level)
    lin = srgb_to_linear(img.astype(np.float32) / 255.0)
    # longer exposure -> blur (direction random unless given: object / camera motion is unknown per crop)
    ang = rng.uniform(-30, 30) if blur_angle is None else blur_angle
    lin = motion_blur(lin, BLUR_PX_PER_EXP * (exp_mult - 1) * px_scale, ang)
    # photons -> electrons with shot noise, plus read noise
    mean_e = lin * FULL_WELL_E * LEVELS[level] * exp_mult
    e = rng.poisson(np.maximum(mean_e, 0)).astype(np.float32) + rng.normal(0, READ_NOISE_E, lin.shape)
    # analog gain, normalise back to the daylight scale, clip like a sensor
    out = np.clip(e * gain / FULL_WELL_E, 0, 1)
    return (np.clip(linear_to_srgb(out), 0, 1) * 255 + 0.5).astype(np.uint8)


def crop_seed(path, level):
    return zlib.crc32(f"{path}|{level}".encode())


# ----------------------------------------------------------------------------- preview
def _label(im, txt):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(im, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def preview():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="meta/crops.parquet")
    ap.add_argument("--data", default="data/sensor")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    C = pd.read_parquet(a.meta)
    for i, n in enumerate(LEVEL_NAMES):
        e, g, b = camera_settings(i)
        print(f"{n:10s} exposure x{e:4.0f}  gain x{g:5.1f}  brightness left {b:5.3f}")
    full, it = a.full, 0
    win = "step 5 degradation preview"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        it += 1
        if not full:
            rows = []
            for grp, g in C.groupby("group"):
                r = g.sample(1, random_state=it).iloc[0]
                im = cv2.imread(r.path)
                s = 150 / max(im.shape[:2])
                scale = im.shape[1] / max(r.x1 - r.x0, 1)          # crop px per original px
                tiles = []
                for lv in range(len(LEVELS)):
                    d = degrade(im, lv, crop_seed(r.path, lv), px_scale=scale)
                    d = cv2.resize(d, None, fx=s, fy=s)
                    can = np.full((172, 160, 3), 40, np.uint8)
                    can[22:22 + d.shape[0], :d.shape[1]] = d[:150, :160]
                    tiles.append(_label(can, f"{grp[:10]} {LEVEL_NAMES[lv]}"))
                rows.append(np.hstack(tiles))
            view = np.vstack(rows)
        else:
            r = C.sample(1, random_state=it).iloc[0]
            src = "val" if r.split == "test" else "train"
            im = cv2.imread(f"{a.data}/{src}/{r.scene}/sensors/cameras/{r.camera}/{r.t_img_ns}.jpg")
            s = 420 / im.shape[0]
            small = cv2.resize(im, None, fx=s, fy=s)
            tiles = [_label(cv2.resize(degrade(im, lv, it), (small.shape[1], small.shape[0])), LEVEL_NAMES[lv])
                     for lv in range(len(LEVELS))]
            view = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        cv2.imshow(win, view)
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("f"):
            full = not full
    cv2.destroyAllWindows()


if __name__ == "__main__":
    preview()
