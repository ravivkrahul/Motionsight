"""Check that an Argoverse 2 Sensor folder has what the pipeline needs, before running anything.

Expected layout (the same as the official AV2 bucket, s3://argoverse/datasets/av2/sensor/):
    <data>/train/<scene_id>/annotations.feather
    <data>/train/<scene_id>/city_SE3_egovehicle.feather
    <data>/train/<scene_id>/calibration/intrinsics.feather
    <data>/train/<scene_id>/calibration/egovehicle_SE3_sensor.feather
    <data>/train/<scene_id>/sensors/cameras/ring_front_{left,center,right}/<timestamp_ns>.jpg
    <data>/val/<scene_id>/...            (same; val scenes become the TEST split)
Lidar, stereo, side and rear cameras may be present; they are ignored.

Run from the project folder:
    python check_data.py                       # checks data/sensor
    python check_data.py --data /path/to/av2/sensor
"""
import argparse
import os

CAMS = ["ring_front_left", "ring_front_center", "ring_front_right"]
NEED = ["annotations.feather", "city_SE3_egovehicle.feather",
        "calibration/intrinsics.feather", "calibration/egovehicle_SE3_sensor.feather"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensor")
    a = ap.parse_args()
    if not os.path.isdir(a.data):
        raise SystemExit(f"Not found: {a.data}\nPoint --data at the folder that contains train/ and val/, "
                         "or link it:  ln -s /path/to/av2/sensor data/sensor")
    ok_all = True
    for split in ("train", "val"):
        d = os.path.join(a.data, split)
        if not os.path.isdir(d):
            print(f"[!] {d} missing")
            ok_all = False
            continue
        scenes = sorted(s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s)))
        labels = [s for s in scenes if all(os.path.exists(os.path.join(d, s, f)) for f in NEED)]
        imgs = [s for s in labels if all(os.path.isdir(os.path.join(d, s, "sensors/cameras", c)) and
                                         os.listdir(os.path.join(d, s, "sensors/cameras", c)) for c in CAMS)]
        partial = [s for s in labels if os.path.isdir(os.path.join(d, s, "sensors/cameras")) and s not in imgs]
        print(f"{split:5s}: {len(scenes)} scene folders | {len(labels)} with labels+pose+calibration | "
              f"{len(imgs)} with all 3 front cameras")
        if partial:
            print(f"   [!] {len(partial)} scenes have a cameras folder but miss a front camera "
                  f"(e.g. {partial[0]}): re-download them or they are skipped")
        if split == "val" and not imgs:
            print("   [!] no val scenes with images -> the test split would be empty")
            ok_all = False
        if split == "train" and len(imgs) < 20:
            print("   [!] very few train scenes with images; results will be noisy")
    print("\nOnly scenes WITH front-camera images are used (train -> train/tune, val -> test).")
    print("OK, run:  bash run_all.sh" if ok_all else "Fix the [!] items above first.")


if __name__ == "__main__":
    main()
