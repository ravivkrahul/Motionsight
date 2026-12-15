# MotionSight: recognising road users by how they move when cameras go dark

**Road User Classification via Dynamics Under Visual Degradation.** CMSC818V final project
(University of Maryland), Rahul Ravi Vk and Raymond Chen.

This repository has the full pipeline **and the exact Argoverse 2 scene lists we used**, so the dataset
and the results can be reproduced.

**Question.** As the light drops, does recognising a road user from how it **moves** degrade more
gracefully than recognising it from how it **looks**, and does fusing the two beat both at every light level?

## The 3 models

```
3D tracks (AV2 labels, 10 Hz) -> world frame -> 3 s windows -> motion features -> [ DYNAMICS ] --+
                                                                                                 +-> [ FUSION ] -> class
front cameras -> object crops -> darken to L0..L5 -> ResNet-18 features -------> [ APPEARANCE ] -+
```

| Model | Input | What is trained | Light levels |
|---|---|---|---|
| **Appearance** | crop of the object from the best front camera, darkened | a small 2-layer MLP on frozen ImageNet ResNet-18 features (+ box aspect ratio) | trained on all 6 levels |
| **Dynamics** | the object's 3D track: speed, acceleration, jerk, turn rate, curvature, heading vs travel direction, speed periodicity (3 s windows) | gradient boosting (decision trees), balanced class weights | does not use images, so it is the same at every level |
| **Fusion** | the two models' class probabilities for the track | nothing; one weight `w` picked on the tune split | `score = w * log p_appearance + (1 - w) * log p_dynamics` |

- **Classes:** car, pedestrian, large_vehicle, two_wheeler, animal, ped_with_device (21 AV2 labels
  mapped to 6 groups by `GROUPS` in `step3_motion_features.py`).
- **Per track:** appearance averages its crops (larger, more visible crops count more); dynamics averages its windows.
- **Darkening (`degrade.py`)** is a physical camera model. Less light -> longer exposure (motion blur) ->
  higher gain -> photon shot noise + read noise -> gamma. L0 is daylight; L5 is 1/2048 of the light.
- **Tracks at test time are the labelled AV2 3D tracks.** This measures recognition, not detection.

## Our results (362 scenes; 897 test tracks in 50 val scenes)

Test-track accuracy (%):

| Model | L0 day | L1 1/8 | L2 1/32 | L3 1/128 | L4 1/512 | L5 1/2048 |
|---|---|---|---|---|---|---|
| Appearance | 93.1 | 92.8 | 91.8 | 90.7 | 88.9 | 80.9 |
| Dynamics | 80.6 | 80.6 | 80.6 | 80.6 | 80.6 | 80.6 |
| **Fusion** | **94.0** | **93.9** | **93.0** | **92.9** | **91.6** | **87.4** |

Macro-F1 at L5: fusion 0.62, appearance 0.46. The rare classes (6 animal, 3 ped_with_device test tracks)
are still mostly wrong.

---

## 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CPU is enough. On a laptop, our 362 scenes take about 1 hour, mostly in step 5.

## 2. Data

### Our dataset: 362 Argoverse 2 Sensor scenes

| List | Scenes | Becomes | How they were picked |
|---|---|---|---|
| `scenes/train_first200.txt` | 200 AV2 train | train / tune | most moving road users in front of the car, rare classes first (`select_scenes.py`) |
| `scenes/train_extra112.txt` | 112 AV2 train | train / tune | added to collect every animal and pedestrian-with-device track (`select_more.py`) |
| `scenes/val.txt` | 50 AV2 val | **test** | same rule as the first 200 |

`scenes/train.txt` is the first two lists together (312 scenes). `scenes/scene_stats.csv` counts the
moving, in-front road users of every class in all 850 labelled train/val scenes; the selection scripts read it.

Download it (about 120 GB: labels, poses, calibration and the 3 front cameras; no lidar):

```bash
# needs s5cmd: https://github.com/peak/s5cmd/releases  (no AWS account)
bash get_data.sh                    # into ./data/sensor, then runs check_data.py
BUDGET_GB=200 bash get_data.sh      # the download stops when ./data reaches BUDGET_GB (default 160)
```

Scenes already on disk are skipped, so an interrupted download can simply be rerun.
`bash download_av2.sh size` shows the disk use.

### Layout the code expects

```
data/sensor/
  train/<scene_id>/annotations.feather
                   city_SE3_egovehicle.feather
                   calibration/intrinsics.feather
                   calibration/egovehicle_SE3_sensor.feather
                   sensors/cameras/ring_front_left|ring_front_center|ring_front_right/<timestamp_ns>.jpg
  val/<scene_id>/...
```

- Only scenes with front-camera images are used.
- AV2 `train` scenes are split 85/15 into **train** and **tune** (seed 0).
- AV2 `val` scenes are the **test** set.
- With our 362 scenes this gives 312 train/tune and 50 test scenes, and 897 test tracks.

**Already have AV2 elsewhere?** Link it instead of downloading:
`mkdir -p data && ln -s /path/to/av2/sensor data/sensor`. The code then uses every scene there that has
front-camera images, so the results will differ from ours unless it holds the same 362 scenes.

### Choosing a different set of scenes

```bash
bash download_av2.sh labels                                    # labels + poses of all 850 scenes (small)
python select_scenes.py --n-train 200 --n-val 50               # writes selection/selected_*.txt + scene_stats.csv
bash download_av2.sh list selection/selected_train.txt train
bash download_av2.sh list selection/selected_val.txt val
python select_more.py --n-train 112 --n-val 0 --stats selection/scene_stats.csv   # optional: more rare classes
bash download_av2.sh list selection/extra_train.txt train
```

## 3. Run

```bash
bash run_all.sh                                   # uses ./data/sensor
AV2_SENSOR=/path/to/av2/sensor bash run_all.sh    # makes the data/sensor link first
REBUILD=1 bash run_all.sh                         # after changing the set of scenes
```

Or step by step, from this folder:

| Step | Script | Does | Writes |
|---|---|---|---|
| 1 | `step1_prepare.py` | keeps 21 road-user labels, makes the train/tune/test split, one row per track | `meta/tracks.parquet`, `meta/split_*.txt` |
| 2 | `step2_pair.py` | merges rider + bike and cab + trailer boxes into one object | `meta/tracks_merged.parquet` |
| 3 | `step3_motion_features.py` | motion features of every 3 s window (for dynamics) | `meta/features.parquet` |
| 4 | `step4_crops.py` | crops each object from the best front camera (occluded crops dropped) | `data/crops/`, `meta/crops.parquet` |
| 5 | `step5_image_features.py` | darkens every crop to L0..L5, ResNet-18 features (slowest step, cached) | `meta/app_feats_s128_L*.npy` |
| 6 | `step6_train.py` | **trains appearance, dynamics and the fusion weight**, scores the test set | `results/models/`, `results/step6_results.txt`, `results/step6_accuracy.png` |
| 7 | `step7_predict_dark.py` | reloads the 3 saved models, darkens the test crops, predicts; optional `--save-crops` | `results/step7/` |

**Outputs to read**
- `results/step6_results.txt`: accuracy and macro-F1 per light level, F1 per class, confusion matrices.
- `results/step6_accuracy.png`: 3 lines, accuracy vs light level.
- `results/step6_test_predictions.csv`: every test track at every level, with the true class and each model's prediction.
- `results/models/`: `appearance.pt`, `dynamics.joblib`, and `fusion.json` (the weight `w`).

**Caching.** Step 3 reuses `meta/features.parquet` unless you pass `--rebuild` (or use `REBUILD=1`).
Step 5 recomputes a light level when its cached features do not match `meta/crops.parquet`.
Every step overwrites its outputs, so copy `meta/` and `results/` first if you want to keep a run.

## 4. Viewers (open windows, write no files)

```bash
python live_viewer.py --split val        # 3 front cameras with the labelled 3D boxes
python degrade.py                        # the 6 light levels on random crops (f: full frames)
python view_crops.py --split test --group animal
python live_predictions.py               # test scenes darkened; boxes green = correct, red = wrong
```

`live_predictions.py` keys: `0`-`5` light level, `m` switch model (fusion / appearance / dynamics),
`w` wrong predictions only, `space` play/pause, `n`/`p` next/previous scene, `q` quit.

## 5. Experimental: a detector instead of labelled tracks

`experimental_detect_track.py` replaces the labelled test boxes with YOLOv8 + ByteTrack on the darkened
centre camera, and lifts the boxes to 3D on a flat ground plane. It needs `pip install ultralytics` and
step 6 first. It is a starting point only. On 3 test scenes the detector found every moving object in
daylight but about 3% at L5.

```bash
python experimental_detect_track.py --levels 0 5 --max-scenes 3
```

## 6. Files

| File | Role |
|---|---|
| `models.py` | the 3 models: appearance MLP, dynamics gradient boosting, fusion rule; save and load |
| `degrade.py` | low-light camera model, `degrade(img, level, seed, px_scale)` |
| `step1_prepare.py` … `step7_predict_dark.py` | the pipeline, in order |
| `run_all.sh`, `check_data.py` | run everything; check the data layout |
| `get_data.sh`, `download_av2.sh` | download our 362 scenes (or any scene list) from the public AV2 bucket |
| `scenes/` | our scene lists and per-scene class counts |
| `select_scenes.py`, `select_more.py` | pick scenes by their label content (no images needed) |
| `live_viewer.py`, `view_crops.py`, `live_predictions.py` | viewers |
| `experimental_detect_track.py` | detector + tracker test (section 5) |

## 7. Troubleshooting

- **`check_data.py` reports scenes without front cameras:** those scenes are skipped. Add the images or ignore them.
- **Step 5 is slow or uses every core:** set `--workers` (or `WORKERS=2 bash run_all.sh`).
- **`Image features do not match meta/crops.parquet`:** rerun step 5. It happens when step 4 was rerun after step 5.
- **`OpenCV has no GUI support` in the viewers:** `pip uninstall -y opencv-python-headless && pip install opencv-python`.
- **`ValueError: buffer source array is read-only` in new code:** copy pyarrow arrays with `np.array(..., dtype=float)`.
