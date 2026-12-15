#!/usr/bin/env bash
# Argoverse 2 Sensor downloader (labels + poses + calibration + 3 front cameras; no lidar, stereo, side or rear cameras).
# Usage:
#   bash download_av2.sh labels            # step 1: labels + poses for all train/val scenes
#   bash download_av2.sh images 5          # step 2: images for first N val scenes (test)
#   bash download_av2.sh images 100 train  # step 3: scale up (stops at BUDGET_GB)
#   bash download_av2.sh list selection/selected_train.txt train   # images for chosen scenes
#   bash download_av2.sh size              # show disk used so far
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)/data"   # data/ next to this script
BUDGET_GB="${BUDGET_GB:-160}"   # hard stop for data/ size; override: BUDGET_GB=150 bash download_av2.sh ...
FRONT_ONLY=1           # 1 = only ring_front_center/left/right (~half the size)
B="s3://argoverse/datasets/av2"
S5="s5cmd --no-sign-request"

used_gb() { du -s --block-size=1G "$ROOT" 2>/dev/null | cut -f1; }

case "${1:-}" in
  labels)
    for sp in train val; do
      mkdir -p "$ROOT/sensor/$sp"
      $S5 cp "$B/sensor/$sp/*/annotations.feather"         "$ROOT/sensor/$sp/"
      $S5 cp "$B/sensor/$sp/*/city_SE3_egovehicle.feather" "$ROOT/sensor/$sp/"
    done
    echo "Labels done: $(du -sh "$ROOT/sensor" | cut -f1)"
    ;;

  images)
    N="${2:-5}"; SP="${3:-val}"
    EXC=(--exclude "*sensors/lidar/*" --exclude "*stereo_*")
    [[ $FRONT_ONLY == 1 ]] && EXC+=(--exclude "*ring_rear_*" --exclude "*ring_side_*")
    mkdir -p "$ROOT/sensor/$SP"
    for id in $($S5 ls "$B/sensor/$SP/" | awk '{print $NF}' | head -"$N"); do
      id="${id%/}"
      if [[ -d "$ROOT/sensor/$SP/$id/sensors/cameras" ]]; then echo "skip $id"; continue; fi
      if (( $(used_gb) >= BUDGET_GB )); then echo "Budget ${BUDGET_GB} GB reached, stopping."; break; fi
      echo ">> $id"
      $S5 cp "${EXC[@]}" "$B/sensor/$SP/$id/*" "$ROOT/sensor/$SP/$id/"
    done
    echo "Used: $(du -sh "$ROOT" | cut -f1)"
    ;;

  list)
    LIST="$2"; SP="${3:-train}"
    EXC=(--exclude "*sensors/lidar/*" --exclude "*stereo_*")
    [[ $FRONT_ONLY == 1 ]] && EXC+=(--exclude "*ring_rear_*" --exclude "*ring_side_*")
    mkdir -p "$ROOT/sensor/$SP"
    while read -r id; do
      [[ -z "$id" ]] && continue
      if [[ -d "$ROOT/sensor/$SP/$id/sensors/cameras" ]]; then echo "skip $id"; continue; fi
      if (( $(used_gb) >= BUDGET_GB )); then echo "Budget ${BUDGET_GB} GB reached, stopping."; break; fi
      echo ">> $id"
      $S5 cp "${EXC[@]}" "$B/sensor/$SP/$id/*" "$ROOT/sensor/$SP/$id/"
    done < "$LIST"
    echo "Used: $(du -sh "$ROOT" | cut -f1)"
    ;;

  size)
    du -sh "$ROOT"/* "$ROOT"/sensor/* 2>/dev/null; df -h "$ROOT" | tail -1
    ;;

  *) sed -n '2,10p' "$0" ;;
esac
