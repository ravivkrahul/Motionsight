#!/usr/bin/env bash
# Run the whole pipeline (steps 1 -> 7) on an Argoverse 2 Sensor folder.
#
# Usage (from this folder):
#   bash run_all.sh                                  # data already at ./data/sensor
#   AV2_SENSOR=/path/to/av2/sensor bash run_all.sh   # links your copy to ./data/sensor first
#   REBUILD=1 bash run_all.sh                        # ignore cached features (after adding/removing scenes)
#   WORKERS=8 bash run_all.sh                        # more data-loader processes for step 6
#
# Logs go to logs/<step>.log as well as the screen.
set -euo pipefail
cd "$(dirname "$0")"
WORKERS="${WORKERS:-4}"
REBUILD="${REBUILD:-0}"
mkdir -p logs data meta results

if [[ -n "${AV2_SENSOR:-}" ]]; then
  if [[ -e data/sensor && ! -L data/sensor ]]; then
    echo "data/sensor exists and is a real folder; not replacing it. Unset AV2_SENSOR or move it." >&2; exit 1
  fi
  ln -sfn "$(realpath "$AV2_SENSOR")" data/sensor
  echo "data/sensor -> $(realpath "$AV2_SENSOR")"
fi

python check_data.py --data data/sensor | tee logs/check_data.log
if grep -q "Fix the \[!\]" logs/check_data.log; then exit 1; fi

STEP3_FLAGS=""
if [[ "$REBUILD" == "1" ]]; then
  STEP3_FLAGS="--rebuild"                 # step 5 notices a changed crop list by itself
fi

run() { echo; echo "===== $1 ====="; local name="$1"; shift; python "$@" 2>&1 | tee "logs/${name}.log"; }
run step1  step1_prepare.py
run step2  step2_pair.py
run step3  step3_motion_features.py $STEP3_FLAGS
run step4  step4_crops.py
run step5  step5_image_features.py --workers "$WORKERS"
run step6  step6_train.py
run step7  step7_predict_dark.py --levels 0 1 2 3 4 5 --workers "$WORKERS"

echo
echo "Done. Results: results/step6_results.txt and results/step6_accuracy.png; models in results/models/"
