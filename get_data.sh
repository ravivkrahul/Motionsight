#!/usr/bin/env bash
# Download exactly the 362 Argoverse 2 Sensor scenes we used (312 train/tune + 50 test), front cameras only.
#   ~120 GB on disk. Needs s5cmd (https://github.com/peak/s5cmd); no AWS account.
#   Safe to rerun: scenes already on disk are skipped.
# Usage (from this folder):
#   bash get_data.sh                    # into ./data/sensor
#   BUDGET_GB=200 bash get_data.sh      # raise the size cap of ./data (default 160)
set -euo pipefail
cd "$(dirname "$0")"
command -v s5cmd >/dev/null || { echo "Install s5cmd first: https://github.com/peak/s5cmd/releases" >&2; exit 1; }
bash download_av2.sh list scenes/train.txt train
bash download_av2.sh list scenes/val.txt val
python check_data.py --data data/sensor
