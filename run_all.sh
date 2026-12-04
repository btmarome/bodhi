#!/usr/bin/env bash
# Execute every paper notebook in order, in place. Figures land in figures/main and figures/supplement.
set -euo pipefail
cd "$(dirname "$0")"

python analysis/main/methods_task_figure/build_task_figure.py

NOTEBOOKS=(
  analysis/main/R1-2_behavior_ratings.ipynb
  analysis/main/R3-5_decoding_eeg.ipynb
  analysis/main/R6_temporal_generalization.ipynb
  analysis/main/R7_decoding_pupil.ipynb
  analysis/supplement/S2_logistic_regression.ipynb
  analysis/supplement/S3_gaze.ipynb
  analysis/supplement/S4_extent_split.ipynb
  analysis/supplement/S6_matched_snr.ipynb
)
for nb in "${NOTEBOOKS[@]}"; do
  echo "== $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
done
python tools/clean_outputs.py
echo "done"
