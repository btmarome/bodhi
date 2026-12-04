# BODHI: working memory load and cognitive effort (EEG)

Code for:

> Marome, B.\*, Jones, H. M.\*, Suplica, D., & Awh, E. (in prep). *Giving up on effort as an explanation of EEG-based signatures of working memory load.*
> \*These authors contributed equally.

Data: OpenNeuro [ds009163](https://openneuro.org/datasets/ds009163) (doi:[10.18112/openneuro.ds009163.v1.0.0](https://doi.org/10.18112/openneuro.ds009163.v1.0.0)) · Code archive: Zenodo (DOI assigned at release)

Subjects performed two change detection tasks (dot clouds and split discs) in which working memory load (set size 1 vs. 2) was crossed with an effort manipulation that made each task harder without adding items. EEG, eye tracking, behavior, and post-session effort and difficulty ratings were recorded (N = 22 recorded, 21 analyzed).

---

## Repository layout

```
config.py              paths + subject lists; every notebook reads from here
environment.yml        conda environment (Python + R for Bayes factors)
mvEEG/                 decoding package (modified from the Awh/Vogel lab mvEEG package for this project)
preprocessing/         BrainVision/EyeLink -> BIDS -> epoched derivatives (pypeline)
experiment/task/       PsychoPy task code, as run (see its README for as-run parameters)
experiment/survey/     jsPsych effort/difficulty survey
analysis/main/         one notebook per Results section
analysis/supplement/   one notebook per Supplementary section
figures/               every notebook writes its figures here (main/ and supplement/)
tools/                 one-time data preparation
```

## Paper → code

| Paper | Figures / tables | Notebook |
|---|---|---|
| Methods: task displays | Fig 1 | `analysis/main/methods_task_figure/build_task_figure.py` |
| Results 1–2: accuracy, ratings | Figs 2–3 | `analysis/main/R1-2_behavior_ratings.ipynb` |
| Results 3–5: within-task, cross-task, generalization (EEG) | Figs 4–6 | `analysis/main/R3-5_decoding_eeg.ipynb` |
| Result 6: temporal generalization | Fig 7 | `analysis/main/R6_temporal_generalization.ipynb` |
| Result 7: pupil | Figs 8–9 | `analysis/main/R7_decoding_pupil.ipynb` |
| S1: difficulty and effort survey | Table S1 | `analysis/main/R1-2_behavior_ratings.ipynb` |
| S2: logistic regression replication | Figs S1–S3 | `analysis/supplement/S2_logistic_regression.ipynb` |
| S3: eye movements | Figs S4–S5 | `analysis/supplement/S3_gaze.ipynb` |
| S4: spatial attention control | Fig S6 | `analysis/supplement/S4_extent_split.ipynb` |
| S5: full 2 × 2 behavior | Fig S7, Table S2 | `analysis/main/R1-2_behavior_ratings.ipynb` |
| S6: matched signal-to-noise | Fig S8 | `analysis/supplement/S6_matched_snr.ipynb` |

## Reproducing the results

1. **Environment**

   ```bash
   conda env create -f environment.yml
   conda activate bodhi
   ```

   Bayes factors come from the R package BayesFactor via rpy2; the environment installs both. To use an R installed elsewhere, set `R_HOME` to that R (it must have BayesFactor installed).

2. **Data.** Download the OpenNeuro dataset ([ds009163](https://openneuro.org/datasets/ds009163)) and either place it next to this repo as `bids/`, or point to it:

   ```bash
   export BODHI_BIDS_ROOT=/path/to/the/openneuro/dataset
   ```

3. **One-time preparation.** The dataset ships the preprocessed epochs as `.fif`; mvEEG reads a `.npy` copy. This writes it (about 4.5 GB):

   ```bash
   python tools/prepare_data.py
   ```

4. **Run.** Open the notebooks in order, or run them all headless:

   ```bash
   bash run_all.sh
   ```

   Decoding notebooks cache classifier outputs under `derivatives/sub-XX/classification/`. A first run recomputes everything and is slow; later runs load from disk.

Preprocessing from raw (`preprocessing/`) is included for transparency. The analyses start from the shared preprocessed derivatives, so you do not need to re-run it.

## Subjects

Subject lists live in `config.py`. sub-16 is excluded (session ended early due to excessive eye movements); its data are included in the dataset and marked in `participants.tsv`.

## License

Code: MIT (see `LICENSE`). Stimulus images: CC BY 4.0. Data: CC0 (OpenNeuro).

## Contact

Brecken Marome, Department of Psychology, University of Chicago (GitHub: btmarome)
