# Preprocessing

Raw BrainVision EEG + EyeLink recordings -> BIDS -> epoched, artifact-flagged derivatives
(`derivatives/sub-XX/eeg/*_desc-preprocessed_*`). The shared OpenNeuro dataset already
contains both the BIDS raw data and these derivatives, so you only need this to reproduce
preprocessing itself.

- `preprocessing-BODHI.ipynb`: the pipeline as run (parameters at the top: epoch −250 to
  1,500 ms, baseline −250 to 0 ms, rejection window −250 to 1,000 ms, 60 Hz low-pass,
  500 Hz). Reads raw files from `config.RAW_ROOT` and writes to `config.BIDS_ROOT`.
- `manual_desync_fix.ipynb`: diagnostic notebook used to inspect and resolve EEG /
  eye-tracker event desynchronization for individual sessions. (The one behavioral
  correction, `MANUAL_EXCLUDE` in `config.py`, was found separately in the behavior
  notebook.)
- `pypeline/`: the preprocessing package (Awh/Vogel lab), as used here.
- `base_bids_files/`: sidecar templates copied into the BIDS dataset.

Event codes come from `experiment/task/eeg_dict.py`.
