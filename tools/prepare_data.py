"""One-time data preparation after downloading the dataset.

The OpenNeuro dataset ships each subject's preprocessed epochs once, as
`*_desc-preprocessed_eeg.fif` (saved in double precision). mvEEG reads a NumPy
copy of the same array (`*_desc-preprocessed_eeg.npy`). This writes that copy from
`mne.read_epochs(fif).get_data()`; it matches the array the paper's analyses used to
machine precision (relative error ~1e-16).

    python tools/prepare_data.py           # all subjects, skips existing .npy
    python tools/prepare_data.py --force   # rewrite
"""
import argparse
import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

deriv = Path(config.ROOT)
fifs = sorted(deriv.glob("sub-*/eeg/sub-*_task-bodhi_desc-preprocessed_eeg.fif"))
if not fifs:
    sys.exit(f"No preprocessed epochs found under {deriv}. Is BODHI_BIDS_ROOT set?")

for fif in fifs:
    npy = fif.with_suffix(".npy")
    if npy.exists() and not args.force:
        print(f"skip  {npy.name}")
        continue
    data = mne.read_epochs(fif, preload=True, verbose="error").get_data(copy=True)
    np.save(npy, data)
    print(f"wrote {npy.name}  {data.shape}")
