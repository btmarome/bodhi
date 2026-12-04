"""
Build Koevoet et al.'s eye-pickle from BODHI's pupil-only preprocessed epochs.

Koevoet, D., Jones, H. M., Van der Stigchel, S., & Awh, E. (2026). Dissociating
spatial attention and working memory storage with pupillometry. Journal of
Cognitive Neuroscience, 38(4), 656-672.  OSF: https://osf.io/98qdn/

Input: `desc-pupil1000_eeg.fif`, written by
`analysis_code/preprocessing_pypeline/preprocessing-BODHI-pupil.ipynb`. Those
epochs are native 1000 Hz, un-baselined, eye channels only, and trial-for-trial
identical to `desc-preprocessed` -- so the rejection flags and behaviour from the
main pipeline apply unchanged.

That is the whole point of this module being short. Everything difficult about
getting from a raw EyeLink recording to trial-aligned epochs is already solved
in `preprocess.py`, and the pupil notebook reuses it rather than reimplementing
it. In particular `MANUAL_POS_DROPS` drops sub-03's first 40 eye trials (plus
120-125) and sub-20's first 48, because the EEG crashed -- subject-specific
desync bookkeeping that is not recoverable by any general method.

WHY THE SEPARATE 1000 Hz FILE EXISTS
------------------------------------
The eye channels inside `desc-preprocessed_eeg.fif` are decimated to 500 Hz,
because `preprocess.py` merges them into the EEG epochs with
`epochs.add_channels([eye_epochs])` and MNE requires matching sample rates. The
EEG was recorded at 500 Hz (`SamplingInterval=2000.0` us), so there is no 1000 Hz
EEG to match. That causes two problems for this analysis:

1. Their `blinkreconstruct` parameters are all in samples or
   velocity-per-sample (`maxdur=500`, `margin=10`, `smooth_winlen=21`,
   `vt_start=10`, `vt_end=5`), so at 500 Hz each silently means a different
   physical duration or threshold.
2. Baseline-correcting the GAZE channels destroys absolute screen position,
   which their rejection formula needs -- note the order, radius from ABSOLUTE
   coordinates first and only then baselined:

       y_coor_flip   = (y_coor - screen_height_pix) * -1
       x_coor_center = (x_coor - screen_width_pix / 2)  * conv_x
       y_coor_center = (y_coor_flip - screen_height_pix / 2) * conv_y
       gaze_dev      = sqrt(x_coor_center**2 + y_coor_center**2)
       gaze_dev_blc  = srs.baseline(gaze_dev, gaze_dev, 250, 350)

   This is a GAZE-only problem. For PUPIL, baselining is provably moot: both
   operations are constant subtractions, and the second is computed on the
   already-shifted window, so

       x - b - median(x[win] - b)  ==  x - median(x[win])

   Verified at max difference 1.1e-13 on the trace and exactly 0 on the
   derivative, for pupil size as well as the derivative. Gaze differs only
   because sqrt(x^2 + y^2) is nonlinear; simulated difference ~0.018 deg. So
   `baseline_time=None` in the pupil preprocessing notebook is a gaze
   requirement, and is hardcoded rather than exposed as a toggle because it is
   not a scientific choice -- moot on one side, required on the other.

Reading the 1000 Hz un-baselined file fixes both: their blink defaults are
correct as written, and their gaze formula runs verbatim. (Their
`srs.baseline(dm.pupil, dm.pupil, 250, 350)` also ends up the only baseline
applied to the pupil, but as noted that was never actually a problem.)
Their indices need no adjustment either -- with a -250 ms epoch start at 1000 Hz,
sample 250 is 0 ms and `window(..., 250, 350)` spans 0-99 ms, 100 samples,
matching the paper's "median pupil size 0-100 msec after array onset".

EPOCH: PHASE-MATCHED, NOT DEPTH-MATCHED
---------------------------------------
Their epoch is -250..1250 ms. Their trial is a 250 ms array then a 1000 ms
delay, so the probe lands at 1250 ms: their epoch stops exactly at probe onset
and contains no test display. Ours is a 200 ms array and an 800 ms delay, test
measured at 1020-1050 ms (M = 1038), so the phase-matched epoch is -250..1000
ms.

Matching their sample depth instead would pull ~250 ms of post-probe data in,
where participants are permitted to blink. Measured cost of getting this wrong:
their gaze criterion rejects a median 31.5% of trials (range 1.4-80.4%) over a
1500 ms epoch versus 1.6% (0.1-7.5%) over theirs, against the 2.43% they report.

The `desc-pupil1000` file is saved over the full preprocessing window
(-250..1500 ms); this module crops to -250..1000.

DEAD TRIALS
-----------
`MIN_VALID_FRAC` drops trials whose pupil is lost for the entire analysis
window. These matter because they were never being dropped anywhere:
`koevoet_chain` drops a trial only if its derivative is all-NaN, but a constant-0
pupil differentiates to a finite flat zero and sails through, contributing ~13%
of sub-12's trials and ~9% of sub-05's as flat zeros that dilute every effect
toward zero.

The test is `finite AND > 0`, which encodes the EyeLink convention that blinks
and track loss are written as 0. IT MUST BE GIVEN RAW PUPIL. On
baseline-corrected data it is meaningless -- values are centred on zero, so
`> 0` is true for about half the samples by construction. An earlier version ran
it on baseline-corrected epochs and silently discarded 30-55% of every
subject's trials (sub-02: 1419 -> 636). The `desc-pupil1000` file is
un-baselined, so the test is valid here.

Blinks are otherwise passed through untouched IN THE PUPIL CHANNEL:
`mode='advanced'` detects them by VELOCITY, so the crash from ~2000 to 0 is the
detection signal, and converting those zeros to NaN first defeats reconstruction
entirely (tested: 100% NaN across the blink window, no reconstruction).

GAZE needs no masking. Measured on the built pickle across all 20 subjects:
891-1019 px, 100% finite, 0% zero, 0% off-screen, median deviation 0.24-0.46
deg, and their 1 deg criterion rejects 0.0%. Two earlier "fixes" here chased a
100%-rejection bug that lived in the analysis script, not the data: a missing
centring subtraction turned a 0.09 deg fixation into 21.4 deg. See the note in
`_subject_arrays`.

COLUMN MAPPING
--------------
    theirs            ours
    ---------------   --------------------------------------------------
    pupil             eye-averaged pupil, raw (area, 0 = blink)
    x_coor, y_coor    eye-averaged gaze, absolute EyeLink pixels
    setsize           new_set_size                1, 2
    attention_size    ordinal sample_total_width  1..8 (XS..XXL)
    width             same ordinal
    total_dots        sample_total_n_dots
    acc, rt           accuracy (0/1), rt
    file              subject id
    trial             trial_number
    valid, arf        1

CAVEAT ON `attention_size`: theirs is the NUMBER OF ATTENDED LOCATIONS (1-6),
orthogonal to load BY DESIGN -- that orthogonality is the point of their
paradigm. Ours is total cloud extent, and in our data it CORRELATES WITH LOAD at
r = +0.234 (mean bucket 4.16 for SS1 vs 4.99 for SS2), because total width sums
across clouds. It is a usable spatial covariate, but it is NOT their construct,
and their breadth/load independence claim cannot be tested with it.

BODHI-only columns, ignored by their script:
    effort      1 = largeChg (Easy), 0 = smallChg (Hard). Our novel factor.
    adjacency   0-3
    task        'dc' or 'conj'
    trial_exp   raw condition string
"""

from pathlib import Path

import mne
import mne_bids
import numpy as np
import pandas as pd

# Phase-matched to their -250..1250 (which ends at their probe onset); ours ends
# at our test onset. See the module docstring.
TMIN_MS = -250
TMAX_MS = 1000
EXPECTED_SFREQ = 1000.0
PUPIL_DESC = "pupil1000"

# Screen bounds, for rejecting out-of-bounds gaze. From the eyetracking sidecar
# ("ScreenResolution": "1920 x 1080 px"), and matching their screen_width_pix /
# screen_height_pix.
SCREEN_W_PX = 1920
SCREEN_H_PX = 1080

# Minimum fraction of VALID pupil (finite AND > 0) in the analysis window.
# Effectively bimodal -- median valid fraction is 1.00 for every subject and dead
# trials sit at ~0% -- so the threshold is not delicate. 0.5 means "at most half
# the window lost", lenient next to blinkreconstruct's own maxdur=500 ms ceiling
# on what it will attempt to repair. Per-subject counts are printed.
MIN_VALID_FRAC = 0.5

WIDTH_ORDER = ["XS", "S", "SM", "M", "ML", "L", "XL", "XXL"]
WIDTH_TO_ORD = {w: i + 1 for i, w in enumerate(WIDTH_ORDER)}

PUPIL_CHANS = ["pupil_left", "pupil_right"]
X_CHANS = ["xpos_left", "xpos_right"]
Y_CHANS = ["ypos_left", "ypos_right"]


def valid_fraction(traces, times_ms, window_ms=(TMIN_MS, TMAX_MS)):
    """Fraction of samples per trial that are finite AND > 0, in `window_ms`.

    MUST BE GIVEN RAW PUPIL -- see the module docstring. The `> 0` test encodes
    the EyeLink convention that blinks and track loss are written as 0, so a
    finite-only test would score a fully-lost trial as perfect.
    """
    w = (times_ms >= window_ms[0]) & (times_ms <= window_ms[1])
    seg = np.asarray(traces, dtype=float)[..., w]
    return np.mean(np.isfinite(seg) & (seg > 0), axis=-1)


def _subject_arrays(sub, data_dir, beh_path, experiment_name="Bodhi",
                    tmin_ms=TMIN_MS, tmax_ms=TMAX_MS,
                    min_valid_frac=MIN_VALID_FRAC, verbose=True):
    """(pupil, x, y, behavior, info) for one subject at native 1000 Hz."""
    from .spatial_decoding import _load_behavior

    data_dir = Path(data_dir)
    eye_bp = mne_bids.BIDSPath(root=data_dir, subject=sub, task=experiment_name,
                               datatype="eeg", description=PUPIL_DESC,
                               suffix="eeg", extension=".fif", check=False)
    if not Path(str(eye_bp.fpath)).exists():
        raise FileNotFoundError(
            f"sub-{sub}: no {PUPIL_DESC} file at {eye_bp.fpath}. Run "
            f"analysis_code/preprocessing_pypeline/preprocessing-BODHI-pupil.ipynb "
            f"first -- it writes the native-1000 Hz, un-baselined eye epochs this "
            f"module reads.")

    epochs = mne.read_epochs(str(eye_bp.fpath), verbose=False)
    if epochs.info["sfreq"] != EXPECTED_SFREQ:
        raise ValueError(
            f"sub-{sub}: {PUPIL_DESC} is {epochs.info['sfreq']} Hz, expected "
            f"{EXPECTED_SFREQ}. Their blinkreconstruct defaults are in samples "
            f"and velocity-per-sample, so the rate must match.")
    epochs.crop(tmin=tmin_ms / 1000.0, tmax=tmax_ms / 1000.0, include_tmax=True)

    # rejection flags and behaviour come from the MAIN pipeline; the pupil file
    # is trial-for-trial identical to it, which the pupil notebook asserts.
    ref = mne_bids.BIDSPath(root=data_dir, subject=sub, task=experiment_name,
                            datatype="eeg", description="preprocessed", check=False)
    flags_path = ref.copy().update(suffix="rejection_flags", extension=".npy")
    flags = np.load(flags_path.fpath)
    if len(epochs) != len(flags):
        raise ValueError(
            f"sub-{sub}: {len(epochs)} pupil epochs vs {len(flags)} rejection "
            f"flags. These must describe the same trials -- rebuild the "
            f"{PUPIL_DESC} file.")

    def _avg(chans):
        picks = [c for c in chans if c in epochs.ch_names]
        if not picks:
            raise ValueError(f"sub-{sub}: none of {chans} present")
        # nan-safe, so a dropped eye does not zero the trial
        return np.nanmean(epochs.get_data(picks=picks, verbose=False), axis=1)

    pupil, xs, ys = (_avg(c)[~flags] for c in (PUPIL_CHANS, X_CHANS, Y_CHANS))
    times_ms = np.round(epochs.times * 1000).astype(int)

    # ── GAZE VALIDITY ────────────────────────────────────────────────────────
    # Measured on the built pickle, all 20 subjects: gaze spans 891-1019 px
    # (within +-70 px of the 960,540 centre), 100% finite, 0% exactly zero, 0%
    # off-screen, median deviation 0.24-0.46 deg, and their 1 deg criterion
    # rejects 0.0% of trials. So no masking is required and none is applied --
    # the gaze in desc-pupil1000 is simply clean.
    #
    # Recorded because two earlier "fixes" here were built on wrong diagnoses of
    # a 100%-rejection bug: first that blinks were coding gaze to (0,0) and thus
    # to a screen corner (21.32 deg out), then that out-of-bounds samples were
    # pushing past the corner. Neither was happening. The actual cause was a
    # missing centring subtraction in the ANALYSIS script -- absolute pixels
    # multiplied by deg/px without subtracting screen centre, which turns a
    # 0.09 deg fixation into 21.4 deg. Fixed in koevoet_port.py; nothing was
    # ever wrong with the data.
    vf = valid_fraction(pupil, times_ms)
    alive = vf >= min_valid_frac
    if verbose:
        counts = {q: int(np.sum(vf < q)) for q in (0.05, 0.25, 0.50, 0.75)}
        print(f"    {int((~flags).sum())} pass artifact rejection; "
              f"{int((~alive).sum())} of those below {min_valid_frac:.0%} valid "
              f"pupil in {tmin_ms}..{tmax_ms} ms "
              f"(below 5/25/50/75%: {counts[0.05]}/{counts[0.25]}/"
              f"{counts[0.50]}/{counts[0.75]})")
    pupil, xs, ys = pupil[alive], xs[alive], ys[alive]

    behavior = _load_behavior(sub, beh_path, flags_path).reset_index(drop=True)
    behavior = behavior[alive].reset_index(drop=True)
    if len(behavior) != len(pupil):
        raise ValueError(f"sub-{sub}: behavior {len(behavior)} vs kept trials "
                         f"{len(pupil)} -- unresolved desync, see _load_behavior")
    if verbose:
        print(f"    {len(pupil)} kept, depth {pupil.shape[1]} @ "
              f"{EXPECTED_SFREQ:.0f} Hz, pupil 0-coded "
              f"{100*np.mean(pupil == 0):.2f}%, gaze NaN "
              f"{100*np.mean(np.isnan(xs)):.2f}%")
    return pupil, xs, ys, behavior, {"n_dead_dropped": int((~alive).sum())}


def build_eye_pickle(subs, data_dir, beh_path, out_path, task="dc",
                     experiment_name="Bodhi", tmin_ms=TMIN_MS, tmax_ms=TMAX_MS,
                     min_valid_frac=MIN_VALID_FRAC, verbose=True):
    """Write one eye pickle in their DataMatrix format.

    Args:
        subs: subject IDs.
        data_dir: derivatives root (config.ROOT).
        beh_path: the behavior BIDSPath used throughout analysis_code/.
        out_path: destination .pkl.
        task: "dc" (dot cloud, matching their JonesExp2) or "conj".
    """
    try:
        from datamatrix import DataMatrix, SeriesColumn, io as dm_io
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Requires the `datamatrix` package -- NOT `python-datamatrix`, which is "
            "a 0.0.0.1 placeholder on PyPI that installs nothing importable:\n"
            "    python -m pip install datamatrix") from e

    if task not in ("dc", "conj"):
        raise ValueError("task must be 'dc' or 'conj'")

    P, X, Y, rows, summary = [], [], [], [], []
    for sub in subs:
        if verbose:
            print(f"\n{'='*56}\nsub-{sub}\n{'='*56}")
        p, x, y, beh, info = _subject_arrays(
            sub, data_dir, beh_path, experiment_name, tmin_ms, tmax_ms,
            min_valid_frac, verbose)

        sel = ((beh["new_dotcloud"] == 1) if task == "dc"
               else (beh["new_dotcloud"] == 0)).to_numpy()
        b = beh[sel].reset_index(drop=True)
        p, x, y = p[sel], x[sel], y[sel]

        if task == "dc":
            setsize = b["new_set_size"].to_numpy(dtype=float)
            effort = b["new_largeChg"].to_numpy(dtype=float)
            width = b["sample_total_width_label"].map(WIDTH_TO_ORD).to_numpy(dtype=float)
            dots = b["sample_total_n_dots"].to_numpy(dtype=float)
            adjacency = b["adjacency"].to_numpy(dtype=float)
        else:
            te = b["trial_exp"].astype(str)
            setsize = np.where(te.str.contains("ss1"), 1.0,
                               np.where(te.str.contains("ss2"), 2.0, np.nan))
            effort = np.where(te.str.startswith("any_"), 0.0, 1.0)
            width = dots = adjacency = np.full(len(b), np.nan)

        P.append(p); X.append(x); Y.append(y)
        rows.append(pd.DataFrame({
            "setsize": setsize, "attention_size": width, "width": width,
            "total_dots": dots,
            "acc": b["accuracy"].astype(float).to_numpy(),
            "rt": b["rt"].to_numpy(dtype=float),
            "file": f"sub-{sub}",
            "trial": b["trial_number"].to_numpy(dtype=float),
            "valid": 1.0, "arf": 1.0,
            "effort": effort, "adjacency": adjacency, "task": task,
            "trial_exp": b["trial_exp"].astype(str).to_numpy(),
        }))
        summary.append({"sub": sub, "n_trials": int(len(b)),
                        "n_dead_dropped": info["n_dead_dropped"],
                        "pupil_zero_pct": round(100*float(np.mean(p == 0)), 2),
                        "gaze_nan_pct": round(100*float(np.mean(np.isnan(x))), 2)})

    P, X, Y = np.concatenate(P), np.concatenate(X), np.concatenate(Y)
    meta = pd.concat(rows, ignore_index=True)
    n, depth = P.shape

    dm = DataMatrix(length=n)
    for name, arr in (("pupil", P), ("x_coor", X), ("y_coor", Y)):
        dm[name] = SeriesColumn(depth=depth)
        dm[name][:] = arr
    for col in meta.columns:
        dm[col] = list(meta[col])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dm_io.writepickle(dm, str(out_path))

    df = pd.DataFrame(summary)
    if verbose:
        print(f"\n{df.to_string(index=False)}")
        print(f"\nwrote {out_path}  --  {n} trials x depth {depth} "
              f"({out_path.stat().st_size / 1e6:.0f} MB)")
        print(f"epoch {tmin_ms}..{tmax_ms} ms at {EXPECTED_SFREQ:.0f} Hz, "
              f"un-baselined, absolute gaze.")
        print(f"Their srs.baseline(..., 250, 350) is the ONLY baseline applied, "
              f"and spans 0-99 ms as in their script.")
    return df
