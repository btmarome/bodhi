"""
mvEEG.spatial_decoding
======================
Pipeline for spatially-matched EEG decoding analyses.

Typical usage in a notebook
----------------------------
    from mvEEG.spatial_decoding import DecodingAnalysis, DecodingPipeline

    ANALYSES = [
        DecodingAnalysis(
            name  = "Dotcloud1vs2",
            train = ['dc/adjacent/ss1', 'dc/adjacent/ss2'],
        ),
        DecodingAnalysis(
            name        = "1vs2DotcloudtoConj",
            train       = ['dc/adjacent/ss1', 'dc/adjacent/ss2'],
            ext         = ['conj/ss1', 'conj/ss2'],
            alternative = "two-sided",
        ),
    ]

    pipeline = DecodingPipeline(
        analyses      = ANALYSES,
        beh_path      = beh_path,
        flags_path    = flags_path,
        bin_size      = BIN_SIZE,
        n_folds       = N_FOLDS,
        n_perms       = N_PERMS,
        overwrite     = OVERWRITE,
    )

    pipeline.run_all()
    pipeline.plot_all()

Plot steps
----------
Each DecodingAnalysis has a `plot_steps` list controlling what gets plotted.
Default when no ext:   ["acc", "hyperplane"]
Default with ext:      ["acc", "contrasts", "hyperplane"]

Available steps:
    "acc"           — overall classification accuracy across time
    "contrasts"     — pairwise hyperplane contrasts (requires ext)
    "subject_grid"  — per-subject confidence score grid (diagnostic)
    "hyperplane"    — stepped hyperplane reveal (always included)
"""

from __future__ import annotations

import hashlib
import json
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne_bids
import tqdm
from dataclasses import dataclass, field
from pathlib import Path
from mne.parallel import parallel_func

import mvEEG
from mvEEG.interpreter import CONTRAST_YLABEL
from config import (
    ROOT, EXPERIMENT_NAME, GOOD_SUBS, BAD_CHANS, MANUAL_EXCLUDE,
    CONDITION_DICT, GROUP_NAMES, GROUP_COLORS, TRIAL_PHASES,
)


# ── Behavior helpers ──────────────────────────────────────────────────────────

def _ensure_chg_col(behavior: pd.DataFrame) -> pd.DataFrame:
    if "chg" not in behavior.columns:
        behavior = behavior.copy()
        behavior["chg"] = behavior["trial_exp"].str.split("_").str[-1]
    return behavior


def _add_trial_columns(behavior: pd.DataFrame) -> pd.DataFrame:
    """
    Append decoded columns based on trial_exp strings.

    new_dotcloud : 1 = dotcloud, 0 = conjunction
    new_set_size : 1 = ss1, 2 = ss2, NaN = conj
    new_adjacent : 1 = ss1 or ss2-adjacent, 0 = ss2-near/far or conj
    new_size     : XS/S/SM/M/ML/L/XL/XXL for DC trials, NaN otherwise
    new_largeChg : 1 = largeChg, 0 = smallChg, NaN = conj
    """
    te = behavior["trial_exp"]

    behavior["new_dotcloud"] = (
        te.str.startswith("ss1_") | te.str.startswith("ss2_")
    ).astype(int)

    behavior["new_set_size"] = np.nan
    behavior.loc[te.str.startswith("ss1_"), "new_set_size"] = 1
    behavior.loc[te.str.startswith("ss2_"), "new_set_size"] = 2

    behavior["new_adjacent"] = 0
    behavior.loc[te.str.startswith("ss1_"), "new_adjacent"] = 1
    behavior.loc[
        te.str.startswith("ss2_") & te.str.contains("adjacent"), "new_adjacent"
    ] = 1

    sizes = ["XXL", "XL", "ML", "SM", "XS", "M", "L", "S"]  # longest first

    def _extract_size(s):
        for sz in sizes:
            if f"_{sz}_" in s or s.endswith(f"_{sz}"):
                return sz
        return np.nan

    behavior["new_size"] = te.apply(_extract_size)

    behavior["new_largeChg"] = np.nan
    behavior.loc[
        te.str.startswith("ss1_") | te.str.startswith("ss2_"), "new_largeChg"
    ] = 0
    behavior.loc[te.str.contains("largeChg"), "new_largeChg"] = 1

    return behavior


def _load_behavior(sub: str, beh_path, flags_path) -> pd.DataFrame:
    """Load, clean, and rejection-flag behavior for one subject.

    Does NOT filter by trial type — keeps all post-rejection trials so
    indices align 1-to-1 with load_eeg output.

    Trial-count mismatches between behavior and rejection_flags are resolved
    via MANUAL_EXCLUDE (config.py) — confirmed extra/desynced trial_numbers
    per subject, diagnosed against the real EEG event stream in
    analysis/main/R1-2_behavior_ratings.ipynb, not by blindly truncating to
    the shorter length. A mismatch that survives MANUAL_EXCLUDE means there's
    an unresolved desync for this subject: this raises rather than silently
    misaligning behavior rows with EEG trials (that blunt truncation
    previously shipped a real bug for sub-03 — same final trial count as the
    correct answer, but the wrong trials from partway through the session
    onward, invisible because nothing ever asserted on the sequence itself).
    """
    behavior = pd.read_table(beh_path.update(subject=sub).fpath, index_col=0)
    if "is_practice" in behavior.columns:
        behavior = behavior[~behavior["is_practice"]].reset_index(drop=True)
    if "rejected" in behavior.columns:
        behavior = behavior[~behavior["rejected"]].reset_index(drop=True)
    if sub in MANUAL_EXCLUDE:
        behavior = behavior[
            ~behavior["trial_number"].isin(MANUAL_EXCLUDE[sub])
        ].reset_index(drop=True)
    rejection_flags = np.load(flags_path.update(subject=sub).fpath)
    if len(behavior) != len(rejection_flags):
        raise ValueError(
            f"sub-{sub}: behavior={len(behavior)}, rejection_flags={len(rejection_flags)} "
            f"— unresolved desync. Diagnose with the DEBUG_SUB cell in "
            f"analysis/main/R1-2_behavior_ratings.ipynb, add the trial(s) to "
            f"MANUAL_EXCLUDE in config.py, then retry."
        )
    behavior = behavior[~rejection_flags].reset_index(drop=True)
    behavior = _ensure_chg_col(behavior)
    behavior = _add_trial_columns(behavior)
    return behavior


def _filter_behavior_to_eeg(behavior: pd.DataFrame, wrangl) -> pd.DataFrame:
    """Filter behavior rows to exactly the trials loaded by load_eeg.

    load_eeg selects EEG trials whose condition is in wrangl.group_dict (built by
    token-superset matching the train/test groups against CONDITION_DICT). We
    reproduce that selection in behavior space by matching each behavior row's
    trial_exp against the loaded condition strings, so behavior aligns 1-to-1
    with ydata for ANY combination of DC / conj train and ext conditions.

    trial_exp formats:
        DC SS1 : 'ss1_<SIZE>_<chg>'                 (adjacent is implicit)
        DC SS2 : 'ss2_<SIZE>_<arrangement>_<chg>'
        conj only: '<feat>_ss<N>'
        conj any : 'any_<feat>_ss<N>'
    """
    loaded = list(wrangl.group_dict.keys())

    def _dc_row_tokens(s: str) -> set:
        toks = set(s.split("_"))
        if s.startswith("ss1_"):
            toks.add("adjacent")  # SS1 is always adjacent; trial_exp omits it
        return toks

    # Precompute required-token sets for each loaded DC condition.
    dc_cond_tokens = [
        set(c.split("/")[1:]) for c in loaded if c.split("/")[0] == "dc"
    ]

    # Precompute the exact conj trial_exp strings for each loaded conj condition.
    conj_trial_exps = set()
    for c in loaded:
        parts = c.split("/")
        if parts[0] != "conj":
            continue
        only_any, feat, ss = parts[1], parts[2], parts[3]
        prefix = "any_" if only_any == "any" else ""
        conj_trial_exps.add(f"{prefix}{feat}_{ss}")

    def _row_match(s: str) -> bool:
        if s.startswith("ss1_") or s.startswith("ss2_"):
            rt = _dc_row_tokens(s)
            return any(ct <= rt for ct in dc_cond_tokens)
        return s in conj_trial_exps

    mask = behavior["trial_exp"].astype(str).apply(_row_match)
    return behavior[mask].reset_index(drop=True)


# ── Spatial matching & binning ────────────────────────────────────────────────

def nan_interpolate_xdata(Xdata, sub=None, max_nan_frac=0.5, verbose=True,
                          drop_unfixable=True):
    """Fill NaNs in (n_trials, n_chans, n_times) data by linear interpolation
    over time, for use as DecodingPipeline(xdata_transform=...).

    Why this exists: the decoding path was built for EEG, which has no NaNs --
    artifacts are handled by rejecting whole trials upstream. Pupil channels
    loaded through the same path are different: the tracker returns no pupil
    during a blink, so isolated samples are missing on otherwise good trials.
    Without this, a single NaN propagates through time binning and the classifier
    returns NaN for that window.

    Per trial and channel:
      * interpolate interior NaNs linearly over time, holding the edge values
        constant beyond the first/last valid sample;
      * if a trial/channel is more than `max_nan_frac` NaN, do NOT interpolate --
        filling most of a trial invents data. With drop_unfixable=True (default)
        those trials are removed instead, and the function returns
        (Xdata, keep_mask) so DecodingPipeline can drop the same rows from ydata
        and behavior. Whole trials with no pupil signal at all (sub-10 has some)
        are the main case; they cannot be salvaged and sklearn will not accept
        NaN, so the only alternatives are dropping them or fabricating values.

    Dropping is the right call rather than, say, filling with the channel mean:
    a constant-valued trial is not neutral. If missing trials are unevenly
    distributed across conditions, filling shifts one class's mean toward the
    fill value and the classifier can read that as signal.

    Note on resolution: load_eeg time-bins before returning, so a bin is NaN if
    ANY raw sample in its window was. Interpolation therefore happens at bin
    resolution, which is coarser than interpolating raw samples at preprocessing
    time. If the NaN rate reported here is more than a few percent, fix it in
    preprocessing instead.
    """
    X = np.asarray(Xdata, dtype=float).copy()
    n_trials, n_chans, n_times = X.shape
    t = np.arange(n_times)

    nan_mask = np.isnan(X)
    if not nan_mask.any():
        if verbose:
            print(f"  sub-{sub}: no NaNs in {n_trials} x {n_chans} x {n_times}")
        return (X, np.ones(n_trials, bool)) if drop_unfixable else X

    n_fixed = n_skipped = 0
    for i in range(n_trials):
        for c in range(n_chans):
            bad = nan_mask[i, c]
            if not bad.any():
                continue
            if bad.mean() > max_nan_frac or bad.all():
                n_skipped += 1
                continue
            good = ~bad
            X[i, c, bad] = np.interp(t[bad], t[good], X[i, c, good])
            n_fixed += 1

    keep = np.isfinite(X).all(axis=(1, 2))
    if verbose:
        frac = 100 * nan_mask.mean()
        msg = (f"  sub-{sub}: {frac:.2f}% NaN samples -- interpolated {n_fixed} "
               f"trial/channel traces, {n_skipped} above the "
               f"{max_nan_frac:.0%} threshold")
        if (~keep).any():
            msg += (f"; {int((~keep).sum())}/{n_trials} trials "
                    f"({100 * (~keep).mean():.1f}%) unusable")
        print(msg)

    if drop_unfixable:
        return X, keep
    return X


def match_by_size(
    beh: pd.DataFrame, idx_0: np.ndarray, idx_1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Match two trial index sets by new_size bucket (XS/S/SM/M/ML/L/XL/XXL).

    Shuffles both sets first so matched pairs differ across folds.
    Trials with NaN size are excluded.
    Returns parallel arrays of matched indices into the original EEG array.
    """
    g1 = beh.iloc[idx_0][["new_size"]].copy()
    g1["orig_idx"] = idx_0
    g1 = g1.dropna(subset=["new_size"]).sample(frac=1).reset_index(drop=True)

    g2 = beh.iloc[idx_1][["new_size"]].copy()
    g2["orig_idx"] = idx_1
    g2 = g2.dropna(subset=["new_size"]).sample(frac=1).reset_index(drop=True)

    g1_matched, g2_matched = [], []
    for size, g2_grp in g2.groupby("new_size"):
        g1_grp = g1[g1["new_size"] == size]
        n = min(len(g1_grp), len(g2_grp))
        if n == 0:
            continue
        g1_matched.extend(g1_grp["orig_idx"].iloc[:n].tolist())
        g2_matched.extend(g2_grp["orig_idx"].iloc[:n].tolist())

    return np.array(g1_matched, dtype=int), np.array(g2_matched, dtype=int)


def bin_pairs(
    X: np.ndarray, idx_0: np.ndarray, idx_1: np.ndarray, bin_size: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Bin spatially-matched pairs. Each pair counts as one item → bins balanced."""
    perm  = np.random.permutation(len(idx_0))
    idx_0 = idx_0[perm]
    idx_1 = idx_1[perm]
    n_bins = len(idx_0) // bin_size
    idx_0  = idx_0[: n_bins * bin_size]
    idx_1  = idx_1[: n_bins * bin_size]
    X_0 = X[idx_0].reshape(n_bins, bin_size, X.shape[1], X.shape[2]).mean(1)
    X_1 = X[idx_1].reshape(n_bins, bin_size, X.shape[1], X.shape[2]).mean(1)
    return X_0, X_1, n_bins


def bin_normal(
    X: np.ndarray, y: np.ndarray, label_0: int, label_1: int, bin_size: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Bin non-DC trials class-by-class; equalise to the smaller class."""
    idx_0  = np.random.permutation(np.where(y == label_0)[0])
    idx_1  = np.random.permutation(np.where(y == label_1)[0])
    n_bins = min(len(idx_0), len(idx_1)) // bin_size
    X_0 = X[idx_0[: n_bins * bin_size]].reshape(
        n_bins, bin_size, X.shape[1], X.shape[2]
    ).mean(1)
    X_1 = X[idx_1[: n_bins * bin_size]].reshape(
        n_bins, bin_size, X.shape[1], X.shape[2]
    ).mean(1)
    return X_0, X_1, n_bins


class InsufficientTrialsError(ValueError):
    """A fold generator cannot build usable folds for this subject.

    Raised (rather than yielding nothing) so DecodingPipeline can skip the
    subject with a message, the same way it already handles load_eeg failures
    and behavior/EEG mismatches. Yielding nothing instead surfaces four frames
    downstream as numpy's 'need at least one array to stack'.
    """


def block_half_folds(
    wrangl,
    behavior: pd.DataFrame,
    Xdata: np.ndarray,
    ydata: np.ndarray,
    training_groups: list,
    testing_groups: list,
    n_folds: int = 200,
    bin_size: int = 10,
    block_col: str = "block_number",
    swap: bool = False,
    verbose: bool = True,
):
    """Drop-in replacement for spatially_matched_folds that trains on the FIRST
    half of blocks and tests on the SECOND half (or the reverse, with swap=True).

    Purpose. Effort is manipulated BETWEEN BLOCKS, so in an ordinary fold split
    trials from the same block land in both train and test. Any slow, block-level
    signal -- tonic pupil level or drift, arousal, electrode drift -- is then
    partly memorised rather than generalised, and a decoder can score above chance
    without any trial-level effort information at all. Splitting by block removes
    that leakage: every test block is one the classifier has never seen.

    What the result means:
      * generalises -> the easy/hard signature recurs across independent blocks,
        so it is a property of the condition rather than of particular blocks or
        of a session-long drift;
      * fails -> the ordinary split was reading block identity.

    Note this does NOT separate block-level effort from other block-level state
    (arousal, motivation, time on task). No analysis of a blocked manipulation can.
    It separates a recurring condition signature from block-specific idiosyncrasy,
    which is a different and weaker -- but testable -- claim.

    Spatial matching is preserved: dot cloud sides are matched by new_size within
    each half, exactly as spatially_matched_folds does.

    Blocks are median-split on `block_col` among the blocks that actually contain
    the two classes, so a task that occupies only some blocks still splits evenly.
    Requires same-source train/test (no cross-decoding) and no ext pairs.
    """
    assert list(training_groups[:2]) == list(testing_groups[:2]), (
        "block_half_folds is a within-condition control: training and testing "
        "groups must match. Cross-decoding has no unambiguous block split."
    )
    assert len(testing_groups) == 2, "block_half_folds does not support ext pairs"
    if block_col not in behavior.columns:
        raise KeyError(f"behavior has no '{block_col}' column; columns include "
                       f"{list(behavior.columns)[:12]}")

    group_dict = wrangl.group_dict
    ydata      = wrangl._relabel_trials(ydata)

    def _lookup(group_str):
        return group_dict[next(k for k in group_dict
                               if all(p in k.split("/") for p in group_str.split("/")))]

    lab_0, lab_1 = _lookup(training_groups[0]), _lookup(training_groups[1])
    is_dc = training_groups[0].split("/")[0] == "dc"

    idx_0 = np.where(ydata == lab_0)[0]
    idx_1 = np.where(ydata == lab_1)[0]
    blocks_col = behavior[block_col].to_numpy()

    blocks_0 = np.unique(blocks_col[idx_0])
    blocks_1 = np.unique(blocks_col[idx_1])
    shared   = np.intersect1d(blocks_0, blocks_1)

    # The split must be STRATIFIED BY CLASS whenever the manipulation is blocked.
    # Effort is: easy trials occur only in easy blocks. Splitting the pooled block
    # list by position can therefore hand one half all the easy blocks and the
    # other all the hard ones (block order was randomised), leaving a half with a
    # single class and yielding no usable folds at all. So each class's own blocks
    # are split in half and the halves are combined.
    #
    # When the two classes share blocks (an interleaved manipulation, e.g. set
    # size) there is nothing to stratify and a block must go wholly to one side,
    # so the pooled list is split instead.
    if len(shared) == 0:
        cut_0, cut_1 = max(1, len(blocks_0) // 2), max(1, len(blocks_1) // 2)
        first_blocks  = np.concatenate([blocks_0[:cut_0], blocks_1[:cut_1]])
        second_blocks = np.concatenate([blocks_0[cut_0:], blocks_1[cut_1:]])
        split_mode = "stratified by class (blocked manipulation)"
    else:
        used = np.unique(np.concatenate([blocks_0, blocks_1]))
        cut = len(used) // 2
        first_blocks, second_blocks = used[:cut], used[cut:]
        split_mode = "pooled (classes share blocks)"

    train_blocks, test_blocks = ((second_blocks, first_blocks) if swap
                                 else (first_blocks, second_blocks))

    in_train = np.isin(blocks_col, train_blocks)
    in_test  = np.isin(blocks_col, test_blocks)

    tr_0, tr_1 = idx_0[in_train[idx_0]], idx_1[in_train[idx_1]]
    te_0, te_1 = idx_0[in_test[idx_0]],  idx_1[in_test[idx_1]]

    if verbose:
        _fmt = lambda b: ",".join(str(int(x)) for x in np.sort(b))
        print(f"    split: {split_mode}")
        print(f"    train blocks [{_fmt(train_blocks)}] / test blocks [{_fmt(test_blocks)}]")
        print(f"    train n = {len(tr_0)}/{len(tr_1)}   test n = {len(te_0)}/{len(te_1)}")

    if min(len(tr_0), len(tr_1), len(te_0), len(te_1)) < bin_size:
        raise InsufficientTrialsError(
            f"block_half_folds: fewer than bin_size={bin_size} trials for a class in "
            f"one half (train {len(tr_0)}/{len(tr_1)}, test {len(te_0)}/{len(te_1)}). "
            f"Class 0 spans {len(blocks_0)} block(s), class 1 spans {len(blocks_1)}; "
            f"a class confined to a single block cannot be split across halves. "
            f"Most often this is a subject whose trials were heavily reduced "
            f"upstream (artifact rejection, or the pupil NaN guard)."
        )

    def _prep(a, b):
        """Match (dc) or balance (non-dc), then bin into pseudo-trials."""
        if is_dc:
            m0, m1 = match_by_size(behavior, a, b)
        else:
            n = min(len(a), len(b))
            m0 = np.random.permutation(a)[:n]
            m1 = np.random.permutation(b)[:n]
        if min(len(m0), len(m1)) < bin_size:
            return None
        return bin_pairs(Xdata, m0, m1, bin_size)

    for _ in range(n_folds):
        tr = _prep(tr_0, tr_1)
        te = _prep(te_0, te_1)
        if tr is None or te is None:
            continue
        X_tr_0, X_tr_1, n_tr = tr
        X_te_0, X_te_1, n_te = te

        X_train = np.concatenate([X_tr_0, X_tr_1])
        y_train = np.array([0] * n_tr + [1] * n_tr)
        X_test  = np.concatenate([X_te_0, X_te_1])
        y_test  = np.array([0] * n_te + [1] * n_te)
        yield X_train, X_test, y_train, y_test


def leave_block_out_folds(
    wrangl,
    behavior: pd.DataFrame,
    Xdata: np.ndarray,
    ydata: np.ndarray,
    training_groups: list,
    testing_groups: list,
    n_folds: int = 200,
    bin_size: int = 10,
    block_col: str = "block_number",
    n_test_blocks: int = 1,
    verbose: bool = True,
):
    """Leave-block-out fold generator: a drop-in replacement for
    spatially_matched_folds that holds out whole BLOCKS rather than trials.

    Why this rather than block_half_folds. Both remove the leakage that matters
    for a blocked manipulation -- no test block is ever seen in training -- but
    the half split fixes one arbitrary partition and trains on only half the
    blocks. This version cycles the held-out block(s) across every possible
    partition and trains on all the rest, which:
      * roughly doubles the training data relative to a half split,
      * averages over partitions instead of sampling one, so a null cannot be
        blamed on an unlucky split,
      * needs no `swap` counterpart -- the direction question dissolves.

    One block per class is held out on each fold (n_test_blocks controls how
    many), so both classes are always present on both sides -- necessary because
    effort is blocked and a class lives only in its own blocks. Where the two
    classes share blocks (an interleaved manipulation), the same block is held
    out for both.

    Folds cycle deterministically through the partitions and wrap around, so
    n_folds larger than the number of partitions simply re-visits each one with
    a fresh spatial matching and binning draw. Spatial matching (match_by_size
    for dot cloud) is applied within the train and test sides independently,
    exactly as spatially_matched_folds does.

    Requires same-source train/test and no ext pairs.
    """
    assert list(training_groups[:2]) == list(testing_groups[:2]), (
        "leave_block_out_folds is a within-condition control: training and "
        "testing groups must match."
    )
    assert len(testing_groups) == 2, "leave_block_out_folds does not support ext pairs"
    if block_col not in behavior.columns:
        raise KeyError(f"behavior has no '{block_col}' column")

    group_dict = wrangl.group_dict
    ydata      = wrangl._relabel_trials(ydata)

    def _lookup(group_str):
        return group_dict[next(k for k in group_dict
                               if all(p in k.split("/") for p in group_str.split("/")))]

    lab_0, lab_1 = _lookup(training_groups[0]), _lookup(training_groups[1])
    is_dc = training_groups[0].split("/")[0] == "dc"

    idx_0 = np.where(ydata == lab_0)[0]
    idx_1 = np.where(ydata == lab_1)[0]
    blocks_col = behavior[block_col].to_numpy()

    blocks_0 = np.unique(blocks_col[idx_0])
    blocks_1 = np.unique(blocks_col[idx_1])
    shared   = np.intersect1d(blocks_0, blocks_1)

    # Enumerate the held-out sets: one (or n_test_blocks) block per class when the
    # classes occupy separate blocks, otherwise a shared block held out for both.
    if len(shared) == 0:
        if min(len(blocks_0), len(blocks_1)) <= n_test_blocks:
            raise InsufficientTrialsError(
                f"leave_block_out_folds: class 0 spans {len(blocks_0)} block(s) and "
                f"class 1 spans {len(blocks_1)}; need more than n_test_blocks="
                f"{n_test_blocks} in each to hold any out."
            )
        combos_0 = list(itertools.combinations(blocks_0, n_test_blocks))
        combos_1 = list(itertools.combinations(blocks_1, n_test_blocks))
        partitions = [np.array(a + b) for a in combos_0 for b in combos_1]
        split_mode = "per-class hold-out (blocked manipulation)"
    else:
        used = np.unique(np.concatenate([blocks_0, blocks_1]))
        if len(used) <= n_test_blocks:
            raise InsufficientTrialsError(
                f"leave_block_out_folds: only {len(used)} block(s) available"
            )
        partitions = [np.array(c) for c in itertools.combinations(used, n_test_blocks)]
        split_mode = "shared hold-out (classes share blocks)"

    if verbose:
        # Wording differs by mode and the difference matters: per-class hold-out
        # takes n_test_blocks from EACH class (2 x n_test_blocks blocks in total),
        # while shared hold-out takes n_test_blocks in total and gives both classes
        # the same held-out blocks. Saying "per class" in the shared case would
        # overstate the test set by 2x in the log.
        held_desc = (f"{n_test_blocks} block(s) per class "
                     f"({2 * n_test_blocks} in total)" if len(shared) == 0
                     else f"{n_test_blocks} block(s) in total, shared by both classes")
        print(f"    split: {split_mode}; {len(partitions)} partitions, "
              f"holding out {held_desc}")
        if n_folds % len(partitions):
            # Partitions are exchangeable, so uneven visits cost a little variance
            # rather than introducing bias -- but the count is worth seeing.
            lo, hi = divmod(n_folds, len(partitions))
            print(f"    note: n_folds={n_folds} is not a multiple of "
                  f"{len(partitions)}; {hi} partition(s) visited {lo + 1}x and "
                  f"{len(partitions) - hi} visited {lo}x")

    def _prep(a, b):
        if is_dc:
            m0, m1 = match_by_size(behavior, a, b)
        else:
            n = min(len(a), len(b))
            m0 = np.random.permutation(a)[:n]
            m1 = np.random.permutation(b)[:n]
        if min(len(m0), len(m1)) < bin_size:
            return None
        return bin_pairs(Xdata, m0, m1, bin_size)

    n_yielded = 0
    for f in range(n_folds):
        held = partitions[f % len(partitions)]
        in_test  = np.isin(blocks_col, held)
        in_train = ~in_test

        tr_idx_0, tr_idx_1 = idx_0[in_train[idx_0]], idx_1[in_train[idx_1]]
        te_idx_0, te_idx_1 = idx_0[in_test[idx_0]],  idx_1[in_test[idx_1]]

        # The whole point of this generator, asserted rather than assumed. It is
        # currently guaranteed by in_train = ~in_test, so this can only fire if a
        # later edit breaks the complement -- which is exactly when it is wanted.
        # match_by_size and the permutation in _prep only ever return subsets of
        # what they are handed, so checking here covers what is yielded below.
        assert not np.isin(blocks_col[np.concatenate([tr_idx_0, tr_idx_1])], held).any(), \
            f"leave_block_out_folds: held-out block(s) {held} appear in the training set"

        tr = _prep(tr_idx_0, tr_idx_1)
        te = _prep(te_idx_0, te_idx_1)
        if tr is None or te is None:
            continue

        X_tr_0, X_tr_1, n_tr = tr
        X_te_0, X_te_1, n_te = te
        yield (np.concatenate([X_tr_0, X_tr_1]),
               np.concatenate([X_te_0, X_te_1]),
               np.array([0] * n_tr + [1] * n_tr),
               np.array([0] * n_te + [1] * n_te))
        n_yielded += 1

    if n_yielded == 0:
        raise InsufficientTrialsError(
            f"leave_block_out_folds: no partition yielded enough trials to fill a "
            f"bin (bin_size={bin_size}); {len(partitions)} partitions tried. "
            f"Class 0 spans {len(blocks_0)} block(s), class 1 spans {len(blocks_1)}."
        )


def spatially_matched_folds(
    wrangl,
    behavior: pd.DataFrame,
    Xdata: np.ndarray,
    ydata: np.ndarray,
    training_groups: list,
    testing_groups: list,
    n_folds: int = 200,
    bin_size: int = 10,
):
    """Fold generator for spatially-matched decoding.

    For any DC side, matches trials by new_size bucket so cloud size is never
    the axis of separation. Non-DC sides bin normally.

    behavior must already be filtered to only the trials loaded by load_eeg
    (use _filter_behavior_to_eeg), so indices align 1-to-1 with ydata.

    training_groups : [str, str]
    testing_groups  : [str, str] or [str, str, str, str, ...] (even length)
                      First two are the primary test (same-source or cross).
                      Additional pairs are ext test sets; they get labels 2/3,
                      4/5, 6/7, ... in the yielded y_test.

    y_train is always binary 0/1.
    y_test  is 0/1 for primary test; 2/3, 4/5, ... for each ext pair.
    """
    group_dict = wrangl.group_dict
    ydata      = wrangl._relabel_trials(ydata)

    def _lookup(group_str):
        """Return the group index for this group string."""
        return group_dict[
            next(
                k for k in group_dict
                if all(p in k.split("/") for p in group_str.split("/"))
            )
        ]

    tr_label_0  = _lookup(training_groups[0])
    tr_label_1  = _lookup(training_groups[1])
    tr_dc       = training_groups[0].split("/")[0] == "dc"

    te_label_0  = _lookup(testing_groups[0])
    te_label_1  = _lookup(testing_groups[1])
    te_dc       = testing_groups[0].split("/")[0] == "dc"
    same_source = training_groups[:2] == testing_groups[:2]

    has_ext = len(testing_groups) > 2
    if has_ext:
        assert (len(testing_groups) - 2) % 2 == 0, (
            "testing_groups must have an even number of ext conditions after the first pair"
        )
        ext_pairs = []
        for i in range(2, len(testing_groups), 2):
            ext_pairs.append((
                _lookup(testing_groups[i]),
                _lookup(testing_groups[i + 1]),
                i,
                testing_groups[i].split("/")[0] == "dc",   # ext_dc flag
            ))

    for _ in range(n_folds):

        # ── Train side ────────────────────────────────────────────────────────
        tr_idx_0 = np.where(ydata == tr_label_0)[0]
        tr_idx_1 = np.where(ydata == tr_label_1)[0]
        if tr_dc:
            m0, m1 = match_by_size(behavior, tr_idx_0, tr_idx_1)
            X_tr_0, X_tr_1, n_tr = bin_pairs(Xdata, m0, m1, bin_size)
        else:
            X_tr_0, X_tr_1, n_tr = bin_normal(
                Xdata, ydata, tr_label_0, tr_label_1, bin_size
            )

        # ── Test side ─────────────────────────────────────────────────────────
        if same_source:
            n_te       = max(1, int(n_tr * 0.2))
            test_bins  = np.random.choice(n_tr, n_te, replace=False)
            train_bins = np.setdiff1d(np.arange(n_tr), test_bins)
            X_train    = np.concatenate([X_tr_0[train_bins], X_tr_1[train_bins]])
            y_train    = np.array([0] * len(train_bins) + [1] * len(train_bins))
            X_te_0     = X_tr_0[test_bins]
            X_te_1     = X_tr_1[test_bins]
        else:
            X_train  = np.concatenate([X_tr_0, X_tr_1])
            y_train  = np.array([0] * n_tr + [1] * n_tr)
            te_idx_0 = np.where(ydata == te_label_0)[0]
            te_idx_1 = np.where(ydata == te_label_1)[0]
            if te_dc:
                m0, m1 = match_by_size(behavior, te_idx_0, te_idx_1)
                X_te_0, X_te_1, n_te = bin_pairs(Xdata, m0, m1, bin_size)
            else:
                X_te_0, X_te_1, n_te = bin_normal(
                    Xdata, ydata, te_label_0, te_label_1, bin_size
                )

        X_te_primary = np.concatenate([X_te_0, X_te_1])
        y_te_primary = np.array([0] * n_te + [1] * n_te)

        # ── Ext test pairs ────────────────────────────────────────────────────
        # Each ext pair is balanced against the primary pair, then ALL pairs are
        # accumulated (not overwritten) so every label slot is populated. The
        # primary pair is included once, balanced to the largest kept ext pair.
        if has_ext:
            X_parts, y_parts = [], []
            max_n_per = 0
            for ext_label_0, ext_label_1, i, ext_dc in ext_pairs:
                label_a, label_b = i, i + 1
                if ext_dc:
                    ext_idx_0 = np.where(ydata == ext_label_0)[0]
                    ext_idx_1 = np.where(ydata == ext_label_1)[0]
                    m0, m1 = match_by_size(behavior, ext_idx_0, ext_idx_1)
                    X_ext_0, X_ext_1, n_ext = bin_pairs(Xdata, m0, m1, bin_size)
                else:
                    X_ext_0, X_ext_1, n_ext = bin_normal(
                        Xdata, ydata, ext_label_0, ext_label_1, bin_size
                    )
                if n_ext == 0:
                    continue
                n_per    = min(n_te, n_ext)
                max_n_per = max(max_n_per, n_per)
                # SUBSAMPLE PAIRS, NOT SIDES, for DC. bin_pairs applied ONE
                # permutation to both sides, so X_ext_0[i] and X_ext_1[i] carry
                # the same new_size bucket -- that pairing IS the spatial
                # matching. Drawing the two halves of ext_keep independently
                # discards it, and it only shows when n_ext > n_per, i.e.
                # exactly when the ext pair is larger than the primary and
                # actually gets cut. Non-DC keeps the independent draw: there
                # is no pairing to preserve, bin_normal built the sides
                # separately.
                k_ext = np.random.choice(n_ext, n_per, replace=False)
                ext_keep = np.concatenate([
                    k_ext,
                    (k_ext if ext_dc
                     else np.random.choice(n_ext, n_per, replace=False)) + n_ext,
                ])
                X_ext = np.concatenate([X_ext_0, X_ext_1])
                y_ext = np.array([label_a] * n_ext + [label_b] * n_ext)
                X_parts.append(X_ext[ext_keep])
                y_parts.append(y_ext[ext_keep])

            # Include the primary pair once, subsampled to match the ext scale.
            # Same pairs-not-sides rule as above. When same_source the primary
            # test bins were carved out of the TRAIN pair, so the flag that
            # says whether they are paired is tr_dc, not te_dc.
            primary_dc = tr_dc if same_source else te_dc
            n_pr    = min(n_te, max_n_per) if max_n_per else n_te
            k_pr    = np.random.choice(n_te, n_pr, replace=False)
            te_keep = np.concatenate([
                k_pr,
                (k_pr if primary_dc
                 else np.random.choice(n_te, n_pr, replace=False)) + n_te,
            ])
            X_test = np.concatenate([X_te_primary[te_keep]] + X_parts)
            y_test = np.concatenate([y_te_primary[te_keep]] + y_parts)
        else:
            X_test = X_te_primary
            y_test = y_te_primary

        yield X_train, X_test, y_train, y_test


# ── DecodingAnalysis dataclass ────────────────────────────────────────────────

# Set by DecodingPipeline._run_one to the analysis currently being run, and read by
# xdata_transform callables that need to mirror load_eeg's _select_labels step.
# None outside a run. Not part of any public API -- treat it as read-only.
CURRENT_ANALYSIS = None


@dataclass
class DecodingAnalysis:
    """Declarative spec for one spatially-matched decoding analysis.

    Only `name` and `train` are required. Everything else is auto-derived
    from GROUP_NAMES / GROUP_COLORS or has a sensible default.

    Parameters
    ----------
    name : str
        Unique identifier used as RUN_DESCRIPTION and for BIDS file paths.
    train : list[str]
        Exactly two group strings defining the binary decoding axis
        (class 0 and class 1).
    ext : list[str], optional
        Additional group pairs for out-of-condition generalisation testing.
        Must be even-length; each consecutive pair becomes labels 2/3, 4/5, ...
    alternative : str
        Hypothesis direction for significance testing. "less" (default) or
        "two-sided".
    arrow_labels : list[str]
        Labels for the two directional arrows on the hyperplane plot.
        Defaults to ["Set size 1", "Set size 2"].
    plot_steps : list[str], optional
        Ordered list of plot types to produce. If None, auto-selects based
        on whether ext is present:
            no ext  → ["acc", "hyperplane"]
            with ext → ["acc", "contrasts", "hyperplane"]
        Available steps: "acc", "contrasts", "subject_grid", "hyperplane"
    sig_y_start : float
        Y position of the first significance bar. Default -2.4.
    sig_y_step : float
        Vertical spacing between significance bars. Default 0.1.
    label_overrides : dict[str, str], optional
        Override auto-derived display names for specific group strings.
    color_overrides : dict[str, str], optional
        Override auto-derived colors for specific display names.
    """

    name:            str
    train:           list
    ext:             list  = field(default_factory=list)
    alternative:     str   = "less"
    arrow_labels:    list  = field(default_factory=lambda: ["Set size 1", "Set size 2"])
    plot_steps:      list  = field(default_factory=list)   # empty = auto
    sig_y_start:     float = -2.4
    sig_y_step:      float = 0.1
    label_overrides: dict  = field(default_factory=dict)
    color_overrides: dict  = field(default_factory=dict)
    # y-axis label stem for contrast plots. Defaults to the project-wide term in
    # interpreter.CONTRAST_YLABEL ("Hyperplane Contrast") so every figure agrees; override
    # per analysis only if a panel needs a qualifier, e.g. "Load decodability".
    contrast_label:  str   = None

    # ── Derived properties ────────────────────────────────────────────────────

    @property
    def testing_groups(self) -> list:
        return self.train + self.ext

    @property
    def all_groups(self) -> list:
        return self.train + self.ext

    @property
    def active_plot_steps(self) -> list:
        """Resolve plot_steps, filling in the default if not specified.

        "contrasts" is always included now — with no ext, this plots the
        single anchor-pair contrast; with ext, it also plots each ext pair.
        """
        if self.plot_steps:
            return self.plot_steps
        return ["acc", "contrasts", "hyperplane"]

    def display_name(self, group: str) -> str:
        if group in self.label_overrides:
            return self.label_overrides[group]
        if group in GROUP_NAMES:
            return GROUP_NAMES[group]
        return " ".join(t.upper() for t in group.split("/"))

    @property
    def train_labels(self) -> list:
        return [self.display_name(g) for g in self.train]

    @property
    def ext_label_pairs(self) -> list:
        pairs = []
        for i in range(0, len(self.ext), 2):
            pairs.append((
                self.display_name(self.ext[i]),
                self.display_name(self.ext[i + 1]),
            ))
        return pairs

    @property
    def all_display_labels(self) -> list:
        labels = self.train_labels[:]
        for a, b in self.ext_label_pairs:
            labels += [a, b]
        return labels

    @property
    def classifier_labels(self) -> list:
        return list(range(len(self.all_display_labels)))

    @property
    def colors(self) -> list:
        fallback = ["#E69F00", "#56B4E9", "#F0E442", "#999999"]
        out = []
        for label in self.all_display_labels:
            if label in self.color_overrides:
                out.append(self.color_overrides[label])
            elif label in GROUP_COLORS:
                out.append(GROUP_COLORS[label])
            else:
                out.append(fallback[len(out) % len(fallback)])
        return out

    @property
    def anchor_labels(self) -> list:
        return self.train_labels

    @property
    def sig_pairs(self) -> list:
        pairs = [self.train_labels[:]]
        for a, b in self.ext_label_pairs:
            pairs.append([a, b])
        return pairs

    @property
    def sig_ys(self) -> list:
        return [
            self.sig_y_start + i * self.sig_y_step
            for i in range(len(self.sig_pairs))
        ]

    @property
    def sig_colors(self) -> list:
        return [self.colors[0]] + [
            self.colors[2 + i * 2] for i in range(len(self.ext_label_pairs))
        ]

    @property
    def contrast_pairs(self) -> list:
        """Label pairs for plot_2_contrasts: anchor pair + each ext pair."""
        return [self.train_labels] + [list(p) for p in self.ext_label_pairs]

    @property
    def contrast_colors(self) -> list:
        return [self.colors[0]] + [
            self.colors[2 + i * 2] for i in range(len(self.ext_label_pairs))
        ]

    def _assert_slot_order(self, interp):
        seen = []
        for label in interp.labels:
            if label not in seen:
                seen.append(label)
        assert seen == self.all_display_labels, (
            f"Interpreter label order mismatch.\n"
            f"  Expected: {self.all_display_labels}\n"
            f"  Got:      {seen}"
        )


# ── DecodingPipeline ──────────────────────────────────────────────────────────

class DecodingPipeline:
    """Run and plot a list of DecodingAnalysis specs.

    Parameters
    ----------
    analyses : list[DecodingAnalysis]
    beh_path : mne_bids.BIDSPath
    flags_path : mne_bids.BIDSPath
    bin_size : int
    n_folds : int
    n_perms : int
    overwrite : bool
    wrangler_kwargs : dict, optional
        Extra kwargs forwarded to mvEEG.Wrangler (e.g. t_win, t_step).
    """

    def __init__(
        self,
        analyses:        list,
        beh_path,
        flags_path,
        bin_size:        int  = 10,
        n_folds:         int  = 200,
        n_perms:         int  = 5,
        overwrite:       bool = False,
        overwrite_sig_test: bool = False,
        wrangler_kwargs: dict = None,
        sig_test:               str  = "cluster",
        sig_test_kwargs:        dict = None,
        significance_from_zero: bool = False,
        significance_between:   bool = False,   # off by default; see note at _build_interp
        plot_null:              bool = False,
        classifier_factory:     callable = None,
        xdata_transform:        callable = None,
        load_eeg_kwargs:        dict = None,
    ):
        self.analyses        = analyses
        self.beh_path        = beh_path
        self.flags_path      = flags_path
        self.bin_size        = bin_size
        self.n_folds         = n_folds
        self.n_perms         = n_perms
        self.overwrite       = overwrite
        self.overwrite_sig_test = overwrite_sig_test
        self.wrangler_kwargs = wrangler_kwargs or {}
        self.sig_test               = sig_test
        # Project default: MNE cluster permutation, 10000 permutations, one-tailed
        # where the question is "is decoding above chance" (the vs-chance and
        # vs-zero tests pass alternative="greater"; the between-contrast test
        # passes "two-sided" because that is a different question).
        #
        # The sig cache is keyed on sig_test AND a hash of these kwargs, so
        # switching test type writes new cache files rather than reusing the
        # pointwise ones. Leave overwrite_sig_test False to keep them.
        self.sig_test_kwargs        = {"n_permutations": 10000, **(sig_test_kwargs or {})}
        self.significance_from_zero = significance_from_zero
        self.significance_between   = significance_between
        self.plot_null              = plot_null
        # Optional: zero-arg callable returning a fresh sklearn classifier instance,
        # e.g. lambda: LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').
        # Defaults to None, which falls back to mvEEG.Classifier's own default
        # (LogisticRegression). Useful for spot-checking an alternative classifier
        # (e.g. shrinkage LDA for a true cross-validated LDC) without committing
        # to it pipeline-wide.
        self.classifier_factory     = classifier_factory
        # Optional: callable(Xdata, sub) -> Xdata, applied immediately after
        # load_eeg and before any matching, binning or classification. The
        # intended use is a data-quality guard for non-EEG channels loaded through
        # the same path -- see nan_interpolate_xdata, needed for pupil channels,
        # which carry NaNs wherever the eye tracker lost the pupil (blinks).
        # EEG analyses leave this as None and are entirely unaffected.
        self.xdata_transform        = xdata_transform
        # Optional: extra keyword arguments forwarded to wrangl.load_eeg. Exists
        # for time_bin=False, which hands xdata_transform data at the native
        # sampling rate so a temporal derivative can be taken before binning
        # (see Wrangler.bin_time). A transform used this way MUST return data on
        # the wrangler's self.t grid, since everything downstream assumes it.
        self.load_eeg_kwargs        = load_eeg_kwargs or {}
        self._cache          = {}   # analysis.name -> {"wrangl": ..., "interp": ...}
        self._sig_cache_dir  = Path(ROOT) / "derivatives" / "sig_test_cache"
        self._sig_cache_dir.mkdir(parents=True, exist_ok=True)

    def _sig_cache_path(self, analysis_name: str, context: str) -> Path:
        """
        Build a deterministic cache path for a given analysis + test context.
        context is a short string identifying which comparison was run
        (e.g. "acc", "hyperplane_0v1", "contrast_between").
        The filename encodes the test type and kwargs so changing either
        invalidates the cache automatically.
        """
        kwargs_hash = hashlib.md5(
            json.dumps(
                {"sig_test": self.sig_test, **self.sig_test_kwargs},
                sort_keys=True,
            ).encode()
        ).hexdigest()[:8]
        fname = f"{analysis_name}__{context}__{self.sig_test}__{kwargs_hash}.npz"
        return self._sig_cache_dir / fname

    def _cached_sig_test(self, cache_path: Path, interp, t, a, b, alternative, context_label):
        """
        Run do_significance_testing, using cached results if available and
        overwrite_sig_test is False. Saves results to cache_path after running.
        Returns (p, sig05, sig10).
        """
        from mvEEG.interpreter import Interpreter

        if not self.overwrite_sig_test and cache_path.exists():
            data  = np.load(cache_path)
            p     = data["p"]
            sig05 = data["sig05"].astype(bool)
            sig10 = data["sig10"].astype(bool) if "sig10" in data else None
            print(f"  [loaded from cache: {cache_path.name}]")
            n_sig = int(sig05.sum())
            n_tot = len(sig05)
            print(f"  Significant timepoints: {round(n_sig/n_tot*100, 2)}% ({n_sig}/{n_tot})")
            return p, sig05, sig10

        print(f"  [{context_label}]")
        p, sig05, sig10 = Interpreter.do_significance_testing(
            t, a, b,
            alternative=alternative,
            sig_test=self.sig_test,
            sig_test_kwargs=self.sig_test_kwargs,
        )
        save_kwargs = dict(p=p, sig05=sig05)
        if sig10 is not None:
            save_kwargs["sig10"] = sig10
        np.savez(cache_path, **save_kwargs)
        print(f"  [saved to cache: {cache_path.name}]")
        return p, sig05, sig10

    # ── Running ───────────────────────────────────────────────────────────────

    def run_all(self, sub_start: int = 0):
        for analysis in self.analyses:
            print(f"\n{'='*60}\n{analysis.name}\n{'='*60}")
            self._run_one(analysis, sub_start)

    def run(self, name: str, sub_start: int = 0):
        self._run_one(self._get(name), sub_start)

    def _run_one(self, analysis: DecodingAnalysis, sub_start: int = 0):
        # Published so an xdata_transform can tell which analysis is running.
        # load_eeg applies _select_labels before returning, so a transform that
        # needs to align per-trial information of its own (e.g. a blink mask built
        # from a different file) has to mirror that selection, and the selection
        # depends on this analysis's groups. Module-level rather than an instance
        # attribute so a transform shared across several pipelines can read it
        # without holding a reference to any of them.
        global CURRENT_ANALYSIS
        CURRENT_ANALYSIS = analysis

        conditions = list(CONDITION_DICT.keys())

        wrangl = mvEEG.Wrangler(
            data_dir=ROOT,
            experiment_name=EXPERIMENT_NAME,
            conditions=conditions,
            condition_dict=CONDITION_DICT,
            training_groups=analysis.train,
            testing_groups=analysis.testing_groups,
            trial_bin_size=1,
            included_subs=GOOD_SUBS,
            **{k: v for k, v in self.wrangler_kwargs.items()
               if k not in ("training_groups", "testing_groups",
                            "conditions", "condition_dict",
                            "trial_bin_size", "included_subs")},
        )

        clfr = mvEEG.Classifier(
            labels=analysis.classifier_labels,
            classifier=self.classifier_factory() if self.classifier_factory else None,
        )

        for isub in tqdm.tqdm(range(sub_start, wrangl.nsub)):
            sub = wrangl.subs[isub]

            sub_path = mne_bids.BIDSPath(
                root=ROOT,
                task=EXPERIMENT_NAME,
                subject=sub,
                datatype="classification",
                description=analysis.name,
                extension=".npy",
                check=False,
            )

            if not self.overwrite and len(sub_path.match()) > 0:
                continue

            sub_path.mkdir()

            behavior = _load_behavior(sub, self.beh_path, self.flags_path)
            behavior = _filter_behavior_to_eeg(behavior, wrangl)

            try:
                Xdata, ydata = wrangl.load_eeg(
                    isub, reject=True,
                    drop_chans_manual=BAD_CHANS.get(sub, []),
                    **self.load_eeg_kwargs,
                )
            except Exception as e:
                print(f"  sub-{sub}: load_eeg failed — {e}")
                continue

            if len(behavior) != len(ydata):
                print(
                    f"  sub-{sub}: behavior/EEG mismatch "
                    f"({len(behavior)} vs {len(ydata)}), skipping"
                )
                continue

            # Applied AFTER the alignment check, so a returned keep-mask can be
            # used to drop the same rows from Xdata, ydata and behavior together.
            # The transform may return Xdata, or (Xdata, keep_mask).
            if self.xdata_transform is not None:
                _out = self.xdata_transform(Xdata, sub)
                if isinstance(_out, tuple):
                    Xdata, _keep = _out
                    _keep = np.asarray(_keep, dtype=bool)
                    if not _keep.all():
                        if _keep.sum() == 0:
                            print(f"  sub-{sub}: no usable trials after "
                                  f"xdata_transform, skipping")
                            continue
                        Xdata   = Xdata[_keep]
                        ydata   = ydata[_keep]
                        behavior = behavior.iloc[_keep].reset_index(drop=True)
                else:
                    Xdata = _out

            _yrel  = wrangl._relabel_trials(ydata)
            _tr_dc = analysis.train[0].split('/')[0] == 'dc'
            _idx_0 = np.where(_yrel == 0)[0]
            _idx_1 = np.where(_yrel == 1)[0]
            if _tr_dc:
                _m0, _m1 = match_by_size(behavior, _idx_0, _idx_1)
                _n_pairs = len(_m0)
                print(f"  sub-{sub}: {_n_pairs} matched pairs → {_n_pairs // self.bin_size} bins")
            else:
                _n_pairs = min(len(_idx_0), len(_idx_1))
                print(f"  sub-{sub}: {_n_pairs} trials per class → {_n_pairs // self.bin_size} bins")

            all_out = []
            try:
                for _ in range(self.n_perms):
                    parallel, p_func, _ = parallel_func(
                        clfr.decode_across_time, n_jobs=-1
                    )
                    out = parallel(
                        p_func(
                            X_train=X_train, X_test=X_test,
                            y_train=y_train,  y_test=y_test,
                        )
                        for X_train, X_test, y_train, y_test in spatially_matched_folds(
                            wrangl, behavior, Xdata, ydata,
                            analysis.train, analysis.testing_groups,
                            n_folds=self.n_folds,
                            bin_size=self.bin_size,
                        )
                    )
                    all_out.append(out)
            except InsufficientTrialsError as e:
                # One unusable subject should not abort the whole run -- same
                # convention as the load_eeg / behavior-mismatch skips above.
                print(f"  sub-{sub}: skipped — {e}")
                continue

            # A fold generator can also just come up empty (e.g. every fold fell
            # below bin_size after matching). Catch it here rather than letting
            # np.stack raise 'need at least one array to stack'.
            if not all_out or any(len(perm) == 0 for perm in all_out):
                print(f"  sub-{sub}: skipped — fold generator produced no folds")
                continue

            acc, acc_shuff, conf_mat, confidence_scores = [
                np.stack([np.stack([fold[i] for fold in perm]) for perm in all_out])
                for i in range(4)
            ]

            for suffix, array in zip(
                ["accuracy", "shuffledAccuracy", "confusionMatrix",
                 "confidenceScores", "times"],
                [acc.mean(0), acc_shuff.mean(0), conf_mat.mean(0),
                 confidence_scores.mean(0), wrangl.t],
            ):
                sub_path.update(suffix=suffix)
                np.save(sub_path.fpath, array)

        self._cache[analysis.name] = {"wrangl": wrangl}

    # ── Plotting ──────────────────────────────────────────────────────────────

    def plot_all(self, **kwargs):
        for analysis in self.analyses:
            print(f"\n{'='*60}\n{analysis.name}\n{'='*60}")
            self.plot(analysis.name, **kwargs)

    def plot(self, name: str, ylim=(-2.5, 2.5), arrow_ys=(-.5, .5),
             label_text_ys=(-2.4, 1.95), contrast_ylim=None):
        # contrast_ylim is SEPARATE from ylim: ylim is the hyperplane-reveal
        # range (slot distances), contrast_ylim the contrast-panel range
        # (differences of those). They are not on the same scale, and the
        # contrast panels used to have no way to be set at all.
        analysis = self._get(name)
        interp   = self._build_interp(analysis)
        analysis._assert_slot_order(interp)

        base_sig_kwargs = dict(
            sig_test=self.sig_test,
            sig_test_kwargs=self.sig_test_kwargs,
            plot_null=self.plot_null,
        )
        contrast_sig_kwargs = dict(
            **base_sig_kwargs,
            significance_from_zero=self.significance_from_zero,
            significance_between=self.significance_between,
            ylim=contrast_ylim,
        )
        plot_kwargs = dict(
            ylim=ylim, arrow_ys=arrow_ys, label_text_ys=label_text_ys
        )

        # Build a cached sig_fn that wraps _cached_sig_test
        def sig_fn(t, a, b=0, alternative="two-sided", context="unknown"):
            cache_path = self._sig_cache_path(analysis.name, context)
            return self._cached_sig_test(cache_path, interp, t, a, b, alternative, context)

        for step in analysis.active_plot_steps:
            if step == "acc":
                _plot_acc(analysis, interp, sig_fn=sig_fn, **base_sig_kwargs)
            elif step == "contrasts":
                _plot_contrasts(analysis, interp, sig_fn=sig_fn, **contrast_sig_kwargs)
            elif step == "subject_grid":
                _plot_subject_grid(analysis, interp)
            elif step == "hyperplane":
                _plot_hyperplane_reveal(analysis, interp, sig_fn=sig_fn, **plot_kwargs, **base_sig_kwargs)
            else:
                print(f"  Unknown plot step '{step}', skipping.")

    def _build_interp(self, analysis: DecodingAnalysis):
        cache = self._cache.setdefault(analysis.name, {})
        if "interp" in cache:
            return cache["interp"]
        interp = mvEEG.Interpreter(
            data_dir=ROOT,
            experiment_name=EXPERIMENT_NAME,
            labels=analysis.all_display_labels,
            trial_phases=TRIAL_PHASES,
            subs=GOOD_SUBS,
        )
        cache["interp"] = interp
        return interp

    def _get(self, name: str) -> DecodingAnalysis:
        for a in self.analyses:
            if a.name == name:
                return a
        raise KeyError(f"No analysis named '{name}'")


# ── Individual plot functions ─────────────────────────────────────────────────

def _plot_acc(analysis: DecodingAnalysis, interp, sig_fn=None, sig_test="pointwise", sig_test_kwargs=None, plot_null=False):
    """Overall classification accuracy across time."""
    if sig_fn is None:
        # Direct call — no caching
        interp.plot_acc(
            dset=analysis.name,
            significance_testing=True,
            sig_test=sig_test,
            sig_test_kwargs=sig_test_kwargs,
            plot_null=plot_null,
        )
    else:
        # Cached path: plot without significance, then overlay sig markers manually
        ax = interp.plot_acc(dset=analysis.name, significance_testing=False)
        acc, acc_shuff, t = interp.dataset.get_data(
            analysis.name, keys=["accuracy", "shuffledAccuracy", "times"]
        )
        acc       = acc.mean(1)
        acc_shuff = acc_shuff.mean(1)
        sig_y     = 0.5 - 0.05
        p, sig05, sig10 = sig_fn(t, acc, acc_shuff, alternative="greater", context="acc")
        interp._sig_scatter(ax, t, sig05, sig10, sig_y, "tab:red", p=p, plot_null=plot_null)

    plt.title(f"{analysis.name}  —  Accuracy")
    plt.tight_layout()
    plt.show()


def _plot_contrasts(
    analysis: DecodingAnalysis,
    interp,
    sig_fn=None,
    sig_test="pointwise",
    sig_test_kwargs=None,
    significance_from_zero=False,
    significance_between=True,
    plot_null=False,
    ylim=None,
):
    """Pairwise hyperplane contrasts: one per condition pair (anchor + each ext, if any).

    `ylim=None` derives the range FROM THE DATA. It used to be hardcoded to
    [-2, 3], which was tuned to LogisticRegression accuracy-style contrasts;
    an LDA/LDC hyperplane contrast is roughly an order of magnitude smaller, so
    every trace sat flat on zero and the significance marker rows (default
    -0.5, -0.6, ...) floated far below the data. Pass an explicit (lo, hi) to
    pin it, e.g. to share one range across analyses.

    Works for single-pair (anchor-only, no ext) analyses as well as multi-pair
    (with ext) analyses. "significance_between" is only meaningful with 2+ pairs,
    so it's automatically disabled for single-pair analyses.
    """
    n_pairs = len(analysis.contrast_pairs)
    significance_between = significance_between and (n_pairs >= 2)

    pair_labels = [f"{pair[0]} vs {pair[1]}" for pair in analysis.contrast_pairs]
    ylabel = (CONTRAST_YLABEL if analysis.contrast_label is None
              else f"{analysis.contrast_label} (a.u.)")

    # ── Vertical range and marker rows ───────────────────────────────────────
    # Derived together, because the marker rows have to live in a band that the
    # range reserves for them. Done here rather than at each call site so every
    # caller gets a sensible picture without knowing the estimator's scale.
    _cs_r, _ = interp.dataset.get_data(analysis.name, keys=["confidenceScores", "times"])
    _stack = []
    for _pair in analysis.contrast_pairs:
        _pi = interp._get_pair_from_label(_pair)
        _stack.append(np.mean(_cs_r[:, :, _pi[1]] - _cs_r[:, :, _pi[0]], axis=1))
    _stack = np.asarray(_stack)                       # (n_pairs, n_subs, n_times)
    _m  = _stack.mean(1)
    _se = _stack.std(1, ddof=1) / np.sqrt(_stack.shape[1])
    _hi, _lo = float((_m + _se).max()), float((_m - _se).min())
    _span = max(_hi - _lo, 1e-9)
    if ylim is None:
        # Headroom above, and a band below deep enough for one marker row per
        # pair plus the between-contrast row when it is drawn.
        ylim = (_lo - (0.20 + 0.075 * n_pairs) * _span, _hi + 0.14 * _span)
    ylim = (float(ylim[0]), float(ylim[1]))
    _yspan = ylim[1] - ylim[0]
    # Marker rows stacked upward from just inside the bottom of the axes, and
    # the between-contrast row just inside the top. Both were absolute values
    # (-0.5 - 0.1*i, and 3.0) that only made sense on the old fixed range.
    _default_sig_ys = [ylim[0] + (0.05 + 0.055 * i) * _yspan for i in range(n_pairs)]
    _between_y = ylim[1] - 0.05 * _yspan

    if sig_fn is None:
        interp.plot_2_contrasts(
            dsets=[analysis.name] * n_pairs,
            labels=pair_labels,
            pairs=analysis.contrast_pairs,
            colors=analysis.contrast_colors,
            significance_from_zero=significance_from_zero,
            significance_between=significance_between,
            sig_test=sig_test,
            sig_test_kwargs=sig_test_kwargs,
            plot_null=plot_null,
            ylim=list(ylim),
            ylabel=ylabel,
        )
    else:
        ax = interp.plot_2_contrasts(
            dsets=[analysis.name] * n_pairs,
            labels=pair_labels,
            pairs=analysis.contrast_pairs,
            colors=analysis.contrast_colors,
            significance_from_zero=False,
            significance_between=False,
            ylim=list(ylim),
            ylabel=ylabel,
        )
        cs, t = interp.dataset.get_data(analysis.name, keys=["confidenceScores", "times"])
        sig_ys = list(getattr(analysis, "contrast_sig_ys", _default_sig_ys))

        if significance_from_zero:
            for i, (pair, color, sig_y) in enumerate(
                zip(analysis.contrast_pairs, analysis.contrast_colors, sig_ys)
            ):
                pair_idx = interp._get_pair_from_label(pair)
                contrast  = np.mean(cs[:, :, pair_idx[1]] - cs[:, :, pair_idx[0]], axis=1)
                context   = f"contrast_fromzero_{i}"
                print(f"\n  [{pair_labels[i]} vs 0]")
                p, sig05, sig10 = sig_fn(t, contrast, 0, alternative="greater", context=context)
                interp._sig_scatter(ax, t, sig05, sig10, sig_y, color, p=p, plot_null=plot_null)

        if significance_between:
            pair0_idx  = interp._get_pair_from_label(analysis.contrast_pairs[0])
            contrast_0 = np.mean(cs[:, :, pair0_idx[1]] - cs[:, :, pair0_idx[0]], axis=1)
            for i in range(1, n_pairs):
                pairi_idx  = interp._get_pair_from_label(analysis.contrast_pairs[i])
                contrast_i = np.mean(cs[:, :, pairi_idx[1]] - cs[:, :, pairi_idx[0]], axis=1)
                context    = f"contrast_between_{i}"
                print(f"\n  [between-contrast: line 0 vs line {i}]")
                p, sig05, sig10 = sig_fn(t, contrast_0, contrast_i, alternative="two-sided", context=context)
                interp._sig_scatter(ax, t, sig05, sig10, _between_y, analysis.contrast_colors[i], p=p, plot_null=plot_null)

    plt.title(f"{analysis.name}  —  Contrasts")
    plt.tight_layout()
    plt.show()


def _plot_subject_grid(analysis: DecodingAnalysis, interp):
    """Per-subject confidence score grids for each condition pair."""
    nsub       = len(GOOD_SUBS)
    all_labels = analysis.all_display_labels
    data       = interp.dataset._data_dict[analysis.name]["confidenceScores"]

    for pair in [analysis.train_labels] + [list(p) for p in analysis.ext_label_pairs]:
        idx_a = all_labels.index(pair[0])
        idx_b = all_labels.index(pair[1])

        fig, axes = plt.subplots(4, 5, figsize=(15, 10), sharey=True)
        for isub, ax in enumerate(axes.flat):
            if isub >= nsub:
                ax.set_visible(False)
                continue
            ax.plot(data[isub].mean(0)[idx_a].T, label=pair[0])
            ax.plot(data[isub].mean(0)[idx_b].T, label=pair[1])
            ax.hlines(0, *ax.get_xlim(), color="k", linewidth=0.8)
            ax.set_title(f"sub-{GOOD_SUBS[isub]}", fontsize=8)

        handles, lbls = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, lbls, loc="lower right")
        fig.suptitle(f"{analysis.name}  —  {pair[0]} vs {pair[1]}")
        plt.tight_layout()
        plt.show()


def _plot_hyperplane_reveal(
    analysis:      DecodingAnalysis,
    interp,
    ylim:          tuple = (-2.5, 2.5),
    arrow_ys:      tuple = (-.5, .5),
    label_text_ys: tuple = (-2.4, 1.95),
    sig_fn:        object = None,
    sig_test:      str   = "pointwise",
    sig_test_kwargs: dict = None,
    plot_null:     bool  = False,
):
    """Stepped hyperplane reveal: anchor only → anchor + probe 1 → ... → all."""
    anchor     = analysis.anchor_labels
    probes     = [label for pair in analysis.ext_label_pairs for label in pair]
    all_labels = analysis.all_display_labels
    all_colors = analysis.colors

    plot_sets = [anchor]
    for k in range(0, len(probes), 2):
        plot_sets.append(anchor + probes[: k + 2])

    n_steps = len(plot_sets)

    for plot_i, active_labels in enumerate(plot_sets):
        fig, ax = plt.subplots(figsize=(12, 6))
        interp.colors = [all_colors[all_labels.index(l)] for l in active_labels]

        is_last    = plot_i == n_steps - 1
        n_sig      = len(analysis.sig_pairs) if is_last else 1
        sig_pairs  = analysis.sig_pairs[:n_sig]
        sig_ys     = analysis.sig_ys[:n_sig]
        sig_colors = analysis.sig_colors[:n_sig]
        alts       = [analysis.alternative] * n_sig

        if sig_fn is None:
            interp.plot_hyperplane(
                labels=active_labels,
                dset=analysis.name,
                sig_pairs=sig_pairs,
                sig_colors=sig_colors,
                sig_ys=sig_ys,
                significance_testing=True,
                sig_test=sig_test,
                sig_test_kwargs=sig_test_kwargs,
                plot_null=plot_null,
                ylim=list(ylim),
                arrow_ys=list(arrow_ys),
                label_text_ys=list(label_text_ys),
                arrow_labels=analysis.arrow_labels,
                alternatives=alts,
                ax=ax,
            )
        else:
            interp.plot_hyperplane(
                labels=active_labels,
                dset=analysis.name,
                sig_pairs=sig_pairs,
                sig_colors=sig_colors,
                sig_ys=sig_ys,
                significance_testing=False,
                ylim=list(ylim),
                arrow_ys=list(arrow_ys),
                label_text_ys=list(label_text_ys),
                arrow_labels=analysis.arrow_labels,
                alternatives=alts,
                ax=ax,
            )
            # Overlay significance markers using cached sig_fn
            cs, t = interp.dataset.get_data(analysis.name, keys=["confidenceScores", "times"])
            cs = cs.mean(1)
            for pair, alt, color, y in zip(sig_pairs, alts, sig_colors, sig_ys):
                pair_idx  = interp._get_pair_from_label(pair)
                context   = f"hyperplane_{pair_idx[0]}v{pair_idx[1]}_step{plot_i}"
                pair_lbl  = [interp.labels[pair_idx[0]], interp.labels[pair_idx[1]]]
                print(f"\n  [{pair_lbl[0]} vs {pair_lbl[1]}, alternative={alt}]")
                p, sig05, sig10 = sig_fn(t, cs[:, pair_idx[0]], cs[:, pair_idx[1]],
                                         alternative=alt, context=context)
                interp._sig_scatter(ax, t, sig05, sig10, y, color, p=p, plot_null=plot_null)

        plt.title(f"{analysis.name}  —  Hyperplane step {plot_i + 1}/{n_steps}")
        plt.tight_layout()
        plt.show()
