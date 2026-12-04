"""
quartet_folds
=============
Disjoint, condition-matched fold construction for BODHI decoding analyses.

Extracted verbatim from `disjoint_cross_decode_8020.ipynb` so that the three
places needing this logic (that notebook, `run_all_calculations.ipynb` section
1.8, and `generalization_matrix.ipynb`) share one implementation instead of
three copies that drift.

The core guarantee: within an extent bucket, one trial is drawn from each of the
four (set size x effort) cells to form a *quartet*, and each quartet goes wholly
to train or wholly to test. Because every quartet contributes exactly one trial
to each cell, pooling either axis is automatically balanced and the two classes
have identical extent composition. Train and test are therefore disjoint for
BOTH axes simultaneously, which is what makes cross-axis generalization
interpretable rather than trivially inflated by shared trials.

Dot cloud trials use the extent-bucket layer (`build_quartet_folds_split`),
since total angular extent is partly diagnostic of set size. Conjunction trials
have no such confound, so `build_conj_folds_split` applies the same
quartet-style cell structure WITHOUT the bucket layer, which retains far more
trials per subject (every cell is equalised only to the smallest cell, not to a
per-bucket minimum).

TEST_FRAC is the fraction of quartets (or of each conjunction cell) held out for
testing. 0.2 matches the same_source branch of
`mvEEG.spatial_decoding.spatially_matched_folds`, and therefore every other
analysis in the project.
"""

import numpy as np

SIZE_BUCKETS = ['XS', 'S', 'SM', 'M', 'ML', 'L', 'XL', 'XXL']   # never merged
TEST_FRAC = 0.2


def build_quartet_folds_split(dc, size_buckets=SIZE_BUCKETS, test_frac=TEST_FRAC, seed=None):
    """Disjoint, size-matched train/test index sets from one subject's dc/adjacent
    behavior, allocated `test_frac` to test instead of the 50/50 alternation used by
    build_quartet_folds in disjoint_cross_decode_test.ipynb.

    Expects behavior already filtered to dc/adjacent trials with
    new_size / new_set_size / new_largeChg intact -- exactly what
    _load_behavior + _filter_behavior_to_eeg produce, same as the 50/50 version.

    Returns:
        train_idx, test_idx : dict[(set_size, effort_label)] -> np.ndarray of dc
            row indices (positions into `dc`, valid for dc.iloc[...] / Xdata row
            indexing once EEG rows are aligned to `dc` the same way).
        quartets_per_bucket : dict[size_bucket] -> int, 0 means dropped, not merged.
        test_per_bucket     : dict[size_bucket] -> int, realised test allocation,
            for checking that the largest-remainder carry did what it should.
    """
    rng = np.random.default_rng(seed)

    # Restrict to DOT CLOUD rows explicitly. Conjunction rows are already excluded
    # incidentally, because _add_trial_columns leaves new_set_size / new_largeChg /
    # new_size as NaN for them and none of the cell filters below match NaN. Doing
    # it explicitly anyway, so the guarantee does not depend on that coincidence --
    # the mirror-image assumption is what broke build_conj_folds_split.
    # No reset_index: returned values index into Xdata.
    if "new_dotcloud" in dc.columns:
        dc = dc[dc["new_dotcloud"] == 1].copy()
    else:
        _te = dc["trial_exp"].astype(str)
        dc = dc[_te.str.startswith("ss1_") | _te.str.startswith("ss2_")].copy()
    if len(dc) == 0:
        raise ValueError(
            "build_quartet_folds_split received no dot cloud trials. Check that the "
            "behavior frame passed in actually contains dc conditions."
        )

    cells = {}
    for ss in [1, 2]:
        for chg, chg_label in [(1, 'Easy'), (0, 'Hard')]:
            cells[(ss, chg_label)] = dc.index[
                (dc['new_set_size'] == ss) & (dc['new_largeChg'] == chg)
            ].to_numpy()

    train_idx = {k: [] for k in cells}
    test_idx  = {k: [] for k in cells}
    quartets_per_bucket, test_per_bucket = {}, {}

    # Largest-remainder carry: fractional test quota left over from one bucket is
    # spent on the next, so the realised split converges to test_frac overall
    # instead of rounding down in every bucket. Generalises the 50/50 version's
    # `parity` flip, which is this same mechanism at test_frac = 0.5.
    carry = 0.0

    # Shuffled bucket order so the rounded-up quota isn't always spent on the same
    # buckets -- see the markdown above.
    for size in [str(s) for s in rng.permutation(list(size_buckets))]:
        bucket_cell_idx = {
            k: v[dc.loc[v, 'new_size'].to_numpy() == size] for k, v in cells.items()
        }
        n_quartet = min(len(v) for v in bucket_cell_idx.values())
        quartets_per_bucket[size] = n_quartet
        test_per_bucket[size] = 0
        if n_quartet == 0:
            continue   # bucket contributes nothing for this subject; skipped, not merged

        # Sample each cell down to n_quartet and pair index-for-index into quartets
        sampled = {}
        for k, v in bucket_cell_idx.items():
            v = v.copy()
            rng.shuffle(v)
            sampled[k] = v[:n_quartet]
        quartets = [tuple(sampled[k][i] for k in cells) for i in range(n_quartet)]

        # Proportional allocation with carry. Clamped so a bucket can never send
        # every quartet to test (that would leave the bucket contributing nothing
        # to training while still consuming its trials).
        quota  = n_quartet * test_frac + carry
        n_test = int(np.floor(quota + 1e-9))
        n_test = max(0, min(n_test, n_quartet - 1)) if n_quartet > 1 else 0
        carry  = quota - n_test
        test_per_bucket[size] = n_test

        order = rng.permutation(n_quartet)
        for pos, qi in enumerate(order):
            side = test_idx if pos < n_test else train_idx
            for k, trial_idx in zip(cells, quartets[qi]):
                side[k].append(trial_idx)

    # Disjoint by construction (every quartet went to exactly one side); both sides
    # drawn from the same per-bucket quartet stream, so extent composition matches
    # in expectation across folds.
    train_idx = {k: np.array(v, dtype=int) for k, v in train_idx.items()}
    test_idx  = {k: np.array(v, dtype=int) for k, v in test_idx.items()}
    return train_idx, test_idx, quartets_per_bucket, test_per_bucket


def build_conj_folds_split(conj, test_frac=TEST_FRAC, seed=None):
    """Conj equivalent of build_quartet_folds_split, minus the size-bucket layer --
    no cloud-extent confound exists for conjunction trials. Stratify into the 4
    (set_size, effort) cells, equalise to the smallest cell, split each at
    test_frac. Train/test are disjoint and every cell contributes equally to both
    sides, same balance guarantee as the dc quartet folds.

    Returns train_idx, test_idx, quartets_per_bucket, test_per_bucket -- the last
    two as single-key dicts so the return shape matches build_quartet_folds_split
    and the diagnostic/dispatch code can treat both builders uniformly.
    """
    rng = np.random.default_rng(seed)

    # Restrict to CONJUNCTION rows before deriving any labels.
    #
    # This guard is load-bearing. The label rules below are pattern matches on
    # trial_exp, and dot cloud strings satisfy them by accident: 'ss1_M_largeChg'
    # does not start with 'any_' (so it would be labelled Easy) and does contain
    # 'ss1' (so it would be labelled set size 1). Handed a frame containing both
    # tasks -- which is exactly what a cross-task analysis produces -- every dot
    # cloud trial lands in a conjunction Easy cell, leaving the Easy class ~60%
    # dot cloud and the Hard class 0%. The classifier then separates TASK rather
    # than effort, which shows up as an enormous evoked transient on the trained
    # axis. Found the hard way; do not remove.
    #
    # No reset_index: the returned values index into Xdata, which is row-aligned
    # with the frame as passed in.
    _te_all = conj["trial_exp"].astype(str)
    _is_conj = ~(_te_all.str.startswith("ss1_") | _te_all.str.startswith("ss2_"))
    if "new_dotcloud" in conj.columns:
        _is_conj &= conj["new_dotcloud"] == 0
    conj = conj[_is_conj].copy()
    if len(conj) == 0:
        raise ValueError(
            "build_conj_folds_split received no conjunction trials. Check that the "
            "behavior frame passed in actually contains conj conditions."
        )

    if "new_conj_set_size" not in conj.columns or "new_conj_effort" not in conj.columns:
        te = conj["trial_exp"].astype(str)
        conj["new_conj_effort"] = np.where(te.str.startswith("any_"), 0.0, 1.0)      # 1=Easy, 0=Hard
        conj["new_conj_set_size"] = np.where(
            te.str.contains("ss1"), 1.0, np.where(te.str.contains("ss2"), 2.0, np.nan)
        )

    cells = {}
    for ss in [1, 2]:
        for eff, eff_label in [(1, "Easy"), (0, "Hard")]:
            cells[(ss, eff_label)] = conj.index[
                (conj["new_conj_set_size"] == ss) & (conj["new_conj_effort"] == eff)
            ].to_numpy()

    n_min  = min(len(v) for v in cells.values())
    n_test = int(round(n_min * test_frac))
    n_test = max(0, min(n_test, n_min - 1)) if n_min > 1 else 0

    train_idx, test_idx = {}, {}
    for k, idx in cells.items():
        idx = idx.copy()
        rng.shuffle(idx)
        test_idx[k]  = idx[:n_test]
        train_idx[k] = idx[n_test:n_min]

    return train_idx, test_idx, {"conj": n_min}, {"conj": n_test}


def get_decode_labels(train_idx, test_idx, decode='set_size'):
    """Pool one set of quartet-based folds into whichever contrast is being
    decoded. `decode` is 'set_size' (SS1 vs SS2, effort balanced) or 'effort'
    (Easy vs Hard, set size balanced). Identical to the 50/50 notebook's version.
    """
    if decode == 'set_size':
        train_pos = np.concatenate([train_idx[(1, 'Easy')], train_idx[(1, 'Hard')]])   # SS1
        train_neg = np.concatenate([train_idx[(2, 'Easy')], train_idx[(2, 'Hard')]])   # SS2
        test_pos  = np.concatenate([test_idx[(1, 'Easy')],  test_idx[(1, 'Hard')]])
        test_neg  = np.concatenate([test_idx[(2, 'Easy')],  test_idx[(2, 'Hard')]])
    elif decode == 'effort':
        train_pos = np.concatenate([train_idx[(1, 'Easy')], train_idx[(2, 'Easy')]])   # Easy
        train_neg = np.concatenate([train_idx[(1, 'Hard')], train_idx[(2, 'Hard')]])   # Hard
        test_pos  = np.concatenate([test_idx[(1, 'Easy')],  test_idx[(2, 'Easy')]])
        test_neg  = np.concatenate([test_idx[(1, 'Hard')],  test_idx[(2, 'Hard')]])
    else:
        raise ValueError(f"decode must be 'set_size' or 'effort', got {decode!r}")
    return train_pos, train_neg, test_pos, test_neg


def _cross_fold_core(behavior, Xdata, fold_builder, primary_decode, ext_decode,
                     n_folds, bin_size, skip_log=None):
    """Shared body for all 4 cross-decode directions. One fold_builder call per fold
    (build_quartet_folds_split for dc, build_conj_folds_split for conj -- both return
    train_idx/test_idx keyed identically, so this works unchanged on either), then
    get_decode_labels pools the SAME test half two ways: once by primary_decode
    (labels 0/1, the trained axis) and once by ext_decode (labels 2/3, the
    cross-decoded axis).

    Unchanged from the 50/50 notebook apart from `skip_log`, which counts folds
    dropped for want of bins. At TEST_FRAC = 0.2 the test side is roughly 3-4 bins,
    so a subject near the edge can drop folds -- silently, in the original. Counting
    them makes that visible.
    """
    from mvEEG.spatial_decoding import bin_pairs   # imported lazily so the fold
        # builders above stay usable without the full mvEEG dependency chain

    for i in range(n_folds):
        train_idx, test_idx, *_ = fold_builder(behavior, seed=i)

        train_pos, train_neg, test_prim_pos, test_prim_neg = get_decode_labels(
            train_idx, test_idx, decode=primary_decode
        )
        X_tr_pos, X_tr_neg, n_tr = bin_pairs(Xdata, train_pos, train_neg, bin_size)
        if n_tr == 0:
            if skip_log is not None:
                skip_log["no_train_bins"] += 1
            continue
        X_train = np.concatenate([X_tr_pos, X_tr_neg])
        y_train = np.array([0] * n_tr + [1] * n_tr)

        X_te_prim_pos, X_te_prim_neg, n_te_primary = bin_pairs(
            Xdata, test_prim_pos, test_prim_neg, bin_size
        )

        # ext test (labels 2/3): the SAME test half, pooled by the other axis
        # -- this is the actual cross-decode.
        _, _, test_ext_pos, test_ext_neg = get_decode_labels(
            train_idx, test_idx, decode=ext_decode
        )
        X_te_ext_pos, X_te_ext_neg, n_te_ext = bin_pairs(
            Xdata, test_ext_pos, test_ext_neg, bin_size
        )

        if n_te_primary == 0 or n_te_ext == 0:
            if skip_log is not None:
                skip_log["no_test_bins"] += 1
            continue

        X_test = np.concatenate([X_te_prim_pos, X_te_prim_neg, X_te_ext_pos, X_te_ext_neg])
        y_test = np.array(
            [0] * n_te_primary + [1] * n_te_primary + [2] * n_te_ext + [3] * n_te_ext
        )
        if skip_log is not None:
            skip_log["kept"] += 1
        yield X_train, X_test, y_train, y_test
