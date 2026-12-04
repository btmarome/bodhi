"""Fold construction for the trained-axis generalization matrix.

Extracted VERBATIM from analysis_code/decoding/generalization_matrix.ipynb cells 4
and 5 so that the EEG and pupil versions of the matrix cannot drift apart. Nothing
here is modality-specific: labels come from `behavior` columns and binning operates
on whatever channels the Wrangler was told to keep, so the same fold generator
serves both. The only per-modality differences live in the notebooks, in
`dropped_chans` and `xdata_transform`.

Usage, in both notebooks:

    import mvEEG.spatial_decoding as sd
    from matrix_folds import matrix_matched_folds, set_groups_to_name, FOLD_SKIP_LOG

    set_groups_to_name({(tuple(a.train), tuple(a.testing_groups)): a.name
                        for a in MATRIX_ANALYSES})
    _original = sd.spatially_matched_folds
    sd.spatially_matched_folds = matrix_matched_folds
    ...run...
    sd.spatially_matched_folds = _original
"""

import numpy as np
from functools import partial

from .spatial_decoding import bin_pairs
from .quartet_folds import (
    TEST_FRAC,
    build_quartet_folds_split,
    build_conj_folds_split,
    get_decode_labels,
)


def _pool_and_bin(Xdata, idx_pos, idx_neg, bin_size, matched):
    """Bin one label pair. `matched` selects paired binning (dot cloud, where the two
    sides are extent-matched quartet-for-quartet) vs independent binning (conjunction,
    where there is no pairing to preserve).
    """
    if matched:
        return bin_pairs(Xdata, idx_pos, idx_neg, bin_size)
    n = min(len(idx_pos), len(idx_neg)) // bin_size
    if n == 0:
        return None, None, 0
    p = np.random.permutation(len(idx_pos))[: n * bin_size]
    q = np.random.permutation(len(idx_neg))[: n * bin_size]
    shape = (n, bin_size, Xdata.shape[1], Xdata.shape[2])
    return (Xdata[idx_pos[p]].reshape(shape).mean(1),
            Xdata[idx_neg[q]].reshape(shape).mean(1), n)


def _matrix_fold_core(behavior, Xdata, train_task, primary_decode,
                      n_folds, bin_size, skip_log=None):
    """One trained axis, three projections onto it.

    train_task     : 'dc' or 'conj' -- which task the hyperplane is fit on
    primary_decode : 'set_size' or 'effort' -- which axis is trained

    Labels:
        0/1  trained axis            (held-out test half of the training task)
        2/3  same task, other axis   (the SAME test half, pooled the other way)
        4/5  other task, set_size    (independent trials, no holdout needed)
        6/7  other task, effort      (the same other-task trials, pooled the other way)
    """
    other_decode = 'effort' if primary_decode == 'set_size' else 'set_size'
    tr_builder = (partial(build_quartet_folds_split, test_frac=TEST_FRAC)
                  if train_task == 'dc' else
                  partial(build_conj_folds_split, test_frac=TEST_FRAC))
    # Cross-task side: no holdout required (physically disjoint trials), so ask the
    # builder for a 50/50 split and use both halves as one test pool.
    ot_builder = (partial(build_conj_folds_split, test_frac=0.5)
                  if train_task == 'dc' else
                  partial(build_quartet_folds_split, test_frac=0.5))
    tr_matched = train_task == 'dc'     # dot cloud sides are extent-paired
    ot_matched = train_task != 'dc'

    for i in range(n_folds):
        tr_idx, te_idx, *_ = tr_builder(behavior, seed=i)

        # -- trained axis (labels 0/1) -------------------------------------------
        a, b, c, d = get_decode_labels(tr_idx, te_idx, decode=primary_decode)
        X_tr_p, X_tr_n, n_tr = _pool_and_bin(Xdata, a, b, bin_size, tr_matched)
        if n_tr == 0:
            if skip_log is not None: skip_log['no_train_bins'] += 1
            continue
        X_train = np.concatenate([X_tr_p, X_tr_n])
        y_train = np.array([0] * n_tr + [1] * n_tr)

        X_p0, X_n0, n0 = _pool_and_bin(Xdata, c, d, bin_size, tr_matched)

        # -- same task, other axis (labels 2/3): identical test trials ------------
        _, _, e, f = get_decode_labels(tr_idx, te_idx, decode=other_decode)
        X_p1, X_n1, n1 = _pool_and_bin(Xdata, e, f, bin_size, tr_matched)

        # -- other task, both axes (labels 4/5 and 6/7) --------------------------
        o_tr, o_te, *_ = ot_builder(behavior, seed=i)
        o_all = {k: np.concatenate([o_tr[k], o_te[k]]) for k in o_tr}
        g, h, _, _ = get_decode_labels(o_all, o_all, decode='set_size')
        X_p2, X_n2, n2 = _pool_and_bin(Xdata, g, h, bin_size, ot_matched)
        j, k, _, _ = get_decode_labels(o_all, o_all, decode='effort')
        X_p3, X_n3, n3 = _pool_and_bin(Xdata, j, k, bin_size, ot_matched)

        if min(n0, n1, n2, n3) == 0:
            if skip_log is not None: skip_log['no_test_bins'] += 1
            continue

        # Equalise the four pairs so none dominates the confidence distribution.
        #
        # SUBSAMPLE PAIRS, NOT SIDES, wherever the sides are paired. Dot cloud
        # rows arrive here matched position-for-position: bin_pairs applied ONE
        # permutation to both index arrays, so Xp[i] and Xn[i] carry the same
        # extent bucket. Drawing keep_p and keep_n independently -- which this
        # used to do -- throws that away.
        #
        # It only bites when a slot is bigger than n_per and actually gets cut.
        # For a dc-TRAINED analysis the dc slots are the held-out ones, they are
        # the smallest, they set n_per, so choice(n, n) is a reshuffle and the
        # set is unchanged. For a conj-TRAINED analysis the dc slots are the
        # CROSS-TASK ones, drawn from the full dc pool, and they get cut hard.
        # Measured on synthetic behavior with the extent bucket encoded as a
        # one-hot pattern: worst per-fold mismatch in bucket proportion was
        # 0.18-0.23 for conj-trained slots 2/3 before this change and 0.0000
        # after, at both bin_size 1 and 10. The old behaviour was unbiased
        # (max |z| = 1.9 over 1200 fold-slots) so it added variance rather than
        # a confound, but total angular extent is partly diagnostic of set size
        # -- which is the whole reason the quartet layer exists -- so leaving an
        # unmatched dc path in was not defensible.
        #
        # Conjunction keeps its independent draw: there is no pairing to
        # preserve there, and _pool_and_bin built those sides independently.
        n_per = min(n0, n1, n2, n3)
        # Slots 0/1 are the trained task and 2/3 the other task, so the matched
        # flags line up with the pair list below in that order.
        slot_matched = [tr_matched, tr_matched, ot_matched, ot_matched]
        parts, labels = [], []
        for slot, (Xp, Xn, n) in enumerate([(X_p0, X_n0, n0), (X_p1, X_n1, n1),
                                            (X_p2, X_n2, n2), (X_p3, X_n3, n3)]):
            keep_p = np.random.choice(n, n_per, replace=False)
            keep_n = (keep_p if slot_matched[slot]
                      else np.random.choice(n, n_per, replace=False))
            parts += [Xp[keep_p], Xn[keep_n]]
            labels += [2 * slot] * n_per + [2 * slot + 1] * n_per

        if skip_log is not None: skip_log['kept'] += 1
        yield X_train, np.concatenate(parts), y_train, np.array(labels)


# (train_task, primary_decode) per analysis name -- the dispatcher reads this rather
# than the group strings, since four analyses share one monkey-patch target.
MATRIX_CONFIGS = {
    "MatrixDotcloudLoadTrained":  ('dc',   'set_size'),
    "MatrixDotcloudEffortTrained":('dc',   'effort'),
    "MatrixConjLoadTrained":      ('conj', 'set_size'),
    "MatrixConjEffortTrained":    ('conj', 'effort'),
}

# Resolved (training_groups, testing_groups) -> analysis name, filled in below.
_GROUPS_TO_NAME = {}
FOLD_SKIP_LOG = {}


def matrix_matched_folds(wrangl, behavior, Xdata, ydata, training_groups,
                         testing_groups, n_folds=200, bin_size=10):
    """Drop-in replacement for spatial_decoding.spatially_matched_folds.

    wrangl/ydata are accepted for call-signature compatibility only; all labels are
    derived from `behavior` columns, never from the Wrangler's ydata (which has
    scrambled label *values* whenever same-family train+ext groups are combined in
    one call -- inclusion depends only on group_dict keys, which stay correct).
    """
    key = (tuple(training_groups), tuple(testing_groups))
    name = _GROUPS_TO_NAME.get(key)
    if name is None:
        raise NotImplementedError(
            f"no matrix config for train={training_groups}, test={testing_groups}"
        )
    train_task, primary_decode = MATRIX_CONFIGS[name]
    skip_log = FOLD_SKIP_LOG.setdefault(name, {'kept': 0, 'no_train_bins': 0, 'no_test_bins': 0})
    yield from _matrix_fold_core(behavior, Xdata, train_task, primary_decode,
                                n_folds, bin_size, skip_log=skip_log)

def set_groups_to_name(mapping):
    """Register (training_groups, testing_groups) -> analysis name.

    Kept as a setter rather than a module constant because the analysis names differ
    between the EEG notebook ("Matrix...") and the pupil one ("PupilMatrix..."),
    while the fold logic does not.
    """
    _GROUPS_TO_NAME.clear()
    _GROUPS_TO_NAME.update(mapping)
    return _GROUPS_TO_NAME


def register_configs(mapping):
    """Register analysis name -> (train_task, primary_decode)."""
    MATRIX_CONFIGS.clear()
    MATRIX_CONFIGS.update(mapping)
    return MATRIX_CONFIGS


def check_fold_disjointness(behavior, configs=None, n_seeds=6, verbose=True):
    """Assert that no trial appears in both the training set and any test slot.

    The guarantee this checks is the one the whole matrix rests on: the trained axis
    is fit on one set of trials and every projection is read from trials it never
    saw. Three separate mechanisms deliver it, and this walks all three:

      slots 0/1  the held-out half of the training task, from the same
                 train/test split that produced the training set
      slots 2/3  the SAME held-out trials, pooled by the other axis instead --
                 identical trials by design, which is why a difference between
                 slots 0/1 and 2/3 cannot come from a difference in trials
      slots 4/5  the other task entirely, so disjoint by construction
      and 6/7

    configs defaults to all four (train_task, primary_decode) combinations. Returns
    the number of (training set, test slot) pairs checked.
    """
    if configs is None:
        configs = [('dc', 'set_size'), ('dc', 'effort'),
                   ('conj', 'set_size'), ('conj', 'effort')]
    checked = 0
    for train_task, primary in configs:
        other = 'effort' if primary == 'set_size' else 'set_size'
        tr_b = (partial(build_quartet_folds_split, test_frac=TEST_FRAC)
                if train_task == 'dc' else
                partial(build_conj_folds_split, test_frac=TEST_FRAC))
        ot_b = (partial(build_conj_folds_split, test_frac=0.5) if train_task == 'dc'
                else partial(build_quartet_folds_split, test_frac=0.5))
        for seed in range(n_seeds):
            tr_idx, te_idx, *_ = tr_b(behavior, seed=seed)
            a, b, c, d = get_decode_labels(tr_idx, te_idx, decode=primary)
            _, _, e, f = get_decode_labels(tr_idx, te_idx, decode=other)
            o_tr, o_te, *_ = ot_b(behavior, seed=seed)
            o_all = {k: np.concatenate([o_tr[k], o_te[k]]) for k in o_tr}
            g, h, _, _ = get_decode_labels(o_all, o_all, decode='set_size')
            j, k, _, _ = get_decode_labels(o_all, o_all, decode='effort')

            train = set(np.concatenate([a, b]).tolist())
            slots = {
                "0/1 trained axis":          set(np.concatenate([c, d]).tolist()),
                "2/3 same task, other axis": set(np.concatenate([e, f]).tolist()),
                "4/5 other task, load":      set(np.concatenate([g, h]).tolist()),
                "6/7 other task, effort":    set(np.concatenate([j, k]).tolist()),
            }
            for label, s in slots.items():
                shared = train & s
                assert not shared, (
                    f"{train_task}/{primary} seed={seed}: {len(shared)} trials appear "
                    f"in both the training set and slots {label}"
                )
                checked += 1
            assert slots["0/1 trained axis"] == slots["2/3 same task, other axis"], (
                f"{train_task}/{primary} seed={seed}: slots 0/1 and 2/3 are not the "
                f"same trials, so the two are not matched on the trials that produced them"
            )
    if verbose:
        print(f"no train/test leakage: {checked} (training set, test slot) pairs "
              f"checked across {len(configs)} configs x {n_seeds} seeds; "
              f"slots 0/1 and 2/3 are the identical trial set in every fold")
    return checked
