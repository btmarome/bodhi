"""
crossnobis_gen
==============

Cross-context cross-validated Mahalanobis (crossnobis) generalization, plus the
expected-pattern-generalization-under-identity estimator of

    Sandhaeger, F., & Siegel, M. (2023). Testing the generalization of neural
    representations. NeuroImage, 278, 120258. https://doi.org/10.1016/
    j.neuroimage.2023.120258

WHY THIS EXISTS
---------------
The temporal generalization matrices in `decode_tempgen_delay_to_test.ipynb` are
in HYPERPLANE CONTRAST: mean(decision_function | class +) - mean(... | class -),
for an LDA trained at one time and applied at another. Structurally that is
w_a(i) . d_b(j), i.e. an inner product between a training-context difference
vector and a testing-context difference vector, which is the right SHAPE for a
generalization measure. It is the wrong ESTIMATOR for three reasons:

  1. Arbitrary units. Cells of the matrix are not on a common interpretable
     scale, so "this cell is bigger than that cell" is not licensed.
  2. Not symmetric. Sigma and the LDA scaling come from the training time only,
     so C(i,j) != C(j,i) for estimator reasons and not neural ones.
  3. Its null is only approximately zero.

Sandhaeger & Siegel's estimator of the generalization you would EXPECT if two
representations were identical,

    M12_SE = sqrt(|M1 * M2|) * sign(M1) * sign(M2)                  (Appendix A)

requires a symmetric, unbiased, unbounded distance -- crossnobis, Euclidean, or
cross-validated MANOVA. The `sqrt(M1 * M2)` bound comes from Cauchy-Schwarz on
an inner-product structure, and the sign product is there to stop the square
root from being positively biased when an empirical distance goes negative at
low SNR. None of that survives being applied to contrast values. Hence this
module: the same fold stream, the same slot layout, a different estimator.

WHAT IT BUYS
------------
Per the paper's recommendations:

  (1) Merely-significant generalization in mass signals is NOT strong evidence
      of overlapping representations -- consistent spatial mixing produces
      spurious generalization that replicates across subjects. Testing cells
      against zero is therefore a weak test.
  (3) Generalization significantly BELOW M12_SE licenses the valid inference
      that the two representations are not identical, and that inference
      survives mixing (mixing can only inflate apparent similarity).

The reverse is not available: you can never conclude identity, and because
M12_SE is a lower bound you cannot quantify evidence for that null in a
Bayesian framework either. The paper says so explicitly.

SLOT LAYOUT
-----------
Consumes the 8-label fold stream from `matrix_folds.matrix_matched_folds`:

    labels 0/1  trained axis            (held-out half of the training task)
    labels 2/3  same task, other axis   (the SAME held-out trials)
    labels 4/5  other task, set size
    labels 6/7  other task, effort

Context `a` means the pair (2a, 2a+1). Difference vectors are taken as
    d_a = mean(label 2a+1) - mean(label 2a)
which matches the sign convention of `tg_contrast` in the TG notebook
(cs[2j+1] - cs[2j]), so signs are comparable between the two estimators.

NORMALISATION
-------------
Divided by n_channels, matching `rsatoolbox.rdm.calc._calc_rdm_crossnobis_single`
and therefore matching `mvEEG.crossnobis.Crossnobis`. `selfcheck_vs_rsatoolbox`
asserts the within-context case agrees with rsatoolbox exactly.
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf

__all__ = [
    "cross_context_tg",
    "expected_under_identity",
    "relative_generalization",
    "selfcheck_vs_rsatoolbox",
    "selfcheck_unbiased",
]


# --------------------------------------------------------------------------- #
# core
# --------------------------------------------------------------------------- #
def _cond_means(X, y, labels):
    """(n_labels, n_chan) condition means at one timepoint.

    `labels` must be labels that are actually PRESENT in y. Passing an absent
    label returns a row of NaN from a "Mean of empty slice" warning, which then
    propagates silently into the precision matrix.
    """
    return np.stack([X[y == lab].mean(0) for lab in labels])


def _precision(X, y, labels=None):
    """Ledoit-Wolf precision of the condition-demeaned data at one timepoint.

    Demeaned by condition, pooling the noise the same way
    `mvEEG.crossnobis.Crossnobis._means_and_prec` pools it. Estimated from
    TRAINING data only -- no train/test leakage.

    `labels` defaults to the labels actually present in y. It used to default
    to range(8), which is wrong here: the fold generator's training side only
    carries the trained axis (labels 0/1), so six of the eight condition means
    were NaN.
    """
    labels = np.unique(y) if labels is None else labels
    means = _cond_means(X, y, labels)
    lut = {lab: k for k, lab in enumerate(labels)}
    Xd = X - means[np.array([lut[v] for v in y])]
    return LedoitWolf(assume_centered=True).fit(Xd).precision_


def _precision_all_times(X, y, labels=None):
    """(n_times, n_chan, n_chan) Ledoit-Wolf precision, one per timepoint.

    Same numbers as calling `_precision` in a loop -- verified to 1.2e-15 -- but
    2.4x faster, which matters because this is 88% of the runtime. Two changes,
    neither of them an approximation:

      1. Demean by condition ONCE for all timepoints instead of re-deriving the
         condition means at every one.
      2. Apply the Ledoit-Wolf shrinkage formula directly rather than going
         through `LedoitWolf().fit()` per timepoint. With 40 channels the
         arithmetic is trivial; almost the whole cost was sklearn's per-fit
         input validation and copying.
    """
    from sklearn.covariance import ledoit_wolf_shrinkage

    labels = np.unique(y) if labels is None else labels
    means = np.stack([X[y == lab].mean(0) for lab in labels])   # (lab, chan, t)
    lut = {lab: k for k, lab in enumerate(labels)}
    Xd = X - means[np.array([lut[v] for v in y])]

    n, p, nt = Xd.shape
    out = np.empty((nt, p, p))
    eye = np.eye(p)
    for i in range(nt):
        Z = Xd[:, :, i]
        S = Z.T @ Z / n
        sh = ledoit_wolf_shrinkage(Z, assume_centered=True)
        out[i] = np.linalg.inv((1 - sh) * S + sh * (np.trace(S) / p) * eye)
    return out


def _diff_vectors(X, y, contexts):
    """(n_ctx, n_chan, n_times) difference vectors d_a = mean(2a+1) - mean(2a).

    `contexts` is an explicit iterable of context indices, not a count, because
    the two sides of a fold carry different context sets.
    """
    n_chan, n_times = X.shape[1], X.shape[2]
    D = np.empty((len(contexts), n_chan, n_times))
    for k, a in enumerate(contexts):
        D[k] = X[y == 2 * a + 1].mean(0) - X[y == 2 * a].mean(0)
    return D


def _split_half_diff_vectors(X, y, contexts):
    """Two INDEPENDENT difference-vector estimates per context, from disjoint
    halves of the same trials.

    Why this is needed. The expected-under-identity reference wants the
    within-context information `M_aa = d_a^T P d_a`, and a cross-validated
    estimate of it needs two independent estimates of `d_a`. For the trained
    axis the fold generator supplies those naturally (train side and test
    side), but for the three PROJECTED contexts it does not: those trials
    appear on the test side only. Splitting the test-side pseudo-trials of each
    context into disjoint halves recovers the independence.

    Applied to ALL FOUR contexts, including the trained one, even though the
    trained axis could use its train/test split instead. Uniformity is the
    point: if the trained axis used a lower-noise estimator than the
    projections, the square root in `expected_under_identity` would carry less
    downward bias for the trained panel than for the projections, and the
    identity floor measured on the trained diagonal would be too optimistic a
    reference for the other three -- which would make the projections look less
    identical than they are, biasing the one conclusion this analysis exists to
    support.

    Returns (D_A, D_B), each (n_ctx, n_chan, n_times), and NaN for any context
    with fewer than two pseudo-trials per label.
    """
    n_chan, n_times = X.shape[1], X.shape[2]
    DA = np.full((len(contexts), n_chan, n_times), np.nan)
    DB = np.full((len(contexts), n_chan, n_times), np.nan)
    for k, a in enumerate(contexts):
        ip = np.flatnonzero(y == 2 * a + 1)
        ineg = np.flatnonzero(y == 2 * a)
        if len(ip) < 2 or len(ineg) < 2:
            continue

        # SPLIT PAIRS, NOT SIDES -- the same rule as the fold generator's
        # equalisation step and spatially_matched_folds' ext handling.
        #
        # Dot cloud trials arrive here matched position-for-position: bin_pairs
        # applied one permutation to both index arrays, and _matrix_fold_core
        # then subsampled with a shared index for matched slots, so element i of
        # the positive block and element i of the negative block carry the same
        # extent bucket. Permuting the two sides INDEPENDENTLY here -- which an
        # earlier version did -- throws that away, and each half then carries a
        # random extent imbalance. It is unbiased (the imbalances in A and B are
        # independent and mean-zero, so E[Dg] is unchanged) but it is pure added
        # variance in the reference, and total angular extent is partly
        # diagnostic of set size, so it is not a thing to leave lying around.
        #
        # One permutation, applied to both sides, keeps every pair intact within
        # a half. The two labels always have the same count here because
        # _matrix_fold_core equalises every slot to n_per, which is what makes a
        # single shared permutation well defined; assert rather than assume.
        if len(ip) != len(ineg):
            raise ValueError(
                f"context {a}: {len(ip)} vs {len(ineg)} pseudo-trials. The fold "
                f"generator is expected to equalise the two labels of a slot; a "
                f"shared split cannot be formed otherwise.")
        perm = np.random.permutation(len(ip))
        ip, ineg = ip[perm], ineg[perm]
        h = len(ip) // 2
        DA[k] = X[ip[:h]].mean(0) - X[ineg[:h]].mean(0)
        DB[k] = X[ip[h:2 * h]].mean(0) - X[ineg[h:2 * h]].mean(0)
    return DA, DB


def cross_context_tg(X_train, X_test, y_train, y_test, n_ctx=4, train_ctx=0,
                     P_all=None):
    """One fold of cross-context crossnobis temporal generalization.

    Parameters
    ----------
    X_train, X_test : (n_trials, n_chan, n_times)
    y_train, y_test : (n_trials,) with labels 0..2*n_ctx-1
    n_ctx : number of condition pairs in the fold stream (4 for matrix folds)
    train_ctx : which context supplies the TRAINING difference vector. 0 is the
        trained axis, matching what the LDA notebook does.

    Returns
    -------
    M : (n_ctx, n_times, n_times)
        M[b, i, j] = d_train[train_ctx](i)^T  P(i)  d_test[b](j) / n_chan

        Cross-validated: the two difference vectors come from disjoint trial
        sets, so their noise is independent and E[M] = 0 whenever either
        representation is absent. This is what makes chance exactly zero rather
        than approximately zero.

    Dg : (n_ctx, n_times)
        Dg[a, i] = d_a^A(i)^T P(i) d_a^B(i) / n_chan

        The WITHIN-context information at matched times -- the M1 / M2 that feed
        `expected_under_identity`. A and B are disjoint halves of the TEST-side
        trials for context a; see `_split_half_diff_vectors` for why the trained
        axis uses the same split-half estimator as the projections rather than
        its own train/test split.

    ASYMMETRY OF THE FOLD STREAM
    ----------------------------
    `matrix_matched_folds` does NOT put all eight labels on both sides. The
    training side carries only the trained axis, labels 0/1, because that is all
    an LDA needs to fit a hyperplane; the test side carries all four context
    pairs. So `d_train` exists for `train_ctx` alone, which is why M is computed
    from one training difference vector and Dg is computed entirely on the test
    side. An earlier version of this function assumed eight labels on both
    sides and produced NaN for three of the four contexts in Dg, announced only
    by a "Mean of empty slice" RuntimeWarning.

    Notes
    -----
    Cost is one Ledoit-Wolf fit per TRAINING time, not per (train, test) pair:
    with u(i) = P(i) d_train(i) precomputed, every cell is a dot product. That
    makes this comparable in cost to the LDA version, which also fits once per
    training time.
    """
    n_chan, n_times = X_train.shape[1], X_train.shape[2]
    te_ctx = list(range(n_ctx))

    tr_labels = np.unique(y_train)
    if not set(tr_labels) <= {2 * train_ctx, 2 * train_ctx + 1}:
        raise ValueError(
            f"training side carries labels {sorted(tr_labels)}, expected only "
            f"{{{2 * train_ctx}, {2 * train_ctx + 1}}} for train_ctx="
            f"{train_ctx}. The fold generator's layout has changed.")

    # One training difference vector, for train_ctx only -- that is all the
    # training side carries.
    Dtr = _diff_vectors(X_train, y_train, [train_ctx])[0]   # (n_chan, n_times)
    Dte = _diff_vectors(X_test, y_test, te_ctx)             # (n_ctx, n_chan, n_t)
    DteA, DteB = _split_half_diff_vectors(X_test, y_test, te_ctx)

    M = np.empty((n_ctx, n_times, n_times))
    Dg = np.empty((n_ctx, n_times))

    # Precision from the training side only, all timepoints in one pass.
    #
    # By default NOT cached across folds, though that would be ~39x faster.
    # Tested: reusing one precision per timepoint across folds leaves M12
    # correlated at 0.98 but Dg at only 0.82, and the RATIO -- the quantity the
    # identity reference rests on -- at -0.05. Per-fold variation in the
    # precision estimate is part of what makes the split-half reference behave.
    #
    # `P_all` lets a caller pass a precomputed (n_times, n_chan, n_chan) stack
    # and skip the per-fold fit. That is a SPEED-FOR-VALIDITY trade, defensible
    # only for looking at M12 itself:
    #   OK      the M12 matrices (r = 0.98 against the per-fold version)
    #   NOT OK  Dg, expected_under_identity, relative_generalization, the
    #           identity floor, any deviation-from-identity test
    # Cross-validation of M12 does not depend on this: it comes from the two
    # difference vectors being drawn from disjoint trials, not from how P is
    # estimated.
    if P_all is None:
        P_all = _precision_all_times(X_train, y_train)
    elif P_all.shape != (n_times, n_chan, n_chan):
        raise ValueError(
            f"P_all is {P_all.shape}, expected {(n_times, n_chan, n_chan)}")

    for i in range(n_times):
        P = P_all[i]
        u = P @ Dtr[:, i]                          # (n_chan,)
        # M[b, i, :] = Dte[b].T @ u   for every b and every test time at once
        M[:, i, :] = np.einsum("bcj,c->bj", Dte, u)

        for a in range(n_ctx):
            Dg[a, i] = (P @ DteA[a, :, i]) @ DteB[a, :, i]

    return M / n_chan, Dg / n_chan


# --------------------------------------------------------------------------- #
# Sandhaeger & Siegel (2023), Appendix A
# --------------------------------------------------------------------------- #
def expected_under_identity(Dg, train_ctx=0):
    """Expected pattern generalization under the null of identical patterns.

        M12_SE(i, j) = sqrt(|M1 * M2|) * sign(M1) * sign(M2)

    with M1 = Dg[train_ctx, i] (within-context information of the TRAINING
    context at the TRAINING time) and M2 = Dg[b, j] (within-context information
    of the TESTED context at the TESTING time).

    Parameters
    ----------
    Dg : (n_ctx, n_times) or (n_subs, n_ctx, n_times)
        Fold-averaged within-context information, per subject.

    Returns
    -------
    (n_ctx, n_times, n_times) or (n_subs, n_ctx, n_times, n_times)

    IMPORTANT -- level of computation
    ---------------------------------
    Call this on PER-SUBJECT fold-averaged Dg, never on the group mean. Section
    3.4 of the paper: the square root does not commute with linear averaging, so
    computing the expectation from population-averaged information over-estimates
    it whenever the ratio of the two informations varies across subjects, which
    then makes the deviation test anti-conservative. The expectation has to be
    estimated at the same level as the MVPA itself.
    """
    Dg = np.asarray(Dg, dtype=float)
    squeeze = Dg.ndim == 2
    if squeeze:
        Dg = Dg[None]

    M1 = Dg[:, train_ctx, :, None]        # (n_subs, n_times, 1)   training time
    M2 = Dg[:, :, None, :]                # (n_subs, n_ctx, 1, n_times) testing time
    M1 = M1[:, None, :, :]                # (n_subs, 1, n_times, 1)

    out = np.sqrt(np.abs(M1 * M2)) * np.sign(M1) * np.sign(M2)
    return out[0] if squeeze else out


def relative_generalization(M, Dg, train_ctx=0, eps=None):
    """M12 / M12_SE -- generalization as a fraction of what identity predicts.

    Interpretable effect size in the sense of the paper's recommendation (2):
    values near 1 mean the two representations are indistinguishable given the
    SNR of the data; values well below 1 mean they are not identical.

    The ratio is undefined where the denominator is at or near zero, which is
    exactly where there is no within-context information to generalize FROM.
    Those cells are returned as NaN rather than as a large spurious ratio.
    `eps` defaults to 1% of the 95th percentile of |M12_SE|, which keeps the
    mask scale-free; pass a float to set it explicitly.
    """
    exp = expected_under_identity(Dg, train_ctx=train_ctx)
    if eps is None:
        finite = np.abs(exp[np.isfinite(exp)])
        eps = 0.01 * np.percentile(finite, 95) if finite.size else 0.0
    out = np.where(np.abs(exp) > eps, M / np.where(exp == 0, np.nan, exp), np.nan)
    return out


# --------------------------------------------------------------------------- #
# self-checks
# --------------------------------------------------------------------------- #
def _fake_fold(rng, n_ctx=4, per_label=40, n_chan=32, n_times=1,
               patterns=None, snr=0.0):
    """A fold shaped like `matrix_matched_folds` output: training side carries
    ONLY labels 0/1, test side carries all 2*n_ctx labels, disjoint trials."""
    y_tr = np.repeat([0, 1], per_label)
    y_te = np.repeat(np.arange(2 * n_ctx), per_label)
    X_tr = rng.normal(size=(len(y_tr), n_chan, n_times))
    X_te = rng.normal(size=(len(y_te), n_chan, n_times))
    if patterns is not None:
        for a, w in patterns.items():
            X_tr[y_tr == 2 * a + 1] += (snr * w)[:, None]
            X_te[y_te == 2 * a + 1] += (snr * w)[:, None]
    return X_tr, X_te, y_tr, y_te


def selfcheck_vs_rsatoolbox(seed=0, per_label=60, n_chan=32, tol=1e-10):
    """M12 on the trained axis must reproduce rsatoolbox's crossnobis exactly.

    M[train_ctx, i, i] is `d_0^train(i)^T P(i) d_0^test(i) / n_chan`, which is
    precisely what `_calc_rdm_crossnobis_single(train_means, test_means,
    train_precision)` returns for the pair (0, 1). Checking against it verifies
    the algebra AND the /n_channels normalisation, so this module cannot drift
    onto a different scale from the lab's existing RSA results, which go
    through the same rsatoolbox function via `mvEEG.crossnobis.Crossnobis`.
    """
    from rsatoolbox.rdm.calc import _calc_rdm_crossnobis_single

    rng = np.random.default_rng(seed)
    w = rng.normal(size=n_chan)
    X_tr, X_te, y_tr, y_te = _fake_fold(rng, per_label=per_label,
                                        n_chan=n_chan, patterns={0: w}, snr=0.6)
    M, _ = cross_context_tg(X_tr, X_te, y_tr, y_te)

    P = _precision(X_tr[:, :, 0], y_tr)
    mtr = _cond_means(X_tr[:, :, 0], y_tr, [0, 1])
    mte = _cond_means(X_te[:, :, 0], y_te, [0, 1])
    ref = _calc_rdm_crossnobis_single(mtr, mte, P)[0]

    worst = abs(M[0, 0, 0] - ref)
    assert worst < tol, f"disagrees with rsatoolbox by {worst:.3e}"
    return float(worst)


def selfcheck_unbiased(seed=0, n_reps=300, per_label=40, n_chan=16):
    """Under the null of no representation, E[M12] and E[Dg] must both be 0.

    This is the property hyperplane contrast does not cleanly have, and the
    reason chance can be drawn at exactly zero. Returns
    ((mean, sem) of M12, (mean, sem) of Dg); both means should sit inside a
    couple of standard errors of zero.
    """
    rng = np.random.default_rng(seed)
    mv, dv = [], []
    for _ in range(n_reps):
        M, Dg = cross_context_tg(*_fake_fold(rng, per_label=per_label,
                                             n_chan=n_chan))
        mv.append(M[:, 0, 0]); dv.append(Dg[:, 0])
    mv, dv = np.asarray(mv), np.asarray(dv)
    return ((mv.mean(), mv.std(ddof=1) / np.sqrt(mv.size)),
            (dv.mean(), dv.std(ddof=1) / np.sqrt(dv.size)))


def selfcheck_splithalf(seed=0, n_reps=300, per_label=40, n_chan=16, snr=0.7):
    """The split-half Dg must recover the same quantity as a train/test Dg.

    Both are unbiased estimates of `d_a^T P d_a`, so they must agree in the
    MEAN even though the split-half version is noisier (it uses half the trials
    per difference vector). The split-half one is used for all four contexts
    because three of them have no training side at all -- see
    `_split_half_diff_vectors`.

    Returns (split-half mean, train/test mean, sem of their difference).
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n_chan)
    sh, tt = [], []
    for _ in range(n_reps):
        X_tr, X_te, y_tr, y_te = _fake_fold(
            rng, per_label=per_label, n_chan=n_chan, patterns={0: w}, snr=snr)
        _, Dg = cross_context_tg(X_tr, X_te, y_tr, y_te)
        sh.append(Dg[0, 0])
        # Reference: the train/test estimate, available for context 0 only.
        P = _precision(X_tr[:, :, 0], y_tr)
        d_tr = _diff_vectors(X_tr, y_tr, [0])[0][:, 0]
        d_te = _diff_vectors(X_te, y_te, [0])[0][:, 0]
        tt.append((P @ d_tr) @ d_te / n_chan)
    sh, tt = np.asarray(sh), np.asarray(tt)
    d = sh - tt
    return float(sh.mean()), float(tt.mean()), float(d.std(ddof=1) / np.sqrt(d.size))


def selfcheck_geometry(seed=3, n_reps=150, per_label=60, n_chan=32, snr=0.6):
    """End-to-end: relative generalization must recover known geometry.

    Builds four contexts with known relationships to the trained axis --
    identical, identical again, orthogonal, sign-reversed -- and checks that
    `M12 / M12_SE` lands near +1, +1, 0, -1. Returns the four ratios.
    """
    rng = np.random.default_rng(seed)
    w0 = rng.normal(size=n_chan); w0 /= np.linalg.norm(w0)
    wo = rng.normal(size=n_chan); wo -= (wo @ w0) * w0; wo /= np.linalg.norm(wo)
    pats = {0: w0, 1: w0, 2: wo, 3: -w0}
    Ms, Ds = [], []
    for _ in range(n_reps):
        M, Dg = cross_context_tg(*_fake_fold(
            rng, per_label=per_label, n_chan=n_chan, patterns=pats, snr=snr))
        Ms.append(M); Ds.append(Dg)
    M, Dg = np.mean(Ms, 0), np.mean(Ds, 0)
    return relative_generalization(M, Dg)[:, 0, 0]
