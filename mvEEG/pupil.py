import numpy as np
import pandas as pd
import mne_bids
import mne
import matplotlib.pyplot as plt
import seaborn as sns
import pingouin as pg
import scipy.stats as sista
from statsmodels.stats.multitest import multipletests
from mne.stats import permutation_cluster_1samp_test
from .plot_utils import plot_trial_phases, get_plot_line
from .spatial_decoding import _load_behavior


# ── Size-bucket quartet matching (dc) / cell stratification (conj) ─────────────
# Ported from analysis_code/decoding/disjoint_cross_decode_test.ipynb
# (build_quartet_folds / build_conj_folds), minus the train/test split -- pupil
# traces just need every cell's trials pooled and spatially balanced against the
# other 3 cells, not held out for cross-validation.
#
# The problem this solves: dot cloud size (new_size: XS/S/SM/M/ML/L/XL/XXL)
# varies trial-to-trial and correlates with set size (more items need more
# room), and pupil dilation tracks overall attentional/spatial allocation --
# so an SS1-vs-SS2 or Easy-vs-Hard pupil difference could really just be a
# cloud-size difference in disguise unless spatial extent is held constant.
#
# Fix (dc): treat each new_size bucket as its own fixed condition. Per bucket,
# take min(count) across the 4 (set_size x effort) cells and subsample every
# cell down to that count -- a bucket missing trials in any cell is dropped
# entirely, not merged into a neighbor.
#
# Conjunction has no dot cloud (no spatial-extent confound) -- cells are just
# stratified to equal counts directly, no size-bucket layer.

SIZE_BUCKETS = ["XS", "S", "SM", "M", "ML", "L", "XL", "XXL"]
CELL_KEYS = [(1, "Easy"), (1, "Hard"), (2, "Easy"), (2, "Hard")]


def _dc_quartet_indices(dc: pd.DataFrame, size_buckets=SIZE_BUCKETS, seed=None) -> dict:
    """
    Size-bucket-matched trial indices for one subject's dc/adjacent behavior.
    `dc` must be a (boolean-masked, NOT reset-index) slice of a behavior frame
    with new_size/new_set_size/new_largeChg columns, so dc.index values are
    valid row positions into the corresponding Xdata array.

    Returns dict[(set_size, effort_label)] -> np.ndarray of row positions,
    all 4 cells guaranteed equal length within each bucket (pooled across buckets).
    """
    rng = np.random.default_rng(seed)

    cells = {
        k: dc.index[(dc["new_set_size"] == k[0]) & (dc["new_largeChg"] == (1 if k[1] == "Easy" else 0))].to_numpy()
        for k in CELL_KEYS
    }

    cell_idx = {k: [] for k in CELL_KEYS}
    for size in size_buckets:
        bucket_cell_idx = {k: v[dc.loc[v, "new_size"].to_numpy() == size] for k, v in cells.items()}
        n_quartet = min(len(v) for v in bucket_cell_idx.values())
        if n_quartet == 0:
            continue
        for k, v in bucket_cell_idx.items():
            v = v.copy()
            rng.shuffle(v)
            cell_idx[k].extend(v[:n_quartet].tolist())

    return {k: np.array(v, dtype=int) for k, v in cell_idx.items()}


def _conj_quartet_indices(conj: pd.DataFrame, seed=None) -> dict:
    """
    Count-matched (no spatial confound, so no size-bucket layer) trial indices
    for one subject's conj behavior. `conj` must be a boolean-masked (NOT
    reset-index) slice so conj.index values are valid row positions.

    Derives new_conj_set_size / new_conj_effort from trial_exp if not already
    present (any_ prefix = Hard, no prefix = Easy -- same parsing used in
    disjoint_cross_decode_test.ipynb / kardan_cca_replication_subject_level.ipynb).

    Returns dict[(set_size, effort_label)] -> np.ndarray of row positions, all
    4 cells equal length.
    """
    rng = np.random.default_rng(seed)

    if "new_conj_set_size" not in conj.columns or "new_conj_effort" not in conj.columns:
        conj = conj.copy()
        te = conj["trial_exp"].astype(str)
        conj["new_conj_effort"] = np.where(te.str.startswith("any_"), 0.0, 1.0)  # 1=Easy, 0=Hard
        conj["new_conj_set_size"] = np.where(
            te.str.contains("ss1"), 1.0, np.where(te.str.contains("ss2"), 2.0, np.nan)
        )

    cells = {
        k: conj.index[
            (conj["new_conj_set_size"] == k[0]) & (conj["new_conj_effort"] == (1 if k[1] == "Easy" else 0))
        ].to_numpy()
        for k in CELL_KEYS
    }

    n_min = min(len(v) for v in cells.values())
    cell_idx = {}
    for k, idx in cells.items():
        idx = idx.copy()
        rng.shuffle(idx)
        cell_idx[k] = idx[:n_min]

    return cell_idx


class Pupil:
    """
    Loads and analyzes pupil size (area) data from the same preprocessed
    BIDS epochs used for EEG/ERP analyses (pupil_left/pupil_right channels
    were merged into these epochs during preprocessing, so no separate
    eyetracking parsing/syncing is needed here).

    Mirrors the structure of erp.ERP: one xdata/ydata array pair per subject,
    hierarchical (slash-separated) condition selection, and mean +/- SEM
    plotting. Adds:
      - significance testing over time (test_traces): pointwise paired t-test with
        FDR correction by default, matching the project's primary convention
        (Interpreter.do_significance_testing's "pointwise" path); cluster-based
        permutation is still available via sig_test="cluster"

    Pupil DECODING is not here: it runs through the ordinary DecodingPipeline with
    pupil-only channels (see analysis_code/pupil/pupil_bodhi.ipynb), so it shares
    the EEG analyses' folds, caching and plotting rather than reimplementing them.
      - size-bucket quartet matching (get_quartet_traces / get_ss_traces / get_effort_traces),
        the same spatial-extent-confound control used for EEG decoding in
        analysis_code/decoding/disjoint_cross_decode_test.ipynb, so DC set-size
        and effort pupil comparisons aren't confounded by dot-cloud spatial breadth

    Args:
        data_dir (str): root of the derivatives directory (same as ERP/Wrangler's data_dir)
        experiment_name (str): task name, e.g. "Bodhi"
        condition_dict (dict): maps slash-separated hierarchical condition labels
            (e.g. "dc/ss1/adjacent/XS/largeChg") to integer event codes. Pass
            config.CONDITION_DICT so grouping strings like "dc/ss1" or
            "conj/only" work the same way they do for decoding.
        included_subs (list[str] | None): subject IDs to include (defaults to all found)
        dropped_subs (list[str] | None): subject IDs to exclude
        eyes (str): "mean" (default) averages left/right pupil channels together
            (nan-safe, so a dropped eye doesn't zero out the trial); "left"/"right"
            keeps a single eye; "both" keeps both channels stacked (n_trials, 2, n_times)
        baseline (tuple[float, float] | None): optional (tmin, tmax) in seconds to
            re-baseline each trial against (subtracts the nanmean of that window).
            Left as None by default since the epochs were already baseline-corrected
            at preprocessing time -- only set this if you want a different window.
        trim_timepoints (tuple[int, int] | None): optional (tmin_ms, tmax_ms) to crop
            the epochs to before extracting pupil data (same convention as
            Wrangler's trim_timepoints, in ms). Trial_phases entries that fall
            entirely outside the trimmed window are dropped automatically when
            plotting; entries that only partially overlap are clipped to it.
        reject (bool): drop trials flagged in rejection_flags.npy (default True)
        beh_path, flags_path (mne_bids.BIDSPath | None): same BIDSPath objects used
            in the decoding notebooks (root=Path(ROOT).parent, datatype="beh" / rejection
            flags). Required for get_quartet_traces / get_ss_traces / get_effort_traces
            (the spatially-matched comparisons) -- not needed for the plain
            get_subject_traces / plot_pupil path.
        colors (list): default color cycle for plotting
    """

    def __init__(
        self,
        data_dir,
        experiment_name,
        condition_dict: dict,
        included_subs: list | None = None,
        dropped_subs: list | None = None,
        eyes: str = "mean",
        baseline: tuple | None = None,
        trial_phases: dict | None = None,
        reject: bool = True,
        beh_path=None,
        flags_path=None,
        trim_timepoints: tuple | None = None,
        colors: list = [f"C{i}" for i in range(10)],
    ):
        if eyes not in ("mean", "left", "right", "both"):
            raise ValueError("eyes must be one of 'mean', 'left', 'right', 'both'")
        if (beh_path is None) != (flags_path is None):
            raise ValueError("beh_path and flags_path must be given together")
        if beh_path is not None and not reject:
            raise ValueError("beh_path/flags_path require reject=True (behavior is rejection-flag-aligned)")

        self.trial_phases = trial_phases
        self.colors = colors
        self.eyes = eyes
        self.baseline = baseline
        self.trim_timepoints = trim_timepoints

        self.data_dir = data_dir
        self.experiment_name = experiment_name
        self.condition_dict = condition_dict
        self.conditions = list(condition_dict.keys())

        self.bids_path = mne_bids.BIDSPath(
            root=self.data_dir,
            task=self.experiment_name,
            datatype="eeg",
            description="preprocessed",
            check=False,
        )

        dropped_subs = [] if dropped_subs is None else dropped_subs
        if included_subs is None:  # default to all subs
            self.subs = mne_bids.get_entity_vals(self.bids_path.root, "subject", ignore_subjects=dropped_subs)
        else:
            self.subs = included_subs
            if any([sub in included_subs for sub in dropped_subs]):
                raise ValueError(
                    "Included and dropped subjects overlap"
                    + f"subjects: {[sub for sub in dropped_subs if sub in included_subs]}"
                )

        self.nsub = len(self.subs)

        pupil_picks = {
            "mean": ["pupil_left", "pupil_right"],
            "left": ["pupil_left"],
            "right": ["pupil_right"],
            "both": ["pupil_left", "pupil_right"],
        }[eyes]

        self.xdata_all = np.empty((self.nsub), dtype="object")
        self.ydata_all = np.empty((self.nsub), dtype="object")
        self.behavior_all = np.empty((self.nsub), dtype="object") if beh_path is not None else None
        self.artifacts = {}

        for isub, sub in enumerate(self.subs):
            sub_path = self.bids_path.copy().update(subject=sub)
            epochs = mne.read_epochs(sub_path.update(suffix="eeg", extension=".fif").fpath, verbose=False)
            events = pd.read_csv(sub_path.update(suffix="events", extension=".tsv").fpath, sep="\t")

            if self.trim_timepoints is not None:
                # ms -> s for mne; include_tmax=True matches self.times' inclusive
                # "<=" filter below (see Wrangler.load_eeg for the same convention/reasoning)
                epochs.crop(
                    tmin=self.trim_timepoints[0] / 1000,
                    tmax=self.trim_timepoints[1] / 1000,
                    include_tmax=True,
                )

            missing = [ch for ch in pupil_picks if ch not in epochs.ch_names]
            if missing:
                raise ValueError(f"sub-{sub} is missing pupil channel(s) {missing}")

            pupil_data = epochs.get_data(picks=pupil_picks)  # (n_trials, n_eyes, n_times)

            if isub == 0:  # generate base values shared across subs
                self.times = np.array(epochs.times * 1000).astype(int)
                self.sfreq = epochs.info["sfreq"]

            if eyes == "mean":
                xdata = np.nanmean(pupil_data, axis=1)  # (n_trials, n_times)
            elif eyes == "both":
                xdata = pupil_data  # (n_trials, 2, n_times)
            else:
                xdata = pupil_data[:, 0, :]  # (n_trials, n_times)

            if self.baseline is not None:
                b0, b1 = self.baseline
                bmask = (epochs.times >= b0) & (epochs.times <= b1)
                base = np.nanmean(xdata[..., bmask], axis=-1, keepdims=True)
                xdata = xdata - base

            ydata = events["value"].to_numpy()

            if reject:  # drop artifact marked trials (same rejection_flags used for EEG)
                flags = np.load(sub_path.update(suffix="rejection_flags", extension=".npy").fpath)
                xdata = xdata[~flags]
                ydata = ydata[~flags]
                self.artifacts[sub] = flags

            self.xdata_all[isub] = xdata
            self.ydata_all[isub] = ydata

            if beh_path is not None:
                # _load_behavior applies the SAME rejection_flags mask (via flags_path)
                # and reset_index(drop=True), so row i here lines up with xdata[i]/ydata[i]
                # above -- as long as `reject=True`, which is enforced above.
                self.behavior_all[isub] = _load_behavior(sub, beh_path, flags_path)

    # ── Plain (unmatched) condition selection ───────────────────────────────────

    def _select_conditions(self, xdata, ydata, group=None):
        """
        Selects trials belonging to a hierarchical group, e.g. "dc/ss1" or
        "conj/only". A trial's condition matches if every slash-separated
        subgroup token in `group` appears among the condition's own tokens.
        """
        if group is None:
            return xdata, ydata

        if isinstance(group, str) and "/" in group:
            group = group.split("/")
        elif isinstance(group, str):
            group = [group]

        labels = [cond for cond in self.conditions if all([subgroup in cond.split("/") for subgroup in group])]
        if len(labels) == 0:
            raise ValueError(f"No conditions matched group {group!r}")
        codes = [self.condition_dict[condition] for condition in labels]
        included_trials = np.in1d(ydata, codes)

        return xdata[included_trials], ydata[included_trials]

    def get_subject_traces(self, group, subs=None):
        """
        Returns per-subject mean pupil trace for a condition group, with NO
        spatial-extent matching -- plain average of every trial matching
        `group`. For DC set-size/effort comparisons prefer get_ss_traces /
        get_effort_traces, which control for dot-cloud size.

        Args:
            group: condition group string/list, e.g. "dc/ss1" (see _select_conditions)
            subs: optional list of subject indices to use (defaults to all)

        Returns:
            np.ndarray, shape (n_subs, n_times) -- (n_subs, 2, n_times) if eyes="both"
        """
        subs = np.arange(self.nsub) if subs is None else subs

        if self.eyes == "both":
            traces = np.empty((len(subs), 2, len(self.times)))
        else:
            traces = np.empty((len(subs), len(self.times)))

        for i, isub in enumerate(subs):
            xdata, _ = self._select_conditions(self.xdata_all[isub], self.ydata_all[isub], group=group)
            traces[i] = np.nanmean(xdata, axis=0)

        return traces

    # ── Size-bucket quartet matching ─────────────────────────────────────────────

    def get_quartet_traces(self, task: str, subs=None, n_reps: int = 100, seed: int = 42) -> dict:
        """
        Per-subject pupil traces for the 2 (set size) x 2 (effort) cell design,
        spatially balanced across cells -- see module docstring / _dc_quartet_indices
        / _conj_quartet_indices. For `task="dc"`, restricted to dc/adjacent trials
        (matches the spatially-matched decoding convention elsewhere: adjacent-only
        keeps SS1 -- which has no near/far distinction -- comparable to SS2).

        Which excess trials get dropped per bucket/cell is random, so this repeats
        the matching n_reps times with a fresh draw each rep and averages -- same
        fold-averaging convention used for the EEG decoding side (n_folds/n_perms).

        Requires Pupil(..., beh_path=..., flags_path=...).

        Args:
            task: "dc" or "conj"
            subs: optional subject indices
            n_reps: number of random quartet/cell draws to average over

        Returns:
            dict[(set_size, effort_label)] -> np.ndarray, shape (n_subs, n_times).
            Keys are (1, "Easy"), (1, "Hard"), (2, "Easy"), (2, "Hard").
        """
        if self.behavior_all is None:
            raise ValueError("Pupil must be constructed with beh_path/flags_path to use get_quartet_traces")
        if task not in ("dc", "conj"):
            raise ValueError("task must be 'dc' or 'conj'")

        subs = np.arange(self.nsub) if subs is None else subs
        rng = np.random.default_rng(seed)

        traces = {k: np.empty((len(subs), len(self.times))) for k in CELL_KEYS}

        for i, isub in enumerate(subs):
            xdata = self.xdata_all[isub]
            beh = self.behavior_all[isub]

            if task == "dc":
                sub_beh = beh[(beh["new_dotcloud"] == 1) & (beh["new_adjacent"] == 1)]
                build_fn = _dc_quartet_indices
            else:
                sub_beh = beh[beh["new_dotcloud"] == 0]
                build_fn = _conj_quartet_indices

            rep_means = {k: [] for k in CELL_KEYS}
            for _ in range(n_reps):
                cell_idx = build_fn(sub_beh, seed=int(rng.integers(1_000_000_000)))
                for k in CELL_KEYS:
                    idx = cell_idx.get(k, np.array([], dtype=int))
                    if len(idx) == 0:
                        continue
                    rep_means[k].append(np.nanmean(xdata[idx], axis=0))

            for k in CELL_KEYS:
                traces[k][i] = np.nanmean(rep_means[k], axis=0) if len(rep_means[k]) else np.nan

        return traces

    @staticmethod
    def marginalize_ss(cells: dict):
        """Collapse a get_quartet_traces() dict over effort -> (ss1_trace, ss2_trace)."""
        ss1 = np.nanmean(np.stack([cells[(1, "Easy")], cells[(1, "Hard")]]), axis=0)
        ss2 = np.nanmean(np.stack([cells[(2, "Easy")], cells[(2, "Hard")]]), axis=0)
        return ss1, ss2

    @staticmethod
    def marginalize_effort(cells: dict):
        """Collapse a get_quartet_traces() dict over set size -> (easy_trace, hard_trace)."""
        easy = np.nanmean(np.stack([cells[(1, "Easy")], cells[(2, "Easy")]]), axis=0)
        hard = np.nanmean(np.stack([cells[(1, "Hard")], cells[(2, "Hard")]]), axis=0)
        return easy, hard

    def get_ss_traces(self, task: str, subs=None, n_reps: int = 100, seed: int = 42):
        """Spatially-matched SS1 vs SS2 traces (see get_quartet_traces). Returns (ss1, ss2)."""
        cells = self.get_quartet_traces(task, subs=subs, n_reps=n_reps, seed=seed)
        return self.marginalize_ss(cells)

    def get_effort_traces(self, task: str, subs=None, n_reps: int = 100, seed: int = 42):
        """Spatially-matched Easy vs Hard traces (see get_quartet_traces). Returns (easy, hard)."""
        cells = self.get_quartet_traces(task, subs=subs, n_reps=n_reps, seed=seed)
        return self.marginalize_effort(cells)

    # ── Significance testing ─────────────────────────────────────────────────────

    def test_traces(self, trace_a, trace_b, sig_test="pointwise", alpha=0.05,
                    alternative="two-sided", correction_method="fdr_bh",
                    test_from_ms=0.0, n_permutations=1000, tail=0, threshold=None,
                    seed=42, times=None):
        """
        Paired significance test over time between two precomputed
        (n_subs, n_times) trace arrays (within-subject difference vs. 0).

        sig_test:
            "pointwise"  per-timepoint paired t-test + multiplicity correction
                         (default `fdr_bh`). This is the project's primary
                         convention -- the same test and correction as
                         Interpreter.do_significance_testing's pointwise path,
                         which the decoding and RSA analyses use. Unlike a cluster
                         test it licenses statements about individual timepoints
                         (Sassenhagen & Draschkow, 2019).
            "cluster"    mne.stats.permutation_cluster_1samp_test, retained for
                         the 2D/exploratory cases and for backward compatibility.

        times: time vector matching the trace columns. Defaults to self.times;
            pass a coarser grid (e.g. decoding window centres) when testing
            anything that is not on the raw pupil sample grid.

        test_from_ms: only timepoints at or after this time enter the test and the
            multiplicity correction; earlier ones are returned False. Defaults to
            0 ms (post-stimulus only), mirroring do_significance_testing's `t > 0`
            mask -- correcting over the pre-stimulus baseline would spend power on
            timepoints no claim is made about.

        Returns a dict with keys:
            'sig_mask'  boolean over self.times, True where significant
            'p'         corrected p per timepoint (1.0 outside the test window)
            'p_raw'     uncorrected p per timepoint (pointwise only)
            't_obs'     t statistic per timepoint
            'diff'      the (n_subs, n_times) difference array
            'clusters', 'cluster_pv'   populated for sig_test="cluster", empty otherwise
            'sig_test'  which test was run
        """
        diff = trace_a - trace_b
        n_times = diff.shape[1]
        tvec = np.asarray(self.times if times is None else times)
        if len(tvec) != n_times:
            raise ValueError(f"times has {len(tvec)} entries but traces have {n_times} columns")
        sel = tvec >= test_from_ms

        sig_mask = np.zeros(n_times, dtype=bool)
        p_out = np.ones(n_times)
        p_raw_out = np.ones(n_times)
        t_out = np.zeros(n_times)

        if sig_test == "cluster":
            t_obs, clusters, cluster_pv, _ = permutation_cluster_1samp_test(
                diff[:, sel], n_permutations=n_permutations, tail=tail,
                threshold=threshold, seed=seed, out_type="mask", verbose=False,
            )
            t_out[sel] = t_obs
            sub_mask = np.zeros(int(sel.sum()), dtype=bool)
            for cl, pv in zip(clusters, cluster_pv):
                if pv < alpha:
                    sub_mask[cl] = True
                p_out[np.where(sel)[0][cl]] = pv
            sig_mask[sel] = sub_mask
            print(f"  Test type : cluster permutation (tail={tail}, "
                  f"n_permutations={n_permutations})")
            print(f"  Clusters  : {len(clusters)} found, "
                  f"{int((np.asarray(cluster_pv) < alpha).sum()) if len(cluster_pv) else 0} "
                  f"significant")
            out_clusters, out_pv = clusters, cluster_pv
        else:
            t_stat, p_raw = sista.ttest_1samp(diff[:, sel], 0, axis=0,
                                              alternative=alternative)
            t_out[sel] = t_stat
            p_raw_out[sel] = p_raw
            if correction_method is not None:
                p_corr = multipletests(p_raw, alpha=alpha, method=correction_method)[1]
            else:
                p_corr = p_raw
            p_out[sel] = p_corr
            sig_mask[sel] = p_corr < alpha
            print(f"  Test type : pointwise paired t-test + {correction_method} "
                  f"correction ({alternative})")
            out_clusters, out_pv = [], np.array([])

        n_tested = int(sel.sum())
        print(f"  Significant timepoints: {int(sig_mask.sum())}/{n_tested} tested "
              f"({100 * sig_mask.sum() / max(n_tested, 1):.1f}%), "
              f"window >= {test_from_ms:.0f} ms")

        return {"t_obs": t_out, "clusters": out_clusters, "cluster_pv": out_pv,
                "sig_mask": sig_mask, "p": p_out, "p_raw": p_raw_out,
                "diff": diff, "sig_test": sig_test}

    def cluster_test_traces(self, trace_a, trace_b, **kwargs):
        """Backward-compatible alias: test_traces with sig_test="cluster"."""
        kwargs.setdefault("sig_test", "cluster")
        return self.test_traces(trace_a, trace_b, **kwargs)

    def cluster_test(self, group_a, group_b, subs=None, **cluster_kwargs):
        """Unmatched test between two condition-group strings (see get_subject_traces).
        Defaults to the pointwise t + FDR test; pass sig_test="cluster" for the
        permutation test."""
        trace_a = self.get_subject_traces(group_a, subs=subs)
        trace_b = self.get_subject_traces(group_b, subs=subs)
        if trace_a.ndim == 3:  # eyes="both" -- average eyes together for the test
            trace_a, trace_b = trace_a.mean(1), trace_b.mean(1)
        return self.test_traces(trace_a, trace_b, **cluster_kwargs)

    # ── Plotting ──────────────────────────────────────────────────────────────────

    def _draw_sig_bar(self, ax, sig_mask, ylim, color="k"):
        if not sig_mask.any():
            return
        ylims = ax.get_ylim() if ylim is None else ylim
        bar_y = ylims[0] + 0.02 * (ylims[1] - ylims[0])
        sig_times = self.times[sig_mask]
        breaks = np.where(np.diff(sig_times) > (self.times[1] - self.times[0]) * 1.5)[0]
        starts = np.concatenate(([0], breaks + 1))
        ends = np.concatenate((breaks, [len(sig_times) - 1]))
        for s, e in zip(starts, ends):
            ax.plot([sig_times[s], sig_times[e]], [bar_y, bar_y], color=color, lw=4, solid_capstyle="butt")

    def plot_traces(
        self,
        traces_list,
        labels,
        colors=None,
        ax=None,
        trial_phases=None,
        ylim=None,
        test_pairs=None,
        cluster_kwargs=None,
    ):
        """
        Plots mean +/- SEM for a list of precomputed (n_subs, n_times) trace
        arrays -- the shared plotting backend for plot_pupil (token-based,
        unmatched) and quartet/marginal (spatially-matched) traces alike.

        Args:
            traces_list: list of (n_subs, n_times) arrays
            labels: legend labels, same length as traces_list
            test_pairs: optional list of (i, j) index pairs into traces_list to
                significance-test; each gets its own significance bar (stacked if
                more than one)
            cluster_kwargs: extra kwargs passed to test_traces (e.g.
                sig_test="cluster", alternative="less", test_from_ms=200)

        Returns:
            dict of {label: test_traces() result} for each tested pair
        """
        if ax is None:
            _, ax = plt.subplots()

        colors = self.colors if colors is None else colors
        cluster_kwargs = {} if cluster_kwargs is None else cluster_kwargs

        for i, (trace, label) in enumerate(zip(traces_list, labels)):
            mean, upper, lower = get_plot_line(trace)
            ax.plot(self.times, mean, label=label, color=colors[i])
            ax.fill_between(self.times, upper, lower, alpha=0.2, color=colors[i])

        results = {}
        if test_pairs is not None:
            for bar_i, (i, j) in enumerate(test_pairs):
                res = self.test_traces(traces_list[i], traces_list[j], **cluster_kwargs)
                results[f"{labels[i]} vs {labels[j]}"] = res
                ylims = ax.get_ylim() if ylim is None else ylim
                bar_span = 0.02 * (ylims[1] - ylims[0])
                shifted_ylim = (ylims[0] - bar_i * bar_span * 1.5, ylims[1])
                self._draw_sig_bar(ax, res["sig_mask"], shifted_ylim, color=colors[i])

        ax.legend()
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Pupil Area (a.u.)")
        if ylim is not None:
            ax.set_ylim(ylim)

        trial_phases = self.trial_phases if trial_phases is None else trial_phases
        plot_trial_phases(ax, self._clip_trial_phases(trial_phases), ax.get_ylim())

        return results

    def _clip_trial_phases(self, trial_phases):
        """Drop/clip trial_phases entries that fall outside self.times (relevant
        when trim_timepoints cuts the epoch shorter than the phase dict assumes,
        e.g. dropping "Test" when trimming to end mid-delay)."""
        if not trial_phases:
            return trial_phases
        tmin, tmax = self.times[0], self.times[-1]
        clipped = {}
        for phase, (start, end) in trial_phases.items():
            new_start, new_end = max(start, tmin), min(end, tmax)
            if new_start >= new_end:
                continue  # entirely outside the plotted window, or clipped to zero width
            clipped[phase] = [new_start, new_end]
        return clipped

    def plot_pupil(
        self,
        condition_subsets,
        labels=None,
        colors=None,
        ax=None,
        subs=None,
        trial_phases=None,
        ylim=None,
        test_pair=None,
        cluster_kwargs=None,
    ):
        """
        Plots mean +/- SEM pupil traces for each condition group, NO spatial
        matching (see get_subject_traces). For DC set-size/effort comparisons,
        prefer plot_quartet / traces from get_ss_traces or get_effort_traces
        passed to plot_traces.

        Args:
            condition_subsets: list of condition groups to plot, e.g. ["dc/ss1", "dc/ss2"]
            test_pair: optional (i, j) index pair into condition_subsets to test

        Returns:
            (traces dict keyed by condition_subsets, cluster_test result dict or None)
        """
        labels = condition_subsets if labels is None else labels
        traces_list = []
        for group in condition_subsets:
            sub_traces = self.get_subject_traces(group, subs=subs)
            if sub_traces.ndim == 3:
                sub_traces = sub_traces.mean(1)
            traces_list.append(sub_traces)

        test_pairs = [test_pair] if test_pair is not None else None
        results = self.plot_traces(
            traces_list, labels, colors=colors, ax=ax, trial_phases=trial_phases,
            ylim=ylim, test_pairs=test_pairs, cluster_kwargs=cluster_kwargs,
        )
        traces = dict(zip(condition_subsets, traces_list))
        cluster_result = next(iter(results.values())) if results else None
        return traces, cluster_result

    def plot_quartet(
        self,
        task: str,
        subs=None,
        n_reps: int = 100,
        seed: int = 42,
        colors=None,
        labels=None,
        ax=None,
        trial_phases=None,
        ylim=None,
        test_pairs=(((1, "Easy"), (1, "Hard")), ((2, "Easy"), (2, "Hard"))),
        cluster_kwargs=None,
    ):
        """
        Plots all 4 spatially-matched (set_size x effort) cells for one task on
        one axis (see get_quartet_traces).

        Args:
            task: "dc" or "conj"
            test_pairs: cell-key pairs to test; default is the two
                within-set-size effort contrasts (Easy vs Hard at SS1, and at SS2).
                Pass e.g. [((1,"Easy"),(2,"Easy")), ((1,"Hard"),(2,"Hard"))] for the
                within-effort set-size contrasts instead, or both lists concatenated.

        Returns:
            (cells dict from get_quartet_traces, dict of test_traces results)
        """
        cells = self.get_quartet_traces(task, subs=subs, n_reps=n_reps, seed=seed)
        default_labels = {
            (1, "Easy"): "SS1 Easy", (1, "Hard"): "SS1 Hard",
            (2, "Easy"): "SS2 Easy", (2, "Hard"): "SS2 Hard",
        }
        labels = [default_labels[k] for k in CELL_KEYS] if labels is None else labels
        traces_list = [cells[k] for k in CELL_KEYS]

        test_pair_idx = [(CELL_KEYS.index(a), CELL_KEYS.index(b)) for a, b in test_pairs] if test_pairs else None

        results = self.plot_traces(
            traces_list, labels, colors=colors, ax=ax, trial_phases=trial_phases,
            ylim=ylim, test_pairs=test_pair_idx, cluster_kwargs=cluster_kwargs,
        )
        return cells, results

    # ── Direct pairwise comparisons (time course + delay-period bar) ────────────

    def _default_window(self):
        """Delay period: gap between the end of the "Stim." trial_phase and the
        start of "Test", read from self.trial_phases (see config.TRIAL_PHASES)."""
        if not self.trial_phases or "Stim." not in self.trial_phases or "Test" not in self.trial_phases:
            raise ValueError(
                "No default window: Pupil must be constructed with trial_phases containing "
                "'Stim.' and 'Test' entries, or pass window=(tmin, tmax) explicitly."
            )
        return (self.trial_phases["Stim."][1], self.trial_phases["Test"][0])

    def plot_comparison(
        self,
        trace_a,
        trace_b,
        label_a,
        label_b,
        colors=None,
        window=None,
        window_label="Delay Period",
        fig=None,
        axes=None,
        figsize=(9, 4),
        cluster_kwargs=None,
        title=None,
    ):
        """
        Direct two-condition comparison in the lab's standard style (see
        Interpreter.plot_2_contrasts_bar): a time-course panel with pointwise
        t + FDR significance (see test_traces), next to a bar plot of each subject's window-averaged mean
        with a paired t-test (p) and Bayes factor (BF10 -- pingouin, same
        package/convention used for bayes_ttest significance elsewhere in this
        project).

        Args:
            trace_a, trace_b: (n_subs, n_times) arrays -- e.g. two cells from
                get_quartet_traces(), or get_ss_traces()/get_effort_traces() output
            window: (tmin, tmax) in ms to average for the bar plot. Defaults to
                the delay period (gap between the "Stim." and "Test" trial_phases).

        Returns:
            dict with keys: cluster (test_traces() result -- key name kept for
            backward compatibility), means_a, means_b (n_subs,) window-averaged
            arrays, ttest (pingouin DataFrame)
        """
        if axes is None:
            fig, axes = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [3, 1]})
        ax_time, ax_bar = axes
        colors = self.colors[:2] if colors is None else colors
        cluster_kwargs = {} if cluster_kwargs is None else cluster_kwargs
        window = self._default_window() if window is None else window

        # ── time course ──────────────────────────────────────────────────────
        results = self.plot_traces(
            [trace_a, trace_b], [label_a, label_b], colors=colors, ax=ax_time,
            test_pairs=[(0, 1)], cluster_kwargs=cluster_kwargs,
        )
        cluster_result = next(iter(results.values()))

        # ── window-averaged bar plot ─────────────────────────────────────────
        wmask = (self.times >= window[0]) & (self.times <= window[1])
        means_a = np.nanmean(trace_a[:, wmask], axis=1)
        means_b = np.nanmean(trace_b[:, wmask], axis=1)

        sns.barplot(data=[means_a, means_b], errorbar="se", ax=ax_bar, palette=colors)
        ax_bar.set_xticks([0, 1], [label_a, label_b], rotation=20, ha="right", fontsize=8)
        ax_bar.set_ylabel("Pupil Area (a.u.)")
        ax_bar.set_title(window_label)

        stats = pg.ttest(means_a, means_b, paired=True)
        pcol = "p-val" if "p-val" in stats.columns else "p_val"
        p = float(stats[pcol].values[0])
        bf10 = float(stats["BF10"].values[0])

        stars = "n.s." if p > 0.05 else "*" if p > 0.01 else "**" if p > 0.001 else "***"
        ylims = ax_bar.get_ylim()
        sig_y = ylims[1] - 0.02 * (ylims[1] - ylims[0])
        ax_bar.plot([0, 1], [sig_y, sig_y], "k")
        ax_bar.text(0.5, sig_y, f"{stars}\np = {p:.3f}\nBF10 = {bf10:.3f}", ha="center", va="bottom")
        ax_bar.set_ylim(ylims[0], ylims[1] + 0.18 * (ylims[1] - ylims[0]))

        if title is not None:
            ax_time.set_title(title)

        return {"cluster": cluster_result, "means_a": means_a, "means_b": means_b, "ttest": stats}

    def plot_task_comparisons(
        self,
        task: str,
        subs=None,
        n_reps: int = 100,
        seed: int = 42,
        window=None,
        figsize=(11, 16),
        cluster_kwargs=None,
    ):
        """
        4 direct, spatially-matched pairwise comparisons for one task, each as a
        time-course + delay-period-bar panel (see plot_comparison):
            - load @ Easy:   SS1 Easy  vs SS2 Easy
            - load @ Hard:   SS1 Hard  vs SS2 Hard
            - effort @ SS1:  SS1 Easy  vs SS1 Hard
            - effort @ SS2:  SS2 Easy  vs SS2 Hard

        Returns:
            dict[comparison name] -> plot_comparison() result dict
        """
        cells = self.get_quartet_traces(task, subs=subs, n_reps=n_reps, seed=seed)
        label_prefix = "Dotcloud" if task == "dc" else "Conj."

        comparisons = [
            ("load @ Easy",  (1, "Easy"), (2, "Easy"), f"{label_prefix} SS1 Easy", f"{label_prefix} SS2 Easy"),
            ("load @ Hard",  (1, "Hard"), (2, "Hard"), f"{label_prefix} SS1 Hard", f"{label_prefix} SS2 Hard"),
            ("effort @ SS1", (1, "Easy"), (1, "Hard"), f"{label_prefix} SS1 Easy", f"{label_prefix} SS1 Hard"),
            ("effort @ SS2", (2, "Easy"), (2, "Hard"), f"{label_prefix} SS2 Easy", f"{label_prefix} SS2 Hard"),
        ]

        fig, axes = plt.subplots(len(comparisons), 2, figsize=figsize, gridspec_kw={"width_ratios": [3, 1]})

        results = {}
        for row, (name, key_a, key_b, label_a, label_b) in enumerate(comparisons):
            results[name] = self.plot_comparison(
                cells[key_a], cells[key_b], label_a, label_b,
                window=window, axes=axes[row], cluster_kwargs=cluster_kwargs,
                title=f"{label_prefix}: {name}",
            )

        plt.tight_layout()
        return results
