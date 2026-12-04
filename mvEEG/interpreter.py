import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as sista
from statsmodels.stats.multitest import multipletests
from .dataloader import DataLoader
from .plot_utils import get_plot_line, plot_trial_phases, apply_plot_xlim
import pingouin as pg

# Single source of truth for the contrast y-axis label. Jones et al. (2024) name
# the METRIC "hyperplane contrast" and the QUANTITY it measures "decodability"
# ("Decodability was defined as the contrast between the two conditions'
# distances from the hyperplane"); Suplica et al. (2025) and Chang et al. (2026)
# follow the same usage.
#
# Axes are labelled with the metric rather than the concept: the number plotted
# is literally the contrast between the two conditions' distances from the
# hyperplane, in arbitrary units, and naming it that way means the axis states
# what was computed rather than what it is taken to index.
#
# Change it here and every figure follows.
# "LDC", not "Hyperplane Contrast": the quantity is the cross-validated linear
# discriminant contrast, and naming it that keeps the decoding figures, the
# generalization matrix and the temporal generalization colourbar consistent.
CONTRAST_YLABEL = "LDC (a.u.)"

mpl.rcParams["font.sans-serif"] = "Arial"
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["svg.fonttype"] = "none"


class Interpreter:
    """
    A class to interpret and visualize EEG data for classification experiments.

    Arguments:
    ----------
    labels : list
        A list of labels corresponding to each value in the classification dataset
    data_dir: str
        The root directory of the dataset
    experiment_name: str
        the name of the experiment
    descriptions: list
        A list of descriptions (individual runs) to preload. Any descriptions not specified can still be lazy loaded when called
    subs: list
        A list of subjects to load. If not specified, will load all subjects with non-nan values


    Attributes:
    -----------
    labels : list
        A list of labels corresponding to each value in the classification dataset
    dataset : DataLoader
        An instance of DataLoader to load and manage the dataset. Initialized by the class
    colors : list
        A list of colors for plotting.

    Methods:
    --------
    get_plot_line():
        Takes in a 2D array of shape [subjects, time points] and returns mean, and upper/lower SEM lines.
    plot_single_phase(ax, phase_time, ylim, hide=False):
        Plots a shaded region on the given axis and returns the aggregate stimulus time.
    do_significance_testing(t, a, b=0, test=None, alternative="two-sided", correction_method="fdr_bh"):
        Runs significance testing at each time point and determines the appropriate test.
    plot_acc(dset=None, ax=None, significance_testing=False, phase_times=None, save=False, title=None, ylim=[0, 1], chance_text_y=0.2, chance=0.5, skip_aesthetics=False, color="tab:red", sig_y=None, label=None):
        Plots accuracy for one subject for one condition.
    plot_hyperplane(labels, dset=None, ax=None, phase_times=None, title=None, ylim=[-4, 4], legend_title="Trial condition", legend_pos="lower right", label_text_x=-105, label_text_ys=[-3.4, 2.8], stim_label_xy=[100, 3.5], arrow_ys=[-1.1, 1.2], arrow_labels=None, significance_testing=False, sig_pairs=[(0, 1)], sig_ys=[0.2], alternatives=["greater"], sig_colors=["C0"]):
        Plots the hyperplane for the given labels and dataset.
    plot_hyperplane_contrast(dset=None, ax=None, pair=None, significance_testing=False, phase_times=None, title=None, ylim=[-1, 5], skip_aesthetics=False, color="tab:red", sig_y=None, label=None):
        Plots the hyperplane contrast for the given dataset and pair.
    plot_confusion_matrix(labels=None, dset=None, ax=None, earliest_t=200, lower=0, upper=1, chance=None, color_map=plt.cm.RdGy_r, title=""):
        Plots the confusion matrix for the classifier.
    plot_2_contrasts(dsets, pairs, labels, colors=["C0", "C1"], ax=None, significance_from_zero=False, significance_between=False, sig_y_between=3, sig_color=None, test_tail="two-sided", sig_ys=[-0.5, -0.6], **kwargs):
        Plots two hyperplane contrast graphs on the axis for comparison.
    plot_2_contrasts_bar(dsets, pairs, labels, t_start=200, ax=None, significance_between=False, sig_y=1, test_tail="two-sided", ylim=None, title=None, **kwargs):
        Plots two hyperplane contrasts as a bar graph and computes the Bayes factor between the two.
    """

    def __init__(
        self,
        labels: list,
        data_dir: str,
        experiment_name: str,
        descriptions: list | None = None,
        subs: list | None = None,
        trial_phases: dict | None = None,
    ):

        self.dataset = DataLoader(
            root_dir=data_dir,
            data_type="classification",
            experiment_name=experiment_name,
            descriptions=descriptions,
            subs=subs,
        )

        self.labels = labels
        self.colors = ["royalblue", "firebrick", "forestgreen", "orange", "purple", "cyan"]
        self.trial_phases = trial_phases


    @staticmethod
    def _sig_scatter(ax, t, sig05, sig10, sig_y, color, p=None, plot_null=False):
        """
        Draw significance markers on ax.

        plot_null=False (default): show H1 evidence
          - pointwise/cluster: filled squares where p < 0.05
          - bayes_ttest: open squares BF in [threshold, 10), filled squares BF >= 10

        plot_null=True: show H0 evidence instead (bayes_ttest only)
          - faded filled circles where BF < 1
        """
        # Full time vector: do_significance_testing now returns one value per
        # timepoint, pre-stimulus included, so slicing here would misalign the
        # markers against the data by however many baseline samples there are.
        t_post = np.asarray(t)

        if plot_null:
            # H0 mode: only show where data favor null (BF < 1)
            if p is not None and sig10 is not None:
                null_mask = p < 1.0
                if null_mask.any():
                    ax.scatter(t_post[null_mask], np.full(null_mask.sum(), sig_y),
                               color=color, s=10, marker="o", zorder=999,
                               alpha=0.3, linewidths=0.5)
        else:
            # H1 mode: show where data favor alternative
            if sig10 is None:
                # pointwise / cluster: all filled squares
                if sig05.any():
                    ax.scatter(t_post[sig05], np.full(sig05.sum(), sig_y),
                               color=color, s=10, marker="s", zorder=999,
                               linewidths=0.5)
            else:
                # bayes_ttest: open for moderate, filled for strong
                mod    = sig05 & ~sig10
                strong = sig10
                if mod.any():
                    ax.scatter(t_post[mod], np.full(mod.sum(), sig_y),
                               s=10, marker="s", zorder=999,
                               facecolors="none", edgecolors=color, linewidths=0.5)
                if strong.any():
                    ax.scatter(t_post[strong], np.full(strong.sum(), sig_y),
                               color=color, s=10, marker="s", zorder=999,
                               linewidths=0.5)

    @staticmethod
    def do_significance_testing(
        t,
        a,
        b=0,
        test=None,
        alternative="two-sided",
        correction_method="fdr_bh",
        sig_test="pointwise",
        sig_test_kwargs=None,
    ):
        """
        Perform significance testing on the provided data.

        Parameters:
        t (array-like): Time points corresponding to the data.
        a (array-like, shape (n_subs, n_times)): Data array to test.
        b (array-like or scalar, optional): Comparison data or scalar baseline. Default is 0.
        test (callable, optional): Statistical test function (pointwise path only). Default is None.
        alternative (str, optional): "two-sided", "less", or "greater". Default is "two-sided".
        correction_method (str, optional): FDR/FWER correction method (pointwise path only). Default is "fdr_bh".
        sig_test (str, optional): Which test to run. One of:
            "pointwise"   — per-timepoint t-test + FDR/FWER correction (default)
            "cluster"     — MNE cluster permutation test
            "bayes_ttest" — Bayesian t-test per timepoint (JZS prior, analytically exact)
                            Reports BF10 at each timepoint; significance threshold is BF > bf_threshold.
        sig_test_kwargs (dict, optional): Extra keyword arguments forwarded to the chosen test:
            "pointwise":   (none currently used beyond correction_method)
            "cluster":     n_permutations (int, default 10000), cluster_alpha (float, default 0.05),
                           n_jobs (int, default -1)
            "bayes_ttest": bf_threshold (float, default 3.0), r (float, default 0.707)

        Returns:
        A tuple containing:
            - p (array-like): p-values or BF10 values, one per timepoint in `t`
              (the FULL epoch, pre-stimulus included).
            - sig05 (array-like): Boolean array indicating significance at threshold.
        """
        if sig_test_kwargs is None:
            sig_test_kwargs = {}

        # EVERY timepoint is tested, including the pre-stimulus period.
        #
        # This used to restrict to t > 0. Two reasons it no longer does:
        #   1. The baseline period is where a confound announces itself. A
        #      contrast that is already significant before the stimulus appears
        #      cannot be stimulus processing, and hiding those timepoints hides
        #      exactly the diagnostic that matters -- which is how pre-stimulus
        #      pupil effort decoding went unnoticed until it was looked for.
        #   2. Restricting the window changes the multiple-comparison denominator.
        #      Under FDR, fewer comparisons means smaller q for the same p; under
        #      cluster permutation, the window defines what a cluster can span.
        #      Testing the full epoch makes the correction independent of an
        #      arbitrary display choice.
        #
        # Returned arrays are therefore the SAME LENGTH as t. Callers that used to
        # write `mask[t > 0] = sig05` must now assign the whole array.
        t_mask = np.ones(len(t), dtype=bool)
        a_post = a[:, t_mask]
        diff   = a_post - b if isinstance(b, (int, float)) else a_post - b[:, t_mask]
        n_post = diff.shape[1]
        t_post = t[t_mask]

        tail_map = {"two-sided": 0, "greater": 1, "less": -1}

        # ── cluster permutation ───────────────────────────────────────────────
        if sig_test == "cluster":
            from mne.stats import permutation_cluster_1samp_test

            # 10000 permutations is the project default. With 21 subjects the
            # exact permutation space is 2**21 = 2,097,152 sign flips, so 10000 is
            # a random subset and the p-value has a Monte-Carlo floor of 1/10001.
            n_permutations = sig_test_kwargs.get("n_permutations", 10000)
            cluster_alpha  = sig_test_kwargs.get("cluster_alpha",  0.05)
            n_jobs         = sig_test_kwargs.get("n_jobs", -1)
            tail           = tail_map.get(alternative, 0)
            # tail=1 with alternative="greater" is the above-chance test: MNE then
            # forms clusters from positive excursions only and the threshold is
            # one-tailed. Passing "two-sided" here (as the between-contrast tests
            # do) gives tail=0, which is a different question and is intended.
            _, clusters, cluster_pv, _ = permutation_cluster_1samp_test(
                diff,
                n_permutations=n_permutations,
                tail=tail,
                threshold=None,
                n_jobs=n_jobs,
                seed=42,
                verbose=False,
            )

            p     = np.ones(n_post)
            sig05 = np.zeros(n_post, dtype=bool)

            print(f"  Test type : cluster permutation (tail={tail}, "
                  f"n_permutations={n_permutations}, all {n_post} timepoints)")
            if len(clusters) == 0:
                print("  Clusters  : none found")
            else:
                print(f"  Clusters  : {len(clusters)} found")
                for i, (cluster, pval) in enumerate(zip(clusters, cluster_pv)):
                    cluster_times = t_post[cluster[0]]
                    print(
                        f"    cluster {i+1}: "
                        f"t=[{cluster_times[0]}, {cluster_times[-1]}] ms, "
                        f"n={len(cluster_times)}, p={pval:.4f}"
                    )
                    p[cluster[0]]     = pval
                    sig05[cluster[0]] = pval < cluster_alpha

            sig10 = None  # not applicable for cluster permutation

        # ── bayesian t-test (JZS prior, per timepoint) ───────────────────────
        # NOTE: A Bayesian t-test per timepoint (JZS prior, analytically exact)
        # was explored but found to have convergence issues with subject-averaged data
        # (one obs per subject per timepoint). It would be appropriate with fold-level
        # accuracy data. For now, per-timepoint JZS Bayes factors are used instead —
        # analytically exact, no MCMC required, well-established (Rouder et al. 2009).
        elif sig_test == "bayes_ttest":
            import pingouin as pg

            bf_threshold = sig_test_kwargs.get("bf_threshold", 3.0)
            r            = sig_test_kwargs.get("r", 0.707)   # JZS Cauchy prior width

            print(f"  Test type : Bayesian t-test per timepoint (JZS prior, r={r})")
            print(f"  BF threshold: {bf_threshold}")

            bf_vals = np.ones(n_post)
            sig05   = np.zeros(n_post, dtype=bool)

            for ti in range(n_post):
                t_stat, _ = sista.ttest_1samp(diff[:, ti], 0, alternative=alternative)
                bf = pg.bayesfactor_ttest(
                    t=t_stat,
                    nx=diff.shape[0],
                    alternative=alternative,
                    r=r,
                )
                bf_vals[ti] = float(bf)
                sig05[ti]   = float(bf) > bf_threshold

            p = bf_vals
            sig10 = bf_vals > 10
            print(f"  BF > {bf_threshold} (moderate, open):  {int(sig05.sum())}/{n_post} timepoints")
            print(f"  BF > 10 (strong, filled): {int(sig10.sum())}/{n_post} timepoints")

        # ── pointwise t-test ──────────────────────────────────────────────────
        # Explicitly named, and anything unrecognised RAISES rather than landing
        # here. This used to be a bare `else`, so sig_test=None, a typo, or
        # "Cluster" with a capital silently ran a pointwise t-test while the
        # caller believed it had asked for cluster permutation -- a difference
        # that changes the markers but nothing else visible.
        elif sig_test not in ("pointwise", None) :
            raise ValueError(
                f"unknown sig_test={sig_test!r}. Expected 'cluster', "
                f"'bayes_ttest' or 'pointwise'.")
        else:
            if test is None:
                if isinstance(b, (int, float)):
                    test = sista.ttest_1samp
                elif a.size == b.size:
                    test = sista.ttest_rel

            _, p = test(a, b, alternative=alternative)
            p = p[t_mask]
            if correction_method is not None:
                _, p, _, _ = multipletests(p, alpha=0.05, method=correction_method)

            sig05 = p < 0.05
            sig10 = None  # not applicable for pointwise
            print(f"  Test type : pointwise t-test + {correction_method} correction")

        n_sig = int(sig05.sum())
        n_tot = len(sig05)
        print(f"  Significant timepoints: {round(n_sig/n_tot*100, 2)}% ({n_sig}/{n_tot})")

        return p, sig05, sig10

    def plot_acc(
        self,
        dset=None,
        ax=None,
        significance_testing=False,
        save=False,
        title=None,
        ylim=[0, 1],
        chance_text_y=0.2,
        chance=0.5,
        skip_aesthetics=False,
        color="tab:red",
        sig_y=None,
        label=None,
        trial_phases=None,
        sig_test="pointwise",
        sig_test_kwargs=None,
        plot_null=False,
    ):
        """
        Plots accuracy for one subject for one condition
        Arguments:
        dset (str): description of the condition to plot (can leave blank if only one condition)
        ax (matplotlib axis): axis to plot into (creates if doesn't exist)
        significance_testing (bool): run significance testing and plot significance dots
        phase_times: dictionary or list of lists of phase times
        save (bool): whether to save figure
        title (str): title of figure
        ylim (list of 2 floats): y limits of figure
        chance_text_y (float): y position of chance label
        chance (float): chance level for plot (defaults to 0.5)
        skip_aesthetics (bool): set to True to skip aesthetic features and only plot the line
        color (str): color of line
        sig_y (float): y position of significance dots
        label (str): label of line
        sig_test (str): "pointwise", "cluster", or "bayes_ttest"
        sig_test_kwargs (dict): extra kwargs forwarded to do_significance_testing
        plot_null (bool): if True, plot markers where BF < 1 (evidence for H0); bayes_ttest only
        """

        # extract values and average over iterations

        acc, acc_shuff, t = self.dataset.get_data(dset, keys=["accuracy", "shuffledAccuracy", "times"])

        acc = acc.mean(1)
        acc_shuff = acc_shuff.mean(1)

        acc_mean, acc_upper, acc_lower = get_plot_line(acc)
        acc_shuff_mean, acc_shuff_upper, acc_shuff_lower = get_plot_line(acc_shuff)

        sig_y = chance - 0.05 if sig_y is None else sig_y

        if ax is None:
            _, ax = plt.subplots()

        ax.plot(t, acc_mean, color=color, label=label, linewidth=2)
        ax.fill_between(t, acc_upper, acc_lower, color=color, alpha=0.5)

        ax.plot(t, acc_shuff_mean, color="gray")
        ax.fill_between(t, acc_shuff_upper, acc_shuff_lower, color="gray", alpha=0.5)

        if significance_testing:
            p, sig05, sig10 = self.do_significance_testing(
                t, acc, acc_shuff, alternative="greater",
                sig_test=sig_test,
                sig_test_kwargs=sig_test_kwargs,
            )
            self._sig_scatter(ax, t, sig05, sig10, sig_y, color, p=p, plot_null=plot_null)

        if not skip_aesthetics:
            trial_phases = self.trial_phases if trial_phases is None else trial_phases
            plot_trial_phases(ax, trial_phases, ylim)
            ax.plot(t, np.ones((len(t))) * chance, "--", color="gray", zorder=0)
            # aesthetics
            ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
            ax.yaxis.set_ticks_position("left")
            ax.xaxis.set_ticks_position("bottom")
            ax.yaxis.set_ticks(np.arange(0.1, 1.1, 0.1))
            plt.setp(ax.get_xticklabels(), fontsize=14)
            plt.setp(ax.get_yticklabels(), fontsize=14)
            # NOTE: ax.set_* not plt.* -- pyplot's stateful calls act on the
            # CURRENT axes, which in a multi-panel figure is whichever subplot
            # was created last, not the `ax` this call was handed. That silently
            # applied every panel's limits to the final subplot and left the rest
            # autoscaled (visible as one panel with different x limits).
            apply_plot_xlim(ax, t)
            ax.set_ylim(ylim)
            # ax.legend(loc="lower right", frameon=False, fontsize=None)

            # labelling
            ax.set_xlabel("Time from stimulus onset (ms)", fontsize=14)
            ax.set_ylabel("Classification accuracy", fontsize=14)

            if title is not None:
                ax.set_title(title, fontsize=18)
        return ax

    def plot_acc_indiv(
        self,
        dset=None,
        subplot_shape=None,
        significance_testing=False,
        save=False,
        title=None,
        ylim=[0, 1],
        chance_text_y=0.2,
        chance=0.5,
        skip_aesthetics=False,
        color="tab:red",
        sig_y=None,
        label=None,
        trial_phases=None,
        sig_test="pointwise",
        sig_test_kwargs=None,
        plot_null=False,
    ):
        """
        Plots accuracy for one subject for one condition
        Arguments:
        dset (str): description of the condition to plot (can leave blank if only one condition)
        ax (matplotlib axis): axis to plot into (creates if doesn't exist)
        significance_testing (bool): run significance testing and plot significance dots
        trial_phases: dictionary or list of lists of 2 items describing when different phases occured
        save (bool): whether to save figure
        title (str): title of figure
        ylim (list of 2 floats): y limits of figure
        chance_text_y (float): y position of chance label
        chance (float): chance level for plot (defaults to 0.5)
        skip_aesthetics (bool): set to True to skip aesthetic features and only plot the line
        color (str): color of line
        sig_y (float): y position of significance dots
        label (str): label of line
        sig_test (str): "pointwise", "cluster", or "bayes_ttest"
        sig_test_kwargs (dict): extra kwargs forwarded to do_significance_testing
        plot_null (bool): if True, plot markers where BF < 1 (evidence for H0); bayes_ttest only
        """

        # extract values and average over iterations

        acc, acc_shuff, t = self.dataset.get_data(dset, keys=["accuracy", "shuffledAccuracy", "times"])

        if subplot_shape is None:
            subplot_shape = (1, acc.shape[0])

        fig, axes = plt.subplots(subplot_shape[0], subplot_shape[1], figsize=(15, 5))

        for i in range(acc.shape[0]):
            acc_sub = acc[i]
            acc_shuff_sub = acc_shuff[i]

            ax = axes[i] if acc.shape[0] > 1 else axes

            acc_mean, acc_upper, acc_lower = get_plot_line(acc_sub)
            acc_shuff_mean, acc_shuff_upper, acc_shuff_lower = get_plot_line(acc_shuff_sub)

            sig_y = chance - 0.05 if sig_y is None else sig_y

            ax.plot(t, acc_mean, color=color, label=label, linewidth=2)
            ax.fill_between(t, acc_upper, acc_lower, color=color, alpha=0.5)

            ax.plot(t, acc_shuff_mean, color="gray")
            ax.fill_between(t, acc_shuff_upper, acc_shuff_lower, color="gray", alpha=0.5)

            if significance_testing:
                p, sig05, sig10 = self.do_significance_testing(
                    t, acc_sub, acc_shuff_sub, alternative="greater",
                    sig_test=sig_test,
                    sig_test_kwargs=sig_test_kwargs,
                )
                self._sig_scatter(ax, t, sig05, sig10, sig_y, color, p=p, plot_null=plot_null)

            if not skip_aesthetics:
                trial_phases = self.trial_phases if trial_phases is None else trial_phases
                plot_trial_phases(ax, trial_phases, ylim)
                ax.plot(t, np.ones((len(t))) * chance, "--", color="gray", zorder=0)
                # aesthetics
                ax.spines["right"].set_visible(False)
                ax.spines["top"].set_visible(False)
                ax.yaxis.set_ticks_position("left")
                ax.xaxis.set_ticks_position("bottom")
                ax.yaxis.set_ticks(np.arange(0.1, 1.1, 0.1))
                plt.setp(ax.get_xticklabels(), fontsize=14)
                plt.setp(ax.get_yticklabels(), fontsize=14)
                # ax.set_* not plt.* -- see the note in plot_acc.
                apply_plot_xlim(ax, t)
                ax.set_ylim(ylim)
                # ax.legend(loc="lower right", frameon=False, fontsize=11)

                # labelling
                ax.set_xlabel("Time from stimulus onset (ms)")
                ax.set_ylabel("Classification accuracy", fontsize=14)
                ax.set_title(f"Sub {i}", fontsize=18)
        return fig

    def plot_hyperplane(
        self,
        labels,
        dset=None,
        ax=None,
        title=None,
        ylim=(-4, 4),
        legend_title="Trial condition",
        legend_pos="lower right",
        label_text_x=-105,
        label_text_ys=(-3.4, 2.8),
        stim_label_xy=(100, 3.5),
        arrow_ys=(-1.1, 1.2),
        arrow_labels=None,
        significance_testing=False,
        sig_pairs=((0, 1)),
        sig_ys=(0.2),
        alternatives=["greater"],
        sig_colors=["C0"],
        trial_phases=None,
        sig_test="pointwise",
        sig_test_kwargs=None,
        plot_null=False,
    ):
        """
        Plots the hyperplane for the given dataset and labels.
        Parameters:
        -----------
        labels : list
            List of condition labels to plot.
        dset : str, optional
            Dataset identifier to retrieve data from. Default is None.
        ax : matplotlib.axes.Axes, optional
            Axes object to plot on. If None, a new figure and axes are created. Default is None.
        trial_phases: dictionary or list of lists of 2 items describing when different phases occured
        title : str, optional
            Title of the plot. Default is None.
        ylim : list, optional
            Y-axis limits for the plot. Default is [-4, 4].
        legend_title : str, optional
            Title for the legend. Default is "Trial condition".
        legend_pos : str, optional
            Position of the legend. Default is "lower right".
        label_text_x : int, optional
            X-coordinate for the label text. Default is -105.
        label_text_ys : list, optional
            Y-coordinates for the label text. Default is [-3.4, 2.8].
        stim_label_xy : list, optional
            Coordinates for the stimulus label. Default is [100, 3.5].
        arrow_ys : list, optional
            Y-coordinates for the arrows. Default is [-1.1, 1.2].
        arrow_labels : list, optional
            Labels for the arrows. If None, defaults to the first two labels. Default is None.
        significance_testing : bool, optional
            Whether to perform significance testing. Default is False.
        sig_pairs : list, optional
            Pairs of conditions to test for significance. Default is [(0, 1)].
        sig_ys : list, optional
            Y-coordinates for significance markers. Default is [0.2].
        alternatives : list, optional
            List of alternative hypotheses for significance testing. Default is ["greater"].
        sig_colors : list, optional
            Colors for significance markers. Default is ["C0"].
        sig_test (str): "pointwise", "cluster", or "bayes_ttest"
        sig_test_kwargs (dict): extra kwargs forwarded to do_significance_testing

        """

        confidence_scores, t = self.dataset.get_data(dset, keys=["confidenceScores", "times"])

        confidence_scores = confidence_scores.mean(1)

        if ax is None:
            _, ax = plt.subplots()

        ax.plot(t, np.zeros((len(t))), "--", color="gray")

        condition_subset = [self.labels.index(label) for label in labels]
        if len(condition_subset) == 0:
            raise ValueError(f"No conditions were selected from {self.labels}")

        for i, condition in enumerate(condition_subset):
            mean, upper, lower = get_plot_line(confidence_scores[:, condition])
            ax.plot(t, mean, color=self.colors[i], label=labels[i], linewidth=2)
            ax.fill_between(t, upper, lower, color=self.colors[i], alpha=0.5)

        leg = ax.legend(title=legend_title, loc=legend_pos, fontsize=12)
        plt.setp(leg.get_title(), fontsize=12)

        # aesthetics
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.yaxis.set_ticks_position("left")
        ax.xaxis.set_ticks_position("bottom")
        plt.setp(ax.get_xticklabels(), fontsize=14)

        ax.set_ylim(ylim)

        trial_phases = self.trial_phases if trial_phases is None else trial_phases
        plot_trial_phases(ax, trial_phases, ylim)

        if significance_testing:
            sig_pairs = [self._get_pair_from_label(pair) for pair in sig_pairs]
            if len(alternatives) < len(sig_pairs):
                alternatives = alternatives + [[alternatives[0]] * (len(sig_pairs) - len(alternatives))][0]
            if len(sig_colors) < len(sig_pairs):
                sig_colors = sig_colors + [f"C{i}" for i in range(len(sig_colors), len(sig_pairs))]
            if len(sig_ys) < len(sig_pairs):
                sig_ys = sig_ys + [sig_ys[-1] + 0.2 * i for i in range(len(sig_pairs) - len(sig_ys))]

            for pair, alternative, color, y in zip(sig_pairs, alternatives, sig_colors, sig_ys):
                pair_labels = [self.labels[pair[0]], self.labels[pair[1]]]
                print(f"\n  [{pair_labels[0]} vs {pair_labels[1]}, alternative={alternative}]")
                p, sig05, sig10 = self.do_significance_testing(
                    t,
                    confidence_scores[:, pair[0]],
                    confidence_scores[:, pair[1]],
                    alternative=alternative,
                    sig_test=sig_test,
                    sig_test_kwargs=sig_test_kwargs,
                )
                self._sig_scatter(ax, t, sig05, sig10, y, color, p=p, plot_null=plot_null)

        # ax.set_* not plt.* -- see the note in plot_acc.
        ax.set_title(title, fontsize=18)
        ax.set_xlabel("Time from stimulus onset (ms)", fontsize=14)
        ax.set_ylabel("Distance from hyperplane (a.u.)", fontsize=14)
        if arrow_labels is None:
            arrow_labels = [labels[0], labels[1]]

        plt.text(
            label_text_x,
            label_text_ys[0],
            f"Predicted\n{arrow_labels[0]}",
            fontsize=12,
            ha="center",
        )
        plt.text(
            label_text_x,
            label_text_ys[1],
            f"Predicted\n{arrow_labels[1]}",
            fontsize=12,
            ha="center",
        )
        #plt.text(stim_label_xy[0], stim_label_xy[1], "Stim", fontsize=14, ha="center", c="k")
        plt.arrow(label_text_x, arrow_ys[0], 0, -1, head_width=45, head_length=0.25, color="k")
        plt.arrow(label_text_x, arrow_ys[1], 0, 1, head_width=45, head_length=0.25, color="k")

    def _get_pair_from_label(self, pair):
        """
        Helper function to translate labeled pairs into numerical ones
        """

        if pair is None:
            pair = [0, 1]
        elif all([type(p) == int for p in pair]):
            pair = pair
        elif all([type(p) == str for p in pair]):
            pair = [self.labels.index(p) for p in pair]
        else:
            raise ValueError("Invalid Conditions. Must be None, a list of ints, or a list of str")

        return pair

    def plot_hyperplane_contrast(
        self,
        dset=None,
        ax=None,
        pair=None,
        significance_testing=False,
        title=None,
        ylim=[-1, 5],
        skip_aesthetics=False,
        color="tab:red",
        sig_y=None,
        label=None,
        trial_phases=None,
        sig_test="pointwise",
        sig_test_kwargs=None,
        plot_null=False,
        ylabel=CONTRAST_YLABEL,
    ):
        """
        Plots accuracy for one subject for one condition
        Arguments:
        dset (str): description of the condition to plot (can leave blank if only one condition)
        ax (matplotlib axis): axis to plot into (creates if doesn't exist)
        pair: which pair to calculate
        significance_testing (bool): run significance testing and plot significance dots
        trial_phases: dictionary or list of lists of 2 items describing when different phases occured
        save (bool): whether to save figure
        title (str): title of figure
        ylim (list of 2 floats): y limits of figure
        skip_aesthetics (bool): set to True to skip aesthetic features and only plot the line
        color (str): color of line
        sig_y (float): y position of significance dots
        label (str): label of line
        sig_test (str): "pointwise", "cluster", or "bayes_ttest"
        sig_test_kwargs (dict): extra kwargs forwarded to do_significance_testing
        ylabel (str): y-axis label text; defaults to CONTRAST_YLABEL
        """

        pair = self._get_pair_from_label(pair)

        confidence_scores, t = self.dataset.get_data(dset, keys=["confidenceScores", "times"])
        contrast = np.mean(confidence_scores[:, :, pair[1]] - confidence_scores[:, :, pair[0]], axis=1)

        mean, upper, lower = get_plot_line(contrast)

        sig_y = -0.05 if sig_y is None else sig_y

        if ax is None:
            _, ax = plt.subplots()

        ax.plot(t, mean, color=color, label=label, linewidth=2)
        ax.fill_between(t, upper, lower, color=color, alpha=0.5)

        if significance_testing:
            p, sig05, sig10 = self.do_significance_testing(
                t, contrast, 0, alternative="greater",
                sig_test=sig_test,
                sig_test_kwargs=sig_test_kwargs,
            )
            self._sig_scatter(ax, t, sig05, sig10, sig_y, color, p=p, plot_null=plot_null)

        if not skip_aesthetics:
            trial_phases = self.trial_phases if trial_phases is None else trial_phases
            plot_trial_phases(ax, trial_phases, ylim)
            ax.plot(t, np.zeros((len(t))), "--", color="gray", zorder=0)
            # aesthetics
            ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
            ax.yaxis.set_ticks_position("left")
            ax.xaxis.set_ticks_position("bottom")
            # ax.yaxis.set_ticks(np.arange(.1, 1.1, .1))
            plt.setp(ax.get_xticklabels(), fontsize=14)
            plt.setp(ax.get_yticklabels(), fontsize=14)
            # NOTE: ax.set_* not plt.* -- pyplot's stateful calls act on the
            # CURRENT axes, which in a multi-panel figure is whichever subplot
            # was created last, not the `ax` this call was handed. That silently
            # applied every panel's limits to the final subplot and left the rest
            # autoscaled (visible as one panel with different x limits).
            apply_plot_xlim(ax, t)
            ax.set_ylim(ylim)
            ax.legend(loc="lower right", frameon=False, fontsize=11)

            # labelling
            ax.set_xlabel("Time from stimulus onset (ms)", fontsize=14)
            ax.set_ylabel(ylabel, fontsize=14)
            if title is not None:
                ax.set_title(title, fontsize=18)
        return ax

    def plot_confusion_matrix(
        self,
        labels=None,
        dset=None,
        ax=None,
        earliest_t=200,
        lower=0,
        upper=1,
        chance=None,
        color_map=plt.cm.RdGy_r,
        title="",
    ):
        """
        plots the confusion matrix for the classifier

        Arguments:
        dset (str): description of the condition to plot (can leave blank if only one condition)
        labels (list of str): labels for the confusion matrix
        ax (matplotlib axis): axis to plot into (creates if doesn't exist)
        earliest_t (int): time to start plotting from (should be start of delay period)\
        lower (float): lower bound of color map
        upper (float): upper bound of color map
        chance (float): chance level for plot (defaults to 0.5)
        color_map (matplotlib color map): color map for plot
        title (str): title of plot
        """

        conf_mat, t = self.dataset.get_data(dset, keys=["confusionMatrix", "times"])

        if ax is None:
            _, ax = plt.subplots()

        cm = np.mean(conf_mat[..., t > earliest_t], axis=(0, 1, -1))

        # Normalize
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        # Get labels and chance level, if necessary
        if labels is None:
            labels = self.labels

        if chance is None:
            chance = (upper - lower) / cm.shape[0]

        # Generate plot
        ax = sns.heatmap(
            cm,
            center=chance,
            vmin=lower,
            vmax=upper,
            xticklabels=labels,
            yticklabels=labels,
            # non-arg aesthetics
            annot=True,
            square=True,
            annot_kws={"fontsize": 16},
            linewidths=0.5,
            cmap=color_map,
            ax=ax,
        )

        # Clean up axes -- ax.* not plt.*, see the note in plot_acc
        ax.set_ylabel("True Label", fontsize=16)
        ax.set_title("Predicted Label", fontsize=16)
        ax.tick_params(axis="y", labelrotation=0)
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=15,
            labelbottom=False,
            bottom=False,
            top=False,
            labeltop=True,
            left=False,
        )
        plt.suptitle(title)

        plt.tight_layout()
        return ax

    ## functions to plot multiple of something
    def plot_2_contrasts(
        self,
        dsets,
        pairs,
        labels,
        colors=["C0", "C1"],
        ax=None,
        significance_from_zero=False,
        significance_between=False,
        sig_y_between=3,
        sig_color=None,
        test_tail="two-sided",
        sig_ys=(-0.5, -0.6),
        sig_test="pointwise",
        sig_test_kwargs=None,
        plot_null=False,
        ylabel=CONTRAST_YLABEL,
        **kwargs,
    ):
        """
        Plots N hyperplane contrast graphs on one axis. Useful for comparing
        crosstraining across any number of conditions.

        Wrapper for plot_hyperplane_contrast.

        Arguments:
        dsets (list of N str): dataset descriptions, one per contrast line
        pairs (list of N tuples): condition pairs to contrast, eg [("C2","C1"),("O2","O1")]
        labels (list of N str): legend labels, one per contrast
        colors (list of str): colors per line; auto-extended with "C{i}" if too short
        ax (matplotlib axis): axis to plot into (creates if doesn't exist)
        significance_from_zero (bool): if True, test each contrast against zero and plot
            per-line significance dots at sig_ys positions
        significance_between (bool): if True, test each contrast against the first
            (anchor) contrast; sig markers are drawn in each contrast's own color
        sig_y_between (float): y position of the between-contrast significance dots
        sig_color (str or None): colour for the BETWEEN-contrast significance
            markers. None (default) uses each compared line's own colour, which is
            the historical behaviour. Pass a single colour to draw every
            between-contrast marker in it -- useful when several panels are read
            together and the between-row should be visually distinct from the
            vs-zero rows.
        test_tail (str): tail of the test to run
        sig_ys (list of floats): y positions of per-line significance dots;
            auto-extended if shorter than the number of contrasts
        sig_test (str): "pointwise", "cluster", or "bayes_ttest"
        sig_test_kwargs (dict): extra kwargs forwarded to do_significance_testing
        ylabel (str): y-axis label text; defaults to CONTRAST_YLABEL
        Other kwargs are passed to plot_hyperplane_contrast.

        dsets, pairs, and labels must all be the same length.
        """

        if ax is None:
            _, ax = plt.subplots()

        n = len(pairs)
        if len(dsets) != n or len(labels) != n:
            raise ValueError(
                f"dsets, pairs, and labels must be the same length "
                f"(got {len(dsets)}, {n}, {len(labels)})"
            )

        # Extend colors / sig_ys if fewer were supplied than there are contrasts.
        colors = list(colors)
        if len(colors) < n:
            colors = colors + [f"C{i}" for i in range(len(colors), n)]
        sig_ys = list(sig_ys)
        if len(sig_ys) < n:
            step = (sig_ys[1] - sig_ys[0]) if len(sig_ys) >= 2 else -0.1
            sig_ys = sig_ys + [
                sig_ys[-1] + step * (i + 1) for i in range(n - len(sig_ys))
            ]

        custom_lines = [
            mpl.lines.Line2D([0], [0], color=colors[i], lw=4) for i in range(n)
        ]

        for i in range(n):
            self.plot_hyperplane_contrast(
                dset=dsets[i],
                color=colors[i],
                pair=pairs[i],
                label=labels[i],
                ax=ax,
                sig_y=sig_ys[i],
                skip_aesthetics=(i > 0),
                significance_testing=significance_from_zero,
                sig_test=sig_test,
                sig_test_kwargs=sig_test_kwargs,
                plot_null=plot_null,
                ylabel=ylabel,
                **kwargs,
            )
        ax.legend(custom_lines, labels, loc="lower right", frameon=True, fontsize=11)

        if significance_between:
            cs0, t = self.dataset.get_data(dsets[0], keys=["confidenceScores", "times"])
            pair0 = self._get_pair_from_label(pairs[0])
            contrast_0 = np.mean(cs0[:, :, pair0[1]] - cs0[:, :, pair0[0]], axis=1)

            for i in range(1, n):
                csi = self.dataset.get_data(dsets[i], keys=["confidenceScores"])
                pairi = self._get_pair_from_label(pairs[i])
                contrast_i = np.mean(csi[:, :, pairi[1]] - csi[:, :, pairi[0]], axis=1)

                print(f"\n  [between-contrast: line 0 vs line {i}, alternative={test_tail}]")
                p, sig05, sig10 = self.do_significance_testing(
                    t, contrast_0, contrast_i,
                    alternative=test_tail,
                    sig_test=sig_test,
                    sig_test_kwargs=sig_test_kwargs,
                )
                between_color = colors[i] if sig_color is None else sig_color
                self._sig_scatter(ax, t, sig05, sig10, sig_y_between, between_color,
                                  p=p, plot_null=plot_null)

        return ax

    def plot_2_contrasts_bar(
        self,
        dsets,
        pairs,
        labels,
        t_start=200,
        ax=None,
        significance_between=False,
        sig_y=1,
        test_tail="two-sided",
        ylim=None,
        title=None,
        **kwargs,
    ):
        """
        Plots two hyperplane contrasts as a bar graph. Also computes the bayes-factor between the two.

        Arguments:
        dsets (list of 2 str): descriptions of the conditions to plot. One per line
        pairs (list of 2 tuples): pairs of conditions to compare.
          eg: [("C2",'C1"),("O2","O1")].
          The second will be subtracted from the first
        labels (list of 2 str): labels for the legend
        t_start (int): time to start calculating the contrast from
        ax (matplotlib axis): axis to plot into (creates if doesn't exist)
        significance_between (bool): run significance testing between the two contrasts?
        sig_y (float): y position of significance dots
        test_tail (str): tail of the test to run (two-sided, greater, less)
        ylim (list of 2 floats): y limits of figure
        title (str): title of figure


        """

        if ax is None:
            _, ax = plt.subplots()

        cs1, t = self.dataset.get_data(dsets[0], keys=["confidenceScores", "times"])
        cs2 = self.dataset.get_data(dsets[1], keys=["confidenceScores"])
        pair0 = self._get_pair_from_label(pairs[0])
        pair1 = self._get_pair_from_label(pairs[1])

        contrasts = [
            np.mean(cs1[:, :, pair0[1]][..., t > t_start] - cs1[:, :, pair0[0]][..., t > t_start], axis=(1, 2)),
            np.mean(cs2[:, :, pair1[1]][..., t > t_start] - cs2[:, :, pair1[0]][..., t > t_start], axis=(1, 2)),
        ]

        ax = sns.barplot(data=contrasts, errorbar="se", ax=ax, **kwargs)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.hlines(0, -0.5, 1.5, "gray", "--")
        ax.set_ylabel(CONTRAST_YLABEL)
        ax.set_xticks([0, 1], labels)

        plt.tight_layout()

        stats = pg.ttest(contrasts[0], contrasts[1], paired=True, alternative=test_tail)
        p = stats["p-val"].values[0]

        if significance_between:
            ax.plot([0, 1], [sig_y, sig_y], "k")

            if p > 0.05:
                stars = "n.s."
            elif p > 0.01:
                stars = "*"
            elif p > 0.001:
                stars = "**"
            else:
                stars = "***"
            ax.set_title(title)
            ax.text(0.5, sig_y + 0.05, f'{stars}\nBF10 = {stats["BF10"].values[0]}', ha="center")
            print(stats)
