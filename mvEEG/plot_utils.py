import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as sista


def apply_plot_xlim(ax, t, trim="config"):
    """Set the x limits for a time-series panel, honouring PLOT_TRIM_TIMEPOINTS.

    trim="config" reads config.PLOT_TRIM_TIMEPOINTS at CALL time, so flipping the
    toggle in a notebook takes effect on the next figure without re-importing.
    Pass an explicit (lo, hi) to override, or None to force the full epoch.

    Only the limits move. The data, the significance testing and the FDR
    correction are untouched, which is what makes this safe to change freely --
    see the note in config.
    """
    lo, hi = float(np.min(t)), float(np.max(t))
    if trim == "config":
        from config import PLOT_TRIM_TIMEPOINTS as trim
    if trim is not None:
        want_lo, want_hi = trim
        # Clamp to the data: asking for 1000 ms on an epoch that ends at 974 must
        # not stretch the axis past the last sample and imply missing data.
        lo, hi = max(lo, float(want_lo)), min(hi, float(want_hi))
        if not lo < hi:
            raise ValueError(
                f"PLOT_TRIM_TIMEPOINTS={trim} leaves nothing of the "
                f"{np.min(t)}..{np.max(t)} ms epoch")
    ax.set_xlim(lo, hi)
    return lo, hi


def get_plot_line(a):
    """
    Takes in 2D array of shape [subjects,time points].
    Returns mean, and upper/lower SEM lines.
    """
    mean = a.mean(0)
    sem = sista.sem(a, 0)
    upper, lower = mean + sem, mean - sem
    return mean, upper, lower

def _plot_single_phase(ax, phase_time, ylim, hide=False, color="gray", title=None, fontsize=16):
    """
    plots stim bar and does type checking.
    Args:
        ax (matplotlib.axes.Axes): Axis to plot into.
        phase_time (iterable): Iterable of 2 ints.
        ylim (tuple): Y-axis limits of the figure.
        hide (bool, optional): Set to True to not actually plot the bar but return
                                a stim time. Defaults to False.
    """
    if hide:
        return

    assert len(ylim) == 2, "ylim should be a list of 2 floats"
    assert len(phase_time) == 2, "phase_time should be a list or tuple of 2 numbers"

    # axvspan, not fill_between on ylim: the band's vertical extent is in AXES
    # fractions (0 to 1), so it always spans the full height no matter what the
    # y limits are set to afterwards. fill_between fixed the band to whatever
    # ylim held at call time, and any later rescale -- a shared y range applied
    # across figures once every panel has been measured, for instance -- left
    # the band stopping partway up the axes.
    #
    # `ylim` is still accepted, and is still used to place the phase title, so
    # every existing call site works unchanged.
    ax.axvspan(
        phase_time[0],
        phase_time[1],
        color=color,
        alpha=0.5,
        zorder=-999,
    )
    if title is not None:
        # Title in axes fractions too, for the same reason: at a fixed data y it
        # drifted off the top of the panel whenever the limits changed.
        ax.text(
            np.mean(phase_time),
            0.95,
            title,
            transform=ax.get_xaxis_transform(),
            fontsize=fontsize,
            verticalalignment="top",
            horizontalalignment="center",
            color="black",
        )

def plot_trial_phases(ax, trial_phases, ylim, hide=False):
    """
    Plots bars for multiple phases.
    Args:
        ax (matplotlib.axes.Axes): Axis to plot into.
        trial_phases (dict): Dictionary of trial phases.
        ylim (tuple): Y-axis limits of the figure.
        hide (bool, optional): Set to True to not actually plot the bar but return
                                a stim time. Defaults to False.
    """
    if hide:
        return

    assert len(ylim) == 2, "ylim should be a list of 2 floats"

    if type(trial_phases) is dict:
        for phase, time in trial_phases.items():
            _plot_single_phase(ax, time, ylim, hide=hide, title=phase)
    elif type(trial_phases) in [list, tuple] and type(trial_phases[0]) in [list, tuple]:
        for phase_time in trial_phases:
            _plot_single_phase(ax, phase_time, ylim, hide=hide)
    else:
        raise TypeError(
            "trial_phases should either be a dictionary, or an iterable of lists or tuples. If adding a single phase, use  plot_single_phase."
        )
