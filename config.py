"""Study configuration for BODHI. Every notebook and mvEEG read paths and subject lists from here.

Data location: by default the BIDS dataset is expected next to this repository,

    <parent>/bodhi-release/   (this repo)
    <parent>/bids/            (the OpenNeuro dataset)

Set BODHI_BIDS_ROOT to point anywhere else, e.g.

    export BODHI_BIDS_ROOT=/path/to/ds00XXXX
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
BIDS_ROOT = Path(os.environ.get("BODHI_BIDS_ROOT", REPO.parent / "bids")).expanduser().resolve()
ROOT = str(BIDS_ROOT / "derivatives")       # mvEEG expects a str
RAW_ROOT = Path(os.environ.get("BODHI_RAW_ROOT", REPO.parent / "raw")).expanduser()   # preprocessing only

# Effort/difficulty survey (raw jsPsych exports, participant-pool IDs removed in the shared copy)
_shared_survey = BIDS_ROOT / "sourcedata" / "effort-survey"
SURVEY_DIR = _shared_survey if _shared_survey.is_dir() else REPO.parent / "effort-survey" / "data"

FIGURES_ROOT = REPO / "figures"   # notebooks write to FIGURES_ROOT/main or /supplement
TASK_CODE_DIR = REPO / "experiment" / "task"


GOOD_SUBS = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15", "17", "18", "19", "20", "21", "22"]  # subs with complete data and no major issues
BAD_SUBS = ["16"] # not used
PUPIL_BAD_SUBS = []

PUPIL_SUBS = [s for s in GOOD_SUBS if s not in PUPIL_BAD_SUBS]

BAD_CHANS = {
    #"18": ["PO3", "FC6"],
}  # channels you will be dropping later

# Per-subject trial_number values to exclude from behavior before aligning to
# rejection_flags -- confirmed extra/desynced trials in the raw behavior file
# relative to the EEG event stream, found via the diagnostic cell in
# analysis/main/R1-2_behavior_ratings.ipynb. Single source of truth: both
# that notebook and _load_behavior (mvEEG/spatial_decoding.py) reference this
# dict, so a fix only needs to happen in one place.
MANUAL_EXCLUDE = {
    "03": [123, 124, 125, 126, 127, 128],
}

GLOBAL_BAD_CHANS = ["Fp1", "Fp2", "TP9"] # set this to prevent entirely reprocessing subjects just to globally drop channels; should really only be used for TP9 and Fp1 and Fp2
# NOTE: Fp1/Fp2 are dropped here deliberately -- too unstable/noisy to be worth retaining for
# this analysis. They're also excluded from the artifact-rejection decision at the preprocessing
# stage (see REJ_CHANNELS_IGNORE in preprocessing-BODHI.ipynb), which is now a no-op downstream
# since drop_chans_manual removes them before any analysis sees them anyway.

for sub in GOOD_SUBS:
    BAD_CHANS.setdefault(sub, [])
    BAD_CHANS[sub] = list(set(BAD_CHANS[sub] + GLOBAL_BAD_CHANS))

EXPERIMENT_NAME = "Bodhi"

# Nominal (as-programmed) trial phase boundaries: 200 ms memory array, 800 ms
# retention, so the test display is due at 1000 ms post array onset.
# Verified against 33,405 trigger intervals: the array-to-delay interval was
# 206-226 ms (trigger pulse + 10 ms gaze-poll granularity, not stimulus duration),
# and test onset was 1020-1050 ms (M = 1038) for dot cloud and 1034-1078 ms
# (M = 1061) for conjunction. Nominal values are used here because decoding
# timepoints are spaced 25 ms apart (nearest labels 989 and 1014 ms), so 1000 vs
# the measured earliest onset of 1020 partitions the timepoints identically.
# Report the measured values in Methods; label figure shading as nominal.
TRIAL_PHASES = {"Stim.": [0, 200],
                #"Test": [1000, 1500],
                }

# Nominal test-display onset, in ms. SEPARATE from TRIAL_PHASES on purpose.
#
# TRIAL_PHASES says what to SHADE; TEST_ONSET says when the test display is due.
# Those were the same number read from the same place, so commenting out the
# "Test" band -- a display choice -- also silently removed the end of the
# retention interval from four analyses that computed
# DELAY_WINDOW = (TRIAL_PHASES["Stim."][1], TRIAL_PHASES["Test"][0]).
# They now read TEST_ONSET, so the shading can be turned off without moving an
# analysis window.
#
# Measured onsets were 1020-1050 ms (M = 1038) for dot cloud and 1034-1078 ms
# (M = 1061) for conjunction; 1000 is the nominal value and partitions the
# 25 ms decoding grid identically.
TEST_ONSET = 1000

# Keys are the slash-separated group strings used in training_groups/testing_groups.
GROUP_NAMES = {
    # ── Set size decoding (collapsed over effort) ─────────────────────────────
    'dc/adjacent/ss1':              'Dotcloud SS1',
    'dc/adjacent/ss2':              'Dotcloud SS2',
    'conj/ss1':                     'Conj. SS1',
    'conj/ss2':                     'Conj. SS2',

    # ── Effort decoding within set size ───────────────────────────────────────
    'dc/adjacent/largeChg':         'Dotcloud Easy',
    'dc/adjacent/smallChg':         'Dotcloud Hard',

    # ── Set size decoding split by effort ─────────────────────────────────────
    'dc/adjacent/ss1/largeChg':     'Dotcloud SS1 (Easy)',
    'dc/adjacent/ss2/largeChg':     'Dotcloud SS2 (Easy)',
    'dc/adjacent/ss1/smallChg':     'Dotcloud SS1 (Hard)',
    'dc/adjacent/ss2/smallChg':     'Dotcloud SS2 (Hard)',

    # ── Conjunction effort (collapsed over feature type) ──────────────────────
    'conj/only':                    'Conj. Easy',
    'conj/any':                     'Conj. Hard',
    'conj/only/ss1':                'Conj. SS1 (Easy)',
    'conj/only/ss2':                'Conj. SS2 (Easy)',
    'conj/any/ss1':                 'Conj. SS1 (Hard)',
    'conj/any/ss2':                 'Conj. SS2 (Hard)',

    # In GROUP_NAMES, under "Conjunction by feature type":
    'conj/only/color':              'Conj. Color',
    'conj/only/orient':             'Conj. Orient',
    'conj/only/size':               'Conj. Size',

    # ── Conjunction by feature type ───────────────────────────────────────────
    'conj/only/color/ss1':          'Conj. SS1 (Color)',
    'conj/only/color/ss2':          'Conj. SS2 (Color)',
    'conj/only/orient/ss1':         'Conj. SS1 (Orient)',
    'conj/only/orient/ss2':         'Conj. SS2 (Orient)',
    'conj/only/size/ss1':           'Conj. SS1 (Size)',
    'conj/only/size/ss2':           'Conj. SS2 (Size)',
}

# ── Plot-time epoch trim ─────────────────────────────────────────────────────
# Restrict the x range of decoding figures WITHOUT touching the data or the
# statistics. None = show the full epoch; (-250, 1000) = show the rejection
# window only.
#
# THIS IS A VIEW SETTING, NOT AN ANALYSIS SETTING. It is applied as set_xlim at
# draw time, so:
#   * no analysis needs re-running -- the saved arrays are unchanged;
#   * significance is still computed over every timepoint in the saved array, and
#     the BH-FDR correction still spans that full set. Markers outside the window
#     are simply off-screen.
#
# That last point is the reason this is a view setting rather than a slice. If the
# arrays were trimmed BEFORE testing, FDR would correct over fewer comparisons and
# the q-values would change -- the same contrast would gain significance purely
# because the window shrank. Trimming the view cannot do that.
#
# NOTE this is a different thing from Wrangler(trim_timepoints=...), which trims
# at LOAD time, changes the saved grid, and therefore DOES require a re-run and
# DOES change the FDR denominator. decode_pupil.ipynb uses that one deliberately,
# because blinks after 1000 ms are unvouched-for and had to be kept out of the
# classifier, not merely out of the picture.
PLOT_TRIM_TIMEPOINTS = None      # e.g. (-250, 1000)


# Colors keyed by display name (from GROUP_NAMES values).
GROUP_COLORS = {

    # --PRIMARY-- the original anchor/tint palette, with the pair SWAPPED so the
    # darker (saturated Okabe-Ito) member is the HIGH-load condition: SS2, Hard.
    # The tint is the same L=.80/S=.55 derivation as before, now carried by SS1/Easy.
    # Hex values are unchanged from the original set; only which condition holds
    # which value has flipped.
    #
    # Known cost, accepted deliberately: the tints sit at 1.36-1.57:1 contrast
    # against white, below the 3:1 floor usually quoted for graphical objects, so
    # the LOW-load traces are faint in print. Widen the line or add a marker if a
    # particular figure needs them to carry weight.
    #
    # The _tint() helpers in the decoding notebooks are unaffected: they encode the
    # SPLIT (80/20 vs leave-block-out), not load.
    'Dotcloud SS1':     '#B0E8D9',
    'Dotcloud SS2':     '#009E73',
    'Dotcloud Easy':    '#E8D7B0',
    'Dotcloud Hard':    '#E69F00',

    'Conj. SS1':   '#B0D4E8',
    'Conj. SS2':   '#56B4E9',
    'Conj. Easy':  '#E8C9B0',
    'Conj. Hard':  '#D55E00',

    # --SECONDARY: SS x Effort interaction-- hue = set size, tint = effort, with the
    # same swap applied: Hard now holds the saturated anchor, Easy the tint. Set
    # size stays HUE-coded, so "darker = harder" reads within each set size.
    'Dotcloud SS1 (Easy)':      '#E8B0CF',
    'Dotcloud SS1 (Hard)':      '#CC79A7',
    'Dotcloud SS2 (Easy)':      '#B0D4E8',
    'Dotcloud SS2 (Hard)':      '#0072B2',

    'Conj. SS1 (Easy)':    '#B0E8B9',
    'Conj. SS1 (Hard)':    '#228833',
    'Conj. SS2 (Easy)':    '#E8B0B7',
    'Conj. SS2 (Hard)':    '#EE6677',

    # --SECONDARY: Conjunction feature type-- hue = feature, no-SS-split = SS1/anchor color
    'Conj. Color':        '#7B2D8B',
    'Conj. Orient':       '#2D6A4F',
    'Conj. Size':         '#1B4F8A',

    'Conj. SS1 (Color)':   '#7B2D8B',
    'Conj. SS1 (Orient)':  '#2D6A4F',
    'Conj. SS1 (Size)':    '#1B4F8A',
    'Conj. SS2 (Color)':   '#DFB0E8',
    'Conj. SS2 (Orient)':  '#B0E8CF',
    'Conj. SS2 (Size)':    '#B0CAE8',
}

# condition_dict: maps full slash-separated condition names to integer event codes.
# Used by mvEEG.Wrangler. Centralised here so all notebooks share one definition.
CONDITION_DICT = {
    # ── Dotcloud SS1 ──────────────────────────────────────────────────────────
    "dc/ss1/adjacent/XS/largeChg":  11,  "dc/ss1/adjacent/XS/smallChg":  12,
    "dc/ss1/adjacent/S/largeChg":   13,  "dc/ss1/adjacent/S/smallChg":   14,
    "dc/ss1/adjacent/SM/largeChg":  15,  "dc/ss1/adjacent/SM/smallChg":  16,
    "dc/ss1/adjacent/M/largeChg":   17,  "dc/ss1/adjacent/M/smallChg":   18,
    "dc/ss1/adjacent/ML/largeChg":  19,  "dc/ss1/adjacent/ML/smallChg":  20,
    "dc/ss1/adjacent/L/largeChg":   21,  "dc/ss1/adjacent/L/smallChg":   22,
    "dc/ss1/adjacent/XL/largeChg":  23,  "dc/ss1/adjacent/XL/smallChg":  24,
    "dc/ss1/adjacent/XXL/largeChg": 25,  "dc/ss1/adjacent/XXL/smallChg": 26,

    # ── Dotcloud SS2 ──────────────────────────────────────────────────────────
    "dc/ss2/S/adjacent/largeChg":   31,  "dc/ss2/S/adjacent/smallChg":   32,
    "dc/ss2/S/near/largeChg":       33,  "dc/ss2/S/near/smallChg":       34,
    "dc/ss2/S/far/largeChg":        35,  "dc/ss2/S/far/smallChg":        36,
    "dc/ss2/SM/adjacent/largeChg":  37,  "dc/ss2/SM/adjacent/smallChg":  38,
    "dc/ss2/SM/near/largeChg":      39,  "dc/ss2/SM/near/smallChg":      40,
    "dc/ss2/SM/far/largeChg":       41,  "dc/ss2/SM/far/smallChg":       42,
    "dc/ss2/M/adjacent/largeChg":   43,  "dc/ss2/M/adjacent/smallChg":   44,
    "dc/ss2/M/near/largeChg":       45,  "dc/ss2/M/near/smallChg":       46,
    "dc/ss2/M/far/largeChg":        47,  "dc/ss2/M/far/smallChg":        48,
    "dc/ss2/ML/adjacent/largeChg":  49,  "dc/ss2/ML/adjacent/smallChg":  50,
    "dc/ss2/ML/near/largeChg":      51,  "dc/ss2/ML/near/smallChg":      52,
    "dc/ss2/ML/far/largeChg":       53,  "dc/ss2/ML/far/smallChg":       54,
    "dc/ss2/L/adjacent/largeChg":   55,  "dc/ss2/L/adjacent/smallChg":   56,
    "dc/ss2/L/near/largeChg":       57,  "dc/ss2/L/near/smallChg":       58,
    "dc/ss2/L/far/largeChg":        59,  "dc/ss2/L/far/smallChg":        60,
    "dc/ss2/XL/adjacent/largeChg":  61,  "dc/ss2/XL/adjacent/smallChg":  62,
    "dc/ss2/XL/near/largeChg":      63,  "dc/ss2/XL/near/smallChg":      64,
    "dc/ss2/XL/far/largeChg":       65,  "dc/ss2/XL/far/smallChg":       66,
    "dc/ss2/XXL/adjacent/largeChg": 67,  "dc/ss2/XXL/adjacent/smallChg": 68,
    "dc/ss2/XXL/near/largeChg":     69,  "dc/ss2/XXL/near/smallChg":     70,
    "dc/ss2/XXL/far/largeChg":      71,  "dc/ss2/XXL/far/smallChg":      72,

    # ── Conjunction ───────────────────────────────────────────────────────────
    "conj/only/color/ss1":     101,  "conj/only/color/ss2":     102,
    "conj/only/orient/ss1":    103,  "conj/only/orient/ss2":    104,
    "conj/only/size/ss1":      105,  "conj/only/size/ss2":      106,
    "conj/any/color/ss1":      107,  "conj/any/color/ss2":      108,
    "conj/any/orient/ss1":     109,  "conj/any/orient/ss2":     110,
    "conj/any/size/ss1":       111,  "conj/any/size/ss2":       112,
}

# # Trial timing

# sample_to_delay
# 0.206       58
# 0.208     1474
# 0.210     2066
# 0.212      852
# 0.214     3392
# 0.216    14857
# 0.218     8197
# 0.220     1117
# 0.222       61
# 0.224        6
# 0.226        1
# Name: count, dtype: int64
# sample_to_test
# 1.020       1
# 1.024       1
# 1.026       8
# 1.028      36
# 1.030     274
# 1.032     844
# 1.034    1527
# 1.036    3223
# 1.038    4840
# 1.040    4228
# 1.042    1882
# 1.044     488
# 1.046     119
# 1.048      29
# 1.050      42
# 1.052     157
# 1.054     303
# 1.056     501
# 1.058     906
# 1.060    1341
# 1.062    1791
# 1.064    2511
# 1.066    2770
# 1.068    1852
# 1.070     780
# 1.072     226
# 1.074      29
# 1.076       4
# 1.078       1
# Name: count, dtype: int64
