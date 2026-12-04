"""
EEG Event Code Dictionary for Working Memory Change Detection Experiment

All event codes are stored in a single EVENT_CODES dictionary.
Sample-array onset codes are keyed by `trial_exp` (the condition string
that is already set on every trial object), so lookup is simply:

    EVENT_CODES.get(trial_vars.trial_exp, 0)

Phase codes:
    1:  Fixation onset
    2:  Delay (retention interval) onset
    3:  Test stimulus onset
    4:  Post-response marker

Dotcloud SS1 (11-26):   8 widths × 2 change sizes
Dotcloud SS2 (31-72):   7 widths × 3 adjacencies × 2 change sizes
Conjunction  (101-112):  6 change types × 2 set sizes

Block / outcome / misc markers use separate numeric ranges (200+, 250+).
"""

EVENT_CODES = {
    # ─────────────────────────────────────────────────────────────
    # Generic timing events
    # ─────────────────────────────────────────────────────────────
    'fixation_onset': 1,
    'delay_onset': 2,
    'test_onset': 3,
    'response': 4,

    # ─────────────────────────────────────────────────────────────
    # Dotcloud SS1: 11-26 (8 widths × 2 change sizes)
    # ─────────────────────────────────────────────────────────────
    'ss1_XS_largeChg': 11,   'ss1_XS_smallChg': 12,
    'ss1_S_largeChg': 13,    'ss1_S_smallChg': 14,
    'ss1_SM_largeChg': 15,   'ss1_SM_smallChg': 16,
    'ss1_M_largeChg': 17,    'ss1_M_smallChg': 18,
    'ss1_ML_largeChg': 19,   'ss1_ML_smallChg': 20,
    'ss1_L_largeChg': 21,    'ss1_L_smallChg': 22,
    'ss1_XL_largeChg': 23,   'ss1_XL_smallChg': 24,
    'ss1_XXL_largeChg': 25,  'ss1_XXL_smallChg': 26,

    # ─────────────────────────────────────────────────────────────
    # Dotcloud SS2: 31-72 (7 widths × 3 adjacencies × 2 change sizes)
    # Organized as: width → adjacency → changeSize
    # ─────────────────────────────────────────────────────────────
    # S (total width = 2/3)
    'ss2_S_adjacent_largeChg': 31,  'ss2_S_adjacent_smallChg': 32,
    'ss2_S_near_largeChg': 33,      'ss2_S_near_smallChg': 34,
    'ss2_S_far_largeChg': 35,       'ss2_S_far_smallChg': 36,
    # SM (total width = 1.0)
    'ss2_SM_adjacent_largeChg': 37, 'ss2_SM_adjacent_smallChg': 38,
    'ss2_SM_near_largeChg': 39,     'ss2_SM_near_smallChg': 40,
    'ss2_SM_far_largeChg': 41,      'ss2_SM_far_smallChg': 42,
    # M (total width = 4/3)
    'ss2_M_adjacent_largeChg': 43,  'ss2_M_adjacent_smallChg': 44,
    'ss2_M_near_largeChg': 45,      'ss2_M_near_smallChg': 46,
    'ss2_M_far_largeChg': 47,       'ss2_M_far_smallChg': 48,
    # ML (total width = 5/3)
    'ss2_ML_adjacent_largeChg': 49, 'ss2_ML_adjacent_smallChg': 50,
    'ss2_ML_near_largeChg': 51,     'ss2_ML_near_smallChg': 52,
    'ss2_ML_far_largeChg': 53,      'ss2_ML_far_smallChg': 54,
    # L (total width = 2.0)
    'ss2_L_adjacent_largeChg': 55,  'ss2_L_adjacent_smallChg': 56,
    'ss2_L_near_largeChg': 57,      'ss2_L_near_smallChg': 58,
    'ss2_L_far_largeChg': 59,       'ss2_L_far_smallChg': 60,
    # XL (total width = 7/3)
    'ss2_XL_adjacent_largeChg': 61, 'ss2_XL_adjacent_smallChg': 62,
    'ss2_XL_near_largeChg': 63,     'ss2_XL_near_smallChg': 64,
    'ss2_XL_far_largeChg': 65,      'ss2_XL_far_smallChg': 66,
    # XXL (total width = 8/3)
    'ss2_XXL_adjacent_largeChg': 67,'ss2_XXL_adjacent_smallChg': 68,
    'ss2_XXL_near_largeChg': 69,    'ss2_XXL_near_smallChg': 70,
    'ss2_XXL_far_largeChg': 71,     'ss2_XXL_far_smallChg': 72,

    # ─────────────────────────────────────────────────────────────
    # Conjunction: 101-112 (6 change types × 2 set sizes)
    # ─────────────────────────────────────────────────────────────
    'color_ss1': 101,       'color_ss2': 102,
    'orient_ss1': 103,      'orient_ss2': 104,
    'size_ss1': 105,        'size_ss2': 106,
    'any_color_ss1': 107,   'any_color_ss2': 108,
    'any_orient_ss1': 109,  'any_orient_ss2': 110,
    'any_size_ss1': 111,    'any_size_ss2': 112,

    # ─────────────────────────────────────────────────────────────
    # Block markers
    # ─────────────────────────────────────────────────────────────
    'block_dotcloud_start': 201,
    'block_conjunction_start': 202,
    'block_practice_start': 210,
    'main_experiment_start': 211,

    # ─────────────────────────────────────────────────────────────
    # Trial outcome markers
    # ─────────────────────────────────────────────────────────────
    'correct_response': 220,
    'incorrect_response': 221,
    'trial_rejected': 222,

    # ─────────────────────────────────────────────────────────────
    # Misc
    # ─────────────────────────────────────────────────────────────
    'experiment_end': 255,
}
