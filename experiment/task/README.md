# BODHI — task code

PsychoPy implementation of the two change detection tasks used in the BODHI EEG study
(working memory load and cognitive effort). Converted from an earlier jsPsych/TypeScript
implementation; several files still name their TypeScript ancestor in the header.

Awh/Vogel Lab, Department of Psychology, University of Chicago.

**Naming.** The code uses the original working names: `conjunction` (or `conj`) is the
**split disc task** in the paper, and `dotcloud` is the **dot cloud task**. In the trial
table, `block_condition` is `easy`/`hard` for dot cloud blocks (large/small change
magnitude) and `color`/`orient`/`size` (single-feature) or `all` (multi-feature) for split
disc blocks; `*_practice` marks practice blocks. The analysis code labels the split disc
effort contrast `Only` vs `Any`.

**Running it.** `python main_experiment.py`. Behavior (`.csv`) and EyeLink (`.edf`) files are
written to a `data/` folder created next to the script.

---

## As-run parameters

Everything below is what actually ran, for all 22 recorded sessions. Where a plugin's
dataclass default disagrees, the default is dead code — `main_experiment.py` overrides it
at the call site. Those defaults are annotated in place.

**Trial structure (identical in both tasks)**

| phase | duration |
|---|---|
| fixation | 300 ms |
| memory array | 200 ms |
| retention (blank, fixation only) | 800 ms |
| test | until response, unspeeded |
| ITI | 500–900 ms, jittered uniform |

Responses: `z` = same, `/` = different.

Change occurrence was drawn independently on every trial with probability .5
(`np.random.random() < 0.5` in both plugins, reached because neither main-experiment
call site passes `change`). It was **not** balanced within blocks or conditions, so the
realized rate varies: pooled across subjects it was 49.79% for dot cloud and 50.61% for
conjunction, with per-subject ranges of 46.4-52.2% and 46.1-55.5%. Practice trials are
the exception and are explicitly balanced. Use the recorded `change` column rather than
assuming .5 when computing hit and false-alarm rates.

**Timing verification.** Trigger intervals are longer than the requested durations and
must not be read as stimulus durations: event codes are sent *after* each `win.flip()` and
hold the parallel port for 5 ms, and gaze is polled on a 10 ms cycle. Measured across
33,405 trials:

- array onset → delay onset: 206–226 ms (mode 216)
- array onset → test onset: 1020–1050 ms (M = 1038) dot cloud; 1034–1078 ms (M = 1061) conjunction

The ~23 ms task difference reflects the cost of building the conjunction test display. A
StimTrak photodiode patch is drawn on the array frame in both plugins, so that channel
gives true on-screen duration.

**Blocks.** 20 blocks in fully randomized order; 1,536 trials total.

- dot cloud: 8 blocks × 96 trials (4 easy, 4 hard)
- conjunction: 12 blocks × 64 trials (2 each color-only / orientation-only / size-only, 6 any-feature)

**Dot cloud task.** Clouds of colored dots in an annulus from 2.5° to 10° eccentricity,
partitioned into six 60° sectors (108 angular slices of 3.33°, 15 radial rings of 0.54°),
with the whole grid randomly rotated 0–59° each trial. Cloud angular extent is drawn from
a ladder of eight values (20–160° in 20° steps). At set size 1 the single cloud draws from
all eight; at set size 2 each cloud draws from the four smallest so the *summed* extent
falls on the same ladder — which is why 20° is unattainable at set size 2. Two clouds are
separated by 60° (p = .6), 120° (p = .2), or 180° (p = .2). Dot count is 25–40 per cloud;
at set size 1 the single cloud gets the sum of two draws, matching total dot number across
set sizes. Colors: magenta (255, 75, 255) and green (0, 178, 0). The test display is always
redrawn with a new dot count and new positions, change or not. Changes are either extent
(movement along the ladder) or a rigid rotation, 50/50.

*Effort manipulation:* change magnitude. Easy blocks use extent changes of two ladder
steps (40°) and rotations of 40.0–53.3°; hard blocks use one step (20°) and 13.3–26.7°.

**Conjunction task.** Four elements always on screen: one or two targets plus gray
placeholders, holding total element count constant across set size. Targets are circles
with an oriented bar cut out, varying in color (4 values), orientation (0/45/90/135°), and
diameter (2.0, 2.75, 3.5°), each sampled without replacement so targets differ on every
dimension. Placeholders are annuli at the middle diameter. Positions are drawn by
rejection sampling: centers uniform within ±7° on both axes, rejected within 4.95° of
fixation or 5.95° of another item. At test one item is redrawn and, on a change trial, the
relevant feature is replaced by a value absent from the memory array.

*Effort manipulation:* breadth of the relevant feature set. Easy blocks name the single
dimension that can change; hard blocks leave all three possible.

**Colors, 8-bit RGB**

| | |
|---|---|
| background | 158, 158, 158 |
| conjunction targets | 201,40,28 / 240,225,12 / 21,128,9 / 6,42,158 |
| conjunction placeholders | 98, 98, 98 |
| dot clouds | 255,75,255 / 0,178,0 |

---

## Known issues, disclosed

**Degrees of visual angle are nominal.** The window is created against PsychoPy's
uncalibrated `testMonitor`, so `units='deg'` values were not calibrated to a measured
viewing distance. Treat every degree value here as a design specification rather than a
verified visual angle.

**No photometry.** No display luminance was recorded, so this repository reports no cd/m²
values. `luminance_check.py` is provided to collect them.

**The placeholder gray is not verified as luminance-matched.** It is hardcoded at
(98, 98, 98). `wm_graphics.mean_luminance_color()` is imported by the conjunction plugin
but never called; it would return (105, 105, 105) for this color set under the Rec.601
weighting used in that module, and a photometric match would be lighter still. Because
placeholder count covaries with set size (3 at set size 1, 2 at set size 2), any mismatch
leaves a small residual difference in total display luminance across set sizes. Left
as-run rather than corrected, since changing it would no longer describe the collected
data.

**Session-to-session drift.** Timings were uniform across the study, with one exception:
sub-19 through sub-22 run about 3.5 ms faster than sub-01 through sub-18, consistent with
a software or driver change between the April and July sessions.

---

## Files

| file | role |
|---|---|
| `main_experiment.py` | Experiment driver. **Authoritative for all timings and block structure.** Hardware toggles (`USE_EYETRACKER`, `USE_EEG`, `EEG_ADDRESS`) at the top. |
| `plugin_dotcloud_changedetect.py` | Dot cloud trial: geometry, dot placement, change generation. |
| `plugin_conjunction_changedetect.py` | Conjunction trial: feature sampling, positioning, change generation. |
| `wm_graphics.py` | Window/canvas, fixation, color conversion, luminance helpers. |
| `utils.py` | Sampling and geometry helpers ported from the TypeScript original. |
| `eeg_dict.py` | `EVENT_CODES`: parallel-port codes, keyed by condition string. |
| `eyelinker.py` | EyeLink wrapper. |
| `PsychoPyCustomDisplay.py` | EyeLink calibration display. |
| `template.py` | Base experiment class (C. Quirk, `github.com/colinquirk/templateexperiments`). |
| `screenshot_dotcloud.py`, `screenshot_conjunction.py` | Figure-making only. **Not faithful to the session** — see their docstrings. |
| `test_dot_density.py` | Standalone check of dot placement geometry. |
| `luminance_check.py` | Photometry helper: full-screen uniform patches, gamma ramp, and an interactive gray dial. |
| `images/` | Stimulus assets and condition exemplars. |

## Event codes

Defined in `eeg_dict.py`. Sent on the parallel port (5 ms pulses) and simultaneously as
EyeLink `SYNC` messages, so the two streams can be reconciled offline.

| range | meaning |
|---|---|
| 1–4 | fixation / delay / test onset, response |
| 11–26 | dot cloud, set size 1 (8 extents × 2 change magnitudes) |
| 31–72 | dot cloud, set size 2 (7 summed extents × 3 separations × 2 change magnitudes) |
| 101–112 | conjunction (6 change types × 2 set sizes) |
| 201, 202, 210, 211 | block and phase starts |
| 220, 221, 222 | correct, incorrect, trial rejected for eye movement |
| 255 | experiment end |

## Requirements

PsychoPy (window, stimuli, timing), NumPy, and for hardware runs `pylink` plus a parallel
port. Set `USE_EYETRACKER = False` and `USE_EEG = False` in `main_experiment.py` to run
without either. `EEG_ADDRESS` is set for Booth D and needs changing per booth.
