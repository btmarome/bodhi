# BODHI: working memory load and cognitive effort

EEG, eye tracking, behavior, and post-session ratings from 22 adults who performed two visual change detection tasks. In both tasks, working memory load (set size 1 vs. 2) was crossed with a blocked manipulation of effort that made the task harder without adding items to remember.

Associated paper:

> Marome, B.\*, Jones, H. M.\*, Suplica, D., & Awh, E. (in prep). *Giving up on effort as an explanation of EEG-based signatures of working memory load.*

Analysis code: https://github.com/btmarome/bodhi (archived on Zenodo). The code expects this dataset as its `BODHI_BIDS_ROOT`.

## Tasks

All trials: fixation (300 ms), memory array (200 ms), blank retention interval (800 ms), single-item test probe (until response; `z` = same, `/` = different), jittered ITI (500–900 ms). Blocks were presented in randomized order.

- **Dot cloud task** (`block_type = dotcloud`). One or two clouds of colored dots. On change trials, the probed cloud changed in location or in width. Effort was manipulated by the change magnitude: large, salient changes (easy blocks) vs. small changes (hard blocks). Spatial extent was matched across set sizes.
- **Split disc task** (`block_type = conjunction`). One or two oriented, colored discs of varying size, presented with luminance-matched placeholders. Effort was manipulated by the relevant features: in single-feature (easy) blocks only one known feature could change; in multi-feature (hard) blocks any of color, orientation, or size could change.

Full as-run parameters are in `experiment/task/README.md` in the code repository.

## Contents

```
participants.tsv/.json          demographics (self-reported), inclusion
task-bodhi_events.json          event names, trigger codes, stimulus presentation
task-bodhi_beh.json             column descriptions for the trial tables
sub-XX/eeg/                     BrainVision EEG (30 scalp + 2 EOG + photodiode), 500 Hz
                                events.tsv: trigger codes (see task-bodhi_events.json)
                                recording-eye1 (left) / recording-eye2 (right): EyeLink 1000 Plus,
                                binocular, 1000 Hz, gaze in screen pixels + pupil area; recorded per
                                trial, so timestamps are discontinuous between trials
sub-XX/beh/                     one row per trial (accuracy, RT, stimulus parameters)
phenotype/effort_survey.tsv     post-session effort and difficulty ratings (1–15) for every condition
sourcedata/effort-survey/       raw jsPsych exports of that survey (participant-pool IDs removed)
stimuli/                        stimulus images (task/) and survey exemplars (survey/)
derivatives/                    preprocessed, epoched data used for every analysis in the paper
```

## Subjects

22 recorded, 21 analyzed. sub-16 is excluded (session ended early due to excessive eye movements). Their raw data are included and marked in `participants.tsv`; no derivatives are provided for them.

## Derivatives

`derivatives/sub-XX/eeg/sub-XX_task-bodhi_desc-preprocessed_*`:

- `_eeg.fif`: MNE-Python epochs (−250 to 1,500 ms relative to memory array onset), EEG plus baseline-corrected gaze and pupil channels, saved in double precision. Every analysis in the paper starts from these arrays. The code repository's `tools/prepare_data.py` writes the `.npy` copy that the analysis package reads.
- `_rejection_flags.npy`, `_review_status.npy`, `_artifacts.tsv`: per-trial artifact rejection.
- `_events.tsv`, `_electrodes.tsv`, `_eeg.json`: epoch events and metadata.

Preprocessing is described in the paper's Methods and implemented in `preprocessing/` in the code repository.

## De-identification

Removed before sharing: participant-pool IDs, session dates and clock times, and local file paths in the EyeLink headers. Demographics are self-reported.

## Contact

Brecken Marome, Department of Psychology, University of Chicago.
