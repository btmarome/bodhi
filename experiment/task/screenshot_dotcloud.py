"""
Screenshot helper -- Dot Cloud Change Detection

Displays a single sample array and freezes it so you can capture a screenshot.

NOT A RECORD OF THE EXPERIMENT AS RUN. This is a figure-making utility, and it
differs from main_experiment.py in three ways on purpose or by omission:

  1. fullscr=False and screen=0 below, whereas the experiment ran fullscr=True
     on screen=1. Set both to match if you need a true-to-session capture.
  2. stim_duration is set to FREEZE_SECONDS, not the as-run 0.200 s, and
     delay_duration to 0.001 s to skip the retention interval.

Stimulus parameters it does not set now fall back to plugin defaults that carry
the as-run values, so the captured display is faithful in every respect except
window mode and the two durations above.

Also note run() proceeds past the frozen sample array to the test display and
waits there for a keypress ('z' or '/'), so it does not exit on the timeout
alone.

For display photometry use luminance_check.py instead: a photometer needs a
large uniform field, and these stimuli are far smaller than its acceptance
angle.

Run this from the same folder as the other experiment files.
"""

from psychopy import visual, core, event
from plugin_dotcloud_changedetect import (
    DotCloudChangeDetectionParams,
    DotCloudChangeDetection,
)

FREEZE_SECONDS = 15  # how long the sample array stays on screen

win = visual.Window(
    size=[1920, 1080],
    fullscr=False,       # set True for a real fullscreen screenshot
    color=[0.24, 0.24, 0.24],
    colorSpace='rgb',
    units='deg',
    monitor='testMonitor',
    screen=0
)

params = DotCloudChangeDetectionParams(
    set_size=2,
    width=[1.0, 1.0],
    dots_per_cloud=[60, 60],
    stim_duration=FREEZE_SECONDS,   # hold the sample array on screen
    delay_duration=0.001,           # skip the delay, we only want the sample display
    change=False,                  # doesn't matter, we won't reach the test
)

trial = DotCloudChangeDetection(win, params)
trial.run()

win.close()
core.quit()
