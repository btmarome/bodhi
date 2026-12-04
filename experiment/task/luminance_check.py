"""
Luminance measurement helper — BODHI (Booth D)

Displays full-screen uniform patches, one at a time, so a photometer
(LS-150) can be pointed at screen center and read off. Replaces the
screenshot_*.py helpers for this purpose: those draw small patterned
stimuli, which are far smaller than the meter's acceptance angle.

Window settings deliberately match main_experiment.py exactly
(fullscr=True, screen=1, monitor='testMonitor', colorSpace='rgb'), so
what you measure is what subjects actually saw. Do NOT "fix" the
uncalibrated testMonitor here — that is the condition of interest.

Run from task_code/:   python luminance_check.py

Keys
----
SPACE / RIGHT   next patch
LEFT            previous patch
UP / DOWN       in DIAL mode, adjust gray by +/-1 (SHIFT for +/-10)
L               toggle the corner label on/off
ESCAPE          quit

Meter the CENTER of the screen. The label sits in the top-left corner
and is off by default for exactly this reason.
"""

import numpy as np
from psychopy import visual, core, event

# ── Values under test ────────────────────────────────────────────────────────
# 8-bit RGB, as they appear in the task code.
BACKGROUND      = (158, 158, 158)   # main_experiment.py win color [0.24]*3
CONJ_COLORS = [
    ("conj red",    (201,  40,  28)),   # #c9281c
    ("conj yellow", (240, 225,  12)),   # #f0e10c
    ("conj green",  ( 21, 128,   9)),   # #158009
    ("conj blue",   (  6,  42, 158)),   # #062a9e
]
PLACEHOLDER     = ( 98,  98,  98)   # #626262, hardcoded in the plugin
REC601_PREDICT  = (105, 105, 105)   # what mean_luminance_color() would have returned
DOTCLOUD_COLORS = [
    ("dc magenta", (255,  75, 255)),    # #ff4bff
    ("dc green",   (  0, 178,   0)),    # #00b200
]
# Gamma-linearity ramp. Fit log(L) vs log(RGB/255) across these to decide
# whether the display is linearized (slope ~1) or not (slope ~2.2).
GAMMA_RAMP = [0, 32, 64, 96, 128, 160, 192, 224, 255]


def rgb255_to_psychopy(rgb):
    """PsychoPy 'rgb' colorSpace is -1..1."""
    return [2.0 * (c / 255.0) - 1.0 for c in rgb]


def build_patches():
    p = []
    p.append(("BACKGROUND (task bg)", BACKGROUND, "plain"))
    for name, rgb in CONJ_COLORS:
        p.append((name, rgb, "plain"))
    p.append(("PLACEHOLDER as-run", PLACEHOLDER, "plain"))
    p.append(("Rec601 prediction", REC601_PREDICT, "plain"))
    for name, rgb in DOTCLOUD_COLORS:
        p.append((name, rgb, "plain"))
    for v in GAMMA_RAMP:
        p.append((f"gamma ramp {v}", (v, v, v), "plain"))
    p.append(("DIAL gray (UP/DOWN)", list(REC601_PREDICT), "dial"))
    return p


def main():
    win = visual.Window(
        size=[1920, 1080],
        fullscr=True,
        color=rgb255_to_psychopy(BACKGROUND),
        colorSpace="rgb",
        units="deg",
        monitor="testMonitor",   # matches the experiment; intentionally uncalibrated
        screen=1,
    )

    patch = visual.Rect(
        win, width=2, height=2, units="norm",
        fillColorSpace="rgb", lineWidth=0,
    )
    label = visual.TextStim(
        win, text="", units="norm", pos=(-0.97, 0.93),
        anchorHoriz="left", anchorVert="top",
        height=0.035, color=[0, 0, 0], colorSpace="rgb",
    )

    patches = build_patches()
    i = 0
    show_label = False
    dial = list(REC601_PREDICT)
    readings = []

    print("\n" + "=" * 62)
    print("Meter the CENTER of the screen. Label is off by default (press L).")
    print("Record each reading next to the printed RGB value.")
    print("=" * 62 + "\n")

    while True:
        name, rgb, kind = patches[i]
        rgb = dial if kind == "dial" else rgb
        patch.fillColor = rgb255_to_psychopy(rgb)
        patch.draw()
        if show_label:
            label.text = f"[{i + 1}/{len(patches)}]  {name}\nRGB {tuple(int(c) for c in rgb)}"
            label.draw()
        win.flip()

        keys = event.waitKeys(
            keyList=["space", "right", "left", "up", "down", "l", "escape"],
            modifiers=True,
        )
        key, mods = keys[0]
        shift = mods.get("shift", False)

        if key == "escape":
            break
        elif key in ("space", "right"):
            print(f"  {name:24s} RGB {tuple(int(c) for c in rgb)}")
            readings.append((name, tuple(int(c) for c in rgb)))
            i = (i + 1) % len(patches)
        elif key == "left":
            i = (i - 1) % len(patches)
        elif key == "l":
            show_label = not show_label
        elif key in ("up", "down") and kind == "dial":
            step = 10 if shift else 1
            step = step if key == "up" else -step
            dial = [int(np.clip(c + step, 0, 255)) for c in dial]
            print(f"    dial -> RGB {tuple(dial)}")

    win.close()

    print("\n" + "=" * 62)
    print("Patches shown, in order:")
    for name, rgb in readings:
        print(f"  {name:24s} {rgb}")
    print("""
Next steps
----------
1. BACKGROUND: this is the number that goes in Methods in place of the
   ~61 cd/m2 borrowed from Jones et al. Their mid-gray was RGB 127.5;
   ours is 158, so their value does not transfer.

2. GAMMA RAMP: fit log(L) against log(RGB/255). Slope near 1 means the
   display is linearized, slope near 2.2 means it is not. This is what
   decides whether the background sits near 76 or near 98 cd/m2, and it
   also tells you whether 'gamma-corrected' from the lab boilerplate can
   be said of this setup at all.

3. CONJ COLORS: average the four measured luminances. Then use DIAL mode
   to find the gray whose measured luminance equals that average. That
   is the Jones et al. protocol, and it gives the placeholder value that
   SHOULD have been used. Compare against 'PLACEHOLDER as-run' (98) and
   'Rec601 prediction' (105) to quantify the mismatch for the Methods
   disclosure paragraph.

4. DC COLORS: check magenta against green. If they differ, note it —
   cloud color was assigned randomly per trial and the probed cloud was
   always the first color, so a luminance difference is balanced across
   conditions but worth reporting.
""")
    core.quit()


if __name__ == "__main__":
    main()
