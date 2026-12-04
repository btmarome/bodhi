"""
Interactive dot density tester with SS1/SS2.

Controls:
    LEFT/RIGHT  – cycle through cloud widths (XS → XXL)
    UP/DOWN     – increase/decrease dot count by 5 (per-cloud for SS2)
    1/2         – toggle SS1 / SS2
    T           – show TEST redraw (new dot count + positions, same cloud shape)
    SPACE       – regenerate sample (new randomization)
    Q/ESCAPE    – quit

Dot count logic:
    SS1: sum of two draws from DOTS_PER_CLOUD range (matches SS2 distribution)
    SS2: each cloud drawn independently from DOTS_PER_CLOUD range
    Test: re-randomized dot count and positions (even for "same" trials)
"""

from psychopy import visual, core, event, monitors
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import random_int, linspace, wrap_to_range, shuffle_array
from wm_graphics import hex_to_psychopy_color

mon = monitors.Monitor('testMon')
mon.setWidth(53)
mon.setDistance(57)
mon.setSizePix((1920, 1080))

# ── Cloud geometry ──
N_BINS = 6
N_RINGS = 15
N_SLICES = 108
SLICES_PER_BIN = N_SLICES // N_BINS  # 18
INNER_RADIUS = 2.5
OUTER_RADIUS = 10.0

# Dot count per cloud (each cloud drawn from this range)
DOTS_PER_CLOUD_MIN = 25
DOTS_PER_CLOUD_MAX = 40
MIN_DOTS_PER_SLICE = 1

# Fill fraction scales per ring
DOT_FILL_INNER = 0.95
DOT_FILL_OUTER = 0.60

# Derived constants
RING_STEP = (OUTER_RADIUS - INNER_RADIUS) / (N_RINGS - 1)
SLICE_ANGLE_DEG = 360.0 / N_SLICES
SLICE_ANGLE_RAD = np.radians(SLICE_ANGLE_DEG)

WIDTHS = [1/3, 2/3, 1.0, 4/3, 5/3, 2.0, 7/3, 8/3]
WIDTH_LABELS = ["XS (1/3)", "S (2/3)", "SM (1.0)", "M (4/3)", 
                "ML (5/3)", "L (2.0)", "XL (7/3)", "XXL (8/3)"]

CLOUD_COLORS = ["#ff4bff", "#00b200"]  # purple, green (matching experiment)


def cell_dot_params(r):
    """For a dot at radius r, return (dot_diameter, max_jitter_r, max_jitter_theta_deg)."""
    t = (r - INNER_RADIUS) / (OUTER_RADIUS - INNER_RADIUS)
    t = np.clip(t, 0, 1)
    fill = DOT_FILL_INNER + t * (DOT_FILL_OUTER - DOT_FILL_INNER)
    
    arc_width = r * SLICE_ANGLE_RAD
    cell_min = min(RING_STEP, arc_width)
    dot_diam = fill * cell_min
    
    max_jitter_r = max(0, (RING_STEP - dot_diam) / 2.0)
    max_jitter_theta_deg = max(0, np.degrees((arc_width - dot_diam) / (2.0 * r)))
    
    return dot_diam, max_jitter_r, max_jitter_theta_deg


def get_cloud_slices(width_multiplier, bin_idx=0):
    """Get slice indices for a cloud at a given bin."""
    n_slices = int(SLICES_PER_BIN * width_multiplier)
    start = bin_idx * SLICES_PER_BIN
    return [int(wrap_to_range(start + i, 0, N_SLICES)) for i in range(n_slices)]


def make_cloud(win, cloud_slices, n_dots, random_shift, color_hex):
    """Generate a dot cloud with minDotsPerSlice guarantee."""
    base_thetas = list(linspace(0, 360, N_SLICES + 1))[:-1]
    slice_starts_theta = [wrap_to_range(t + random_shift, 0, 360) for t in base_thetas]
    slice_starts_r = list(linspace(INNER_RADIUS, OUTER_RADIUS, N_RINGS))
    
    n_slices = len(cloud_slices)
    total_slots = n_slices * N_RINGS
    actual_dots = min(n_dots, total_slots)
    
    # Phase 1: guarantee MIN_DOTS_PER_SLICE per slice
    positions = []
    dot_sizes = []
    used_slots = set()
    
    for s in cloud_slices:
        available_rings = list(range(N_RINGS))
        np.random.shuffle(available_rings)
        for ring_ix in available_rings[:MIN_DOTS_PER_SLICE]:
            r_center = slice_starts_r[ring_ix]
            theta_center = slice_starts_theta[s]
            
            dot_diam, max_jr, max_jt = cell_dot_params(r_center)
            r = r_center + np.random.uniform(-max_jr, max_jr)
            theta = theta_center + np.random.uniform(-max_jt, max_jt)
            
            theta_rad = np.radians(theta)
            positions.append((r * np.cos(theta_rad), r * np.sin(theta_rad)))
            dot_sizes.append(dot_diam)
            used_slots.add((s, ring_ix))
    
    # Phase 2: fill remaining dots randomly from unused slots
    remaining = actual_dots - len(positions)
    if remaining > 0:
        free_slots = []
        for s in cloud_slices:
            for ring_ix in range(N_RINGS):
                if (s, ring_ix) not in used_slots:
                    free_slots.append((s, ring_ix))
        np.random.shuffle(free_slots)
        
        for s, ring_ix in free_slots[:remaining]:
            r_center = slice_starts_r[ring_ix]
            theta_center = slice_starts_theta[s]
            
            dot_diam, max_jr, max_jt = cell_dot_params(r_center)
            r = r_center + np.random.uniform(-max_jr, max_jr)
            theta = theta_center + np.random.uniform(-max_jt, max_jt)
            
            theta_rad = np.radians(theta)
            positions.append((r * np.cos(theta_rad), r * np.sin(theta_rad)))
            dot_sizes.append(dot_diam)
    
    actual_dots = len(positions)
    positions = np.array(positions)
    dot_sizes = np.array(dot_sizes)
    color = hex_to_psychopy_color(color_hex)
    
    stim = visual.ElementArrayStim(
        win,
        nElements=len(positions),
        xys=positions,
        colors=color,
        sizes=dot_sizes,
        elementTex=None,
        elementMask='circle',
        colorSpace='rgb',
        units='deg'
    )
    
    return stim, actual_dots, total_slots


def draw_dots_count(n):
    """Draw a dot count from the per-cloud range."""
    return np.random.randint(DOTS_PER_CLOUD_MIN, DOTS_PER_CLOUD_MAX + 1)


def pick_ss2_bins(width_multiplier):
    """Pick two non-overlapping bins for SS2."""
    n_slices_per_cloud = int(SLICES_PER_BIN * width_multiplier)
    bins_needed = max(1, int(np.ceil(n_slices_per_cloud / SLICES_PER_BIN)))
    
    # Simple: pick two bins far apart enough
    bin1 = 0
    bin2 = N_BINS // 2  # opposite side
    return bin1, bin2


def run():
    win = visual.Window(
        size=(1200, 800),
        color=[0.24, 0.24, 0.24],
        units='deg',
        fullscr=False,
        allowGUI=True,
        monitor=mon
    )
    
    width_idx = 0
    set_size = 1
    showing_test = False
    random_shift = random_int(0, 59)
    
    # Manual dot override (None = use random draws)
    manual_dots = None
    
    inner_ring = visual.Circle(win, radius=INNER_RADIUS, edges=128,
                                lineColor='white', fillColor=None, 
                                lineWidth=1, units='deg', opacity=0.3)
    outer_ring = visual.Circle(win, radius=OUTER_RADIUS, edges=128,
                                lineColor='white', fillColor=None,
                                lineWidth=1, units='deg', opacity=0.3)
    fixation = visual.TextStim(win, text='+', color='white', height=1.0, pos=(0, 0), units='deg')
    
    inner_diam, _, _ = cell_dot_params(INNER_RADIUS)
    outer_diam, _, _ = cell_dot_params(OUTER_RADIUS)
    
    running = True
    while running:
        width = WIDTHS[width_idx]
        phase = "TEST (re-drawn)" if showing_test else "SAMPLE"
        
        clouds = []
        total_dots = 0
        dot_counts = []
        
        if set_size == 1:
            # SS1: two draws summed
            slices = get_cloud_slices(width, bin_idx=0)
            if manual_dots is not None:
                n = manual_dots
            else:
                n = draw_dots_count(0) + draw_dots_count(0)  # two draws summed
            stim, actual, slots = make_cloud(win, slices, n, random_shift, CLOUD_COLORS[0])
            clouds.append(stim)
            total_dots = actual
            dot_counts.append(actual)
        else:
            # SS2: two independent clouds
            bin1, bin2 = pick_ss2_bins(width)
            slices1 = get_cloud_slices(width, bin_idx=bin1)
            slices2 = get_cloud_slices(width, bin_idx=bin2)
            
            if manual_dots is not None:
                n1 = manual_dots
                n2 = manual_dots
            else:
                n1 = draw_dots_count(0)
                n2 = draw_dots_count(0)
            
            stim1, actual1, slots1 = make_cloud(win, slices1, n1, random_shift, CLOUD_COLORS[0])
            stim2, actual2, slots2 = make_cloud(win, slices2, n2, random_shift, CLOUD_COLORS[1])
            clouds.extend([stim1, stim2])
            total_dots = actual1 + actual2
            dot_counts = [actual1, actual2]
            slots = slots1  # for display
        
        n_slices = int(SLICES_PER_BIN * width)
        
        # Header
        ss_label = f"SS{set_size}"
        if set_size == 1:
            dots_str = f"Dots: {dot_counts[0]}  (from 2×[{DOTS_PER_CLOUD_MIN}-{DOTS_PER_CLOUD_MAX}])"
        else:
            dots_str = f"Dots: {dot_counts[0]} + {dot_counts[1]} = {total_dots}  ([{DOTS_PER_CLOUD_MIN}-{DOTS_PER_CLOUD_MAX}] each)"
        
        header = visual.TextStim(
            win,
            text=f"{ss_label}  {WIDTH_LABELS[width_idx]}  |  {phase}",
            color='cyan' if showing_test else 'yellow',
            height=1.0, pos=(0, 7), units='deg', bold=True
        )
        
        dots_label = visual.TextStim(
            win,
            text=dots_str,
            color='white', height=0.7, pos=(0, 5.5), units='deg'
        )
        
        manual_str = f"  [MANUAL: {manual_dots}]" if manual_dots else ""
        info = visual.TextStim(
            win,
            text=(f"Slices/cloud: {n_slices}  |  Slots/cloud: {n_slices*N_RINGS}  |  "
                  f"minDotsPerSlice: {MIN_DOTS_PER_SLICE}{manual_str}\n"
                  f"Dot diam: {inner_diam:.3f} (inner) – {outer_diam:.3f} (outer)\n\n"
                  f"1/2 = set size  |  LEFT/RIGHT = width  |  UP/DOWN = manual dots (±5)\n"
                  f"T = test redraw  |  SPACE = new sample  |  R = reset to random  |  Q = quit"),
            color='white', height=0.45, pos=(0, -13), units='deg',
            wrapWidth=35
        )
        
        # Draw everything
        inner_ring.draw()
        outer_ring.draw()
        fixation.draw()
        for c in clouds:
            c.draw()
        header.draw()
        dots_label.draw()
        info.draw()
        win.flip()
        
        keys = event.waitKeys(keyList=['left', 'right', 'up', 'down', 'space',
                                        '1', '2', 't', 'r', 'q', 'escape'])
        
        if 'q' in keys or 'escape' in keys:
            running = False
        elif 'right' in keys:
            width_idx = min(width_idx + 1, len(WIDTHS) - 1)
            showing_test = False
        elif 'left' in keys:
            width_idx = max(width_idx - 1, 0)
            showing_test = False
        elif 'up' in keys:
            if manual_dots is None:
                manual_dots = DOTS_PER_CLOUD_MIN
            manual_dots = min(manual_dots + 5, 150)
            showing_test = False
        elif 'down' in keys:
            if manual_dots is None:
                manual_dots = DOTS_PER_CLOUD_MIN
            manual_dots = max(5, manual_dots - 5)
            showing_test = False
        elif '1' in keys:
            set_size = 1
            showing_test = False
        elif '2' in keys:
            set_size = 2
            showing_test = False
        elif 't' in keys:
            # Test redraw: new dot count + positions, same cloud shape
            showing_test = True
            manual_dots = None  # always use random for test
        elif 'r' in keys:
            manual_dots = None
            showing_test = False
        elif 'space' in keys:
            random_shift = random_int(0, 59)
            showing_test = False
            manual_dots = None
    
    win.close()
    core.quit()


if __name__ == "__main__":
    run()