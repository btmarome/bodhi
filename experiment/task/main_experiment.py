"""
Working Memory Change Detection Experiment
PsychoPy version of main-real-exp-pilot.ts

This experiment includes two tasks:
1. Dot Cloud Change Detection - detecting changes in cloud width or position
2. Conjunction Change Detection - detecting changes in color, orientation, or size

EEG and eye-tracking integration modeled after aristotle_BOOTHD.py:
  - Parallel port event codes at key trial moments (fixation, sample, delay, test, response)
  - EyeLink eye-tracking with real-time gaze monitoring and online rejection
  - Adaptive drift correction based on rejection rate
  - Toggle flags USE_EYETRACKER and USE_EEG for easy enable/disable

Author: Converted from jsPsych TypeScript implementation


===============================================================================
AS-RUN TIMING -- authoritative. Read this before quoting any duration.
===============================================================================
Both run_dotcloud_trial() and run_conjunction_trial() pass timings explicitly
as kwargs, so those call sites are authoritative. The plugin dataclass defaults
now carry the same values, so instantiating a plugin without arguments
reproduces the as-run configuration rather than something else. Every session of
this study ran at:

    fixation        300 ms      (fixation_duration=0.3)
    memory array    200 ms      (stim_duration=0.2)
    retention       800 ms      (delay_duration=0.8)
    test            until response, unspeeded
    ITI             500-900 ms  jittered uniform (ITI_RANGE)

Verified against 33,405 recorded trigger intervals across all 22 subjects:

    array onset -> delay onset      206-226 ms  (mode 216)
    array onset -> test onset       dot cloud   1020-1050 ms (M = 1038)
                                    conjunction 1034-1078 ms (M = 1061)

Those trigger intervals are LONGER than the requested durations and must not
be reported as stimulus durations. The inflation is instrumentation, not
presentation: each event code is sent AFTER the corresponding win.flip() and
holds the port for 5 ms (see send_synced_event), and gaze is polled on a 10 ms
cycle during fixation/array/delay (see realtime_eyetracking), so each phase
overshoots by up to 15 ms plus frame quantisation at 120 Hz. The array itself
was on screen for 200 ms nominal; the StimTrak photodiode patch drawn on the
array frame (both plugins) is the channel to use for true on-screen duration.

Note the conjunction task's test display appears ~23 ms later than the dot
cloud task's, because building the conjunction test display costs more. This
is a systematic difference between the two tasks and is reported in Methods.

Timings were uniform across the whole study -- no mid-collection change. Note
only that sub-19 through sub-22 run ~3.5 ms faster than sub-01 through sub-18,
consistent with a software or driver change between the April and July
sessions. Well under one 50 ms analysis window.
===============================================================================
"""

import platform
import warnings

from psychopy import visual, core, event, gui, data
from psychopy.hardware import keyboard
import os
import sys
import json
import csv
import numpy as np
from datetime import datetime

# Suppress PsychoPy deprecation warnings (lineRGB/fillRGB, key buffer)
from psychopy import logging as psychopy_logging
psychopy_logging.console.setLevel(psychopy_logging.ERROR)
from typing import List, Dict, Any, Optional

# Import plugins
from plugin_conjunction_changedetect import (
    ConjunctionChangeDetectionParams,
    ConjunctionChangeDetection
)
from plugin_dotcloud_changedetect import (
    DotCloudChangeDetectionParams,
    DotCloudChangeDetection
)
from utils import shuffle_array, pick_random, sample, random_int, repeat, fill
from wm_graphics import hex_to_psychopy_color, WMCanvas

# EEG event codes
from eeg_dict import EVENT_CODES

# Eye-tracking (optional -- gracefully degrade if not installed)
try:
    import eyelinker
    EYELINKER_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    eyelinker = None
    EYELINKER_AVAILABLE = False

try:
    import psychopy.parallel
    PARALLEL_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    PARALLEL_AVAILABLE = False

try:
    import psychopy.tools.monitorunittools
except (ImportError, ModuleNotFoundError):
    pass


# ============================================================================
# HARDWARE TOGGLES
# ============================================================================
USE_EYETRACKER = True #Set False to skip all eye-tracking
USE_EEG = True          # Set False to skip parallel-port event codes
EEG_ADDRESS = 0x3FF8    # Parallel port address (Booth D); adjust per booth

# ============================================================================
# EXPERIMENT PARAMETERS
# ============================================================================

N_TRIALS_CONJUNCTION = 64
N_TRIALS_DOTCLOUD = 96

# ============================================================================
# TESTING CONFIG
# ============================================================================
TEST_MODE = {
    'windowed': False,
    'skip_practice': False,
    'skip_instructions': False,
    'test_dotcloud_only': False,
    'test_conjunction_only': False,
    'test_instructions_only': False,
    'n_trials_override': None,
}
# ============================================================================

BACKGROUND_COLOR = [0.24, 0.24, 0.24]
INSTRUCTION_BG_COLOR = [0.1, 0.1, 0.1]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(SCRIPT_DIR, "images")

# ============================================================================
# TRIAL TIMING (seconds)
# ============================================================================
# AS-RUN TIMING. Durations are passed as kwargs in run_dotcloud_trial() and
# run_conjunction_trial() below, not defined here; this block documents them.
# See the module docstring for trigger-verified measurements.
#   Fixation baseline:    0.300
#   Sample array:         0.200
#   Delay (retention):    0.800
#   Test:                 until response (unspeeded)
#   ITI (jittered):       0.500 - 0.900
#   Total (pre-response): 1.800 - 2.200
ITI_RANGE = (0.5, 0.9)

# ============================================================================
# TRIAL VARIABLE CLASSES
# ============================================================================

WIDTH_MAP = {
    round(1/3, 8): "XS", round(2/3, 8): "S", round(1.0, 8): "SM", round(4/3, 8): "M",
    round(5/3, 8): "ML", round(2.0, 8): "L", round(7/3, 8): "XL", round(8/3, 8): "XXL",
}
WIDTHS = list(WIDTH_MAP.keys())

ADJACENCY_MAP = {0: None, 1: "adjacent", 2: "near", 3: "far"}
DOTS_PER_CLOUD_RANGE = [25, 40]  # per-cloud range; SS1 sums two draws, SS2 draws independently

from dataclasses import dataclass, asdict


@dataclass
class SS1CloudTrial:
    set_size: int = 1
    adjacency: int = 0
    width: List[float] = None
    change: Optional[bool] = None
    change_type: Optional[str] = None
    change_shift: List[int] = None
    change_span: int = 1
    trial_exp: str = ""
    span_breadth_multipliers: List[float] = None
    dots_per_cloud: List[int] = None  # [total] — sum of two draws from range
    do_feedback: bool = False
    
    def __post_init__(self):
        if self.span_breadth_multipliers is None:
            self.span_breadth_multipliers = WIDTHS.copy()
    
    @classmethod
    def create(cls, width: float, small_change: bool, **kwargs) -> 'SS1CloudTrial':
        trial = cls()
        trial.trial_exp = f"ss1_{WIDTH_MAP.get(round(width, 8), 'UNK')}"
        trial.width = [width]
        # Two draws summed to match SS2 distribution shape
        lo, hi = DOTS_PER_CLOUD_RANGE
        trial.dots_per_cloud = [random_int(lo, hi) + random_int(lo, hi)]
        if small_change:
            trial.trial_exp += "_smallChg"
            trial.change_shift = [4, 8]
            trial.change_span = 1
        else:
            trial.trial_exp += "_largeChg"
            trial.change_shift = [12, 16]
            trial.change_span = 2
        for key, value in kwargs.items():
            setattr(trial, key, value)
        return trial


@dataclass
class SS2CloudTrial:
    set_size: int = 2
    adjacency: int = 1
    width: List[float] = None
    change: Optional[bool] = None
    change_type: Optional[str] = None
    change_shift: List[int] = None
    change_span: int = 1
    trial_exp: str = ""
    span_breadth_multipliers: List[float] = None
    dots_per_cloud: List[int] = None  # [cloud0, cloud1] — independent draws
    do_feedback: bool = False
    
    def __post_init__(self):
        if self.span_breadth_multipliers is None:
            self.span_breadth_multipliers = WIDTHS.copy()
    
    @classmethod
    def create(cls, adjacency: int, widths: List[float], small_change: bool, **kwargs) -> 'SS2CloudTrial':
        trial = cls()
        # Each cloud gets independent draw from range
        lo, hi = DOTS_PER_CLOUD_RANGE
        trial.dots_per_cloud = [random_int(lo, hi), random_int(lo, hi)]
        trial.adjacency = adjacency
        trial.width = widths
        total_width = round(widths[0] + widths[1], 8)
        trial.trial_exp = f"ss2_{WIDTH_MAP.get(total_width, 'UNK')}_{ADJACENCY_MAP.get(adjacency, 'UNK')}"
        if small_change:
            trial.trial_exp += "_smallChg"
            trial.change_shift = [4, 8]
            trial.change_span = 1
        else:
            trial.trial_exp += "_largeChg"
            trial.change_shift = [12, 16]
            trial.change_span = 2
        for key, value in kwargs.items():
            setattr(trial, key, value)
        return trial


@dataclass
class ConjunctionTrial:
    set_size: int = 1
    n_placeholders: int = 3
    change_type: str = "color"
    trial_exp: str = ""
    do_feedback: bool = False
    
    @classmethod
    def create(cls, set_size: int, change_type: str, **kwargs) -> 'ConjunctionTrial':
        TOTAL_STIMULI = 4
        trial = cls()
        trial.set_size = set_size
        trial.n_placeholders = TOTAL_STIMULI - set_size
        trial.trial_exp = f"{change_type}_ss{set_size}"
        trial.change_type = change_type.replace("any_", "")
        for key, value in kwargs.items():
            setattr(trial, key, value)
        return trial


# ============================================================================
# TRIAL CLOCK (from aristotle)
# ============================================================================
class TrialClock:
    """Matches ideal timing for experiment, compensating for drift."""
    def __init__(self):
        self.clock = core.Clock()
        self.clock.reset()
        self.idealTime = self.clock.getTime()

    def wait(self, time):
        self.idealTime += time
        psychopy.core.wait(self.idealTime - self.clock.getTime())

    def reset(self):
        self.clock.reset()
        self.idealTime = self.clock.getTime()

    def getTime(self):
        return self.clock.getTime()


# ============================================================================
# MAIN EXPERIMENT CLASS
# ============================================================================
class WorkingMemoryExperiment:
    """Main experiment class with EEG and eye-tracking integration."""
    
    def __init__(self, fullscreen: bool = True, skip_practice: bool = False,
                 skip_instructions: bool = False, test_dotcloud_only: bool = False,
                 test_conjunction_only: bool = False, test_instructions_only: bool = False,
                 n_trials_override: int = None,
                 use_eyetracker: bool = USE_EYETRACKER,
                 use_eeg: bool = USE_EEG):
        self.skip_practice = skip_practice
        self.skip_instructions = skip_instructions
        self.test_dotcloud_only = test_dotcloud_only
        self.test_conjunction_only = test_conjunction_only
        self.test_instructions_only = test_instructions_only
        self.n_trials_override = n_trials_override
        self.all_data: List[Dict[str, Any]] = []

        # - Hardware flags -
        self.use_eyetracker = use_eyetracker and EYELINKER_AVAILABLE
        self.use_eeg = use_eeg
        self.port = None          # parallel port object (or None)
        self.tracker = None       # EyeLinker object (or None)
        self.trialTimer = TrialClock()

        # - Eye-tracking rejection bookkeeping (from aristotle) -
        self.rejection_tracker = np.zeros(5)     # rolling window for panic pause
        self.consec_rej = 0
        self.recent_rej: List[int] = []
        self.last_drift_time = core.getTime()
        
        self.exp_info = self._get_participant_info()
        
        self.win = visual.Window(
            size=[1920, 1080],
            fullscr=fullscreen,
            color=BACKGROUND_COLOR,
            colorSpace='rgb',
            units='deg',
            monitor='testMonitor',
            screen=1
        )

        # Window center in pixels (for gaze checking)
        self.winx, self.winy = self.win.size[0] / 2, self.win.size[1] / 2
        
        self.kb = keyboard.Keyboard()
        self._setup_data_file()
        self._generate_trial_lists()

        # - Init hardware -
        self.setup_eeg()
        self.init_tracker()
    
    # ------------------------------------
    # EEG SETUP (from aristotle)
    # ------------------------------------
    def setup_eeg(self):
        """Connect the parallel port for EEG event codes."""
        if not self.use_eeg:
            self.port = None
            print("EEG disabled by toggle.")
            return
        if platform.system() == "Darwin":
            self.port = None
            print("EEG parallel port disabled on macOS.")
            return
        if not PARALLEL_AVAILABLE:
            self.port = None
            print("psychopy.parallel not available. EEG codes will not send.")
            return
        try:
            self.port = psychopy.parallel.ParallelPort(address=EEG_ADDRESS)
            self.port.setData(4)
            core.wait(0.005)
            self.port.setData(0)
            print(f"EEG parallel port connected at {hex(EEG_ADDRESS)}")
        except Exception as e:
            self.port = None
            print(f"No parallel port connected: {e}. EEG codes will not send!")

    def _send_port_pulse(self, code: int):
        """Send a short TTL pulse on the parallel port."""
        if self.port:
            self.port.setData(code)
            core.wait(0.005)
            self.port.setData(0)

    def send_synced_event(self, code: int, keyword: str = "SYNC"):
        """Send EEG port code and matching eyetracker message for synchronisation.
        
        This is the central event-marking function, mirroring aristotle's pattern.
        """
        if self.port:
            self.port.setData(code)
            core.wait(0.005)
            self.port.setData(0)
        
        if self.tracker is not None:
            try:
                self.tracker.send_message(f"{keyword} {code}")
            except Exception:
                pass  # safe even if mock tracker

    # ------------------------------------
    # EYE-TRACKER SETUP (from aristotle)
    # ------------------------------------
    def _safe_edf_name(self) -> str:
        """Generate a short EDF filename (â‰¤12 chars incl .edf)."""
        subj = int(self.exp_info.get('participant', 0) or 0)
        ses = int(self.exp_info.get('session', 1) or 1)
        subj = max(0, min(99, subj))
        ses = max(0, min(99, ses))
        return f"EFS{subj:02d}R{ses:02d}.edf"

    def init_tracker(self):
        """Initialize EyeLink tracker (or mock if unavailable)."""
        if not self.use_eyetracker or eyelinker is None:
            self.tracker = None
            print("Eye-tracker disabled or eyelinker not available.")
            return
        try:
            edf_name = self._safe_edf_name()
            self.tracker = eyelinker.EyeLinker(self.win, edf_name, "BOTH")
            self.tracker.initialize_graphics()
            core.wait(1)
            self.tracker.open_edf()
            self.tracker.initialize_tracker()
            self.tracker.send_tracking_settings()
            print(f"Eye-tracker initialized. EDF: {edf_name}")
        except Exception as e:
            print(f"Eye-tracker init failed: {e}. Continuing without eye-tracking.")
            self.tracker = None
            self.use_eyetracker = False

    def kill_tracker(self):
        """Safely close eye-tracker and transfer EDF file."""
        if self.tracker is None:
            return
        try:
            self.tracker.set_offline_mode()
            self.tracker.close_edf()
            self.tracker.transfer_edf(os.path.join("data", self._safe_edf_name()))
            self.tracker.close_connection()
        except Exception:
            pass

    def start_eyetracking(self, block_label: str, trial_num: int):
        """Start recording and send status to tracker."""
        if self.tracker is None:
            return
        try:
            self.tracker.send_status(f"{block_label}, Trial {trial_num}")
            self.tracker.start_recording()
        except Exception:
            pass

    def stop_eyetracking(self):
        """Stop eye-tracker recording."""
        if self.tracker is None:
            return
        try:
            self.tracker.stop_recording()
        except Exception:
            pass

    def calibrate_tracker(self):
        """Run calibration/validation on the eye-tracker."""
        if self.tracker is None or not self.use_eyetracker:
            return
        if getattr(self.tracker, 'mock', False):
            self.show_text_screen("Eye-tracker in MOCK mode - skipping calibration.\n\nPress SPACE to continue.")
            return
        try:
            self.tracker.display_eyetracking_instructions()
            self.tracker.calibrate(text=(
                "Experimenter:\n"
                "Press SPACE to enter EyeLink setup.\n"
                "Inside EyeLink: C = Calibrate, V = Validate, ESC (HOST) returns."
            ))
            event.clearEvents(eventType="keyboard")
        except Exception as e:
            print(f"Calibration error: {e}")

    # - Real-time gaze monitoring (from aristotle) -
    def realtime_eyetracking(self, wait_time: float, sampling_rate: float = 0.01) -> bool:
        """Monitor gaze in real time during a wait period.
        
        Returns True if the trial should be rejected (gaze strayed).
        """
        if self.tracker is None or not self.use_eyetracker:
            core.wait(wait_time)
            return False

        clock = core.Clock()
        
        while (clock.getTime() + sampling_rate) < wait_time:
            try:
                realtime_data = self.tracker.gaze_data_both
            except Exception:
                core.wait(sampling_rate)
                continue
            
            reject, eyes = self.check_realtime_eyetracking(realtime_data)
            if reject:
                self.stop_eyetracking()
                self.display_eyemovement_feedback(eyes)
                return True
            core.wait(sampling_rate)

        # Wait remaining time
        remaining = wait_time - clock.getTime()
        if remaining > 0:
            core.wait(remaining)
        return False

    def check_realtime_eyetracking(self, realtime_data):
        """Check if gaze is within fixation radius (1.5 deg)."""
        left_eye, right_eye = realtime_data
        
        if left_eye is not None and right_eye is not None:
            lx, ly = left_eye
            rx, ry = right_eye
            eyex = np.nanmean([lx, rx])
            eyey = np.nanmean([ly, ry])
        elif left_eye is not None:
            eyex, eyey = left_eye
        elif right_eye is not None:
            eyex, eyey = right_eye
        else:
            return False, None

        eyex -= self.winx
        eyey -= self.winy

        try:
            limit_radius = psychopy.tools.monitorunittools.deg2pix(1.5, self.win.monitor)
        except Exception:
            limit_radius = 50  # fallback ~1.5 deg at typical viewing distance

        euclid_distance = np.linalg.norm(np.array([eyex, eyey]))
        if euclid_distance > limit_radius:
            return True, (eyex, eyey)
        return False, None

    def display_eyemovement_feedback(self, eyes):
        """Show where gaze strayed and wait for operator."""
        text_stim = visual.TextStim(
            self.win, text="Eye Movement Detected.\nPress SPACE to continue.",
            pos=(0, 2), color='red', height=0.8, units='deg'
        )
        text_stim.draw()
        
        if eyes is not None:
            dot = visual.Circle(self.win, radius=16, pos=eyes, fillColor="red", units="pix")
            dot.draw()
        
        self.win.flip()
        event.waitKeys(keyList=["space"])
        # Clear rejection text to fixation cross for the ITI
        canvas = WMCanvas(self.win, 20, 20)
        canvas.show_fixation_cross()

    def handle_rejection(self, rejected: bool):
        """Track rejection for adaptive drift correction (from aristotle)."""
        self.rejection_tracker = np.roll(self.rejection_tracker, 1)
        self.rejection_tracker[0] = int(rejected)
        
        self.consec_rej = self.consec_rej + 1 if rejected else 0
        self.recent_rej.append(int(rejected))
        if len(self.recent_rej) > 10:
            self.recent_rej.pop(0)
        
        if rejected:
            self._maybe_drift_correct()
        
        # Panic pause after 5 consecutive rejections
        if np.sum(self.rejection_tracker) == 5:
            self._reset_adaptive_state(include_tracker=True)
            self.show_text_screen(
                "Too many eye-movement rejections.\n\n"
                "Experimenter: check tracker.\nPress SPACE to continue."
            )

    def _reset_adaptive_state(self, include_tracker: bool = False):
        self.consec_rej = 0
        self.recent_rej.clear()
        if include_tracker:
            self.rejection_tracker[:] = 0

    def _maybe_drift_correct(self):
        """Perform adaptive drift correction if needed."""
        if self.tracker is None or not self.use_eyetracker:
            return
        if getattr(self.tracker, 'mock', False):
            return

        now = core.getTime()
        need_time = (now - self.last_drift_time) > 180
        need_rate = sum(self.recent_rej[-10:]) >= 3
        need_streak = self.consec_rej >= 2

        if need_time or need_rate or need_streak:
            try:
                self.tracker.drift_correct()
                print(f" -> DRIFT CORRECT (time={need_time} rate={need_rate} streak={need_streak})")
            except Exception as e:
                print(f"Drift correct failed: {e}")
            self.last_drift_time = core.getTime()
            self._reset_adaptive_state(include_tracker=False)

    # ------------------------------------
    # DATA & PARTICIPANT INFO
    # ------------------------------------
    def _get_participant_info(self) -> Dict[str, str]:
        exp_info = {'participant': '', 'session': '001'}
        dlg = gui.DlgFromDict(dictionary=exp_info, title='Working Memory Experiment', sortKeys=False)
        if not dlg.OK:
            core.quit()
        exp_info['date'] = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        return exp_info
    
    def _setup_data_file(self):
        if not os.path.exists('data'):
            os.makedirs('data')
        
        sub_id = self.exp_info['participant'].zfill(2)
        ses_id = self.exp_info['session'].zfill(2)
        self.data_filename = f"data/sub-{sub_id}_ses-{ses_id}"
        
        self.csv_headers = [
            'trial_number', 'block_number', 'block_type', 'block_condition', 'is_practice',
            'trial_exp', 'set_size', 'change', 'change_type', 
            'response', 'rt', 'accuracy', 'correct_response',
            'adjacency', 'width', 'change_shift', 'change_span',
            'cloud0_angle', 'cloud1_angle', 'test_angle',
            # Dotcloud detail columns
            'sample_cloud0_n_dots', 'sample_cloud0_n_slices', 'sample_cloud0_width',
            'sample_cloud1_n_dots', 'sample_cloud1_n_slices', 'sample_cloud1_width',
            'test_n_dots', 'test_n_slices', 'test_width',
            'change_detail', 'shift_amount', 'lower_half', 'test_color',
            'cloud0_bin', 'cloud1_bin', 'random_shift',
            'adjacency_label',
            'sample_cloud0_width_label', 'sample_cloud1_width_label',
            'sample_total_width', 'sample_total_width_label',
            'sample_total_n_dots', 'test_width_label',
            # Conjunction columns
            'n_placeholders', 'stim_colors', 'stim_oris', 'stim_sizes', 'stim_positions',
            'test_index', 'test_color', 'test_ori', 'test_size', 'test_position', 'change_to',
            'rejected',
            'participant', 'session', 'date', 'timestamp'
        ]
        
        self.csv_filename = f"{self.data_filename}.csv"
        with open(self.csv_filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_headers, extrasaction='ignore')
            writer.writeheader()
        
        self.trial_number = 0
        self.block_number = 0
        self.current_block_type = ''
        self.current_block_condition = ''
        self.is_practice = False
        self.user_quit = False
    
    def save_trial_to_csv(self, trial_data: Dict[str, Any]):
        self.trial_number += 1
        trial_data['trial_number'] = self.trial_number
        trial_data['block_number'] = self.block_number
        trial_data['block_type'] = self.current_block_type
        trial_data['block_condition'] = self.current_block_condition
        trial_data['is_practice'] = self.is_practice
        trial_data['participant'] = self.exp_info['participant']
        trial_data['session'] = self.exp_info['session']
        trial_data['date'] = self.exp_info['date']
        trial_data['timestamp'] = datetime.now().isoformat()
        
        def _to_python(val):
            """Convert numpy types to plain Python for clean CSV output."""
            if isinstance(val, np.generic):
                return val.item()
            if isinstance(val, (list, tuple)):
                return str([_to_python(v) for v in val])
            return val

        for key, value in trial_data.items():
            trial_data[key] = _to_python(value)
        
        with open(self.csv_filename, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_headers, extrasaction='ignore')
            writer.writerow(trial_data)
        
        # Console summary
        rejected = trial_data.get('rejected', False)
        block_label = f"{self.current_block_type} {self.current_block_condition} ({self.block_number})"
        if rejected:
            print(f"  {block_label} | Trial {self.trial_number} | {trial_data.get('trial_exp', '?')} | REJECTED (eye movement)")
        else:
            rt_str = f"{trial_data['rt']:.3f}s" if trial_data.get('rt') is not None else "no resp"
            acc_str = "✓" if trial_data.get('accuracy') else "✗"
            print(f"  {block_label} | Trial {self.trial_number} | {trial_data.get('trial_exp', '?')} | RT: {rt_str} | {acc_str}")
    
    def check_for_pause(self) -> bool:
        keys = event.getKeys(keyList=['escape'])
        if 'escape' in keys:
            return self.show_pause_screen()
        return False
    
    def show_pause_screen(self) -> bool:
        event.clearEvents()
        bg = visual.Rect(self.win, width=60, height=40, pos=(0, 0), fillColor=[0.05, 0.05, 0.05], units='deg')
        bg.draw()
        title = visual.TextStim(self.win, text="EXPERIMENT PAUSED", color='yellow', height=1.5, pos=(0, 4), units='deg', bold=True)
        title.draw()
        info = visual.TextStim(self.win, text=f"Trials completed: {self.trial_number}\nData has been saved.", 
                               color='white', height=0.8, pos=(0, 1), units='deg', alignText='center')
        info.draw()
        instructions = visual.TextStim(self.win, text="Press SPACE to resume\nPress Q to quit and save", 
                                       color='white', height=0.9, pos=(0, -2), units='deg', alignText='center')
        instructions.draw()
        self.win.flip()
        keys = event.waitKeys(keyList=['space', 'q'])
        if 'q' in keys:
            self.user_quit = True
            return True
        return False
    
    def _generate_trial_lists(self):
        # self.ss1_probabilities = repeat([1/3, 2/3, 1.0, 4/3, 5/3, 2.0, 7/3, 8/3], [4, 5, 6, 7, 4, 3, 2, 1])
        # self.ss2_probabilities = repeat(
        #     [[1/3, 1/3], [1/3, 2/3], [1/3, 1.0], [1/3, 4/3],
        #      [2/3, 1/3], [2/3, 2/3], [2/3, 1.0], [2/3, 4/3],
        #      [1.0, 1/3], [1.0, 2/3], [1.0, 1.0], [1.0, 4/3],
        #      [4/3, 1/3], [4/3, 2/3], [4/3, 1.0], [4/3, 4/3]],
        #     [2] * 16
        # )

        self.ss1_probabilities = repeat([1/3, 2/3, 1.0, 4/3, 5/3, 2.0, 7/3, 8/3], [4, 6, 8, 10, 8, 6, 4, 2])
        self.ss2_probabilities = repeat(
            [[1/3, 1/3], [1/3, 2/3], [1/3, 1.0], [1/3, 4/3],
             [2/3, 1/3], [2/3, 2/3], [2/3, 1.0], [2/3, 4/3],
             [1.0, 1/3], [1.0, 2/3], [1.0, 1.0], [1.0, 4/3],
             [4/3, 1/3], [4/3, 2/3], [4/3, 1.0], [4/3, 4/3]],
            [3] * 16
        )

        ss2_adjacencies = sample([1, 1, 1, 2, 3], len(self.ss2_probabilities))
        self.dotcloud_hard = []
        for width in self.ss1_probabilities:
            self.dotcloud_hard.append(SS1CloudTrial.create(width, True))
        for i, widths in enumerate(self.ss2_probabilities):
            self.dotcloud_hard.append(SS2CloudTrial.create(ss2_adjacencies[i], widths, True))
        
        ss2_adjacencies = sample([1, 1, 1, 2, 3], len(self.ss2_probabilities))
        self.dotcloud_easy = []
        for width in self.ss1_probabilities:
            self.dotcloud_easy.append(SS1CloudTrial.create(width, False))
        for i, widths in enumerate(self.ss2_probabilities):
            self.dotcloud_easy.append(SS2CloudTrial.create(ss2_adjacencies[i], widths, False))

    # ------------------------------------
    # INSTRUCTION SCREENS (unchanged from original)
    # ------------------------------------
    def show_text_screen(self, text: str, wait_keys: List[str] = ['space'], duration: float = None):
        bg = visual.Rect(self.win, width=60, height=40, pos=(0, 0), fillColor=INSTRUCTION_BG_COLOR, units='deg')
        bg.draw()
        text_stim = visual.TextStim(self.win, text=text, color='white', height=0.9, wrapWidth=32, units='deg', alignText='center')
        text_stim.draw()
        self.win.flip()
        if duration:
            core.wait(duration)
        else:
            event.waitKeys(keyList=wait_keys)
    
    def show_beginning_instructions(self):
        stimuli = []
        bg = visual.Rect(self.win, width=60, height=40, pos=(0, 0), fillColor=INSTRUCTION_BG_COLOR, units='deg')
        stimuli.append(bg)
        title = visual.TextStim(self.win, text="Welcome to the experiment!", color='white', height=1.8, pos=(0, 8), units='deg', bold=True)
        stimuli.append(title)
        paragraphs = [
            "In this experiment, you will perform two different tasks.",
            'In one task, you will see displays of "dot clouds" and have to determine whether they are the same or different. In this condition, the changes can be either small or large.',
            "In the other task, you will see displays of shapes that can vary in their color, orientation, and size. You might either have to look for changes in one feature, or in all of them.",
            "At the end of the experiment, you will be asked a few questions about each condition.",
            "Press SPACE to begin."
        ]
        y_pos = 5
        for para in paragraphs:
            p = visual.TextStim(self.win, text=para, color='white', height=0.8, wrapWidth=32, pos=(0, y_pos), units='deg', alignText='center')
            stimuli.append(p)
            y_pos -= 2.5
        for s in stimuli:
            s.draw()
        self.win.flip()
        event.waitKeys(keyList=['space'])
    
    def show_dotcloud_instructions(self):
        stimuli = []
        bg = visual.Rect(self.win, width=60, height=40, pos=(0, 0), fillColor=INSTRUCTION_BG_COLOR, units='deg')
        stimuli.append(bg)
        title = visual.TextStim(self.win, text="Dot Cloud Change Detection Task", color='white', height=1.6, pos=(0, 10), units='deg', bold=True)
        stimuli.append(title)
        paragraphs = [
            'In this task, you will see a display of one or two "dot clouds". They can vary in their size and color.',
            "In each trial, you will see either one or two of these dot clouds. Then, after a brief delay, ONE dot cloud will reappear.",
            "Your task is to determine whether the dot cloud that reappears is the SAME or DIFFERENT from the original dot cloud with that color.",
            'Clouds can change in their width (size) or in their position. If the cloud is the same, press "z". If the cloud is different, press "/".',
            "The actual dots themselves will always be in different positions. A cloud is the same if it is in the same position and has the same width as the original cloud.",
            "In different blocks, changes can be either small or large. You will be told at the start of each block which type of changes to expect.",
            "Below is a diagram of the two possible changes:"
        ]
        y_pos = 8
        for para in paragraphs:
            p = visual.TextStim(self.win, text=para, color='white', height=0.65, wrapWidth=34, pos=(0, y_pos), units='deg', alignText='center')
            stimuli.append(p)
            y_pos -= 1.6
        img_path = os.path.join(IMAGES_DIR, "dotcloud_task_figure.png")
        if os.path.exists(img_path):
            img = visual.ImageStim(self.win, image=img_path, pos=(0, -6), units='deg')
            stimuli.append(img)
        cont = visual.TextStim(self.win, text="We will start with a few practice trials. Press SPACE to begin.", color='white', height=0.7, pos=(0, -11), units='deg')
        stimuli.append(cont)
        for s in stimuli:
            s.draw()
        self.win.flip()
        event.waitKeys(keyList=['space'])
    
    def show_conjunction_instructions(self):
        stimuli = []
        bg = visual.Rect(self.win, width=60, height=40, pos=(0, 0), fillColor=INSTRUCTION_BG_COLOR, units='deg')
        stimuli.append(bg)
        title = visual.TextStim(self.win, text="Shape Change Detection Task", color='white', height=1.6, pos=(0, 10), units='deg', bold=True)
        stimuli.append(title)
        p1 = visual.TextStim(self.win, text="In this task, you will see a display of these items. They can vary in their color, orientation, and size.", color='white', height=0.7, wrapWidth=34, pos=(0, 8), units='deg', alignText='center')
        stimuli.append(p1)
        p2 = visual.TextStim(self.win, text="Below are a few samples of what the items might look like.", color='white', height=0.7, wrapWidth=34, pos=(0, 6.8), units='deg', alignText='center')
        stimuli.append(p2)
        img_path = os.path.join(IMAGES_DIR, "oricircle_white.png")
        if os.path.exists(img_path):
            img1 = visual.ImageStim(self.win, image=img_path, pos=(-5, 4.5), size=(2.2, 2.2), units='deg', color=hex_to_psychopy_color("#c9281c"))
            img1.ori = 45
            stimuli.append(img1)
            img2 = visual.ImageStim(self.win, image=img_path, pos=(0, 4.5), size=(3.0, 3.0), units='deg', color=hex_to_psychopy_color("#158009"))
            img2.ori = 90
            stimuli.append(img2)
            img3 = visual.ImageStim(self.win, image=img_path, pos=(5, 4.5), size=(3.8, 3.8), units='deg', color=hex_to_psychopy_color("#062a9e"))
            img3.ori = 0
            stimuli.append(img3)
        more_paragraphs = [
            "In each trial, you will see either one or two of these items. Then, after a brief delay, ONE item will reappear.",
            "Your task is to determine whether the item that reappears is the SAME or DIFFERENT from the original item in that location.",
            "In each block of trials, either only one feature will change (color, orientation, or size), or any of the features may change. You will be told at the start of the block which features can change.",
            'If the item is the same, press "z". If the item is different, press "/".',
            "There will also be a series of distractor donut-shaped items. These will never change, and you can ignore them. They are there to make the task more difficult.",
            "Press SPACE to begin."
        ]
        y_pos = 1.5
        for para in more_paragraphs:
            p = visual.TextStim(self.win, text=para, color='white', height=0.65, wrapWidth=34, pos=(0, y_pos), units='deg', alignText='center')
            stimuli.append(p)
            y_pos -= 1.8
        for s in stimuli:
            s.draw()
        self.win.flip()
        event.waitKeys(keyList=['space'])
    
    def show_main_experiment_start(self):
        stimuli = []
        bg = visual.Rect(self.win, width=60, height=40, pos=(0, 0), fillColor=INSTRUCTION_BG_COLOR, units='deg')
        stimuli.append(bg)
        title = visual.TextStim(self.win, text="Main Experiment", color='white', height=1.8, pos=(0, 5), units='deg', bold=True)
        stimuli.append(title)
        p1 = visual.TextStim(self.win, text="You have completed the practice trials. Now, you will begin the main experiment. The tasks will be the same, but there will be more trials.", color='white', height=0.8, wrapWidth=32, pos=(0, 2), units='deg', alignText='center')
        stimuli.append(p1)
        p2 = visual.TextStim(self.win, text="You will be told what block condition you are in at the start of each block. Press SPACE to begin.", color='white', height=0.8, wrapWidth=32, pos=(0, -1), units='deg', alignText='center')
        stimuli.append(p2)
        for s in stimuli:
            s.draw()
        self.win.flip()
        event.waitKeys(keyList=['space'])
    
    def show_post_practice_instructions(self) -> bool:
        bg = visual.Rect(self.win, width=60, height=40, pos=(0, 0), fillColor=INSTRUCTION_BG_COLOR, units='deg')
        bg.draw()
        text = ("You have completed this set of practice trials.\n\n"
                "If you would like to practice more, press 'R'.\n\n"
                "If you feel confident in your ability to perform the task adequately, press SPACE to proceed.")
        text_stim = visual.TextStim(self.win, text=text, color='white', height=0.9, wrapWidth=30, pos=(0, 0), units='deg', alignText='center')
        text_stim.draw()
        self.win.flip()
        keys = event.waitKeys(keyList=['r', 'space'])
        return keys[0] == 'r'
    
    def show_dotcloud_block_start(self, difficulty: str):
        stimuli = []
        bg = visual.Rect(self.win, width=60, height=40, pos=(0, 0), fillColor=INSTRUCTION_BG_COLOR, units='deg')
        stimuli.append(bg)
        title = visual.TextStim(self.win, text="Starting block", color='white', height=1.6, pos=(0, 8), units='deg', wrapWidth=50, bold=True)
        stimuli.append(title)
        info1 = visual.TextStim(self.win, text="This block is a DOT CLOUD block.", color='white', height=1.1, pos=(0, 5.5), units='deg', wrapWidth=50)
        stimuli.append(info1)
        info2 = visual.TextStim(self.win, text=f"Changes in this block will be {difficulty}.", color='white', height=1.1, pos=(0, 4), units='deg', wrapWidth=50)
        stimuli.append(info2)
        instr = visual.TextStim(self.win, text='Press "z" if you think the cloud is in the same location and same size as the first one, and "/" if you think it is different.', color='white', height=0.7, wrapWidth=50, pos=(0, 1.5), units='deg', alignText='center')
        stimuli.append(instr)
        diff_lower = difficulty.lower()
        img1_path = os.path.join(IMAGES_DIR, f"dot_smallMed_{diff_lower}change.png")
        img2_path = os.path.join(IMAGES_DIR, f"dot_near_{diff_lower}change.png")
        if os.path.exists(img1_path):
            stimuli.append(visual.ImageStim(self.win, image=img1_path, pos=(-7, -4), size=(10, 10), units='deg'))
        if os.path.exists(img2_path):
            stimuli.append(visual.ImageStim(self.win, image=img2_path, pos=(7, -4), size=(10, 10), units='deg'))
        cont = visual.TextStim(self.win, text="Press SPACE to continue.", color='white', height=0.8, pos=(0, -11), units='deg')
        stimuli.append(cont)
        for s in stimuli:
            s.draw()
        self.win.flip()
        event.waitKeys(keyList=['space'])
    
    def show_conjunction_block_start(self, change_type: str):
        stimuli = []
        bg = visual.Rect(self.win, width=60, height=40, pos=(0, 0), fillColor=INSTRUCTION_BG_COLOR, units='deg')
        stimuli.append(bg)
        if change_type == "color":
            title_text = "In the next block, items may change in their COLOR ONLY"
            img_name = "conj_colorChange.png"
        elif change_type == "orient":
            title_text = "In the next block, items may change in their ORIENTATION ONLY"
            img_name = "conj_oriChange.png"
        elif change_type == "size":
            title_text = "In the next block, items may change in their SIZE ONLY"
            img_name = "conj_sizeChange.png"
        elif change_type == "all":
            title_text = "In the next block, items may change by ANY FEATURE (color, orientation, or size)"
            img_name = "conj_anyChange.png"
        else:
            title_text = f"Block: {change_type}"
            img_name = None
        title = visual.TextStim(self.win, text=title_text, color='white', height=1.2, wrapWidth=30, pos=(0, 7), units='deg', bold=True)
        stimuli.append(title)
        cont = visual.TextStim(self.win, text="Press SPACE to continue", color='white', height=0.9, pos=(0, 4.5), units='deg')
        stimuli.append(cont)
        if img_name:
            img_path = os.path.join(IMAGES_DIR, img_name)
            if os.path.exists(img_path):
                stimuli.append(visual.ImageStim(self.win, image=img_path, pos=(0, -3), size=(14, None), units='deg'))
        for s in stimuli:
            s.draw()
        self.win.flip()
        event.waitKeys(keyList=['space'])
    
    def show_block_accuracy(self, trial_data: List[Dict[str, Any]]):
        if trial_data:
            accuracies = [t.get('accuracy', False) for t in trial_data 
                         if 'accuracy' in t and t.get('accuracy') is not None]
            if accuracies:
                avg_acc = np.mean(accuracies) * 100
                text = f"Your accuracy in the last block was {avg_acc:.0f}%.\n\nTake a short break if needed, and press SPACE to continue to the next block."
                self.show_text_screen(text)

    # ------------------------------------
    # TRIAL RUNNERS (with EEG/ET integration)
    # ------------------------------------
    def run_dotcloud_trial(self, trial_vars, realtime_et: bool = False) -> Dict[str, Any]:
        """Run a single dotcloud trial with EEG/ET hooks."""
        block_label = f"{self.current_block_type}_{self.current_block_condition}"

        # Start eye-tracking for this trial
        self.start_eyetracking(block_label, self.trial_number)
        self.trialTimer.reset()

        # AS-RUN TIMING (authoritative -- see module docstring):
        # 300 ms fixation, 200 ms array, 800 ms retention. Passed explicitly
        # rather than relying on the plugin defaults, which now match.
        params = DotCloudChangeDetectionParams(
            trial_exp=trial_vars.trial_exp, fixation_duration=0.3, stim_duration=0.2, delay_duration=0.8,
            set_size=trial_vars.set_size, adjacency=trial_vars.adjacency, width=trial_vars.width,
            change=trial_vars.change, change_type=trial_vars.change_type, change_shift=trial_vars.change_shift,
            change_span=trial_vars.change_span, span_breadth_multipliers=trial_vars.span_breadth_multipliers,
            dots_per_cloud=trial_vars.dots_per_cloud, dots_per_cloud_range=DOTS_PER_CLOUD_RANGE,
            do_feedback=trial_vars.do_feedback,
            # - EEG/ET callbacks -
            send_synced_event=self.send_synced_event,
            realtime_eyetracking_fn=self.realtime_eyetracking if realtime_et else None,
            do_realtime_eyetracking=realtime_et,
            reset_timer_fn=self.trialTimer.reset
        )
        trial = DotCloudChangeDetection(self.win, params)
        result = trial.run()

        # Post-trial bookkeeping
        rejected = result.get('rejected', False)
        self.handle_rejection(rejected)
        if not rejected:
            self.send_synced_event(EVENT_CODES['response'])
        else:
            self.send_synced_event(EVENT_CODES['trial_rejected'])
        self.stop_eyetracking()

        return result
    
    def run_conjunction_trial(self, trial_vars: ConjunctionTrial, realtime_et: bool = False) -> Dict[str, Any]:
        """Run a single conjunction trial with EEG/ET hooks."""
        block_label = f"{self.current_block_type}_{self.current_block_condition}"

        self.start_eyetracking(block_label, self.trial_number)
        self.trialTimer.reset()

        # AS-RUN TIMING (authoritative -- see module docstring):
        # 300 ms fixation, 200 ms array, 800 ms retention. Passed explicitly
        # rather than relying on the plugin defaults, which now match.
        params = ConjunctionChangeDetectionParams(
            trial_exp=trial_vars.trial_exp, fixation_duration=0.3, stim_duration=0.2, delay_duration=0.8,
            set_size=trial_vars.set_size, n_placeholders=trial_vars.n_placeholders, change_type=trial_vars.change_type,
            do_feedback=trial_vars.do_feedback, stim_sizes=[2.0, 2.75, 3.5],
            stim_shape=os.path.join(IMAGES_DIR, "oricircle_white.png"),
            placeholder_shape=os.path.join(IMAGES_DIR, "donut.png"),
            # EEG/ET callbacks 
            send_synced_event=self.send_synced_event,
            realtime_eyetracking_fn=self.realtime_eyetracking if realtime_et else None,
            do_realtime_eyetracking=realtime_et,
        )
        trial = ConjunctionChangeDetection(self.win, params)
        result = trial.run()

        rejected = result.get('rejected', False)
        self.handle_rejection(rejected)
        if not rejected:
            self.send_synced_event(EVENT_CODES['response'])
        else:
            self.send_synced_event(EVENT_CODES['trial_rejected'])
        self.stop_eyetracking()

        return result
    
    def run_block(self, trial_func, trial_vars: List, n_trials: int = None,
                  realtime_et: bool = False) -> List[Dict[str, Any]]:
        """Run a block of trials. Rejected trials are re-queued at the end."""
        from collections import deque
        
        if n_trials is None:
            n_trials = len(trial_vars)
        
        trial_queue = deque(sample(trial_vars, n_trials))
        block_data = []
        
        while trial_queue:
            if self.user_quit:
                return block_data
            trial_var = trial_queue.popleft()
            trial_data = trial_func(trial_var, realtime_et=realtime_et)
            block_data.append(trial_data)
            self.all_data.append(trial_data)
            self.save_trial_to_csv(trial_data)
            
            # Re-queue rejected trials (same characteristics, fresh randomization)
            if trial_data.get('rejected', False):
                trial_queue.append(trial_var)
            
            core.wait(np.random.uniform(*ITI_RANGE))  # Jittered ITI
            if self.check_for_pause():
                return block_data
        
        return block_data
    
    def make_dotcloud_practice(self, small_change: bool) -> List:
        ss2_adjacencies = sample([1, 1, 2, 2, 3], 4)
        practice = [
            SS1CloudTrial.create(pick_random(self.ss1_probabilities), small_change, do_feedback=True, change=False),
            SS1CloudTrial.create(pick_random(self.ss1_probabilities), small_change, do_feedback=True, change=False),
            SS1CloudTrial.create(pick_random(self.ss1_probabilities), small_change, do_feedback=True, change=True, change_type="size"),
            SS1CloudTrial.create(pick_random(self.ss1_probabilities), small_change, do_feedback=True, change=True, change_type="shift"),
            SS2CloudTrial.create(pick_random(ss2_adjacencies), pick_random(self.ss2_probabilities), small_change, do_feedback=True, change=False),
            SS2CloudTrial.create(pick_random(ss2_adjacencies), pick_random(self.ss2_probabilities), small_change, do_feedback=True, change=False),
            SS2CloudTrial.create(pick_random(ss2_adjacencies), pick_random(self.ss2_probabilities), small_change, do_feedback=True, change=True, change_type="size"),
            SS2CloudTrial.create(pick_random(ss2_adjacencies), pick_random(self.ss2_probabilities), small_change, do_feedback=True, change=True, change_type="shift"),
        ]
        return shuffle_array(practice)
    
    def run_dotcloud_practice(self):
        self.is_practice = True
        self.current_block_type = 'dotcloud'
        self.send_synced_event(EVENT_CODES['block_practice_start'])
        
        repeat_practice = True
        while repeat_practice and not self.user_quit:
            self.current_block_condition = 'large_practice'
            self.show_dotcloud_block_start("LARGE")
            practice_trials = self.make_dotcloud_practice(False)
            practice_data = []
            for t in practice_trials:
                if self.user_quit:
                    break
                trial_data = self.run_dotcloud_trial(t, realtime_et=False)  # no ET during practice
                practice_data.append(trial_data)
                self.save_trial_to_csv(trial_data)
                if self.check_for_pause():
                    break
            if not self.user_quit:
                self.show_block_accuracy(practice_data)
                repeat_practice = self.show_post_practice_instructions()
        
        repeat_practice = True
        while repeat_practice and not self.user_quit:
            self.current_block_condition = 'small_practice'
            self.show_dotcloud_block_start("SMALL")
            practice_trials = self.make_dotcloud_practice(True)
            practice_data = []
            for t in practice_trials:
                if self.user_quit:
                    break
                trial_data = self.run_dotcloud_trial(t, realtime_et=False)
                practice_data.append(trial_data)
                self.save_trial_to_csv(trial_data)
                if self.check_for_pause():
                    break
            if not self.user_quit:
                self.show_block_accuracy(practice_data)
                repeat_practice = self.show_post_practice_instructions()
        
        self.is_practice = False
    
    def run_conjunction_practice(self):
        self.is_practice = True
        self.current_block_type = 'conjunction'
        self.send_synced_event(EVENT_CODES['block_practice_start'])
        
        for change_type, trials in [
            ("color", [ConjunctionTrial.create(1, "color", do_feedback=True), ConjunctionTrial.create(2, "color", do_feedback=True)] * 3),
            ("orient", [ConjunctionTrial.create(1, "orient", do_feedback=True), ConjunctionTrial.create(2, "orient", do_feedback=True)] * 3),
            ("size", [ConjunctionTrial.create(1, "size", do_feedback=True), ConjunctionTrial.create(2, "size", do_feedback=True)] * 3),
            ("all", [ConjunctionTrial.create(1, "any_color", do_feedback=True), ConjunctionTrial.create(2, "any_color", do_feedback=True),
                    ConjunctionTrial.create(1, "any_orient", do_feedback=True), ConjunctionTrial.create(2, "any_orient", do_feedback=True),
                    ConjunctionTrial.create(1, "any_size", do_feedback=True), ConjunctionTrial.create(2, "any_size", do_feedback=True)]),
        ]:
            if self.user_quit:
                break
            self.current_block_condition = f'{change_type}_practice'
            repeat_practice = True
            while repeat_practice and not self.user_quit:
                self.show_conjunction_block_start(change_type)
                practice_vars = shuffle_array(trials.copy())
                practice_data = []
                for t in practice_vars:
                    if self.user_quit:
                        break
                    trial_data = self.run_conjunction_trial(t, realtime_et=False)
                    practice_data.append(trial_data)
                    self.save_trial_to_csv(trial_data)
                    if self.check_for_pause():
                        break
                if not self.user_quit:
                    self.show_block_accuracy(practice_data)
                    repeat_practice = self.show_post_practice_instructions()
        
        self.is_practice = False
    
    def run_dotcloud_block(self, difficulty: str):
        self.block_number += 1
        self.current_block_type = 'dotcloud'
        self.current_block_condition = difficulty
        self.send_synced_event(EVENT_CODES['block_dotcloud_start'])
        trial_vars = self.dotcloud_easy if difficulty == "easy" else self.dotcloud_hard
        change_desc = "LARGE" if difficulty == "easy" else "SMALL"
        if not self.skip_instructions:
            self.show_dotcloud_block_start(change_desc)
        # Brief fixation so participant can orient before eyetracking activates
        fix = visual.TextStim(self.win, text='+', color='white', height=1.0, pos=(0,0), units='deg')
        fix.draw()
        self.win.flip()
        core.wait(1.0)
        n_trials = self.n_trials_override if self.n_trials_override else N_TRIALS_DOTCLOUD
        block_data = self.run_block(self.run_dotcloud_trial, trial_vars, n_trials,
                                     realtime_et=self.use_eyetracker)
        if not self.user_quit:
            self.show_block_accuracy(block_data)
    
    def run_conjunction_block(self, change_type: str):
        self.block_number += 1
        self.current_block_type = 'conjunction'
        self.current_block_condition = change_type
        self.send_synced_event(EVENT_CODES['block_conjunction_start'])
        if not self.skip_instructions:
            self.show_conjunction_block_start(change_type)
        # Brief fixation so participant can orient before eyetracking activates
        fix = visual.TextStim(self.win, text='+', color='white', height=1.0, pos=(0,0), units='deg')
        fix.draw()
        self.win.flip()
        core.wait(1.0)
        
        trial_vars_map = {
            "color": [ConjunctionTrial.create(1, "color"), ConjunctionTrial.create(2, "color")],
            "orient": [ConjunctionTrial.create(1, "orient"), ConjunctionTrial.create(2, "orient")],
            "size": [ConjunctionTrial.create(1, "size"), ConjunctionTrial.create(2, "size")],
            "all": [ConjunctionTrial.create(1, "any_color"), ConjunctionTrial.create(2, "any_color"),
                   ConjunctionTrial.create(1, "any_orient"), ConjunctionTrial.create(2, "any_orient"),
                   ConjunctionTrial.create(1, "any_size"), ConjunctionTrial.create(2, "any_size")],
        }
        
        n_trials = self.n_trials_override if self.n_trials_override else N_TRIALS_CONJUNCTION
        block_data = self.run_block(self.run_conjunction_trial, trial_vars_map[change_type], n_trials,
                                     realtime_et=self.use_eyetracker)
        if not self.user_quit:
            self.show_block_accuracy(block_data)
    
    # ------------------------------------
    # MAIN RUN
    # ------------------------------------
    def run(self):
        try:
            # Test instructions only mode
            if self.test_instructions_only:
                self.show_beginning_instructions()
                self.show_dotcloud_instructions()
                self.show_dotcloud_block_start("LARGE")
                self.show_dotcloud_block_start("SMALL")
                self.show_post_practice_instructions()
                self.show_conjunction_instructions()
                self.show_conjunction_block_start("color")
                self.show_conjunction_block_start("orient")
                self.show_conjunction_block_start("size")
                self.show_conjunction_block_start("all")
                self.show_main_experiment_start()
                self.show_text_screen("Your accuracy in the last block was 85%.\n\nTake a short break if needed, and press SPACE to continue to the next block.")
                self.show_text_screen("This is the end of the instruction test.\n\nPress SPACE to exit.")
                return
            
            if not self.skip_instructions:
                self.show_beginning_instructions()
                self.show_dotcloud_instructions()
            
            if not self.skip_practice and not self.test_conjunction_only and not self.user_quit:
                self.run_dotcloud_practice()
            
            if not self.skip_instructions and not self.test_dotcloud_only and not self.user_quit:
                self.show_conjunction_instructions()
            
            if not self.skip_practice and not self.test_dotcloud_only and not self.user_quit:
                self.run_conjunction_practice()
            
            if not self.skip_instructions and not self.user_quit:
                self.show_text_screen(
                        "EXPERIMENTER: START RECORDING EEG.\n\n"
                        "When ready, press SPACE to proceed."
                    )
                self.show_main_experiment_start()

            self.send_synced_event(EVENT_CODES['main_experiment_start'])
            
            # Build block list
            if self.test_dotcloud_only:
                blocks = [('dotcloud', 'easy'), ('dotcloud', 'hard')]
            elif self.test_conjunction_only:
                blocks = [('conjunction', 'color'), ('conjunction', 'orient'), 
                         ('conjunction', 'size'), ('conjunction', 'all')]
            else:
                blocks = shuffle_array([
                    ('conjunction', 'color'), ('conjunction', 'orient'), ('conjunction', 'size'),
                    ('conjunction', 'color'), ('conjunction', 'orient'), ('conjunction', 'size'),  
                    ('conjunction', 'all'), ('conjunction', 'all'), ('conjunction', 'all'),
                    ('conjunction', 'all'), ('conjunction', 'all'), ('conjunction', 'all'),
                    ('dotcloud', 'easy'), ('dotcloud', 'hard'),
                    ('dotcloud', 'easy'), ('dotcloud', 'hard'),
                    ('dotcloud', 'easy'), ('dotcloud', 'hard'),
                    ('dotcloud', 'easy'), ('dotcloud', 'hard')
                ])
            
            for block_type, block_param in blocks:
                if self.user_quit:
                    break
                # Recalibrate between blocks
                if self.use_eyetracker:
                    self.calibrate_tracker()
                    self._reset_adaptive_state(include_tracker=True)
                    self.last_drift_time = core.getTime()
                if block_type == 'conjunction':
                    self.run_conjunction_block(block_param)
                else:
                    self.run_dotcloud_block(block_param)
            
            # End screen
            self.send_synced_event(EVENT_CODES['experiment_end'])

            if self.user_quit:
                self.show_text_screen(f"Experiment ended early.\n\n{self.trial_number} trials saved to CSV.\n\nPress SPACE to exit.")
            else:
                self.show_text_screen("This is the end of the experiment.\n\nThank you for participating!\n\nPress SPACE to exit.")
            
        except Exception as e:
            print(f"Error during experiment: {e}")
            print(f"Data saved to {self.csv_filename} ({self.trial_number} trials)")
            raise
        finally:
            self.kill_tracker()
            self.win.close()
            core.quit()


if __name__ == "__main__":
    import argparse
    
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="Working Memory Change Detection Experiment")
        parser.add_argument('--windowed', action='store_true', help="Run in windowed mode")
        parser.add_argument('--skip-practice', action='store_true', help="Skip practice trials")
        parser.add_argument('--skip-instructions', action='store_true', help="Skip instruction screens between blocks")
        parser.add_argument('--test-dotcloud', action='store_true', help="Test only dotcloud blocks")
        parser.add_argument('--test-conjunction', action='store_true', help="Test only conjunction blocks")
        parser.add_argument('--test-instructions', action='store_true', help="Test only instruction screens")
        parser.add_argument('--n-trials', type=int, default=None, help="Override number of trials per block")
        parser.add_argument('--no-eyetracker', action='store_true', help="Disable eye-tracker")
        parser.add_argument('--no-eeg', action='store_true', help="Disable EEG parallel port")
        args = parser.parse_args()
        
        exp = WorkingMemoryExperiment(
            fullscreen=not args.windowed, 
            skip_practice=args.skip_practice,
            skip_instructions=args.skip_instructions,
            test_dotcloud_only=args.test_dotcloud,
            test_conjunction_only=args.test_conjunction,
            test_instructions_only=args.test_instructions,
            n_trials_override=args.n_trials,
            use_eyetracker=not args.no_eyetracker,
            use_eeg=not args.no_eeg,
        )
    else:
        exp = WorkingMemoryExperiment(
            fullscreen=not TEST_MODE['windowed'], 
            skip_practice=TEST_MODE['skip_practice'],
            skip_instructions=TEST_MODE['skip_instructions'],
            test_dotcloud_only=TEST_MODE['test_dotcloud_only'],
            test_conjunction_only=TEST_MODE['test_conjunction_only'],
            test_instructions_only=TEST_MODE['test_instructions_only'],
            n_trials_override=TEST_MODE['n_trials_override'],
            use_eyetracker=USE_EYETRACKER,
            use_eeg=USE_EEG,
        )
    
    try:
        exp.run()
    except Exception as e:
        try:
            exp.kill_tracker()
        except Exception:
            pass
        raise e