"""
Dot Cloud Change Detection Plugin for PsychoPy
Equivalent to plugin-dotclouds-newbins.ts

A plugin to run change detection experiments with dot cloud stimuli.
Clouds can change in their width (size) or position (shift).

Dot density features:
    - Variable dot count per trial (drawn from configurable range)
    - Per-ring dot sizing with fill-fraction scaling (inner=tight, outer=spacious)
    - Cell-constrained jitter (dots never overlap)
    - Minimum 1 dot per slice guaranteed for surface continuity
    - Test display always redraws with NEW dot count + positions

EEG/Eye-tracking integration:
    Optional callback functions can be passed via params to send EEG event codes
    and perform real-time eye-tracking monitoring at key trial moments.
"""

from psychopy import visual, core, event
from typing import List, Tuple, Optional, Dict, Any, Union, Callable
import numpy as np
from dataclasses import dataclass, field

from utils import random_int, shuffle_array, pick_random, linspace, wrap_to_range, range_list
from wm_graphics import WMCanvas, hex_to_psychopy_color
from eeg_dict import EVENT_CODES


@dataclass
class DotCloudChangeDetectionParams:
    """Parameters for the Dot Cloud Change Detection trial."""
    
    trial_exp: str = "changeloc"
    fixation_duration: float = 0.3  # seconds -- as-run
    set_size: Optional[int] = None  # None = random 1 or 2
    adjacency: int = 1  # 0=same bin, 1=adjacent, 2=near, 3=far
    
    # Width of each cloud in bin-fraction units
    # e.g., [0.5, 1.0] means cloud0 takes 0.5 bins, cloud1 takes 1.0 bins
    width: List[float] = field(default_factory=lambda: [1.0, 1.0])
    
    # Cloud colors (hex)
    cloud_colors: List[str] = field(default_factory=lambda: ["#ff4bff", "#00b200"])
    
    # Dot count: list of ints, one per cloud (computed by main_experiment)
    # SS1: [draw1+draw2], SS2: [draw1, draw2]
    dots_per_cloud: List[int] = field(default_factory=lambda: [60])
    
    # Range for re-drawing dot count at test time [min, max] per cloud
    dots_per_cloud_range: List[int] = field(default_factory=lambda: [25, 40])
    
    # Change parameters
    change: Optional[bool] = None  # None = random
    change_type: Optional[str] = None  # None = random from ['size', 'shift']
    # Range (in slices) from which the shift magnitude is drawn. As-run values,
    # set per block by main_experiment.py: [12, 16] on easy (large-change)
    # blocks and [4, 8] on hard (small-change) blocks. The default below is the
    # hard-block value; main_experiment.py always passes this explicitly.
    change_shift: List[int] = field(default_factory=lambda: [4, 8])
    change_span: int = 1  # how many steps in width to change
    # The cloud-extent ladder, in bin-fraction units. As-run this is WIDTHS from
    # main_experiment.py: eight levels from 1/3 to 8/3 of a 60 deg bin, i.e.
    # 20 deg to 160 deg of angular extent. main_experiment.py always passes it.
    span_breadth_multipliers: List[float] = field(
        default_factory=lambda: [1/3, 2/3, 1.0, 4/3, 5/3, 2.0, 7/3, 8/3]
    )
    
    # Response keys
    keys: List[str] = field(default_factory=lambda: ['z', 'slash'])
    
    # Timing. These match the as-run experiment. main_experiment.py also passes
    # them explicitly at its call sites, which remain the single source of truth
    # if the two ever diverge; see the AS-RUN TIMING block in its module
    # docstring for trigger-verified measurements.
    stim_duration: float = 0.200   # seconds -- memory array
    delay_duration: float = 0.800  # seconds -- retention interval
    
    # Feedback
    do_feedback: bool = False
    
    # Visual parameters (in degrees)
    inner_radius: float = 2.5  # inner radius of annulus in degrees
    outer_radius: float = 10.0  # outer radius of annulus in degrees

    # Per-ring fill fraction: dots at inner ring fill more of their cell
    dot_fill_inner: float = 0.95
    dot_fill_outer: float = 0.60
    min_dots_per_slice: int = 1

    #  EEG / Eye-tracking callbacks (set by main experiment) 
    send_synced_event: Optional[Callable] = field(default=None, repr=False)
    realtime_eyetracking_fn: Optional[Callable] = field(default=None, repr=False)
    do_realtime_eyetracking: bool = False
    reset_timer_fn: Optional[Callable] = field(default=None, repr=False)


class DotCloudChangeDetection:
    """
    Runs a dot cloud change detection trial.
    
    Clouds consist of dots arranged in polar coordinates within an annulus.
    The annulus is divided into bins (angular sectors).
    Clouds can change in width (angular extent) or shift position.
    """
    
    # Hardcoded parameters
    N_BINS = 6
    N_RINGS = 15
    N_SLICES = 108
    
    def __init__(self, win: visual.Window, params: DotCloudChangeDetectionParams):
        self.win = win
        self.params = params
        self.canvas = WMCanvas(win)
        
        # Derived parameters
        self.slices_per_bin = self.N_SLICES // self.N_BINS
        if self.N_SLICES % self.N_BINS != 0:
            raise ValueError("N_SLICES must be divisible by N_BINS")
        
        self.bin_width = 360 // self.N_BINS
        self.random_shift = random_int(0, self.bin_width - 1)
        
        # Calculate slice and ring start positions
        base_thetas = linspace(0, 360, self.N_SLICES + 1)[:-1]
        self.slice_starts_theta = [wrap_to_range(t + self.random_shift, 0, 360) for t in base_thetas]
        self.slice_starts_r = list(linspace(params.inner_radius, params.outer_radius, self.N_RINGS))
        
        # Derived constants for cell-constrained dot sizing
        self.ring_step = (params.outer_radius - params.inner_radius) / (self.N_RINGS - 1)
        self.slice_angle_rad = np.radians(360.0 / self.N_SLICES)
        
        # Shuffle colors
        self.colors = shuffle_array(params.cloud_colors)
        
        # Trial state
        self.set_size: int = 0
        self.cloud0_bin: int = 0
        self.cloud0_slices: List[int] = []
        self.cloud0_coords: np.ndarray = None
        self.cloud0_sizes: np.ndarray = None
        self.cloud0_n_dots: int = 0
        self.cloud1_bin: Optional[int] = None
        self.cloud1_slices: Optional[List[int]] = None
        self.cloud1_coords: Optional[np.ndarray] = None
        self.cloud1_sizes: Optional[np.ndarray] = None
        self.cloud1_n_dots: int = 0
        self.lower_half: bool = False
        self.change: bool = False
        self.change_type: str = ""
        self.test_slices: List[int] = []
        self.test_n_dots: int = 0
        self.test_width: Optional[float] = None
        self.change_detail: str = ""
        self.shift_amount: Optional[int] = None
        
        # Response data
        self.response_key: Optional[str] = None
        self.rt: Optional[float] = None

        # Rejection flag (set by real-time eye-tracking)
        self.rejected: bool = False

    #  EEG / ET helper 
    def _send_event(self, code: int, keyword: str = "SYNC"):
        """Send an EEG/eyetracker event if a callback is available."""
        if self.params.send_synced_event is not None:
            self.params.send_synced_event(code, keyword)

    def _maybe_monitor_gaze(self, wait_time: float) -> bool:
        """Monitor gaze during a wait period if real-time ET is enabled."""
        if self.params.do_realtime_eyetracking and self.params.realtime_eyetracking_fn is not None:
            return self.params.realtime_eyetracking_fn(wait_time)
        else:
            core.wait(wait_time)
            return False
    # 

    def _cell_dot_params(self, r: float) -> Tuple[float, float, float]:
        """For a dot at radius r, return (dot_diameter, max_jitter_r, max_jitter_theta_deg).
        
        Fill fraction interpolates from dot_fill_inner at inner ring
        to dot_fill_outer at outer ring. Dot is sized to fit within its cell.
        """
        t = (r - self.params.inner_radius) / (self.params.outer_radius - self.params.inner_radius)
        t = np.clip(t, 0, 1)
        fill = self.params.dot_fill_inner + t * (self.params.dot_fill_outer - self.params.dot_fill_inner)
        
        arc_width = r * self.slice_angle_rad
        cell_min = min(self.ring_step, arc_width)
        dot_diam = fill * cell_min
        
        max_jitter_r = max(0, (self.ring_step - dot_diam) / 2.0)
        max_jitter_theta_deg = max(0, np.degrees((arc_width - dot_diam) / (2.0 * r)))
        
        return dot_diam, max_jitter_r, max_jitter_theta_deg

    def _draw_test_dot_count(self) -> int:
        """Draw a new dot count for the test display.
        
        SS1: sum of two independent draws from range (matches sample distribution).
        SS2: single draw from range (for the probed cloud).
        """
        lo, hi = self.params.dots_per_cloud_range
        if self.set_size == 1:
            return random_int(lo, hi) + random_int(lo, hi)
        else:
            return random_int(lo, hi)

    def assign_cloud_coordinates(
        self,
        slice_ixs: List[int],
        n_dots: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Assign dot positions with cell-constrained sizing and jitter.
        
        Two-phase placement:
          1. Guarantee min_dots_per_slice per slice
          2. Fill remaining dots randomly from unused slots
        
        Returns:
            (positions, dot_sizes) — both as numpy arrays
        """
        n_slices = len(slice_ixs)
        total_slots = n_slices * self.N_RINGS
        actual_dots = min(n_dots, total_slots)
        
        positions = []
        dot_sizes = []
        used_slots = set()
        
        # Phase 1: guarantee min dots per slice
        for s in slice_ixs:
            available_rings = list(range(self.N_RINGS))
            np.random.shuffle(available_rings)
            for ring_ix in available_rings[:self.params.min_dots_per_slice]:
                r_center = self.slice_starts_r[ring_ix]
                theta_center = self.slice_starts_theta[s]
                
                dot_diam, max_jr, max_jt = self._cell_dot_params(r_center)
                r = r_center + np.random.uniform(-max_jr, max_jr)
                theta = theta_center + np.random.uniform(-max_jt, max_jt)
                
                theta_rad = np.radians(theta)
                positions.append((r * np.cos(theta_rad), r * np.sin(theta_rad)))
                dot_sizes.append(dot_diam)
                used_slots.add((s, ring_ix))
        
        # Phase 2: fill remaining from unused slots
        remaining = actual_dots - len(positions)
        if remaining > 0:
            free_slots = []
            for s in slice_ixs:
                for ring_ix in range(self.N_RINGS):
                    if (s, ring_ix) not in used_slots:
                        free_slots.append((s, ring_ix))
            np.random.shuffle(free_slots)
            
            for s, ring_ix in free_slots[:remaining]:
                r_center = self.slice_starts_r[ring_ix]
                theta_center = self.slice_starts_theta[s]
                
                dot_diam, max_jr, max_jt = self._cell_dot_params(r_center)
                r = r_center + np.random.uniform(-max_jr, max_jr)
                theta = theta_center + np.random.uniform(-max_jt, max_jt)
                
                theta_rad = np.radians(theta)
                positions.append((r * np.cos(theta_rad), r * np.sin(theta_rad)))
                dot_sizes.append(dot_diam)
        
        return np.array(positions), np.array(dot_sizes)
    
    def assign_slices_to_cloud(
        self,
        bin_start: int,
        width: int,
        increase: bool
    ) -> List[int]:
        width = int(round(width))
        
        if increase:
            result = [int(wrap_to_range(bin_start + i, 0, self.N_SLICES)) 
                     for i in range(width)]
        else:
            result = [int(wrap_to_range(bin_start + self.slices_per_bin - width + i, 0, self.N_SLICES))
                     for i in range(width)]
        
        if any(x is None for x in result):
            raise ValueError(f"Error in slice assignment: {result}")
        
        return result
    
    def draw_dot_cloud(
        self,
        coords: np.ndarray,
        sizes: np.ndarray,
        color: str,
    ) -> visual.ElementArrayStim:
        """Create an ElementArrayStim with per-element sizes."""
        psychopy_color = hex_to_psychopy_color(color)
        
        return visual.ElementArrayStim(
            self.win,
            nElements=len(coords),
            xys=coords,
            colors=psychopy_color,
            sizes=sizes,
            elementTex=None,
            elementMask='circle',
            colorSpace='rgb',
            units='deg'
        )
    
    def _width_to_label(self, width_mult: float) -> str:
        """Convert a width multiplier to a human-readable label."""
        labels = {
            round(1/3, 8): "XS", round(2/3, 8): "S", round(1.0, 8): "SM",
            round(4/3, 8): "M", round(5/3, 8): "ML", round(2.0, 8): "L",
            round(7/3, 8): "XL", round(8/3, 8): "XXL",
        }
        return labels.get(round(width_mult, 8), f"{width_mult:.3f}")

    _ADJACENCY_LABELS = {0: "same", 1: "adjacent", 2: "near", 3: "far"}

    def present_test(self) -> Tuple[str, float]:
        # Draw NEW dot count for test (even for same trials)
        test_n_dots = self._draw_test_dot_count()
        
        if not self.change:
            self.test_slices = self.cloud0_slices
            self.test_width = self.params.width[0]
            self.change_detail = "none"
        else:
            if self.change_type == "size":
                cloud0_width = self.params.width[0]
                rounded_multipliers = [round(m, 8) for m in self.params.span_breadth_multipliers]
                old_width_ix = rounded_multipliers.index(round(cloud0_width, 8))
                
                candidates = []
                if old_width_ix - self.params.change_span >= 0:
                    candidates.append(self.params.span_breadth_multipliers[old_width_ix - self.params.change_span])
                if old_width_ix + self.params.change_span < len(self.params.span_breadth_multipliers):
                    candidates.append(self.params.span_breadth_multipliers[old_width_ix + self.params.change_span])
                
                self.test_width = pick_random(candidates)
                
                self.test_slices = self.assign_slices_to_cloud(
                    self.cloud0_bin * self.slices_per_bin,
                    int(self.slices_per_bin * self.test_width),
                    self.lower_half
                )
                
                old_label = self._width_to_label(cloud0_width)
                new_label = self._width_to_label(self.test_width)
                direction = "grew" if self.test_width > cloud0_width else "shrank"
                self.change_detail = f"size_{direction}_{old_label}_to_{new_label}"
                
            elif self.change_type == "shift":
                self.test_width = self.params.width[0]  # width stays the same
                self.shift_amount = random_int(self.params.change_shift[0], self.params.change_shift[1])
                self.test_slices = [int(wrap_to_range(s + self.shift_amount, 0, self.N_SLICES)) 
                                   for s in self.cloud0_slices]
                self.change_detail = f"shift_{self.shift_amount}_slices"
            else:
                raise ValueError(f"Invalid change type: {self.change_type}")
        
        # Generate new coordinates with new dot count
        test_coords, test_sizes = self.assign_cloud_coordinates(self.test_slices, test_n_dots)
        self.test_n_dots = len(test_coords)
        test_dots = self.draw_dot_cloud(test_coords, test_sizes, self.colors[0])
        
        self.canvas.draw_fixation()
        test_dots.draw()
        self.win.flip()

        self._send_event(EVENT_CODES['test_onset'])
        
        event.clearEvents()
        clock = core.Clock()
        keys = event.waitKeys(keyList=self.params.keys, timeStamped=clock)
        
        if keys:
            response_key, rt = keys[0]
            return response_key, rt
        else:
            return None, None
    
    def run(self) -> Dict[str, Any]:
        """Run the complete trial."""
        # Determine change type
        if self.params.change_type is not None:
            self.change_type = self.params.change_type
        else:
            self.change_type = "size" if np.random.random() < 0.5 else "shift"
        
        # Determine if change occurs
        if self.params.change is not None:
            self.change = self.params.change
        else:
            self.change = np.random.random() < 0.5
        
        # Determine set size
        if self.params.set_size is not None:
            self.set_size = self.params.set_size
        else:
            self.set_size = 1 if np.random.random() < 0.5 else 2
        
        # Get dot counts from params (list: one per cloud)
        cloud0_dots = self.params.dots_per_cloud[0]
        cloud1_dots = self.params.dots_per_cloud[1] if len(self.params.dots_per_cloud) > 1 else 0
        
        # Assign cloud 0
        self.cloud0_bin = random_int(0, self.N_BINS - 1)
        cloud0_width = self.params.width[0]
        increase_direction = np.random.random() < 0.5
        
        self.cloud0_slices = self.assign_slices_to_cloud(
            self.cloud0_bin * self.slices_per_bin,
            int(self.slices_per_bin * cloud0_width),
            increase_direction
        )
        
        self.lower_half = (self.cloud0_slices[0] % self.slices_per_bin == 0)
        self.cloud0_coords, self.cloud0_sizes = self.assign_cloud_coordinates(
            self.cloud0_slices, cloud0_dots
        )
        self.cloud0_n_dots = len(self.cloud0_coords)
        
        # Assign cloud 1 if set_size == 2
        if self.set_size == 2:
            cloud1_width = self.params.width[1]
            
            if self.lower_half:
                self.cloud1_bin = int(wrap_to_range(
                    self.cloud0_bin - self.params.adjacency, 0, self.N_BINS
                ))
                self.cloud1_slices = self.assign_slices_to_cloud(
                    self.cloud1_bin * self.slices_per_bin,
                    int(self.slices_per_bin * cloud1_width),
                    False
                )
            else:
                self.cloud1_bin = int(wrap_to_range(
                    self.cloud0_bin + self.params.adjacency, 0, self.N_BINS
                ))
                self.cloud1_slices = self.assign_slices_to_cloud(
                    self.cloud1_bin * self.slices_per_bin,
                    int(self.slices_per_bin * cloud1_width),
                    True
                )
            
            self.cloud1_coords, self.cloud1_sizes = self.assign_cloud_coordinates(
                self.cloud1_slices, cloud1_dots
            )
            self.cloud1_n_dots = len(self.cloud1_coords)
        
        if self.params.reset_timer_fn is not None:
            self.params.reset_timer_fn()

        #  FIXATION 
        self.canvas.show_fixation_cross()
        self._send_event(EVENT_CODES['fixation_onset'])
        reject = self._maybe_monitor_gaze(self.params.fixation_duration)
        if reject:
            self.rejected = True
            self.canvas.dispose()
            return self._make_rejected_data()
        
        #  SAMPLE ARRAY 
        cloud0_stim = self.draw_dot_cloud(self.cloud0_coords, self.cloud0_sizes, self.colors[0])
        cloud1_stim = None
        if self.cloud1_coords is not None:
            cloud1_stim = self.draw_dot_cloud(self.cloud1_coords, self.cloud1_sizes, self.colors[1])
        
        self.canvas.draw_fixation()
        cloud0_stim.draw()
        if cloud1_stim is not None:
            cloud1_stim.draw()
        visual.Circle(self.win, lineColor=None, fillColor=[1,1,1], fillColorSpace="rgb", radius=20, pos=[930,510], units="pix").draw()
        self.win.flip()

        sample_code = EVENT_CODES.get(self.params.trial_exp, 0)
        if sample_code:
            self._send_event(sample_code)

        reject = self._maybe_monitor_gaze(self.params.stim_duration)
        if reject:
            self.rejected = True
            self.canvas.dispose()
            return self._make_rejected_data()
        
        #  DELAY 
        self.canvas.draw_fixation()
        self.win.flip()
        self._send_event(EVENT_CODES['delay_onset'])

        reject = self._maybe_monitor_gaze(self.params.delay_duration)
        if reject:
            self.rejected = True
            self.canvas.dispose()
            return self._make_rejected_data()
        
        #  TEST & RESPONSE 
        self.response_key, self.rt = self.present_test()
        
        # Clear test display immediately after response
        self.canvas.draw_fixation()
        self.win.flip()
        
        # Calculate accuracy
        correct_response = self.params.keys[1] if self.change else self.params.keys[0]
        accuracy = self.response_key == correct_response

        # EEG: post-response marker
        self._send_event(EVENT_CODES['response'])
        
        # Prepare trial data
        trial_data = self._make_trial_data(correct_response, accuracy)
        
        # Show feedback if requested
        if self.params.do_feedback:
            feedback_text = "Correct" if accuracy else "Incorrect"
            feedback_color = '#00b200' if accuracy else '#ff4b4b'
            self.canvas.text_screen(feedback_text, font_size=1.5, color=feedback_color)
            core.wait(0.5)
        
        self.canvas.dispose()
        return trial_data

    def _make_trial_data(self, correct_response: str, accuracy: bool) -> Dict[str, Any]:
        """Build the full trial data dictionary for CSV output."""
        return {
            'trial_exp': self.params.trial_exp,
            'response': self.response_key,
            'rt': self.rt,
            'accuracy': accuracy,
            'correct_response': correct_response,
            'set_size': self.set_size,
            'adjacency': self.params.adjacency,
            'width': self.params.width,
            'change_shift': self.params.change_shift,
            'change_span': self.params.change_span,
            'stim_colors': [self.colors[0], self.colors[1]] if self.cloud1_coords is not None else [self.colors[0]],
            'cloud0_angle': [
                self.slice_starts_theta[self.cloud0_slices[0]],
                self.slice_starts_theta[self.cloud0_slices[-1]]
            ],
            'cloud1_angle': [
                self.slice_starts_theta[self.cloud1_slices[0]],
                self.slice_starts_theta[self.cloud1_slices[-1]]
            ] if self.cloud1_slices else None,
            'change': self.change,
            'change_type': self.change_type if self.change else None,
            'test_angle': [
                self.slice_starts_theta[self.test_slices[0]],
                self.slice_starts_theta[self.test_slices[-1]]
            ],
            'rejected': False,
            # ── Detailed dot cloud columns ──
            'sample_cloud0_n_dots': self.cloud0_n_dots,
            'sample_cloud0_n_slices': len(self.cloud0_slices),
            'sample_cloud0_width': self.params.width[0],
            'sample_cloud1_n_dots': self.cloud1_n_dots if self.cloud1_coords is not None else None,
            'sample_cloud1_n_slices': len(self.cloud1_slices) if self.cloud1_slices else None,
            'sample_cloud1_width': self.params.width[1] if len(self.params.width) > 1 else None,
            'test_n_dots': self.test_n_dots,
            'test_n_slices': len(self.test_slices),
            'test_width': self.test_width,
            'change_detail': self.change_detail,
            'shift_amount': self.shift_amount,
            'lower_half': self.lower_half,
            'test_color': self.colors[0],
            # ── Spatial / structural columns ──
            'cloud0_bin': self.cloud0_bin,
            'cloud1_bin': self.cloud1_bin,
            'random_shift': self.random_shift,
            'adjacency_label': self._ADJACENCY_LABELS.get(self.params.adjacency, str(self.params.adjacency)),
            'sample_cloud0_width_label': self._width_to_label(self.params.width[0]),
            'sample_cloud1_width_label': self._width_to_label(self.params.width[1]) if len(self.params.width) > 1 else None,
            'sample_total_width': sum(self.params.width),
            'sample_total_width_label': self._width_to_label(sum(self.params.width)),
            'sample_total_n_dots': self.cloud0_n_dots + (self.cloud1_n_dots if self.cloud1_coords is not None else 0),
            'test_width_label': self._width_to_label(self.test_width) if self.test_width is not None else None,
        }

    def _make_rejected_data(self) -> Dict[str, Any]:
        """Return a minimal data dict for a rejected (eye-movement) trial."""
        return {
            'trial_exp': self.params.trial_exp,
            'response': None,
            'rt': None,
            'accuracy': None,
            'correct_response': None,
            'set_size': self.set_size,
            'adjacency': self.params.adjacency,
            'width': self.params.width,
            'change_shift': self.params.change_shift,
            'change_span': self.params.change_span,
            'stim_colors': [self.colors[0], self.colors[1]] if self.cloud1_coords is not None else [self.colors[0]],
            'cloud0_angle': None,
            'cloud1_angle': None,
            'change': self.change,
            'change_type': self.change_type if self.change else None,
            'test_angle': None,
            'rejected': True,
            # ── Partial data for rejected trials ──
            'sample_cloud0_n_dots': self.cloud0_n_dots if self.cloud0_coords is not None else None,
            'sample_cloud0_n_slices': len(self.cloud0_slices) if self.cloud0_slices else None,
            'sample_cloud0_width': self.params.width[0],
            'sample_cloud1_n_dots': self.cloud1_n_dots if self.cloud1_coords is not None else None,
            'sample_cloud1_n_slices': len(self.cloud1_slices) if self.cloud1_slices else None,
            'sample_cloud1_width': self.params.width[1] if len(self.params.width) > 1 else None,
            'test_n_dots': None,
            'test_n_slices': None,
            'test_width': None,
            'change_detail': None,
            'shift_amount': None,
            'lower_half': self.lower_half if hasattr(self, 'lower_half') else None,
            'test_color': self.colors[0],
            # ── Spatial / structural columns ──
            'cloud0_bin': self.cloud0_bin,
            'cloud1_bin': self.cloud1_bin,
            'random_shift': self.random_shift,
            'adjacency_label': self._ADJACENCY_LABELS.get(self.params.adjacency, str(self.params.adjacency)),
            'sample_cloud0_width_label': self._width_to_label(self.params.width[0]),
            'sample_cloud1_width_label': self._width_to_label(self.params.width[1]) if len(self.params.width) > 1 else None,
            'sample_total_width': sum(self.params.width),
            'sample_total_width_label': self._width_to_label(sum(self.params.width)),
            'sample_total_n_dots': (self.cloud0_n_dots if self.cloud0_coords is not None else 0) + (self.cloud1_n_dots if self.cloud1_coords is not None else 0),
            'test_width_label': None,
        }


def run_dotcloud_trial(win: visual.Window, params: DotCloudChangeDetectionParams) -> Dict[str, Any]:
    """Convenience function to run a single dot cloud change detection trial."""
    trial = DotCloudChangeDetection(win, params)
    return trial.run()