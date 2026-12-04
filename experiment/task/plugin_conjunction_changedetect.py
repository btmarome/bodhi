"""
Conjunction Change Detection Plugin for PsychoPy
Equivalent to plugin-conjunction-changedetect-3way.ts

A plugin to run change detection experiments with conjunction stimuli
that can vary in color, orientation, and size.

EEG/Eye-tracking integration:
    Optional callback functions can be passed via params to send EEG event codes
    and perform real-time eye-tracking monitoring at key trial moments.
"""

from psychopy import visual, core, event
from typing import List, Tuple, Optional, Dict, Any, Callable
import numpy as np
from dataclasses import dataclass, field

from utils import random_int, euclidean, shuffle_array, pick_random, mean
from wm_graphics import WMCanvas, hex_to_psychopy_color, mean_luminance_color
from eeg_dict import EVENT_CODES


@dataclass
class ConjunctionChangeDetectionParams:
    """Parameters for the Conjunction Change Detection trial."""
    
    trial_exp: str = "changeloc"
    fixation_duration: float = 0.3  # seconds -- as-run
    # As-run the display always holds four elements total, so
    # n_placeholders = 4 - set_size (main_experiment.py computes this from
    # TOTAL_STIMULI and passes both explicitly).
    set_size: int = 2
    n_placeholders: int = 2
    
    # Stimulus properties
    stim_colors: List[str] = field(default_factory=lambda: [
        "#c9281c",  # red
        "#f0e10c",  # yellow
        "#158009",  # green
        "#062a9e",  # blue
    ])
    stim_oris: List[int] = field(default_factory=lambda: [0, 45, 90, 135])
    # As-run values. These are full widths/heights (passed to ImageStim as
    # size=(size, size)), i.e. diameters, not radii.
    stim_sizes: List[float] = field(default_factory=lambda: [2.0, 2.75, 3.5])  # degrees
    
    stim_shape: str = "oricircle_white.png"
    placeholder_shape: str = "donut.png"
    
    # Timing. These match the as-run experiment. main_experiment.py also passes
    # them explicitly at its call sites, which remain the single source of truth
    # if the two ever diverge; see the AS-RUN TIMING block in its module
    # docstring for trigger-verified measurements.
    stim_duration: float = 0.200   # seconds -- memory array
    delay_duration: float = 0.800  # seconds -- retention interval
    
    # Trial parameters
    do_feedback: bool = False
    change: Optional[bool] = None  # None = random
    change_type: Optional[str] = None  # None = random from ['color', 'orient', 'size']
    reset_timer_fn: Optional[Callable] = field(default=None, repr=False)
    
    # Response keys
    keys: List[str] = field(default_factory=lambda: ['z', 'slash'])
    
    # Canvas parameters (in degrees)
    canvas_width: float = 20.0
    canvas_height: float = 20.0
    edge_buffer: float = 3.0
    stim_buffer: float = 1.0

    # EEG / Eye-tracking callbacks (set by main experiment)
    send_synced_event: Optional[Callable] = field(default=None, repr=False)
    realtime_eyetracking_fn: Optional[Callable] = field(default=None, repr=False)
    do_realtime_eyetracking: bool = False


class ConjunctionChangeDetection:
    """
    Runs a conjunction change detection trial.
    
    Stimuli can vary in color, orientation, and size.
    On each trial, a display of stimuli is shown, followed by a delay,
    then a single test item appears. The participant must determine if
    the test item is the same or different from the original.
    """
    
    def __init__(self, win: visual.Window, params: ConjunctionChangeDetectionParams):
        self.win = win
        self.params = params
        self.canvas = WMCanvas(win, params.canvas_width, params.canvas_height)
        
        # Trial state
        self.position_array: List[Tuple[float, float]] = []
        self.color_array: List[str] = []
        self.orientation_array: List[int] = []
        self.size_array: List[float] = []
        self.test_index: int = 0
        self.change: bool = False
        self.change_type: Optional[str] = None
        self.change_to: Optional[Any] = None
        self.test_color: Optional[str] = None
        self.test_ori: Optional[int] = None
        self.test_size: Optional[float] = None
        self.test_position: Optional[Tuple[float, float]] = None
        
        # Response data
        self.response_key: Optional[str] = None
        self.rt: Optional[float] = None

        # Rejection flag
        self.rejected: bool = False
        
        self._preload_images()

    # EEG / ET helper    
    def _send_event(self, code: int, keyword: str = "SYNC"):
        """Send an EEG/eyetracker event if a callback is available."""
        if self.params.send_synced_event is not None:
            self.params.send_synced_event(code, keyword)

    def _maybe_monitor_gaze(self, wait_time: float) -> bool:
        """Monitor gaze during a wait period. Returns True if rejected."""
        if self.params.do_realtime_eyetracking and self.params.realtime_eyetracking_fn is not None:
            return self.params.realtime_eyetracking_fn(wait_time)
        else:
            core.wait(wait_time)
            return False
    
    def _preload_images(self):
        pass
    
    def assign_positions(
        self,
        n: int,
        canvas_width: float,
        canvas_height: float,
        stim_size: float,
        stim_buffer: float,
        edge_buffer: float
    ) -> List[Tuple[float, float]]:
        position_array: List[Tuple[float, float]] = []
        stim_diag = np.sqrt(2) * stim_size
        
        half_width = canvas_width / 2
        half_height = canvas_height / 2
        min_x = -half_width + edge_buffer
        max_x = half_width - edge_buffer
        min_y = -half_height + edge_buffer
        max_y = half_height - edge_buffer
        
        i = 0
        loop_counter = 0
        
        while len(position_array) < n:
            i += 1
            
            if i > 1000:
                if loop_counter > 1000:
                    raise RuntimeError(
                        "Too many iterations trying to place stimuli. "
                        "Try reducing set size or changing stimulus size/buffer."
                    )
                else:
                    position_array = []
                    i = 0
                    loop_counter += 1
                    continue
            
            x = np.random.uniform(min_x, max_x)
            y = np.random.uniform(min_y, max_y)
            
            if euclidean(x, y, 0, 0) < stim_diag:
                continue
            
            valid = True
            for (x2, y2) in position_array:
                if euclidean(x, y, x2, y2) < stim_diag + stim_buffer:
                    valid = False
                    break
            
            if valid:
                position_array.append((x, y))
        
        return position_array
    
    def draw_colored_shape(
        self,
        shape_path: str,
        color: str,
        orientation: Optional[float],
        size: float,
        pos: Tuple[float, float]
    ) -> visual.ImageStim:
        psychopy_color = hex_to_psychopy_color(color)
        
        stim = visual.ImageStim(
            self.win,
            image=shape_path,
            pos=pos,
            size=(size, size),
            color=psychopy_color,
            colorSpace='rgb',
            units='deg'
        )
        
        if orientation is not None:
            stim.ori = orientation
        
        return stim
    
    def present_stimuli(
        self,
        color_array: List[str],
        orientation_array: List[int],
        size_array: List[float],
        position_array: List[Tuple[float, float]],
        delay: float,
        duration: float
    ) -> bool:
        """Present the stimulus array.
        
        Returns True if trial was rejected during this phase.
        """
        # Wait for pre-stim delay (fixation already on screen)
        reject = self._maybe_monitor_gaze(delay)
        if reject:
            return True
        
        # Create and draw stimuli
        stimuli = []
        
        for i in range(len(color_array)):
            stim = self.draw_colored_shape(
                self.params.stim_shape,
                color_array[i],
                orientation_array[i],
                size_array[i],
                position_array[i]
            )
            stimuli.append(stim)
        
        # Draw placeholders
        # Placeholder gray, hardcoded. NOTE: this is NOT verified to be
        # luminance-matched to the target color set. mean_luminance_color()
        # (imported above) would return #696969 for stim_colors under the
        # Rec.601 weighting, and a photometric match would be lighter still;
        # the helper is never actually called. Because placeholder COUNT
        # covaries with set size (3 at ss1, 2 at ss2), any mismatch leaves a
        # small residual luminance difference across set sizes. Disclosed in
        # Methods. Left as-run rather than corrected, since changing it would
        # no longer describe the collected data.
        placeholder_color = "#626262"
        middle_size_idx = len(self.params.stim_sizes) // 2
        placeholder_size = self.params.stim_sizes[middle_size_idx]
        
        for i in range(len(color_array), len(position_array)):
            stim = self.draw_colored_shape(
                self.params.placeholder_shape,
                placeholder_color,
                None,
                placeholder_size,
                position_array[i]
            )
            stimuli.append(stim)
        
        # Flip stimulus array
        self.canvas.draw_fixation()
        for stim in stimuli:
            stim.draw()
        visual.Circle(self.win, lineColor=None, fillColor=[1,1,1], fillColorSpace="rgb", radius=20, pos=[930,510], units="pix").draw()
        self.win.flip()

        # EEG: sample onset code (looked up via trial_exp)
        sample_code = EVENT_CODES.get(self.params.trial_exp, 0)
        if sample_code:
            self._send_event(sample_code)

        # Monitor gaze during stimulus presentation
        reject = self._maybe_monitor_gaze(duration)
        if reject:
            return True
        
        # Clear stimuli, keep fixation
        self.canvas.draw_fixation()
        self.win.flip()

        # EEG: delay onset
        self._send_event(EVENT_CODES['delay_onset'])

        return False
    
    def present_test(self) -> Tuple[str, float]:
        if self.change:
            if self.change_type == "color":
                available_colors = [c for c in self.params.stim_colors 
                                   if c not in self.color_array]
                test_color = pick_random(available_colors)
                test_ori = self.orientation_array[self.test_index]
                test_size = self.size_array[self.test_index]
                self.change_to = test_color
                
            elif self.change_type == "orient":
                test_color = self.color_array[self.test_index]
                available_oris = [o for o in self.params.stim_oris 
                                 if o not in self.orientation_array]
                test_ori = pick_random(available_oris)
                test_size = self.size_array[self.test_index]
                self.change_to = test_ori
                
            elif self.change_type == "size":
                test_color = self.color_array[self.test_index]
                test_ori = self.orientation_array[self.test_index]
                available_sizes = [s for s in self.params.stim_sizes 
                                  if s not in self.size_array]
                test_size = pick_random(available_sizes)
                self.change_to = test_size
                
            else:
                raise ValueError(f"Invalid change type: {self.change_type}")
        else:
            test_color = self.color_array[self.test_index]
            test_ori = self.orientation_array[self.test_index]
            test_size = self.size_array[self.test_index]
        
        # Store test-item properties for data output
        self.test_color = test_color
        self.test_ori = test_ori
        self.test_size = test_size
        self.test_position = self.position_array[self.test_index]

        test_stim = self.draw_colored_shape(
            self.params.stim_shape,
            test_color,
            test_ori,
            test_size,
            self.position_array[self.test_index]
        )
        
        self.canvas.draw_fixation()
        test_stim.draw()
        self.win.flip()

        # EEG: test onset
        self._send_event(EVENT_CODES['test_onset'])
        
        # Wait for response
        event.clearEvents()
        clock = core.Clock()
        
        keys = event.waitKeys(
            keyList=self.params.keys,
            timeStamped=clock
        )
        
        if keys:
            response_key, rt = keys[0]
            return response_key, rt
        else:
            return None, None
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete trial.
        
        Returns:
            Dictionary containing trial data.
            Includes 'rejected': True if trial was aborted due to eye movement.
        """
        # Set up trial
        self.position_array = self.assign_positions(
            self.params.set_size + self.params.n_placeholders,
            self.params.canvas_width,
            self.params.canvas_height,
            max(self.params.stim_sizes),
            self.params.stim_buffer,
            self.params.edge_buffer
        )
        
        # Select stimuli properties
        self.color_array = shuffle_array(self.params.stim_colors)[:self.params.set_size]
        self.orientation_array = shuffle_array(self.params.stim_oris)[:self.params.set_size]
        self.size_array = shuffle_array(self.params.stim_sizes)[:self.params.set_size]
        
        # Determine change
        if self.params.change is None:
            self.change = np.random.random() < 0.5
        else:
            self.change = self.params.change
        
        if self.change:
            if self.params.change_type is None:
                self.change_type = pick_random(['color', 'orient', 'size'])
            else:
                self.change_type = self.params.change_type
        else:
            self.change_type = None
        
        self.test_index = random_int(0, self.params.set_size - 1)

        if self.params.reset_timer_fn is not None:
            self.params.reset_timer_fn()
        
        #  FIXATION 
        self.canvas.show_fixation_cross()
        self._send_event(EVENT_CODES['fixation_onset'])
        
        #  STIMULI (includes fixation wait, sample, and clear) 
        rejected = self.present_stimuli(
            self.color_array,
            self.orientation_array,
            self.size_array,
            self.position_array,
            self.params.fixation_duration,
            self.params.stim_duration
        )
        if rejected:
            self.rejected = True
            self.canvas.dispose()
            return self._make_rejected_data()
        
        #  DELAY 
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
        trial_data = {
            'trial_exp': self.params.trial_exp,
            'response': self.response_key,
            'rt': self.rt,
            'accuracy': accuracy,
            'stim_colors': self.color_array,
            'stim_oris': self.orientation_array,
            'stim_sizes': self.size_array,
            'stim_positions': self.position_array,
            'n_placeholders': self.params.n_placeholders,
            'test_index': self.test_index,
            'test_color': self.test_color,
            'test_ori': self.test_ori,
            'test_size': self.test_size,
            'test_position': self.test_position,
            'change': self.change,
            'change_type': self.change_type,
            'change_to': self.change_to,
            'correct_response': correct_response,
            'set_size': self.params.set_size,
            'rejected': False,
        }
        
        # Show feedback if requested
        if self.params.do_feedback:
            feedback_text = "Correct" if accuracy else "Incorrect"
            feedback_color = '#00b200' if accuracy else '#ff4b4b'
            self.canvas.text_screen(feedback_text, font_size=1.5, color=feedback_color)
            core.wait(0.5)
        
        self.canvas.dispose()
        return trial_data

    def _make_rejected_data(self) -> Dict[str, Any]:
        """Return a minimal data dict for a rejected (eye-movement) trial."""
        return {
            'trial_exp': self.params.trial_exp,
            'response': None,
            'rt': None,
            'accuracy': None,
            'stim_colors': self.color_array if self.color_array else None,
            'stim_oris': self.orientation_array if self.orientation_array else None,
            'stim_sizes': self.size_array if self.size_array else None,
            'stim_positions': self.position_array if self.position_array else None,
            'n_placeholders': self.params.n_placeholders,
            'test_index': self.test_index,
            'test_color': self.test_color,
            'test_ori': self.test_ori,
            'test_size': self.test_size,
            'test_position': self.test_position,
            'change': self.change,
            'change_type': self.change_type,
            'change_to': None,
            'correct_response': None,
            'set_size': self.params.set_size,
            'rejected': True,
        }


def run_conjunction_trial(win: visual.Window, params: ConjunctionChangeDetectionParams) -> Dict[str, Any]:
    """Convenience function to run a single conjunction change detection trial."""
    trial = ConjunctionChangeDetection(win, params)
    return trial.run()