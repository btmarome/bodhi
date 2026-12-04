"""
Working Memory Graphics Module for PsychoPy
Equivalent to wm-graphics.ts
Handles canvas setup, fixation cross, and visual element display

NOTE on the luminance helpers below (calculate_luminance, mean_luminance_color):
these compute a Rec.601 weighted sum (0.299R + 0.587G + 0.114B) over raw 8-bit
sRGB values. That is a perceptual approximation, NOT photometric luminance in
cd/m2 -- it does not account for display gamma. It is retained here because it
matches the TypeScript implementation this task was converted from.

mean_luminance_color() is imported by plugin_conjunction_changedetect.py but
never called: the placeholder gray there is hardcoded. See the comment at that
call site. No display photometry was recorded for this study, so no cd/m2
values are reported anywhere in this repository.
"""

from psychopy import visual, core
from typing import Optional, List, Tuple
import numpy as np


class WMCanvas:
    """
    Manages the display window and common visual elements for WM experiments.
    Uses degrees of visual angle for sizing/positioning.
    """
    
    # Default parameters (in degrees of visual angle)
    DEFAULT_WIDTH_DEG = 20.0  # Canvas width in degrees
    DEFAULT_HEIGHT_DEG = 20.0  # Canvas height in degrees
    EDGE_BUFFER_DEG = 3.0  # Buffer from edge
    STIM_SIZE_DEG = 1.5  # Default stimulus size
    STIM_BUFFER_DEG = 0.75  # Buffer between stimuli
    
    BACKGROUND_COLOR = [0.24, 0.24, 0.24]  # #9e9e9e in normalized RGB (-1 to 1 range -> this is approximately 0.62*2-1)
    # Actually #9e9e9e = 158/255 = 0.62, normalized to -1,1 range: 0.62*2-1 = 0.24
    
    def __init__(
        self,
        win: visual.Window,
        width_deg: float = DEFAULT_WIDTH_DEG,
        height_deg: float = DEFAULT_HEIGHT_DEG
    ):
        """
        Initialize the WM Canvas.
        
        Args:
            win: PsychoPy Window object
            width_deg: Canvas width in degrees
            height_deg: Canvas height in degrees
        """
        self.win = win
        self.width_deg = width_deg
        self.height_deg = height_deg
        self.edge_buffer = self.EDGE_BUFFER_DEG
        self.stim_size = self.STIM_SIZE_DEG
        self.stim_buffer = self.STIM_BUFFER_DEG
        
        # Store active stimuli for clearing
        self._stimuli: List[visual.BaseVisualStim] = []
        self._fixation: Optional[visual.TextStim] = None
        
        # Create fixation cross
        self._create_fixation()
    
    def _create_fixation(self):
        """Create the fixation cross stimulus."""
        self._fixation = visual.TextStim(
            self.win,
            text='+',
            color='white',
            height=1.0,  # 1 degree
            pos=(0, 0),
            units='deg'
        )
    
    def show_fixation_cross(self):
        """Display the fixation cross."""
        if self._fixation:
            self._fixation.draw()
            self.win.flip()
    
    def draw_fixation(self):
        """Draw fixation cross without flipping (for layered drawing)."""
        if self._fixation:
            self._fixation.draw()
    
    def add(self, stim: visual.BaseVisualStim):
        """Add a stimulus to the canvas (doesn't draw yet)."""
        self._stimuli.append(stim)
    
    def draw_all(self):
        """Draw all added stimuli (without flip)."""
        for stim in self._stimuli:
            stim.draw()
    
    def render_all(self):
        """Draw all stimuli and flip the screen."""
        self.draw_all()
        self.win.flip()
    
    def clear_screen(self, keep_fixation: bool = False):
        """
        Clear all stimuli from the canvas.
        
        Args:
            keep_fixation: If True, keep the fixation cross
        """
        self._stimuli = []
        if keep_fixation and self._fixation:
            self._fixation.draw()
        self.win.flip()
    
    def clear_stimuli(self):
        """Clear the stimuli list without flipping."""
        self._stimuli = []
    
    def text_screen(
        self,
        text: str,
        font_size: float = 1.5,
        color: str = 'white'
    ):
        """
        Display text on screen.
        
        Args:
            text: Text to display
            font_size: Font size in degrees
            color: Text color
        """
        text_stim = visual.TextStim(
            self.win,
            text=text,
            color=color,
            height=font_size,
            pos=(0, 0),
            units='deg'
        )
        text_stim.draw()
        self.win.flip()
    
    def dispose(self):
        """Clean up resources."""
        self._stimuli = []
        self._fixation = None


def hex_to_psychopy_color(hex_color: str) -> Tuple[float, float, float]:
    """
    Convert hex color to PsychoPy normalized RGB (-1 to 1).
    
    Args:
        hex_color: Color in hex format (e.g., '#ff0000')
    
    Returns:
        Tuple of (r, g, b) values normalized to -1 to 1 range
    """
    hex_color = hex_color.lstrip('#')
    r = int(hex_color[0:2], 16) / 255
    g = int(hex_color[2:4], 16) / 255
    b = int(hex_color[4:6], 16) / 255
    # Convert from 0-1 to -1 to 1 range
    return (r * 2 - 1, g * 2 - 1, b * 2 - 1)


def psychopy_color_to_hex(color: Tuple[float, float, float]) -> str:
    """
    Convert PsychoPy normalized RGB to hex.
    
    Args:
        color: Tuple of (r, g, b) values in -1 to 1 range
    
    Returns:
        Hex color string
    """
    r = int((color[0] + 1) / 2 * 255)
    g = int((color[1] + 1) / 2 * 255)
    b = int((color[2] + 1) / 2 * 255)
    return f'#{r:02x}{g:02x}{b:02x}'


def calculate_luminance(hex_color: str) -> float:
    """
    Calculate perceived luminance of a hex color.
    Uses the same formula as the TypeScript version.
    
    Args:
        hex_color: Color in hex format
    
    Returns:
        Luminance value (0-255)
    """
    hex_color = hex_color.lstrip('#')
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return 0.299 * r + 0.587 * g + 0.114 * b


def mean_luminance_color(colors: List[str]) -> str:
    """
    Calculate mean luminance color from a list of hex colors.
    Returns a grayscale hex color.
    
    Args:
        colors: List of hex color strings
    
    Returns:
        Grayscale hex color string
    """
    avg_lum = np.mean([calculate_luminance(c) for c in colors])
    gray_val = int(round(avg_lum))
    return f'#{gray_val:02x}{gray_val:02x}{gray_val:02x}'
