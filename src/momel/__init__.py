"""pyMOMEL — independent Python implementation of the MOMEL algorithm.

MOMEL (MOdelling MELody, Hirst & Espesser) factors an F0 contour into a smooth
macro-prosodic component described by a sequence of anchor points.  This package
reproduces the behaviour of the C program shipped with Hirst's momel-intsint
Praat plugin.  No code from the plugin is included, and the plugin is not
needed at runtime.
"""

from .core import momel, momel_frames
from .segments import (Segment, momel_from_sound, momel_segmented,
                       segment_by_silence)
from .types import Candidate, MomelParameters, MomelResult, Target

__all__ = [
    "momel",
    "momel_frames",
    "momel_segmented",
    "momel_from_sound",
    "segment_by_silence",
    "Segment",
    "MomelParameters",
    "MomelResult",
    "Target",
    "Candidate",
]

__version__ = "0.1.0"
