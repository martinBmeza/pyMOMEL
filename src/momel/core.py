"""MOMEL: F0 contour → intonation anchor points.

Independent Python implementation of the algorithm behind Daniel Hirst's
momel-intsint Praat plugin.  No code from the plugin is reproduced here and
the plugin is not needed at runtime.

Typical use::

    from momel import momel
    times, f0 = momel(times_s, f0_hz)

``momel_frames`` is the lower-level entry point: it takes the bare 10 ms frame
vector the reference program reads on stdin and returns targets in frame units,
which is the form used for differential testing against the oracle.
"""

from __future__ import annotations

import numpy as np

from .boundaries import add_boundary_targets
from .candidates import generate_candidates
from .preprocessing import eliminate_glitches, to_frames
from .reduction import reduce_candidates
from .types import FRAME_STEP_MS, MomelParameters, MomelResult, Target

__all__ = ["momel", "momel_frames", "MomelParameters", "MomelResult", "Target"]


def momel_frames(hz, params: MomelParameters | None = None) -> list[Target]:
    """Run the three stages on a 10 ms frame vector (unvoiced frames = 0)."""
    params = params or MomelParameters()
    params.validate()

    frames = np.asarray(hz, dtype=np.float32).ravel()
    if params.eliminate_glitches:
        frames = eliminate_glitches(frames)

    candidates = generate_candidates(frames, params)
    if not candidates:
        return []
    targets = reduce_candidates(candidates, params)
    return add_boundary_targets(frames, targets)


def momel(times, f0=None, params: MomelParameters | None = None,
          frame_step_s: float = FRAME_STEP_MS / 1000.0) -> MomelResult:
    """Anchor points of an F0 contour.

    Parameters
    ----------
    times, f0:
        Frame times in seconds and F0 in Hz, same length, on a uniform grid of
        ``frame_step_s``.  Unvoiced frames are ``NaN`` (0 and negative values
        are accepted as unvoiced too).  Passing ``f0`` alone — i.e.
        ``momel(f0_hz)`` — assumes the grid starts at 0.
    params:
        Algorithm parameters; defaults are the plugin's.

    Returns
    -------
    MomelResult
        ``times`` in seconds, ``f0`` in Hz, and the raw frame-unit targets.
        Anchor times may fall outside the input range: boundary targets are
        extrapolated past the first and last voiced frame by construction.
    """
    if f0 is None:
        f0 = times
        t0 = 0.0
        frames = to_frames(f0, None, frame_step_s)
    else:
        t = np.asarray(times, dtype=np.float64).ravel()
        t0 = float(t[0]) if t.size else 0.0
        frames = to_frames(f0, t, frame_step_s)

    targets = momel_frames(frames, params)
    anchor_times = np.array([t.x * frame_step_s + t0 for t in targets], dtype=np.float64)
    anchor_f0 = np.array([t.y for t in targets], dtype=np.float64)
    return MomelResult(anchor_times, anchor_f0, targets)
