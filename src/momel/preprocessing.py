"""Input conditioning: F0 vector → the frame grid the algorithm works on.

The reference program reads a bare column of F0 values, one per 10 ms frame,
with unvoiced frames written as 0.  Everything here exists to produce exactly
that vector from friendlier Python inputs.
"""

from __future__ import annotations

import numpy as np

from .types import FRAME_STEP_MS, GLITCH_RATIO

#: Padding, in frames, kept on both sides of the F0 vector.  The reference
#: keeps 100 zeroed floats there so that out-of-range reads see zeros instead
#: of garbage; several steps of the algorithm rely on that.
PAD = 100


def to_frames(f0, times=None, frame_step_s: float = FRAME_STEP_MS / 1000.0,
              rtol: float = 1e-6) -> np.ndarray:
    """Return the float32 frame vector, with NaN and negatives mapped to 0.

    If ``times`` is given it is validated as a uniform grid of ``frame_step_s``;
    the reference has no notion of irregular sampling, so a non-uniform grid is
    an error rather than something to resample silently.
    """
    values = np.asarray(f0, dtype=np.float64).ravel()

    if times is not None:
        t = np.asarray(times, dtype=np.float64).ravel()
        if t.shape != values.shape:
            raise ValueError(f"times and f0 differ in length: {t.size} vs {values.size}")
        if t.size >= 2:
            steps = np.diff(t)
            if not np.allclose(steps, frame_step_s, rtol=rtol, atol=rtol * frame_step_s):
                raise ValueError(
                    "MOMEL requires a uniform time grid of "
                    f"{frame_step_s * 1000:.3f} ms; observed steps in "
                    f"[{steps.min() * 1000:.6f}, {steps.max() * 1000:.6f}] ms"
                )

    values = np.where(np.isnan(values) | (values < 0.0), 0.0, values)
    return values.astype(np.float32)


def pad_frames(hz: np.ndarray, pad: int = PAD) -> tuple[np.ndarray, int]:
    """Zero-pad ``hz`` on both sides; return the buffer and the offset of frame 0."""
    buf = np.zeros(hz.size + 2 * pad, dtype=np.float32)
    buf[pad:pad + hz.size] = hz
    return buf, pad


def eliminate_glitches(hz: np.ndarray) -> np.ndarray:
    """Zero out frames that stick up above *both* neighbours by more than 5 %.

    Only present in ``momel_osx_intel``; off by default.  The pass
    is sequential and in place, so zeroing a frame changes the decision taken on
    the next one — that is reproduced here on purpose.  Neighbours outside the
    vector read as 0, which makes the test on the left neighbour vacuously true
    at a voicing onset.
    """
    out = np.array(hz, dtype=np.float32, copy=True)
    n = out.size
    ratio = np.float32(1.0 + GLITCH_RATIO)
    for i in range(n):
        prev = out[i - 1] if i > 0 else np.float32(0.0)
        nxt = out[i + 1] if i + 1 < n else np.float32(0.0)
        if out[i] > prev * ratio and out[i] > nxt * ratio:
            out[i] = np.float32(0.0)
    return out
