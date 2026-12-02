"""Stage 1 (``cible``): one quadratic-vertex candidate per frame.

For every frame the algorithm fits a weighted parabola to the F0 values in a
window around it, iteratively dropping frames the parabola sits too far above,
and keeps the vertex of the final parabola as that frame's candidate — provided
the vertex falls near the frame and within the accepted F0 band.
"""

from __future__ import annotations

import numpy as np

from .preprocessing import PAD, pad_frames
from .types import Candidate, MomelParameters, VOICING_THRESHOLD_HZ

f32 = np.float32


def quadratic_fit(weights: np.ndarray, xs: np.ndarray, ys: np.ndarray):
    """Weighted least-squares fit of ``y = a0 + a1·x + a2·x²``.

    Returns ``(a0, a1, a2)`` as float32, or ``None`` when the fit is refused:
    fewer than 3 units of weight, or a degenerate normal system.  Sums are
    accumulated in double and the coefficients stored in single precision, as
    in the reference.
    """
    used = weights != 0.0
    if not used.any():
        return None

    p = weights[used].astype(np.float64)
    x = xs[used].astype(np.float64)
    y = ys[used].astype(np.float64)

    pn = p.sum()
    if pn < 3.0:
        return None

    x2 = x * x
    sx = (p * x).sum()
    sx2 = (p * x2).sum()
    sx3 = (p * (x2 * x)).sum()
    sx4 = (p * (x2 * x2)).sum()
    sy = (p * y).sum()
    sxy = (p * (x * y)).sum()
    sx2y = (p * (x2 * y)).sum()

    spdxy = sxy - (sx * sy) / pn
    spdx2 = sx2 - (sx * sx) / pn
    spdx3 = sx3 - (sx * sx2) / pn
    spdx4 = sx4 - (sx2 * sx2) / pn
    spdx2y = sx2y - (sx2 * sy) / pn

    muet = spdx2 * spdx4 - spdx3 * spdx3
    if spdx2 == 0.0 or muet == 0.0:
        return None

    a2 = f32((spdx2y * spdx2 - spdxy * spdx3) / muet)
    a1 = f32((spdxy - float(a2) * spdx3) / spdx2)
    a0 = f32((sy - float(a1) * sx - float(a2) * sx2) / pn)
    return a0, a1, a2


def _estimate(a0, a1, a2, xs: np.ndarray) -> np.ndarray:
    """Evaluate the parabola on ``xs`` (Horner form, stored single precision)."""
    x = xs.astype(np.float64)
    return (float(a0) + (float(a1) + float(a2) * x) * x).astype(np.float32)


def generate_candidates(hz: np.ndarray, params: MomelParameters) -> list[Candidate]:
    """Return one :class:`Candidate` per frame of ``hz``."""
    params.validate()
    nval = int(hz.size)
    if nval == 0:
        return []

    pad = max(PAD, params.win1 + 1)
    buf, off = pad_frames(hz, pad)

    weights = np.zeros_like(buf)
    voiced = hz > np.float32(VOICING_THRESHOLD_HZ)
    weights[off:off + nval][voiced] = np.float32(1.0)

    half = params.win1 // 2
    maxerr = float(params.maxerr)
    lo, hi = float(params.lo), float(params.hi)

    out: list[Candidate] = []
    for ix in range(nval):
        dpx = ix - half
        fpx = dpx + params.win1
        lo_i, hi_i = off + dpx, off + fpx + 1          # window is inclusive of fpx
        window_hz = buf[lo_i:hi_i]
        window_x = np.arange(dpx, fpx + 1, dtype=np.float64)
        local_w = weights[lo_i:hi_i].copy()

        coeffs = None
        nsup, nsupr = 0, -1
        while nsup > nsupr:
            nsupr = nsup
            nsup = 0
            coeffs = quadratic_fit(local_w, window_x, window_hz)
            if coeffs is None:
                break
            est = _estimate(*coeffs, window_x)
            # An unvoiced frame counts as "suppressed" on every pass, which is
            # what makes this loop terminate.
            zero = window_hz == np.float32(0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = est / window_hz
            drop = zero | (ratio > np.float32(maxerr))
            local_w[drop] = np.float32(0.0)
            nsup = int(np.count_nonzero(drop))

        xc = yc = 0.0
        if coeffs is not None:
            a0, a1, a2 = coeffs
            if a2 != np.float32(0.0):
                vxc = f32(-float(a1) / (float(a2) + float(a2)))
                if (ix - params.win1) < vxc < (ix + params.win1):
                    vyc = f32(float(a0) + (float(a1) + float(a2) * float(vxc)) * float(vxc))
                    if lo < vyc < hi:
                        xc, yc = float(vxc), float(vyc)

        out.append(Candidate(xc, yc))

    return out
