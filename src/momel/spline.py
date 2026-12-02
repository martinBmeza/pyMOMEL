"""Reconstruction of a continuous contour from MOMEL anchor points.

The reference program emits anchors and nothing else — the smooth curve is
drawn by Praat, which interpolates the resulting ``PitchTier``.  Nothing here is
part of the equivalence claim; it exists so that anchors can be plotted and so
that a modelled contour can be subtracted from the original F0.
"""

from __future__ import annotations

import numpy as np


def quadratic_spline(anchor_times, anchor_f0, times):
    """Piecewise-quadratic interpolation through the anchors.

    Between consecutive anchors the curve is the parabola that joins them with
    a horizontal tangent at each end (the shape MOMEL's model implies: anchors
    are turning points).  Outside the anchor range the value is held constant.
    """
    xa = np.asarray(anchor_times, dtype=np.float64).ravel()
    ya = np.asarray(anchor_f0, dtype=np.float64).ravel()
    t = np.asarray(times, dtype=np.float64).ravel()

    if xa.size == 0:
        return np.full(t.shape, np.nan)
    if xa.size == 1:
        return np.full(t.shape, ya[0])

    order = np.argsort(xa, kind="stable")
    xa, ya = xa[order], ya[order]

    out = np.empty(t.shape, dtype=np.float64)
    out[t <= xa[0]] = ya[0]
    out[t >= xa[-1]] = ya[-1]

    for i in range(xa.size - 1):
        x0, x1 = xa[i], xa[i + 1]
        if x1 <= x0:
            continue
        # Inclusive at both ends so that a query landing exactly on an interior
        # anchor gets that anchor's value.
        seg = (t >= x0) & (t <= x1)
        if not seg.any():
            continue
        # Smoothstep in the normalised interval: two half-parabolas meeting at
        # the midpoint, giving zero slope at both anchors.
        u = (t[seg] - x0) / (x1 - x0)
        shape = np.where(u < 0.5, 2.0 * u * u, 1.0 - 2.0 * (1.0 - u) ** 2)
        out[seg] = ya[i] + (ya[i + 1] - ya[i]) * shape

    return out


def modelled_contour(result, times):
    """Convenience wrapper: interpolate a :class:`~momel.types.MomelResult`."""
    return quadratic_spline(result.times, result.f0, times)
