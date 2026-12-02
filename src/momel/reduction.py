"""Stage 2 (``reduc``): frame-wise candidates → a short list of targets.

Three steps: a left/right dissimilarity profile whose peaks cut the candidate
sequence into partitions; per-partition trimming at ±1σ followed by averaging;
and a final merge of targets that end up too close in time.

Single-precision accumulation is reproduced deliberately — the ±1σ trimming and
the threshold crossings are comparisons whose outcome can hinge on it.
"""

from __future__ import annotations

import math

import numpy as np

from .types import Candidate, MomelParameters, SIGMA_FACTOR, Target, VOICING_THRESHOLD_HZ

f32 = np.float32
ZERO = np.float32(0.0)


def distance_profile(candidates: list[Candidate], win2: int):
    """Return ``(dist, threshold)``: how unlike the neighbourhoods on either side
    of each frame are, normalised per axis, and the mean of that measure.

    ``dist[i]`` is ``-1`` where either side holds no valid candidate.
    """
    nval = len(candidates)
    cx = np.array([c.x for c in candidates], dtype=np.float32)
    cy = np.array([c.y for c in candidates], dtype=np.float32)
    valid = cy > np.float32(VOICING_THRESHOLD_HZ)

    lf = win2 // 2
    xdist = np.zeros(nval, dtype=np.float32)
    ydist = np.zeros(nval, dtype=np.float32)
    xds = ydds = ZERO
    npairs = 0

    for i in range(nval - 1):
        j1 = i - lf if i > lf else 0
        j2 = i + lf if i + lf < nval - 1 else nval - 1

        sxg = syg = ZERO
        ng = 0
        for j in range(j1, i + 1):          # left side includes i
            if valid[j]:
                sxg = f32(sxg + cx[j])
                syg = f32(syg + cy[j])
                ng += 1

        sxd = syd = ZERO
        nd = 0
        for j in range(i + 1, j2):          # right side excludes j2
            if valid[j]:
                sxd = f32(sxd + cx[j])
                syd = f32(syd + cy[j])
                nd += 1

        xdist[i] = ydist[i] = np.float32(-1.0)
        if nd * ng > 0:
            xdist[i] = f32(abs(f32(sxg / ng) - f32(sxd / nd)))
            ydist[i] = f32(abs(f32(syg / ng) - f32(syd / nd)))
            xds = f32(xds + xdist[i])
            ydds = f32(ydds + ydist[i])
            npairs += 1

    # Weight each axis by the reciprocal of its own mean distance.  A contour
    # with no valid candidate at all divides by zero here, exactly as the
    # reference does; the resulting infinities push the threshold to 0 and no
    # partition is ever opened.
    with np.errstate(divide="ignore", invalid="ignore"):
        px = np.divide(np.float32(npairs), xds, dtype=np.float32)
        py = np.divide(np.float32(npairs), ydds, dtype=np.float32)

        dist = np.full(nval, np.float32(-1.0), dtype=np.float32)
        for i in range(nval):
            if xdist[i] > ZERO:
                dist[i] = f32((float(xdist[i]) * float(px) + float(ydist[i]) * float(py))
                              / (float(px) + float(py)))
        threshold = np.divide(np.float32(2.0), f32(px + py), dtype=np.float32)
    return dist, threshold


def partition_bounds(dist: np.ndarray, threshold: np.float32) -> list[int]:
    """Cut points of the candidate sequence: the peaks of ``dist`` above
    ``threshold``, plus 0 and ``nval``.

    Returns the ``ncible + 1`` boundaries, so partition ``k`` is
    ``[bounds[k], bounds[k+1])``.
    """
    nval = dist.size
    bounds = [0]
    above = False
    xmax = -1                                # reference reads this uninitialised
    for i in range(nval):
        if not above and dist[i] > threshold:
            above = True
            xmax = i
        if above:
            if dist[i] > dist[xmax]:
                xmax = i
            if dist[i] < threshold:
                bounds.append(xmax)
                above = False
    if above:
        bounds.append(xmax)
    if xmax < nval:
        bounds.append(nval)
    return bounds


def _partition_target(cx: np.ndarray, cy: np.ndarray, start: int, stop: int):
    """Trim a partition at ±1σ in both axes, then average what survives.

    Mutates ``cx``/``cy`` in place (the reference does too) and returns a
    :class:`Target`, or ``None`` when nothing survives.
    """
    sx = sx2 = sy = sy2 = ZERO
    n = 0
    for j in range(start, stop):
        if cy[j] > ZERO:
            sx = f32(sx + cx[j])
            sx2 = f32(sx2 + f32(cx[j] * cx[j]))
            sy = f32(sy + cy[j])
            sy2 = f32(sy2 + f32(cy[j] * cy[j]))
            n += 1

    if n > 1:
        xm = float(sx) / n
        ym = float(sy) / n
        varx = float(sx2) / n - xm * xm
        vary = float(sy2) / n - ym * ym
        if varx <= 0.0:
            varx = 0.1
        if vary <= 0.0:
            vary = 0.1
        et2x = f32(SIGMA_FACTOR * math.sqrt(varx))
        et2y = f32(SIGMA_FACTOR * math.sqrt(vary))
        lo_x, hi_x = f32(xm - float(et2x)), f32(xm + float(et2x))
        lo_y, hi_y = f32(ym - float(et2y)), f32(ym + float(et2y))
        for j in range(start, stop):
            if cy[j] > ZERO and (cx[j] < lo_x or cx[j] > hi_x
                                 or cy[j] < lo_y or cy[j] > hi_y):
                cx[j] = cy[j] = ZERO

    sx = sy = ZERO
    n = 0
    for j in range(start, stop):
        if cy[j] > ZERO:
            sx = f32(sx + cx[j])
            sy = f32(sy + cy[j])
            n += 1
    if n == 0:
        return None
    return Target(float(f32(sx / n)), float(f32(sy / n)), n)


def _merge_close(targets: list[Target], mind: float, minr: float) -> list[Target]:
    """Collapse targets closer than ``mind`` frames.

    Similar in F0 (within ``minr``) → average both position and F0 and add the
    weights; otherwise keep whichever carries more weight.  Comparisons are
    against the *running* target, whose position moves as merges happen, so the
    result depends on processing order.
    """
    merged = [targets[0]]
    for cand in targets[1:]:
        cur = merged[-1]
        if f32(cand.x - cur.x) < np.float32(mind):
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = abs(float(f32(cand.y - cur.y))) / cur.y if cur.y != 0.0 else math.inf
            if rel < minr:
                merged[-1] = Target(float(f32((cur.x + cand.x) / 2.0)),
                                    float(f32((cur.y + cand.y) / 2.0)),
                                    cur.weight + cand.weight)
            elif cur.weight < cand.weight:
                merged[-1] = cand
        else:
            merged.append(cand)
    return merged


def reduce_candidates(candidates: list[Candidate], params: MomelParameters) -> list[Target]:
    """Full stage 2.  Returns at least one target.

    When no partition yields anything, the reference emits a single degenerate
    ``(0, 0)`` target (it copies an unwritten slot); that is reproduced here
    because downstream Praat code and the boundary stage both act on it.
    """
    nval = len(candidates)
    if nval == 0:
        return [Target(0.0, 0.0, 0)]

    dist, threshold = distance_profile(candidates, params.win2)
    bounds = partition_bounds(dist, threshold)

    cx = np.array([c.x for c in candidates], dtype=np.float32)
    cy = np.array([c.y for c in candidates], dtype=np.float32)

    raw: list[Target] = []
    for k in range(len(bounds) - 1):
        target = _partition_target(cx, cy, bounds[k], bounds[k + 1])
        if target is None:
            continue
        if not raw:
            raw.append(target)
        elif target.x > raw[-1].x:            # keep targets strictly increasing
            raw.append(target)
        elif target.weight > raw[-1].weight:
            raw[-1] = target

    if not raw:
        return [Target(0.0, 0.0, 0)]

    raw.sort(key=lambda t: t.x)
    return _merge_close(raw, float(params.mind), float(params.minr))
