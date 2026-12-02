"""Stage 3 (``borne``): extrapolated targets at voicing onset and offset.

When the first (last) target sits well inside the voiced stretch, the pitch
movement between the voicing edge and that target is fitted with a pure
quadratic ``y = a·j²`` anchored on the target, and a synthetic target is placed
at the mirror image of the anchor about the voicing edge.  This is the
improvement to pause-adjacent targets reported in Hirst et al. 2007.

Boundary targets can fall outside the signal (negative time, or past the end);
the reference leaves them there and the Praat wrapper clips afterwards.
"""

from __future__ import annotations

import numpy as np

from .types import BOUNDARY_HALO_FRAMES, Target, VOICING_THRESHOLD_HZ

f32 = np.float32
ZERO = np.float32(0.0)


def voicing_edges(hz: np.ndarray) -> tuple[int, int]:
    """``(first, last)`` frame indices above the voicing threshold.

    Returns ``(nval, -1)`` when nothing is voiced, which is what the reference's
    search loops leave behind and which disables both boundary targets.
    """
    voiced = hz > np.float32(VOICING_THRESHOLD_HZ)
    nval = int(hz.size)
    idx = np.flatnonzero(voiced)
    if idx.size == 0:
        return nval, -1
    return int(idx[0]), int(idx[-1])


def _quadratic_slope(hz: np.ndarray, anchor: Target, indices) -> float:
    """Least-squares ``a`` of ``y - anchor.y = a·j²`` over ``indices``.

    ``j`` counts frames away from the anchor and is incremented on every frame,
    voiced or not; only voiced frames contribute to the sums.
    """
    sx2y = sx4 = ZERO
    j = 0
    for i in indices:
        if 0 <= i < hz.size and hz[i] > np.float32(VOICING_THRESHOLD_HZ):
            x2 = f32(float(j) * float(j))
            sx2y = f32(sx2y + f32(x2 * f32(hz[i] - np.float32(anchor.y))))
            sx4 = f32(sx4 + f32(x2 * x2))
        j += 1
    # sx4 == 0 (anchor on frame 0, or no voiced frame in the span) divides by
    # zero in the reference too; IEEE semantics are kept rather than patched.
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(f32(sx2y / sx4))


def left_boundary(hz: np.ndarray, targets: list[Target]) -> Target | None:
    """Boundary target before the first real target, or ``None``."""
    first_voiced, _ = voicing_edges(hz)
    anchor = targets[0]
    if not int(anchor.x) > first_voiced + BOUNDARY_HALO_FRAMES:
        return None

    a = _quadratic_slope(hz, anchor, range(int(anchor.x), -1, -1))
    edge = float(first_voiced)
    offset = float(f32(anchor.x)) - edge
    x = float(f32(edge - offset))
    y = float(f32(anchor.y + 2.0 * a * offset * offset))
    return Target(x, y, anchor.weight)


def right_boundary(hz: np.ndarray, targets: list[Target]) -> Target | None:
    """Boundary target after the last real target, or ``None``."""
    _, last_voiced = voicing_edges(hz)
    anchor = targets[-1]
    if not int(anchor.x) < last_voiced - BOUNDARY_HALO_FRAMES:
        return None

    a = _quadratic_slope(hz, anchor, range(int(anchor.x), int(hz.size)))
    edge = float(last_voiced)
    offset = edge - float(f32(anchor.x))
    x = float(f32(edge + offset))
    y = float(f32(anchor.y + 2.0 * a * offset * offset))
    return Target(x, y, anchor.weight)


def add_boundary_targets(hz: np.ndarray, targets: list[Target]) -> list[Target]:
    """Return ``[left?] + targets + [right?]`` — the reference's output order."""
    if not targets:
        return targets
    out = list(targets)
    left = left_boundary(hz, targets)
    right = right_boundary(hz, targets)
    if left is not None:
        out.insert(0, left)
    if right is not None:
        out.append(right)
    return out
