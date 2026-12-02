"""Phase 9: behaviour at voicing onsets and offsets.

The frozen-oracle comparison already covers these cases numerically; what is
asserted here is the *structure* the boundary stage is supposed to produce, so a
future change that keeps the anchor count but destroys the extrapolation still
fails.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cases import BOUNDARY_CASES, CASES
from differential import as_printed
from momel import momel_frames
from momel.boundaries import voicing_edges
from tolerances import ARCH_SENSITIVE

REGRESSION = Path(__file__).resolve().parents[1] / "regression"


def anchors(case):
    targets = momel_frames(np.asarray(CASES[case], dtype=np.float32))
    return targets


@pytest.mark.parametrize("case", BOUNDARY_CASES)
def test_boundary_case_matches_frozen_oracle(case):
    expected = json.loads((REGRESSION / case / "reference_output.json").read_text())
    targets = anchors(case)
    atol_ms, atol_hz = ARCH_SENSITIVE.get(case, (0.0, 0.0))
    np.testing.assert_allclose([as_printed(t.x * 10.0) for t in targets],
                               expected["anchor_times_ms"], rtol=0, atol=atol_ms)
    np.testing.assert_allclose([as_printed(t.y) for t in targets],
                               expected["anchor_f0"], rtol=0, atol=atol_hz)


@pytest.mark.parametrize("case", BOUNDARY_CASES)
def test_anchors_are_ordered_in_time(case):
    xs = [t.x for t in anchors(case)]
    assert xs == sorted(xs)


@pytest.mark.parametrize("case", ["initial_silence", "final_silence"])
def test_leading_and_trailing_silence_do_not_move_the_voiced_anchors(case):
    """Padding a contour with silence must not disturb the anchors inside it."""
    padded = np.asarray(CASES[case], dtype=np.float32)
    voiced_from, voiced_to = voicing_edges(padded)
    trimmed = padded[voiced_from:voiced_to + 1]

    padded_anchors = [t.x - voiced_from for t in momel_frames(padded)]
    trimmed_anchors = [t.x for t in momel_frames(trimmed)]

    assert len(padded_anchors) == len(trimmed_anchors)
    # Windows near the edges see different context, so agreement is approximate;
    # what matters is that silence does not shift anchors by whole frames.
    np.testing.assert_allclose(padded_anchors, trimmed_anchors, atol=1.0)


def test_a_pause_splits_the_contour_into_separate_anchor_groups():
    targets = anchors("voiced_unvoiced_voiced")
    gap = np.flatnonzero(np.asarray(CASES["voiced_unvoiced_voiced"]) == 0.0)
    before = [t for t in targets if t.x < gap[0]]
    after = [t for t in targets if t.x > gap[-1]]
    assert before and after


def test_boundary_anchor_can_precede_the_signal():
    """A first target well inside the voiced stretch is mirrored to negative time."""
    targets = anchors("microprosody") if "microprosody" in CASES else anchors("short_pause")
    assert targets[0].x < 0


def test_flat_voiced_island_gives_a_degenerate_anchor_plus_extrapolation():
    """A constant island has no parabola vertex, so the reduction produces the
    degenerate (0, 0) anchor and the boundary stage mirrors *that* about the
    voicing offset — an anchor far past the signal.  Unattractive, but it is
    what the reference does, and the Praat wrapper clips it afterwards."""
    targets = anchors("single_voiced_segment")
    hz = np.asarray(CASES["single_voiced_segment"], dtype=np.float32)
    _, last = voicing_edges(hz)
    assert targets[0] == (0.0, 0.0, 0)
    assert targets[-1].x == 2 * last - targets[0].x
    assert targets[-1].x > hz.size
