"""pyMOMEL vs the frozen oracle output for every synthetic case.

Runs without the reference plugin: the expected anchors were frozen by
tools/build_regression.py and live in tests/regression/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cases import CASES
from differential import as_printed
from momel import momel_frames
from tolerances import (ARCH_SENSITIVE, EXACT_TOLERANCE_HZ, EXACT_TOLERANCE_MS,
                        UNRESOLVED, UNRESOLVED_STABLE_PREFIX)

REGRESSION = Path(__file__).resolve().parents[1] / "regression"


def load_expected(case: str):
    data = json.loads((REGRESSION / case / "reference_output.json").read_text())
    return data["anchor_times_ms"], data["anchor_f0"]


def python_anchors(f0):
    targets = momel_frames(np.asarray(f0, dtype=np.float32))
    return ([as_printed(t.x * 10.0) for t in targets],
            [as_printed(t.y) for t in targets])


@pytest.mark.parametrize("case", sorted(set(CASES) - UNRESOLVED))
def test_matches_frozen_oracle(case):
    ref_t, ref_f = load_expected(case)
    got_t, got_f = python_anchors(CASES[case])

    assert len(got_t) == len(ref_t), (
        f"anchor count: reference {len(ref_t)}, pyMOMEL {len(got_t)}")

    atol_ms, atol_hz = ARCH_SENSITIVE.get(case, (EXACT_TOLERANCE_MS, EXACT_TOLERANCE_HZ))
    np.testing.assert_allclose(got_t, ref_t, rtol=0, atol=atol_ms or 0)
    np.testing.assert_allclose(got_f, ref_f, rtol=0, atol=atol_hz or 0)


@pytest.mark.parametrize("case", sorted(set(CASES) - set(ARCH_SENSITIVE) - UNRESOLVED))
def test_bit_identical_where_claimed(case):
    """The 29 cases claimed as exact must stay exact, digit for digit."""
    ref_t, ref_f = load_expected(case)
    got_t, got_f = python_anchors(CASES[case])
    assert got_t == ref_t
    assert got_f == ref_f


@pytest.mark.parametrize("case", sorted(UNRESOLVED))
def test_unresolved_case_prefix_is_stable(case):
    """Documented divergence: only the leading anchors are asserted.

    The reference itself is not reproducible here (see the README), so
    this test pins what is stable rather than pretending the case passes.
    """
    ref_t, ref_f = load_expected(case)
    got_t, got_f = python_anchors(CASES[case])
    k = UNRESOLVED_STABLE_PREFIX
    assert got_t[:k] == ref_t[:k]
    assert got_f[:k] == ref_f[:k]
