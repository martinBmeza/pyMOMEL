"""Differential tests run against the live reference binary.

Skipped when the plugin is not extracted, so a clone without the (unlicensed,
non-redistributable) reference still has a green suite.
"""

from __future__ import annotations

import pytest

from cases import CASES
from differential import compare
from run_reference import BINARY
from tolerances import ARCH_SENSITIVE, UNRESOLVED

pytestmark = pytest.mark.skipif(not BINARY.exists(),
                                reason="reference plugin not extracted")


@pytest.mark.parametrize("case", sorted(set(CASES) - UNRESOLVED))
def test_live_oracle_agreement(case):
    c = compare(case, CASES[case])
    atol_ms, atol_hz = ARCH_SENSITIVE.get(case, (0.0, 0.0))
    assert c.n_py == c.n_ref
    assert c.max_time_error <= atol_ms
    assert c.max_f0_error <= atol_hz


def test_oracle_is_deterministic():
    f0 = CASES["multiple_peaks"]
    first = compare("multiple_peaks", f0)
    second = compare("multiple_peaks", f0)
    assert first.ref_times == second.ref_times
    assert first.ref_f0 == second.ref_f0


def test_trailing_unvoiced_frames_do_not_change_the_reference():
    """The reference's read loop appends a spurious 0 frame; harmless."""
    import numpy as np
    f0 = CASES["multiple_peaks"]
    base = compare("base", f0)
    padded = compare("padded", np.concatenate([f0, [0.0, 0.0]]))
    assert base.ref_times == padded.ref_times
    assert base.ref_f0 == padded.ref_f0
