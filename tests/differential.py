"""Shared machinery for comparing pyMOMEL against the reference binary.

The oracle prints with ``%g`` (6 significant digits), so a fair comparison
formats the Python anchors the same way before diffing.  That formatting is the
hard floor on any tolerance this project can claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from momel import MomelParameters, momel_frames
from run_reference import DEFAULT_PARAMS, run_oracle

#: Relative precision of the oracle's own output format.
ORACLE_OUTPUT_PRECISION = 1e-6


def as_printed(value: float) -> float:
    """Round-trip through the oracle's ``%g`` output format."""
    return float(f"{value:g}")


@dataclass
class Comparison:
    case: str
    n_ref: int
    n_py: int
    time_errors: np.ndarray      # ms
    f0_errors: np.ndarray        # Hz
    f0_rel_errors: np.ndarray
    ref_times: list
    ref_f0: list
    py_times: list
    py_f0: list

    @property
    def count_matches(self) -> bool:
        return self.n_ref == self.n_py

    @property
    def max_time_error(self) -> float:
        return float(self.time_errors.max()) if self.time_errors.size else 0.0

    @property
    def max_f0_error(self) -> float:
        return float(self.f0_errors.max()) if self.f0_errors.size else 0.0

    @property
    def max_f0_rel_error(self) -> float:
        return float(self.f0_rel_errors.max()) if self.f0_rel_errors.size else 0.0

    def exact(self, atol_ms=0.0, atol_hz=0.0) -> bool:
        return (self.count_matches
                and self.max_time_error <= atol_ms
                and self.max_f0_error <= atol_hz)


def compare(case: str, f0, params: MomelParameters | None = None) -> Comparison:
    """Run both implementations on the same frame vector and diff the anchors."""
    params = params or MomelParameters()
    values = np.asarray(f0, dtype=np.float64)

    ref = run_oracle(values, tuple(
        [params.win1, params.lo, params.hi, params.maxerr,
         params.win2, params.mind, params.minr]
    ) if params else DEFAULT_PARAMS)

    targets = momel_frames(values.astype(np.float32), params)
    py_times = [as_printed(t.x * 10.0) for t in targets]
    py_f0 = [as_printed(t.y) for t in targets]

    k = min(len(py_times), len(ref.anchor_times_ms))
    t_err = np.abs(np.array(py_times[:k]) - np.array(ref.anchor_times_ms[:k]))
    f_err = np.abs(np.array(py_f0[:k]) - np.array(ref.anchor_f0[:k]))
    denom = np.array([abs(v) if v else 1.0 for v in ref.anchor_f0[:k]])
    rel = f_err / denom if k else np.array([])

    return Comparison(
        case=case,
        n_ref=len(ref.anchor_times_ms),
        n_py=len(py_times),
        time_errors=t_err,
        f0_errors=f_err,
        f0_rel_errors=rel,
        ref_times=ref.anchor_times_ms,
        ref_f0=ref.anchor_f0,
        py_times=py_times,
        py_f0=py_f0,
    )
