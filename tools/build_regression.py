"""Freeze the oracle's output for every synthetic case into tests/regression/.

Run this once, with the reference plugin extracted; afterwards the regression
suite runs without the binary.

    python tools/build_regression.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "reference/praat"), str(ROOT / "tests/synthetic")]

import numpy as np  # noqa: E402

from cases import BOUNDARY_CASES, CASES  # noqa: E402
from run_reference import BINARY, DEFAULT_PARAMS, PARAM_NAMES, run_oracle  # noqa: E402

OUT = ROOT / "tests/regression"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    binary_sha = hashlib.sha256(BINARY.read_bytes()).hexdigest()

    for name, f0 in CASES.items():
        case_dir = OUT / name
        case_dir.mkdir(exist_ok=True)

        values = np.asarray(f0, dtype=np.float64)
        (case_dir / "input.hz").write_text(
            "\n".join(repr(float(v)) for v in values) + "\n"
        )

        result = run_oracle(values)
        (case_dir / "reference_output.json").write_text(json.dumps({
            "anchor_times_ms": result.anchor_times_ms,
            "anchor_f0": result.anchor_f0,
        }, indent=2) + "\n")

        (case_dir / "metadata.json").write_text(json.dumps({
            "case": name,
            "generator": f"tests/synthetic/cases.py::CASES['{name}']",
            "n_frames": int(values.size),
            "frame_step_ms": 10.0,
            "is_boundary_case": name in BOUNDARY_CASES,
            "params": dict(zip(PARAM_NAMES, DEFAULT_PARAMS)),
            "oracle": {
                "binary": "momel_linux (plugin momel-intsint, ELF 32-bit i386)",
                "sha256": binary_sha,
                "host_os": "Linux x86-64",
            },
            "frozen_on": date.today().isoformat(),
            "n_anchors": len(result.anchor_times_ms),
        }, indent=2) + "\n")

        print(f"{name:24s} {len(result.anchor_times_ms):3d} anchors")

    print(f"\n{len(CASES)} cases written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
