"""Oracle wrapper for the reference MOMEL implementation.

Runs the C binary shipped with Hirst's momel-intsint Praat plugin on a
uniform 10 ms F0 grid and returns its anchor points, machine-readably.

The binary is used strictly as a behavioural oracle;
nothing here is imported by ``src/momel``.

CLI:
    python reference/praat/run_reference.py f0.txt [--params "30 60 750 1.04 20 5 0.05"]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BINARY = (
    REPO_ROOT
    / "reference/plugin/extracted/Momel-Intsint/plugin_momel-intsint"
    / "analysis/momel_linux"
)

# Defaults hard-coded in the plugin's Praat forms (momel_single_file.praat and
# calculate_momel_targets_extracts.praat both use this exact string).
DEFAULT_PARAMS = (30, 60.0, 750.0, 1.04, 20, 5.0, 0.05)
PARAM_NAMES = ("win1", "lo", "hi", "maxerr", "win2", "mind", "minr")


@dataclass(frozen=True)
class OracleResult:
    anchor_times_ms: list[float]
    anchor_f0: list[float]
    params: dict
    n_frames: int
    returncode: int
    stderr: str
    binary_sha256: str


def parse_params(text: str | None) -> tuple:
    if not text:
        return DEFAULT_PARAMS
    fields = text.split()
    if len(fields) != 7:
        raise ValueError(f"expected 7 momel parameters, got {len(fields)}: {text!r}")
    win1, lo, hi, maxerr, win2, mind, minr = fields
    return (int(win1), float(lo), float(hi), float(maxerr),
            int(win2), float(mind), float(minr))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def format_f0(values) -> str:
    """Render an F0 vector the way the plugin's Praat scripts do.

    Praat writes ``Pitch -> To Matrix`` cell values one per line; unvoiced
    frames are 0.  NaN is mapped to 0 here, which is the correspondence the
    Praat side produces (verified in tests/unit/test_oracle_contract.py).
    """
    out = []
    for v in values:
        v = float(v)
        out.append("0" if v != v else repr(v))
    return "\n".join(out) + "\n"


def run_oracle(f0_values, params=DEFAULT_PARAMS, binary: Path = BINARY) -> OracleResult:
    """Run the reference binary on ``f0_values`` (one value per 10 ms frame)."""
    if not binary.exists():
        raise FileNotFoundError(
            f"reference binary not found: {binary}\n"
            "Extract reference/plugin/original.zip first (see the README)."
        )
    payload = format_f0(f0_values)
    argv = [str(binary)] + [str(p) for p in params]
    # The binary is run from a scratch cwd: the newer builds of the same
    # program write a debug file (tmp.txt) into the working directory.
    with tempfile.TemporaryDirectory() as workdir:
        proc = subprocess.run(
            argv,
            input=payload,
            capture_output=True,
            text=True,
            cwd=workdir,
            timeout=120,
        )

    times, freqs = [], []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 2:
            continue
        try:
            t, f = float(fields[0]), float(fields[1])
        except ValueError:
            continue
        times.append(t)
        freqs.append(f)

    return OracleResult(
        anchor_times_ms=times,
        anchor_f0=freqs,
        params=dict(zip(PARAM_NAMES, params)),
        n_frames=len(payload.splitlines()),
        returncode=proc.returncode,
        stderr=proc.stderr,
        binary_sha256=_sha256(binary),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("f0_file", help="ASCII file, one F0 value (Hz) per 10 ms frame")
    ap.add_argument("--params", default=None,
                    help='"win1 lo hi maxerr win2 mind minr" (default: plugin values)')
    ap.add_argument("--binary", default=str(BINARY))
    args = ap.parse_args(argv)

    values = [float(x) for x in Path(args.f0_file).read_text().split()]
    result = run_oracle(values, parse_params(args.params), Path(args.binary))
    json.dump(asdict(result), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
