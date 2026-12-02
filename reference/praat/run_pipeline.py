"""Oracle for the plugin's *default* Momel pipeline (pause-separated extracts).

Runs ``calculate_momel_targets_extracts.praat`` under the pinned Praat build,
in a throwaway working copy, and returns the anchors it produces together with
the inputs it derived them from (F0 grid + silence segmentation), so the Python
side can be fed exactly the same data.

Nothing is written inside ``reference/plugin/``: the plugin tree is copied to a
temporary directory first, because the script creates ``temp/`` and drops
``.momel`` / ``.PitchTier`` files next to the audio.

    python reference/praat/run_pipeline.py <sound.wav>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PRAAT = REPO_ROOT / "reference/praat/praat6430_barren"
PLUGIN = (REPO_ROOT / "reference/plugin/extracted/Momel-Intsint"
          / "plugin_momel-intsint")
DUMP_SCRIPT = REPO_ROOT / "reference/praat/dump_context.praat"

#: The plugin form's defaults, in the order the script declares them.
PIPELINE_DEFAULTS = dict(
    sound_extension=".wav", pitch_extension=".Pitch", f0_extension=".hz",
    momel_extension=".momel", momel_auto_extension=".momel_auto",
    pitchtier_extension=".PitchTier", overwrite=0, verbose=1,
    min_f0=60, max_f0=750, pitch_step=0.01,
    momel_parameters="30 60 750 1.04 20 5 0.05",
    silence_parameters="-25 0.25 0.05", silence_label="#", sound_label="sound",
)


@dataclass(frozen=True)
class PipelineResult:
    anchor_times_s: list
    anchor_f0: list
    f0: list
    segments: list
    duration: float
    n_frames: int
    params: dict


def _read_pitchtier(path: Path) -> tuple[list, list]:
    text = path.read_text()
    times = [float(m.group(1)) for m in re.finditer(r"number = (\S+)", text)]
    values = [float(m.group(1)) for m in re.finditer(r"value = (\S+)", text)]
    return times, values


def _praat(script: Path, *args, cwd: Path | None = None, extra_path: Path | None = None):
    env = dict(os.environ)
    if extra_path is not None:
        # The plugin script invokes the momel binary by bare name.
        env["PATH"] = f"{extra_path}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(
        [str(PRAAT), "--run", str(script), *[str(a) for a in args]],
        cwd=str(cwd) if cwd else None, env=env,
        capture_output=True, text=True, timeout=600,
    )
    if "not completed" in proc.stdout or "not completed" in proc.stderr:
        raise RuntimeError(f"Praat script failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def run_pipeline(sound: Path, **overrides) -> PipelineResult:
    """Run the reference pipeline end to end on one recording."""
    for needed in (PRAAT, PLUGIN, DUMP_SCRIPT):
        if not needed.exists():
            raise FileNotFoundError(f"missing oracle component: {needed}")

    cfg = {**PIPELINE_DEFAULTS, **overrides}
    sound = Path(sound).resolve()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        analysis = root / "plugin/analysis"
        shutil.copytree(PLUGIN, root / "plugin")

        # The script walks <parent>/<name>/<name>.wav
        case = root / "corpus" / sound.stem
        case.mkdir(parents=True)
        shutil.copy(sound, case / f"{sound.stem}{cfg['sound_extension']}")

        context = root / "context"
        context.mkdir()
        _praat(DUMP_SCRIPT, sound, context, cfg["min_f0"], cfg["max_f0"],
               cfg["pitch_step"], cfg["silence_parameters"],
               cfg["silence_label"], cfg["sound_label"])

        _praat(analysis / "calculate_momel_targets_extracts.praat",
               root / "corpus",
               cfg["sound_extension"], cfg["pitch_extension"], cfg["f0_extension"],
               cfg["momel_extension"], cfg["momel_auto_extension"],
               cfg["pitchtier_extension"], cfg["overwrite"], cfg["verbose"],
               cfg["min_f0"], cfg["max_f0"], cfg["pitch_step"],
               cfg["momel_parameters"], cfg["silence_parameters"],
               cfg["silence_label"], cfg["sound_label"],
               cwd=analysis, extra_path=analysis)

        times, values = _read_pitchtier(case / f"{sound.stem}{cfg['pitchtier_extension']}")
        f0 = [float(x) for x in (context / "f0.txt").read_text().split()]
        segments = []
        for line in (context / "segments.txt").read_text().splitlines():
            fields = line.split()
            if len(fields) >= 2:
                segments.append([float(fields[0]), float(fields[1]),
                                 fields[2] if len(fields) > 2 else ""])
        info = dict(line.split() for line in (context / "info.txt").read_text().splitlines())

    return PipelineResult(
        anchor_times_s=times, anchor_f0=values, f0=f0, segments=segments,
        duration=float(info["duration"]), n_frames=int(info["n_frames"]),
        params=cfg,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sound")
    args = ap.parse_args(argv)
    result = run_pipeline(Path(args.sound))
    payload = asdict(result)
    payload["f0"] = f"<{len(result.f0)} frames>"
    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
