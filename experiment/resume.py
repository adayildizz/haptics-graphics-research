"""Go on with a session that stopped part-way (Ada, 29 Dec: 4 x 70 = 280 trials may not fit in one sitting).

A resumed session is a new session (its own ID, files and folder) that runs the rest of the earlier one's main
block: the same design and the same seed, so the same schedule, without the trials already done and without
practice. Its config snapshot names the earlier session in ``resume_session``; a session resumed more than once
follows that chain back, so every part counts. Each part's CSV keeps the trial numbers of the whole session.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, fields, replace
from pathlib import Path

from . import constant_stimuli, data_logger
from .config import ExperimentConfig

DONE_OUTCOMES = ("answered", "exhausted")  # a timed-out attempt that was retried later is not done


@dataclass(frozen=True)
class Part:
    session_id: str
    snapshot: dict
    rows: list[dict]


def _find(data_dir: Path, name: str) -> Path | None:
    found = data_logger.find_files(data_dir, name)
    return found[0] if found else None


def load_part(data_dir: Path, session_id: str) -> Part | None:
    snapshot_path = _find(data_dir, f"{session_id}_config.json")
    if snapshot_path is None:
        return None
    snapshot = json.loads(snapshot_path.read_text())
    trials_path = snapshot_path.with_name(f"{session_id}_trials.csv")
    rows: list[dict] = []
    if trials_path.is_file():
        with trials_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    return Part(session_id, snapshot, rows)


def chain(data_dir: Path, session_id: str) -> list[Part]:
    """The session and every earlier part it continues, oldest first."""
    parts: list[Part] = []
    seen: set[str] = set()
    current: str | None = session_id
    while current and current not in seen:
        seen.add(current)
        part = load_part(data_dir, current)
        if part is None:
            raise FileNotFoundError(f"session {current} not found under {data_dir}")
        parts.append(part)
        current = part.snapshot.get("resume_session") or None
    return parts[::-1]


def _key(level_pct: float, reference_side: str, condition: str | None, shift: float | None) -> tuple:
    return (round(level_pct, 6), reference_side, condition or "", round(shift or 0.0, 3))


def _row_key(row: dict) -> tuple:
    shift = row.get("cue_shift_mm") or ""
    return _key(float(row["level_pct"]), row["reference_side"], row.get("condition") or None, float(shift) if shift else None)


def done_rows(parts: list[Part]) -> list[dict]:
    """The main-block rows of every part that count as done (answered, or given up after too many timeouts)."""
    return [
        row
        for part in parts
        for row in part.rows
        if str(row.get("is_practice", "0")) in ("0", "") and row.get("outcome") in DONE_OUTCOMES
    ]


def remaining(cfg: ExperimentConfig, seed: int, done: list[dict]) -> list[constant_stimuli.ScheduledTrial]:
    """The schedule of ``seed`` without the trials already done, in their original order."""
    left = Counter(_row_key(row) for row in done)
    pending = []
    for scheduled in constant_stimuli.build_schedule(cfg, seed):
        spec = scheduled.spec
        condition = spec.condition or (constant_stimuli.trial_condition(cfg, spec) if cfg.mixed_conditions else None)
        key = _key(spec.level_pct, spec.reference_side, condition, spec.cue_shift_mm)
        if left[key] > 0:
            left[key] -= 1
            continue
        pending.append(scheduled)
    return pending


def newest_session(participant: str, data_dir: Path) -> str | None:
    """This participant's newest session ID (by its date and time), or None."""
    ids = sorted(
        path.name.removesuffix("_config.json")
        for path in data_logger.find_files(data_dir, f"{participant}_*_config.json")
    )
    return ids[-1] if ids else None


def resume_config(data_dir: Path, session_id: str) -> tuple[ExperimentConfig, int, int]:
    """(the config to resume with, trials already done, trials in the whole block) for ``session_id``."""
    parts = chain(data_dir, session_id)
    first = parts[0].snapshot
    known = {f.name for f in fields(ExperimentConfig)}
    cfg = ExperimentConfig(**{key: value for key, value in first.items() if key in known})
    seed = int(first.get("resolved_rng_seed", first.get("rng_seed")))
    cfg = replace(cfg, rng_seed=seed, resume_session=session_id)
    done = len(done_rows(parts))
    total = len(constant_stimuli.build_trial_sequence(cfg, seed))
    return cfg, done, total
