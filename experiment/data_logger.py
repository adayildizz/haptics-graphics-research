"""CSV/JSON logging for trial-level, per-pass, and session-summary data."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"
# Sessions are grouped (Ada, 21 Dec): data/participants/<code>/<date>_<time>_<condition>/ for real sessions and
# data/pilot/<code>/... for pilots, so the two never mix. The files keep their full names, session id first.
PARTICIPANTS_DIRNAME = "participants"
PILOT_DIRNAME = "pilot"
PILOT_PREFIXES = ("PILOT", "TEST")  # participant codes that are always pilots
SESSION_ID = re.compile(r"(?P<participant>.+)_(?P<date>\d{8})_(?P<time>\d{6})")
NOTES_FILENAME = "notes.txt"


def is_pilot_code(participant: str) -> bool:
    return participant.strip().upper().startswith(PILOT_PREFIXES)


def session_folder(data_dir: Path, session_id: str, condition: str, pilot: bool = False) -> Path:
    """Where a session's files go: <data>/participants|pilot/<code>/<YYYY-MM-DD>_<HHMM>_<condition>/.

    A second session of the same code, minute and condition gets "_2", "_3", ...; the folder is not created here.
    """
    match = SESSION_ID.fullmatch(session_id)
    if match is None:
        raise ValueError(f"not a session id: {session_id!r} (expected CODE_YYYYMMDD_HHMMSS)")
    participant, date, hhmmss = match["participant"], match["date"], match["time"]
    group = PILOT_DIRNAME if pilot or is_pilot_code(participant) else PARTICIPANTS_DIRNAME
    name = f"{date[:4]}-{date[4:6]}-{date[6:]}_{hhmmss[:4]}_{condition}"
    folder = data_dir / group / participant / name
    n = 2
    while folder.exists():
        folder = data_dir / group / participant / f"{name}_{n}"
        n += 1
    return folder


def find_files(data_dir: Path, pattern: str) -> list[Path]:
    """Files matching ``pattern`` anywhere under the data folder: in session folders, and flat (older sessions)."""
    if not data_dir.is_dir():
        return []
    return sorted(data_dir.rglob(pattern))

TRIAL_FIELDS = [
    "session_id",
    "participant_id",
    "dominant_hand",
    "timestamp",
    "trial_index",
    "mode",
    "level_pct",
    "comparison_height_mm",
    "reference_height_mm",
    "bar_width_mm",
    "reference_side",
    "outcome",
    "response",
    "correct",
    "is_catch",
    "is_practice",
    "practice_round",
    "condition",
    "cue_on",
    "cue_shift_mm",
    "ea_on",
    "response_time_s",
    "passes_json",
]

# Row-type discriminator. Every trial the participant was shown gets a row;
# ``outcome`` is what tells them apart, so downstream code never has to infer
# intent from a blank cell. These deliberately line up with the trace
# database's per-attempt ``outcome`` (see trace_store.AttemptOutcome), so the
# CSV and the replay recordings describe the same set of events:
#   answered  -- a response was given (the only rows the curve fit consumes)
#   timeout   -- the response window closed; the trial was re-queued
#   exhausted -- the last attempt allowed by max_trial_attempts also expired.
#                A refinement of "timeout", not a separate kind of event: the
#                trace stores these as timeout too, since "was this the last
#                attempt" is a scheduling fact, not a per-attempt one.
#   aborted   -- exit key or closed window ended the trial (and the session)
OUTCOMES = ("answered", "timeout", "exhausted", "aborted")


def ensure_data_dir(data_dir: Path = DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def init_csv(path: Path, fields: list[str]) -> None:
    if path.exists():
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()


def append_trial(row: dict[str, Any], path: Path) -> None:
    init_csv(path, TRIAL_FIELDS)
    serializable = dict(row)
    if "passes" in serializable and "passes_json" not in serializable:
        serializable["passes_json"] = json.dumps(serializable.pop("passes"))
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writerow({field: serializable.get(field, "") for field in TRIAL_FIELDS})


def load_trials(path: Path) -> list[dict[str, Any]]:
    """Read a trial CSV back, decoding ``passes_json`` and coercing types."""
    rows: list[dict[str, Any]] = []
    with path.open(newline="") as file:
        for raw in csv.DictReader(file):
            row: dict[str, Any] = dict(raw)
            row["trial_index"] = int(row["trial_index"])
            row["level_pct"] = float(row["level_pct"])
            row["comparison_height_mm"] = float(row["comparison_height_mm"])
            row["reference_height_mm"] = float(row["reference_height_mm"])
            # Sessions recorded before the outcome column existed only ever
            # wrote answered trials, so that is the right default for them.
            row["outcome"] = raw.get("outcome") or "answered"
            # None, not False: an unanswered trial made no judgment, and 0
            # would read as a wrong answer.
            row["correct"] = row["correct"] in ("1", "True", "true") if row["correct"] else None
            row["is_catch"] = row["is_catch"] in ("1", "True", "true")
            row["is_practice"] = row["is_practice"] in ("1", "True", "true")
            # 0 for main-block rows and for CSVs written before practice
            # could repeat; practice rows carry the round they were shown in.
            row["practice_round"] = int(raw.get("practice_round") or 0)
            row["dominant_hand"] = raw.get("dominant_hand") or ""
            row["response_time_s"] = float(row["response_time_s"]) if row["response_time_s"] else None
            row["passes"] = json.loads(row["passes_json"]) if row.get("passes_json") else []
            rows.append(row)
    return rows
