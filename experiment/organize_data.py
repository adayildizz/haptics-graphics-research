"""Move older, flat session files into the grouped data folder (Ada, 21 Dec).

Sessions used to write their files straight into ``experiment/data/``. New sessions write into
``data/participants/<code>/<YYYY-MM-DD>_<HHMM>_<condition>/`` (pilots: ``data/pilot/<code>/...``), see
``data_logger.session_folder``. This command moves the older files there too, so everything sits in one place:

    python -m experiment.organize_data            # only lists what it would do
    python -m experiment.organize_data --apply    # moves

It groups the files of a session by their name (``CODE_YYYYMMDD_HHMMSS_trials.csv``, ``_config.json``,
``_trace.sqlite3`` with its ``-wal``/``-shm``, ``_force.sqlite3``, ...), reads the condition and pilot flag from the
config snapshot, and moves the files unchanged. It never deletes or overwrites anything; a session whose files are
not all closed (a session still running) should not be moved, so run it with no session open.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import data_logger
from .start import condition_of_snapshot

# CODE_YYYYMMDD_HHMMSS_<kind>, where kind is trials.csv, config.json, trace.sqlite3(-wal|-shm), force.sqlite3...
SESSION_FILE = re.compile(r"(?P<session>.+?_\d{8}_\d{6})_(?P<kind>[A-Za-z]+\.[A-Za-z0-9]+(?:-wal|-shm)?)")


def plan(data_dir: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    """(moves as (from, to), notes about files left where they are). Looks only at files directly in data_dir."""
    sessions: dict[str, list[Path]] = {}
    for path in sorted(data_dir.iterdir()) if data_dir.is_dir() else []:
        match = SESSION_FILE.fullmatch(path.name) if path.is_file() else None
        if match and data_logger.SESSION_ID.fullmatch(match["session"]):
            sessions.setdefault(match["session"], []).append(path)
    moves: list[tuple[Path, Path]] = []
    notes: list[str] = []
    for session_id, files in sessions.items():
        config = data_dir / f"{session_id}_config.json"
        try:
            snapshot = json.loads(config.read_text())
        except (OSError, ValueError):
            notes.append(f"{session_id}: no readable _config.json, left in place ({len(files)} files)")
            continue
        condition = condition_of_snapshot(snapshot)
        folder = data_logger.session_folder(
            data_dir, session_id, condition, pilot=bool(snapshot.get("pilot_session", False))
        )
        for path in files:
            moves.append((path, folder / path.name))
    return moves, notes


def apply(moves: list[tuple[Path, Path]]) -> int:
    moved = 0
    for source, target in moves:
        if target.exists():
            print(f"  SKIPPED (already there): {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        moved += 1
    return moved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=data_logger.DATA_DIR)
    parser.add_argument("--apply", action="store_true", help="Move the files (without it, only list).")
    args = parser.parse_args(argv)
    moves, notes = plan(args.data_dir)
    for note in notes:
        print(f"  NOTE: {note}")
    if not moves:
        print("Nothing to move: every session is already in its folder.")
        return 0
    last_folder = None
    for source, target in moves:
        if target.parent != last_folder:
            last_folder = target.parent
            print(f"{target.parent.relative_to(args.data_dir)}/")
        print(f"    {source.name}")
    sessions = len({target.parent for _, target in moves})
    if not args.apply:
        print(f"\n{len(moves)} files of {sessions} sessions would move. Run again with --apply to move them.")
        return 0
    moved = apply(moves)
    print(f"\nMoved {moved} files of {sessions} sessions. Nothing was deleted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
