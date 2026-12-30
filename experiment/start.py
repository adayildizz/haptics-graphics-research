"""Start one real session with a single command.

    python -m experiment.start P01 ea         # one condition of the paper's table: ea (E), v (V), cue (EV), conflict
    python -m experiment.start P01 --resume   # go on with P01's newest session where it stopped
    python -m experiment.start P01 mixed      # all four mixed trial by trial (29 Dec; not in the launcher)

The design comes from one file (``configs/session.yaml`` by default). The command changes only the participant
and the condition settings in it, so the conditions cannot differ in anything else. Before the session starts it prints a summary, refuses to start if the force sensor is on and
its calibration file is missing, warns if the data folder already holds sessions of this participant, and waits
for Enter. The session itself runs through ``experiment.main``, as from the GUI.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path

import yaml

from . import constant_stimuli, data_logger
from .config import CUE_SHAPES, HAPTIC_SURFACE_HEIGHT_MM, ExperimentConfig, config_to_dict, load_experiment_config
from .force_session import cal_file_path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
SESSION_CONFIG = CONFIGS_DIR / "session.yaml"
RESOLVED_CONFIG = CONFIGS_DIR / ".start_session.yaml"  # git ignores it; rewritten at every start
# The launcher's "Gelişmiş ayarlar" window (Ada, 21 Dec): it opens on the design file, and on Apply only the
# settings changed there are kept, here, as changes on top of the design file. The launcher uses them until they
# are cleared; the design file itself is never rewritten. Git ignores it.
ADVANCED_OVERRIDES = CONFIGS_DIR / ".advanced_overrides.yaml"
# condition -> the settings it changes. "mixed" (the default, and the launcher's only choice): the paper's table, E,
# V, EV and EV conflict trials in one session in a random order (Ada, 29 Dec). The others run one condition for a
# whole session (pilots): E = ea, V = v, EV = cue, EV conflict = conflict. (hybrid is a setting only: cue_hybrid.)
_OFF = {"cue_enabled": False, "cue_hybrid": False, "ea_enabled": True, "cue_conflict": False, "mixed_conditions": False}
CONDITIONS = {
    "mixed": {**_OFF, "cue_enabled": True, "mixed_conditions": True},
    "ea": _OFF,
    "v": {**_OFF, "cue_enabled": True, "ea_enabled": False},
    "cue": {**_OFF, "cue_enabled": True},
    "conflict": {**_OFF, "cue_enabled": True, "cue_conflict": True},
}
CONDITION_NAMES = {
    "mixed": "E, V, EV and EV conflict trials mixed in a random order",
    "ea": "E: electroadhesion only",
    "v": "V: top-region vibration only, electroadhesion off",
    "cue": "EV: electroadhesion plus the congruent top-region vibration",
    "conflict": "EV conflict: the reference bar's vibration box moved up or down",
    "hybrid": "EA plus top-edge cue in a random half (cue_hybrid)",  # a setting, not a condition to start
}



# Set in the launcher's own window (participant, hand, condition, noise level), so the advanced settings leave them.
LAUNCHER_KEYS = frozenset(
    {"participant_id", "dominant_hand", "masking_noise_volume", "pilot_session", "resume_session", *_OFF}
)


def condition_of(cfg: ExperimentConfig) -> str:
    if cfg.mixed_conditions:
        return "mixed"
    if cfg.cue_hybrid:
        return "hybrid"
    if cfg.cue_conflict:
        return "conflict"
    if not cfg.ea_enabled:
        return "v"
    return "cue" if cfg.cue_enabled else "ea"
# The cue box's size for trying out (Ada, 30 Dec): every box is centred on the bar's top edge, its height being the
# total of the part above and the part below; 20 mm is the design file's. Any other than the
# design file's makes the session a pilot (data/pilot/). The chosen box is in the config snapshot.
BOX_SIZES = {
    "20": {"cue_box_mm": 20.0, "cue_box_place": "centered"},  # 10 mm above the top edge + 10 mm below (30 Dec)
    "10": {"cue_box_mm": 10.0, "cue_box_place": "centered"},  # 5 mm above the top edge + 5 mm below
    "6": {"cue_box_mm": 6.0, "cue_box_place": "centered"},  # 3 + 3
}


def box_size_name(cfg: ExperimentConfig) -> str:
    """The BOX_SIZES name of the config's cue box, or "custom"."""
    for name, values in BOX_SIZES.items():
        if all(getattr(cfg, key) == value for key, value in values.items()):
            return name
    return "custom"


# Pilot level sets (Ada, 20 Dec): --levels picks delta_max_pct; without it the design file's value is used.
# With n_levels 7 each gives three magnitudes per sign. The chosen value is saved in the config snapshot.
LEVEL_SETS = {
    "normal": 0.30,  # +-10/20/30 %, the design file's own value
    "dar": 0.15,  # +-5/10/15 %
    "cok-dar": 0.12,  # +-4/8/12 %: 4 mm, just above the rig's ~3 mm edge error
    "genis": 0.40,  # +-13.3/26.7/40 %: tallest bar 140 mm, inside the 145 mm glass
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m experiment.start",
        description="Start one session: the E, V, EV and EV conflict trials mixed (default), or one condition (pilots).",
    )
    parser.add_argument("participant", help="Participant ID, e.g. P01.")
    parser.add_argument(
        "condition",
        nargs="?",
        choices=sorted(CONDITIONS),
        help="ea (E): EA only; v (V): vibration only, EA off; cue (EV): both; conflict (EV conflict): the box moved.",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Go on with this participant's newest session where it stopped."
    )
    parser.add_argument("--config", type=Path, default=SESSION_CONFIG, help="Design file (default: %(default)s).")
    parser.add_argument(
        "--levels", choices=sorted(LEVEL_SETS), help="Pilot level set (default: the design file's levels)."
    )
    parser.add_argument("--hand", choices=("left", "right"), help="The participant's exploring hand.")
    parser.add_argument(
        "--box",
        choices=sorted(BOX_SIZES, key=float, reverse=True),
        help="Cue box height in mm (pilot): 20 = the bar's top 20 mm (design file); 10 or 6 = centred on the top edge.",
    )
    parser.add_argument("--windowed", action="store_true", help="Use a debug window instead of fullscreen.")
    parser.add_argument("--yes", action="store_true", help="Start without waiting for Enter.")
    args = parser.parse_args(argv)
    if args.condition is None and not args.resume:
        parser.error("the condition is needed (ea, v, cue or conflict), unless --resume")
    return args


def session_config(
    path: Path,
    participant: str,
    condition: str,
    hand: str | None = None,
    levels: str | None = None,
    cue_shape: str | None = None,
    noise_volume: float | None = None,
    overrides: dict | None = None,
    box: str | None = None,
) -> ExperimentConfig:
    """The design file with only the participant, the cue (and, if given, the hand, a pilot level set and the cue's
    shape, config.CUE_SHAPES, and the masking noise level) changed. ``overrides`` are the settings changed in the
    advanced window (read_overrides); they come after the level set and the cue shape, but never touch
    LAUNCHER_KEYS."""
    if not participant.strip():
        raise ValueError("the participant ID must not be empty")
    cfg = replace(
        load_experiment_config(path), participant_id=participant, **CONDITIONS[condition]
    )
    if hand is not None:
        cfg = replace(cfg, dominant_hand=hand)
    if levels is not None:
        cfg = replace(cfg, delta_max_pct=LEVEL_SETS[levels], pilot_session=True)
    if cue_shape is not None:
        cfg = replace(cfg, **CUE_SHAPES[cue_shape])
    if box is not None:
        sized = replace(cfg, **BOX_SIZES[box])
        cfg = sized if sized == cfg else replace(sized, pilot_session=True)
    if overrides:
        changed = {key: value for key, value in overrides.items() if key not in LAUNCHER_KEYS}
        if any(getattr(cfg, key) != value for key, value in changed.items()):
            # A setting changed in the advanced window is a pilot setting too: the session goes to data/pilot/.
            cfg = replace(cfg, **changed, pilot_session=True)
    if noise_volume is not None and abs(round(noise_volume, 2) - cfg.masking_noise_volume) > 1e-9:
        cfg = replace(cfg, masking_noise_volume=round(noise_volume, 2), pilot_session=True)
    tallest = cfg.base_height_mm * (1 + cfg.delta_max_pct)
    if tallest > HAPTIC_SURFACE_HEIGHT_MM:
        raise ValueError(f"the tallest bar would be {tallest:g} mm, taller than the {HAPTIC_SURFACE_HEIGHT_MM:g} mm glass")
    return cfg


def changed_settings(base: ExperimentConfig, edited: ExperimentConfig, keys=None) -> dict:
    """The settings (of ``keys``, or all) where ``edited`` differs from ``base``, with the edited values."""
    before, after = config_to_dict(base), config_to_dict(edited)
    keys = after.keys() if keys is None else keys
    return {key: after[key] for key in keys if key not in LAUNCHER_KEYS and after[key] != before[key]}


def read_overrides(path: Path = ADVANCED_OVERRIDES) -> dict:
    """The advanced window's saved changes; {} when there are none. Unknown keys are dropped."""
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    known = {f.name for f in fields(ExperimentConfig)}
    return {key: value for key, value in raw.items() if key in known and key not in LAUNCHER_KEYS}


def write_overrides(changes: dict, path: Path = ADVANCED_OVERRIDES) -> None:
    """Save the advanced window's changes; with none, remove the file so the launcher runs the design file."""
    if changes:
        path.write_text(yaml.safe_dump(dict(changes), sort_keys=False, allow_unicode=True))
    elif path.exists():
        path.unlink()


def level_set_name(cfg: ExperimentConfig) -> str:
    for name, value in LEVEL_SETS.items():
        if abs(cfg.delta_max_pct - value) < 1e-9:
            return name
    return "design file"


def cue_shape_name(cfg: ExperimentConfig) -> str:
    """Which of config.CUE_SHAPES the cue settings are, or "custom" (set by hand in the advanced settings)."""
    for name, values in CUE_SHAPES.items():
        if all(abs(getattr(cfg, key) - value) < 1e-9 for key, value in values.items()):
            return name
    return "custom"


def main_trial_count(cfg: ExperimentConfig) -> tuple[int, int]:
    """(main trials in total, of them catch trials), from the same function the session builds its block with."""
    trials = constant_stimuli.build_trial_sequence(cfg, seed=0)  # the count does not depend on the seed
    return len(trials), sum(spec.is_catch for spec in trials)


def condition_of_snapshot(snapshot: dict) -> str:
    """The condition of a session from its config snapshot (as ``condition_of``, for files on disk)."""
    if snapshot.get("mixed_conditions"):
        return "mixed"
    if snapshot.get("cue_hybrid"):
        return "hybrid"
    if snapshot.get("cue_conflict"):
        return "conflict"
    if snapshot.get("ea_enabled") is False:
        return "v"
    return "cue" if snapshot.get("cue_enabled") else "ea"


def existing_sessions(participant: str, data_dir: Path = data_logger.DATA_DIR) -> int:
    """How many sessions of this participant the data folder already holds (one config snapshot per session)."""
    if not data_dir.is_dir():
        return 0
    pattern = re.compile(rf"{re.escape(participant)}_\d{{8}}_\d{{6}}_config\.json")
    return sum(1 for path in data_logger.find_files(data_dir, f"{participant}_*_config.json") if pattern.fullmatch(path.name))


def missing_cal_file(cfg: ExperimentConfig) -> Path | None:
    """The calibration file, if the force sensor is on and that file does not exist; else None."""
    if not cfg.force_sensor:
        return None
    path = cal_file_path(cfg.force_cal_file)
    return None if path.is_file() else path


def summary(cfg: ExperimentConfig, condition: str) -> str:
    levels = ", ".join(f"{level * 100:+g}%" for level in constant_stimuli.compute_levels(cfg))
    n_main, n_catch = main_trial_count(cfg)
    if cfg.force_sensor:
        cal = cal_file_path(cfg.force_cal_file)
        force = f"on, calibration {cfg.force_cal_file} ({'found' if cal.is_file() else 'NOT FOUND'})"
    else:
        force = "off"
    where = cfg.cue_port if cfg.cue_connection == "usb" else cfg.cue_device_name
    cue = f"on, {cfg.cue_connection} ({where}), shape {cue_shape_name(cfg)}" if cfg.cue_enabled else "off"
    cue += f"; box {cfg.cue_box_mm:g} mm {cfg.cue_box_place}"
    if cfg.mixed_conditions:
        cue += f"; conditions {', '.join(cfg.conditions)}, EVC shift {cfg.cue_conflict_mm:+g} mm (temporary)"
    noise = f"{cfg.masking_noise_type}, volume {cfg.masking_noise_volume:g}" if cfg.masking_noise else "off"
    lines = [
        ("Participant", cfg.participant_id),
        ("Condition", f"{condition} ({CONDITION_NAMES[condition]})"),
        ("Exploring hand", cfg.dominant_hand or "NOT SET (use --hand left|right)"),
        ("Base height", f"{cfg.base_height_mm:g} mm"),
        ("Bar width", f"{cfg.bar_width_mm:g} mm"),
        ("Levels", f"{levels} (set: {level_set_name(cfg)})"),
        ("Practice trials", f"{cfg.n_practice_trials} per round (repeats below {cfg.practice_pass_fraction:.0%})"),
        ("Main trials", f"{n_main} ({n_main - n_catch} + {n_catch} catch)"),
        ("Response timeout", f"{cfg.response_timeout_s:g} s"),
        ("Masking noise", noise),
        ("Force sensor", force),
        ("Cue", cue),
        ("Blind test mode", "on" if cfg.blind_test_mode else "off"),
    ]
    width = max(len(name) for name, _ in lines)
    return "\n".join(f"  {name + ':':<{width + 1}} {value}" for name, value in lines)


def launch(cfg: ExperimentConfig, windowed: bool) -> int:
    """Run the session through experiment.main with the resolved config, as the GUI does."""
    from . import main as main_module

    RESOLVED_CONFIG.write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
    argv = ["experiment.main", "--config", str(RESOLVED_CONFIG), "--participant", cfg.participant_id]
    if windowed:
        argv.append("--windowed")
    sys.argv = argv
    return main_module.run()


def run(argv: list[str] | None = None, data_dir: Path = data_logger.DATA_DIR) -> int:
    args = parse_args(argv)
    try:
        cfg = session_config(
            args.config, args.participant, args.condition or "ea", args.hand, args.levels, box=args.box
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"ERROR: cannot use {args.config}: {exc}")
        return 2

    if args.resume:
        from . import resume

        earlier = resume.newest_session(cfg.participant_id, data_dir)
        if earlier is None:
            print(f"ERROR: no session of {cfg.participant_id} to go on with in {data_dir}.")
            return 2
        cfg, done, total = resume.resume_config(data_dir, earlier)
        if done >= total:
            print(f"ERROR: {earlier} is complete ({done}/{total} trials); there is nothing to go on with.")
            return 2
        print(f"Going on with {earlier}: {done}/{total} trials done, {total - done} to go, no practice.")
        args.condition = condition_of(cfg)

    print(f"Session from {args.config}:")
    print(summary(cfg, args.condition))

    cal = missing_cal_file(cfg)
    if cal is not None:
        print(f"\nERROR: the force sensor is on but its calibration file does not exist:\n  {cal}")
        print("The session does not start. Put the file there or fix force_cal_file in the design file.")
        return 2

    n_before = existing_sessions(cfg.participant_id, data_dir)
    if n_before and not cfg.resume_session:
        print(
            f"\nWARNING: {data_dir} already holds {n_before} session(s) of {cfg.participant_id}. "
            "Check that the participant ID is right."
        )

    if not args.yes:
        try:
            input("\nPress Enter to start, Ctrl+C to cancel. ")
        except (KeyboardInterrupt, EOFError):
            print("\nCancelled; nothing was started.")
            return 1

    return launch(cfg, args.windowed)


if __name__ == "__main__":
    sys.exit(run())


def code_version() -> str:
    """The code's git commit (with "+local changes" if the working tree differs), or "unknown"; never raises."""
    repo = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(
            ["git", "log", "-1", "--format=%h %cs %s"], cwd=repo, capture_output=True, text=True, timeout=5
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, capture_output=True, text=True, timeout=5
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "branch", "--show-current"], cwd=repo, capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if not commit:
        return "unknown"
    return f"{branch or 'detached'} @ {commit}" + (" (+local changes)" if dirty else "")


def session_notes(cfg: ExperimentConfig, session_id: str) -> str:
    """The text of a session folder's notes.txt: what was run, and room for the operator's own notes."""
    condition = condition_of(cfg)
    kind = "PILOT" if cfg.pilot_session or data_logger.is_pilot_code(cfg.participant_id) else "real session"
    return (
        f"Session {session_id} ({kind})\n"
        f"Code: {code_version()}\n\n"
        f"{summary(cfg, condition)}\n\n"
        "Operator notes (write here after the session: anything unusual, breaks, hardware problems):\n\n"
    )
