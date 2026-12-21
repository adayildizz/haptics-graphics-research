"""The grouped data folder: data/participants|pilot/<code>/<date>_<time>_<condition>/ (Ada, 21 Dec)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from experiment import data_logger, lab, main, organize_data, start
from experiment.replay_data import discover_trace_files
from experiment.start import SESSION_CONFIG, session_config


def test_session_folder_names_and_groups(tmp_path):
    folder = data_logger.session_folder(tmp_path, "P03_20261221_143005", "cue")
    assert folder == tmp_path / "participants" / "P03" / "2026-12-21_1430_cue"
    assert data_logger.session_folder(tmp_path, "P03_20261221_143005", "ea", pilot=True).parent.parent.name == "pilot"
    assert data_logger.session_folder(tmp_path, "pilot1_20261221_143005", "ea").parts[-3] == "pilot"
    assert data_logger.session_folder(tmp_path, "TEST_20261221_143005", "ea").parts[-3] == "pilot"
    folder.mkdir(parents=True)
    assert data_logger.session_folder(tmp_path, "P03_20261221_143059", "cue").name == "2026-12-21_1430_cue_2"
    with pytest.raises(ValueError):
        data_logger.session_folder(tmp_path, "P03", "ea")


def test_pilot_settings_mark_the_session_as_pilot():
    cfg = session_config(SESSION_CONFIG, "P03", "ea", "right")
    assert not cfg.pilot_session
    assert not session_config(SESSION_CONFIG, "P03", "ea", "right", noise_volume=cfg.masking_noise_volume).pilot_session
    assert session_config(SESSION_CONFIG, "P03", "ea", "right", noise_volume=0.6).pilot_session
    assert session_config(SESSION_CONFIG, "P03", "ea", "right", levels="dar").pilot_session


def test_session_paths_make_the_folder_with_notes(tmp_path):
    cfg = session_config(SESSION_CONFIG, "P03", "cue", "right")
    session_id, trial_path, config_path = main._session_paths(cfg, "P03", tmp_path)
    folder = trial_path.parent
    assert folder.parent == tmp_path / "participants" / "P03" and folder.name.endswith("_cue")
    assert config_path.parent == folder and config_path.name == f"{session_id}_config.json"
    notes = (folder / "notes.txt").read_text(encoding="utf-8")
    assert session_id in notes and "real session" in notes and "Operator notes" in notes and "Code:" in notes
    pilot_cfg = replace(cfg, pilot_session=True)
    _, pilot_trials, _ = main._session_paths(pilot_cfg, "P03", tmp_path)
    assert pilot_trials.parts[-4] == "pilot" and "PILOT" in (pilot_trials.parent / "notes.txt").read_text()


def _write_session(folder, sid, snapshot, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{sid}_config.json").write_text(json.dumps(snapshot))
    lines = ["session_id,is_practice,correct"] + [f"{sid},{p},{c}" for p, c in rows]
    (folder / f"{sid}_trials.csv").write_text("\n".join(lines) + "\n")


def test_launcher_finds_sessions_in_folders_and_flat(tmp_path):
    _write_session(tmp_path, "P03_20261220_100000", {"cue_enabled": False}, [(0, 1)])  # an older, flat session
    folder = tmp_path / "participants" / "P03" / "2026-12-21_0900_cue"
    _write_session(folder, "P03_20261221_090000", {"cue_enabled": True}, [(0, 1), (0, 0)])
    sessions = lab.past_sessions("P03", tmp_path)
    assert [(s.condition, s.trials) for s in sessions] == [("ea", 1), ("cue", 2)]
    assert sessions[-1].folder == folder
    assert "2 deneme, %50" in lab.session_result("P03", tmp_path)
    assert start.existing_sessions("P03", tmp_path) == 2
    (folder / "P03_20261221_090000_trace.sqlite3").write_bytes(b"")
    assert discover_trace_files(tmp_path) == [folder / "P03_20261221_090000_trace.sqlite3"]


def test_organize_moves_flat_sessions_and_deletes_nothing(tmp_path):
    sid = "P03_20261220_100000"
    (tmp_path / f"{sid}_config.json").write_text(json.dumps({"cue_enabled": True, "cue_hybrid": True}))
    for suffix in ("_trials.csv", "_trace.sqlite3", "_trace.sqlite3-wal", "_trace.sqlite3-shm", "_force.sqlite3"):
        (tmp_path / f"{sid}{suffix}").write_text(suffix)
    pilot = "PILOT1_20261220_110000"
    (tmp_path / f"{pilot}_config.json").write_text("{}")
    (tmp_path / "P04_20261220_120000_trials.csv").write_text("x")  # no config: left alone
    (tmp_path / "dry_run_x.png").write_text("png")  # not a session file
    assert organize_data.main(["--data-dir", str(tmp_path)]) == 0
    assert (tmp_path / f"{sid}_trials.csv").exists()  # listing alone moves nothing
    assert organize_data.main(["--data-dir", str(tmp_path), "--apply"]) == 0
    folder = tmp_path / "participants" / "P03" / "2026-12-20_1000_hybrid"
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        f"{sid}{s}" for s in ("_config.json", "_trials.csv", "_trace.sqlite3", "_trace.sqlite3-wal",
                              "_trace.sqlite3-shm", "_force.sqlite3")
    )
    assert (folder / f"{sid}_trace.sqlite3-wal").read_text() == "_trace.sqlite3-wal"
    assert (tmp_path / "pilot" / "PILOT1" / "2026-12-20_1100_ea" / f"{pilot}_config.json").exists()
    assert (tmp_path / "P04_20261220_120000_trials.csv").exists() and (tmp_path / "dry_run_x.png").exists()
    moves, _ = organize_data.plan(tmp_path)
    assert moves == []  # a second run has nothing to do
