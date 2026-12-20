"""experiment.lab: the launcher's checks and session list, without a window or hardware."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

from experiment import lab
from experiment.start import SESSION_CONFIG, session_config


def _cfg(condition="ea", **changes):
    return replace(session_config(SESSION_CONFIG, "P03", condition, "right"), **changes)


def _session(data_dir, stamp, cue, rows):
    sid = f"P03_{stamp}"
    (data_dir / f"{sid}_config.json").write_text(json.dumps({"cue_enabled": cue}))
    lines = ["session_id,is_practice,correct"] + [f"{sid},{p},{c}" for p, c in rows]
    (data_dir / f"{sid}_trials.csv").write_text("\n".join(lines) + "\n")


def test_participant_codes():
    assert lab.participant_problem("") is not None
    assert lab.participant_problem("P 03") is not None
    assert lab.participant_problem("../P03") is not None
    assert lab.participant_problem(" P03 ") is None


def test_hand_and_condition_come_from_the_launcher():
    cfg = _cfg("cue")
    assert cfg.dominant_hand == "right" and cfg.cue_enabled and cfg.participant_id == "P03"


def test_past_sessions_reads_condition_and_counts_main_trials_only(tmp_path):
    _session(tmp_path, "20261221_100000", False, [(1, 1), (0, 1), (0, 0)])
    _session(tmp_path, "20261221_110000", True, [(0, 1)])
    (tmp_path / "P031_20261221_120000_config.json").write_text("{}")  # another participant
    sessions = lab.past_sessions("P03", tmp_path)
    assert [(s.condition, s.trials) for s in sessions] == [("ea", 2), ("cue", 1)]


def test_history_warns_when_the_condition_was_already_run(tmp_path):
    _session(tmp_path, "20261221_100000", False, [(0, 1)])
    sessions = lab.past_sessions("P03", tmp_path)
    assert lab.check_history("P03", "ea", sessions).state == lab.WARN
    assert lab.check_history("P03", "cue", sessions).state == lab.OK
    assert lab.check_history("P03", "ea", []).state == lab.OK


def test_cue_before_ea_warns_about_the_order():
    assert lab.check_history("P03", "cue", []).state == lab.WARN


def test_missing_calibration_blocks(tmp_path):
    assert lab.check_calibration(_cfg(force_cal_file=str(tmp_path / "none.cal"))).state == lab.FAIL
    assert lab.check_calibration(_cfg()).state == lab.OK  # the design file's .cal is in the repository


def test_cue_check_only_matters_in_the_cue_condition():
    assert lab.check_cue(_cfg("ea"), ports=[]).state == lab.OK
    assert lab.check_cue(_cfg("cue"), ports=[]).state == lab.FAIL
    esp32 = SimpleNamespace(device="COM7", vid=lab_vid())
    check = lab.check_cue(_cfg("cue"), ports=[esp32])
    assert check.state == lab.OK and "COM7" in check.detail


def lab_vid():
    from experiment.cue_link import ESPRESSIF_USB_VID

    return ESPRESSIF_USB_VID


def test_force_card_check_never_raises():
    assert lab.check_force_card(_cfg()).state in (lab.OK, lab.WARN, lab.FAIL)
    assert lab.check_force_card(_cfg(force_sensor=False)).state == lab.OK


def test_session_result_reports_accuracy(tmp_path):
    _session(tmp_path, "20261221_100000", True, [(1, 0), (0, 1), (0, 1), (0, 0), (0, 1)])
    line = lab.session_result("P03", tmp_path)
    assert "4 deneme" in line and "%75" in line
    assert "bulunamadı" in lab.session_result("P09", tmp_path)


def test_summary_and_command():
    cfg = _cfg()
    assert "100 mm" in lab.design_summary(cfg)
    cmd = lab.session_command(cfg, SESSION_CONFIG, windowed=True)
    assert cmd[1:3] == ["-m", "experiment.main"] and cmd[-1] == "--windowed" and "P03" in cmd
