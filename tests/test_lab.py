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


def test_missing_calibration_blocks(tmp_path):
    assert lab.check_calibration(_cfg(force_cal_file=str(tmp_path / "none.cal"))).state == lab.FAIL
    assert lab.check_calibration(_cfg()).state == lab.OK  # the design file's .cal is in the repository


def test_cue_check_only_matters_in_the_cue_condition():
    assert lab.check_cue(_cfg("ea"), ports=[]).state == lab.OK
    assert lab.check_cue(_cfg("cue"), ports=[]).state == lab.FAIL
    esp32 = SimpleNamespace(device="COM7", vid=lab_vid())
    check = lab.check_cue(_cfg("cue"), ports=[esp32])
    assert check.state == lab.OK and "COM7" in check.detail
    ch340 = SimpleNamespace(device="COM5", vid=0x1A86)
    check = lab.check_cue(_cfg("cue"), ports=[SimpleNamespace(device="COM1", vid=None), ch340])
    assert check.state == lab.OK and "COM5" in check.detail and "CH340" in check.detail
    check = lab.check_cue(_cfg("cue"), ports=[SimpleNamespace(device="COM4", vid=0x2341)])
    assert check.state == lab.WARN and "COM4" in check.detail
    assert "veri kablosu" in lab.check_cue(_cfg("cue"), ports=[SimpleNamespace(device="COM1", vid=None)]).detail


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


def test_the_cue_shape_is_the_design_files_unless_the_click_is_picked():
    from experiment.config import CUE_SHAPES
    from experiment.start import cue_shape_name

    assert cue_shape_name(_cfg("cue")) == "P4"  # BarTopCues' cue 4 in the design file (30 Dec)
    click = session_config(SESSION_CONFIG, "P03", "cue", "right", None, "click")
    assert {key: getattr(click, key) for key in CUE_SHAPES["click"]} == CUE_SHAPES["click"]
    assert cue_shape_name(click) == "click"
    assert cue_shape_name(_cfg("cue", cue_preset=0, cue_amplitude=0.1)) == "custom"
    assert "Titreşim: sönümlü tık, PATTERN 150 1 40 0 0.15 13" in lab.design_summary(click)
    assert "Titreşim: çift darbe, PATTERN 200 2 25 30 0.295" in lab.design_summary(
        session_config(SESSION_CONFIG, "P03", "cue", "right", None, "pulses")
    )
    assert "Titreşim: P4 Sharp click, P 4 / V 0.2" in lab.design_summary(_cfg("cue"))
    assert "Titreşim" not in lab.design_summary(_cfg("ea"))


def test_past_sessions_show_which_cue_shape_was_used(tmp_path):
    from experiment.config import CUE_SHAPES, config_to_dict

    for stamp, condition, shape in (("20261221_100000", "ea", None), ("20261221_110000", "cue", "click")):
        cfg = session_config(SESSION_CONFIG, "P03", condition, "right", None, shape)
        sid = f"P03_{stamp}"
        (tmp_path / f"{sid}_config.json").write_text(json.dumps(config_to_dict(cfg)))
        (tmp_path / f"{sid}_trials.csv").write_text(f"session_id,is_practice,correct\n{sid},0,1\n")
    old = config_to_dict(_cfg("cue"))
    del old["cue_decay_ms"]  # a snapshot from before the click
    (tmp_path / "P03_20261221_120000_config.json").write_text(json.dumps(old))
    sessions = lab.past_sessions("P03", tmp_path)
    assert [s.cue_shape for s in sessions] == ["", "click", "P4"]
    del old["cue_preset"]  # a snapshot from before BarTopCues: the PATTERN line
    (tmp_path / "P03_20261221_130000_config.json").write_text(json.dumps(old))
    assert lab.past_sessions("P03", tmp_path)[-1].cue_shape == "pulses"
    assert CUE_SHAPES  # both shapes known
    assert "sönümlü tık" in lab.check_history("P03", "cue", sessions[:2]).detail


def test_the_noise_bar_changes_only_the_level_and_warns_as_a_pilot():
    design = lab.design_noise_volume()
    assert design == 0.30  # the bar starts here
    same = session_config(SESSION_CONFIG, "P03", "ea", "right", None, None, 0.30000000000000004)  # a Tk float
    assert same.masking_noise_volume == 0.30 and lab.check_noise(same, design).state == lab.OK
    louder = session_config(SESSION_CONFIG, "P03", "ea", "right", None, None, 0.45)
    check = lab.check_noise(louder, design)
    assert check.state == lab.WARN and "PİLOT" in check.detail and "0.45" in check.detail
    assert "beyaz 0.45" in lab.design_summary(louder)
    assert louder.pilot_session  # its files go to data/pilot/
    assert replace(louder, masking_noise_volume=0.30, pilot_session=False) == same  # nothing else moved
    assert lab.check_noise(replace(louder, masking_noise=False), design).state == lab.OK


def test_the_noise_level_used_is_saved_with_the_session(tmp_path):
    cfg = session_config(SESSION_CONFIG, "P03", "ea", "right", None, None, 0.5)
    path = lab.write_resolved(cfg, tmp_path / "resolved.yaml")
    from experiment.config import load_experiment_config

    assert load_experiment_config(path).masking_noise_volume == 0.5


def test_advanced_changes_come_on_top_of_the_design_file_and_warn(tmp_path):
    from experiment.config import load_experiment_config
    from experiment.start import changed_settings, read_overrides, write_overrides

    design = load_experiment_config(SESSION_CONFIG)
    assert design.base_height_mm == 100.0 and design.blind_test_mode  # what the form must open with
    edited = replace(design, base_height_mm=90.0, participant_id="P09", masking_noise_volume=0.5)
    changes = changed_settings(design, edited)
    assert changes == {"base_height_mm": 90.0}  # only what changed, never what the launcher sets itself

    path = tmp_path / "overrides.yaml"
    write_overrides(changes, path)
    overrides = read_overrides(path)
    cfg = session_config(SESSION_CONFIG, "P03", "ea", "right", None, None, 0.30, overrides)
    assert cfg.base_height_mm == 90.0 and cfg.blind_test_mode and cfg.bar_width_mm == design.bar_width_mm
    check = lab.check_advanced(overrides)
    assert check.state == lab.WARN and "base_height_mm 100.0 → 90.0" in check.detail
    assert lab.check_advanced({}).state == lab.OK

    write_overrides({}, path)  # "Gelişmiş değişiklikleri sil", or Apply with nothing changed
    assert not path.exists() and read_overrides(path) == {}


def test_advanced_changes_never_override_the_launchers_own_choices(tmp_path):
    from experiment.start import read_overrides

    path = tmp_path / "overrides.yaml"
    path.write_text("participant_id: X\ncue_enabled: true\nmasking_noise_volume: 0.9\nno_such_key: 1\nbar_width_mm: 15\n")
    overrides = read_overrides(path)
    assert overrides == {"bar_width_mm": 15}
    cfg = session_config(SESSION_CONFIG, "P03", "ea", "right", None, None, 0.30, {**overrides, "cue_enabled": True})
    assert cfg.participant_id == "P03" and not cfg.cue_enabled and cfg.masking_noise_volume == 0.30
    assert cfg.bar_width_mm == 15


def test_an_advanced_cue_pattern_shows_as_custom():
    overrides = {"cue_frequency_hz": 250.0}
    cfg = session_config(SESSION_CONFIG, "P03", "cue", "right", None, "pulses", 0.30, overrides)
    assert cfg.cue_frequency_hz == 250.0 and "özel" in lab.design_summary(cfg)
