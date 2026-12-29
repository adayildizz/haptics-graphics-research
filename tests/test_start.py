"""experiment.start: one command per session, the two conditions differing only in the cue."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from experiment import constant_stimuli, start
from experiment.config import config_to_dict


def _run(argv, tmp_path, monkeypatch):
    """start.run without the session itself: returns (exit code, the config it would launch, or None)."""
    launched = {}

    def fake_launch(cfg, windowed):
        launched["cfg"] = cfg
        return 0

    monkeypatch.setattr(start, "launch", fake_launch)
    code = start.run(argv + ["--yes"], data_dir=tmp_path)
    return code, launched.get("cfg")


@pytest.mark.parametrize("condition, cue", [("ea", False), ("cue", True)])
def test_condition_sets_cue_enabled(condition, cue):
    cfg = start.session_config(start.SESSION_CONFIG, "P01", condition)
    assert cfg.cue_enabled is cue
    assert cfg.participant_id == "P01"


def test_conditions_differ_only_in_the_cue():
    ea = config_to_dict(start.session_config(start.SESSION_CONFIG, "P01", "ea"))
    cue = config_to_dict(start.session_config(start.SESSION_CONFIG, "P01", "cue"))
    assert {key for key in ea if ea[key] != cue[key]} == {"cue_enabled"}


def test_session_file_holds_the_recorded_decisions():
    cfg = start.session_config(start.SESSION_CONFIG, "P01", "ea")
    assert (cfg.base_height_mm, cfg.bar_width_mm, cfg.force_sensor) == (100.0, 20.0, True)


def test_summary_trial_counts_match_the_session():
    cfg = start.session_config(start.SESSION_CONFIG, "P01", "ea")
    for seed in (1, 2, 12345):
        trials = constant_stimuli.build_schedule(cfg, seed)
        assert start.main_trial_count(cfg) == (len(trials), sum(t.spec.is_catch for t in trials))
    n_main, n_catch = start.main_trial_count(cfg)
    assert (n_main, n_catch) == (70, 0)  # 7 levels (0% too, 29 Dec) x 10, no catch trials (20 Dec)
    text = start.summary(cfg, "ea")
    assert "70 (70 + 0 catch)" in text
    assert f"{len(constant_stimuli.build_practice_sequence(cfg, random.Random(0)))} per round" in text


def test_missing_calibration_file_refuses(tmp_path, monkeypatch, capsys):
    design = tmp_path / "design.yaml"
    raw = yaml.safe_load(start.SESSION_CONFIG.read_text())
    raw["force_cal_file"] = str(tmp_path / "missing.cal")
    design.write_text(yaml.safe_dump(raw))
    code, launched = _run(["P01", "ea", "--config", str(design)], tmp_path, monkeypatch)
    assert code == 2 and launched is None
    assert "calibration file does not exist" in capsys.readouterr().out


def test_existing_calibration_file_starts(tmp_path, monkeypatch, capsys):
    code, launched = _run(["P01", "cue"], tmp_path, monkeypatch)
    assert code == 0
    assert launched.cue_enabled is True and launched.participant_id == "P01"
    assert "WARNING" not in capsys.readouterr().out


def test_existing_participant_warns_but_starts(tmp_path, monkeypatch, capsys):
    for stamp in ("20261201_101010", "20261202_111111"):
        (tmp_path / f"P01_{stamp}_config.json").write_text("{}")
        (tmp_path / f"P01_{stamp}_trials.csv").write_text("")
    (tmp_path / "P010_20261201_101010_config.json").write_text("{}")  # another participant
    assert start.existing_sessions("P01", tmp_path) == 2
    assert start.existing_sessions("P02", tmp_path) == 0
    code, launched = _run(["P01", "ea"], tmp_path, monkeypatch)
    assert code == 0 and launched is not None
    assert "already holds 2 session(s) of P01" in capsys.readouterr().out


def test_missing_data_dir_has_no_sessions(tmp_path):
    assert start.existing_sessions("P01", tmp_path / "nope") == 0


def test_force_off_needs_no_calibration_file():
    cfg = replace(start.session_config(start.SESSION_CONFIG, "P01", "ea"), force_sensor=False, force_cal_file="x.cal")
    assert start.missing_cal_file(cfg) is None


def test_enter_is_awaited_and_ctrl_c_cancels(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(start, "launch", lambda cfg, windowed: pytest.fail("must not launch"))

    def interrupted(prompt=""):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupted)
    assert start.run(["P01", "ea"], data_dir=tmp_path) == 1
    assert "Cancelled" in capsys.readouterr().out


def test_launch_passes_the_resolved_config_to_main(tmp_path, monkeypatch):
    from experiment import main as main_module
    from experiment.config import load_experiment_config

    seen = {}
    monkeypatch.setattr(start, "RESOLVED_CONFIG", tmp_path / "resolved.yaml")

    def fake_run():
        args = main_module.parse_args()
        seen["args"] = args
        seen["cfg"] = load_experiment_config(args.config)
        return 0

    monkeypatch.setattr(main_module, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["x"])
    cfg = start.session_config(start.SESSION_CONFIG, "P07", "cue")
    assert start.launch(cfg, windowed=True) == 0
    assert seen["args"].participant == "P07" and seen["args"].windowed
    assert seen["cfg"] == cfg
    assert Path(seen["args"].config) == tmp_path / "resolved.yaml"


@pytest.mark.parametrize(
    "name, magnitudes",
    [("normal", [0, 10, 20, 30]), ("dar", [0, 5, 10, 15]), ("cok-dar", [0, 4, 8, 12]), ("genis", [0, 13.3, 26.7, 40])],
)
def test_level_sets(name, magnitudes):
    cfg = start.session_config(start.SESSION_CONFIG, "P01", "ea", levels=name)
    got = sorted({round(abs(level) * 100, 1) for level in constant_stimuli.compute_levels(cfg)})
    assert got == magnitudes
    assert start.level_set_name(cfg) == name
    assert start.main_trial_count(cfg) == (70, 0)


def test_without_levels_flag_the_design_file_is_used():
    cfg = start.session_config(start.SESSION_CONFIG, "P01", "ea")
    assert start.level_set_name(cfg) == "normal"


def test_a_set_taller_than_the_glass_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(start.LEVEL_SETS, "huge", 0.50)
    with pytest.raises(ValueError, match="glass"):
        start.session_config(start.SESSION_CONFIG, "P01", "ea", levels="huge")


@pytest.mark.parametrize(
    "name, practice",
    [("normal", [20, 30]), ("dar", [10, 15]), ("cok-dar", [8, 12]), ("genis", [26.7, 40])],
)
def test_practice_follows_the_level_set(name, practice):
    """Practice uses the set's two easiest magnitudes, both signs, 4 trials each."""
    cfg = start.session_config(start.SESSION_CONFIG, "P01", "ea", levels=name)
    trials = constant_stimuli.build_practice_sequence(cfg, random.Random(1))
    counts = {}
    for spec in trials:
        key = round(spec.level_pct * 100, 1)
        counts[key] = counts.get(key, 0) + 1
    assert sorted(counts) == sorted([-m for m in practice] + practice)
    assert set(counts.values()) == {4}
