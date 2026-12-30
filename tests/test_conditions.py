"""The paper's conditions mixed in one session (Ada, 29 Dec): E, V, EV, EVC; and resuming a session that stopped."""

from __future__ import annotations

import collections
import random
import types
from dataclasses import replace

import pytest
from render_harness import polyline, run_scripted_trial

from experiment import constant_stimuli as cs
from experiment import data_logger, resume, trial_render
from experiment import main as main_module
from experiment import start
from experiment.config import write_config_snapshot
from experiment.constant_stimuli import TrialSpec, trial_condition, trial_config

from test_cue_link import CALIBRATION, FakeLink, config


def mixed():
    return start.session_config(start.SESSION_CONFIG, "P01", "mixed", "right")


def test_a_session_mixes_the_four_conditions_balanced_and_spread_out():
    cfg = mixed()
    trials = cs.build_trial_sequence(cfg, 11)
    assert len(trials) == 280 and start.main_trial_count(cfg) == (280, 0)
    cells = collections.Counter((t.condition, round(t.level_pct, 2), t.reference_side) for t in trials)
    assert set(cells.values()) == {5}  # each condition x level x side: 5 of its 10 trials
    assert len(cells) == 4 * 7 * 2
    # Blocks of 28: each holds every condition x level once, so no condition bunches up in one part of the session.
    for block in range(10):
        seen = {(t.condition, round(t.level_pct, 2)) for t in trials[28 * block : 28 * (block + 1)]}
        assert len(seen) == 28
    assert [t.condition for t in trials] != [t.condition for t in cs.build_trial_sequence(cfg, 12)]
    assert all(t.cue_shift_mm == (cfg.cue_conflict_mm if t.condition == "EVC" else None) for t in trials)


def test_practice_uses_e_v_and_ev_only():
    practice = cs.build_practice_sequence(mixed(), random.Random(3))
    counts = collections.Counter(t.condition for t in practice)
    assert set(counts) == {"E", "V", "EV"} and sum(counts.values()) == 16 and max(counts.values()) <= 6


def test_each_condition_sets_its_trials_settings():
    cfg = mixed()
    spec = TrialSpec(0.1, 110.0, 100.0, "left")
    e, v, ev, evc = (trial_config(cfg, replace(spec, condition=name)) for name in ("E", "V", "EV", "EVC"))
    assert (e.ea_enabled, e.cue_enabled) == (True, False)
    assert (v.ea_enabled, v.cue_enabled) == (False, True)
    assert (ev.ea_enabled, ev.cue_enabled, ev.cue_box_shift_mm) == (True, True, 0.0)
    evc = trial_config(cfg, replace(spec, condition="EVC", cue_shift_mm=10.0))
    assert (evc.ea_enabled, evc.cue_enabled, evc.cue_box_shift_mm) == (True, True, 10.0)
    assert trial_condition(cfg, replace(spec, condition="V")) == "V"


def test_the_csv_row_names_the_condition_and_what_was_on():
    cfg = mixed()
    spec = TrialSpec(0.1, 110.0, 100.0, "left", condition="EVC", cue_shift_mm=10.0)
    result = types.SimpleNamespace(timestamp="t", response="left", correct=False, response_time_s=1.0, passes=[])
    row = main_module._trial_row("S", cfg, spec, 3, "answered", result)
    assert (row["condition"], row["ea_on"], row["cue_on"], row["cue_shift_mm"]) == ("EVC", 1, 1, "10")
    row = main_module._trial_row("S", cfg, replace(spec, condition="V", cue_shift_mm=None), 4, "answered", result)
    assert (row["condition"], row["ea_on"], row["cue_on"], row["cue_shift_mm"]) == ("V", 0, 1, "")


# Default design in the harness: left bar (reference, 10 mm) x 67-77 mm, top at 135 mm, bottom 145 mm.
REFERENCE_LEFT = TrialSpec(level_pct=0.2, comparison_height_mm=12.0, reference_height_mm=10.0, reference_side="left")


def _run(monkeypatch, condition, path, shift=None):
    link = FakeLink()
    monkeypatch.setattr(trial_render, "CUE_LINK", link)
    cfg = config(mixed_conditions=True, cue_enabled=True)
    spec = replace(REFERENCE_LEFT, condition=condition, cue_shift_mm=shift)
    _, attempt, _, _ = run_scripted_trial(cfg, CALIBRATION, spec, dict(path=path, end="left"))
    writes = [p for _, kind, p in attempt.events if kind == "signal_write" and p["kind"] == "plan"]
    return link.sent, writes


def test_v_never_switches_the_electrovibration_on_but_plays_the_box():
    into_the_bar = polyline([(0, 72, 120), (20, 72, 140), (40, 72, 140)], 41)
    sent, writes = _run(monkeypatch=pytest.MonkeyPatch(), condition="V", path=into_the_bar)
    assert sent and set(sent) == {"ENTER_LEFT"}
    assert not any(w["on"] for w in writes)
    sent, writes = _run(monkeypatch=pytest.MonkeyPatch(), condition="EV", path=into_the_bar)
    assert sent and any(w["on"] for w in writes)
    sent, writes = _run(monkeypatch=pytest.MonkeyPatch(), condition="E", path=into_the_bar)
    assert sent == [] and any(w["on"] for w in writes)


def test_evc_moves_the_reference_box_up_away_from_where_the_ea_puts_the_top():
    # 17 mm above the top (135 mm), outside the bar: the centred 20 mm box reaches 10 mm above the top, the moved one 20.
    above_the_bar = polyline([(0, 72, 105), (20, 72, 118), (40, 72, 118)], 41)
    sent, writes = _run(pytest.MonkeyPatch(), "EVC", above_the_bar, shift=10.0)
    assert sent and set(sent) == {"ENTER_LEFT"} and not any(w["on"] for w in writes)  # vibration there, no EA
    sent, _ = _run(pytest.MonkeyPatch(), "EV", above_the_bar)
    assert sent == []


def _write_session(data_dir, session_id, cfg, seed, rows, resume_session=""):
    cfg = replace(cfg, resume_session=resume_session)
    write_config_snapshot(cfg, data_dir / f"{session_id}_config.json", extra={"resolved_rng_seed": seed})
    path = data_dir / f"{session_id}_trials.csv"
    data_logger.init_csv(path, data_logger.TRIAL_FIELDS)
    result = types.SimpleNamespace(timestamp="t", response="left", correct=True, response_time_s=1.0, elapsed_s=30.0, passes=[])
    for index, (spec, outcome) in enumerate(rows, 1):
        data_logger.append_trial(main_module._trial_row(session_id, cfg, spec, index, outcome, result), path)


def test_a_stopped_session_goes_on_with_the_trials_not_done_yet(tmp_path):
    cfg = replace(mixed(), rng_seed=None)
    schedule = cs.build_trial_sequence(cfg, 99)
    first = [(spec, "answered") for spec in schedule[:100]] + [(schedule[100], "timeout")]
    _write_session(tmp_path, "P01_20261229_100000", cfg, 99, first)
    assert resume.newest_session("P01", tmp_path) == "P01_20261229_100000"
    resumed, done, total = resume.resume_config(tmp_path, "P01_20261229_100000")
    assert (done, total) == (100, 280) and resumed.rng_seed == 99 and resumed.mixed_conditions
    pending = resume.remaining(resumed, 99, resume.done_rows(resume.chain(tmp_path, "P01_20261229_100000")))
    assert [p.spec for p in pending] == schedule[100:]  # the timed-out one was not done
    # A second stop and a second resume: both earlier parts count.
    second = [(spec, "answered") for spec in schedule[100:250]]
    _write_session(tmp_path, "P01_20261229_120000", resumed, 99, second, resume_session="P01_20261229_100000")
    again, done, total = resume.resume_config(tmp_path, "P01_20261229_120000")
    assert (done, total) == (250, 280)
    pending = resume.remaining(again, 99, resume.done_rows(resume.chain(tmp_path, "P01_20261229_120000")))
    assert [p.spec for p in pending] == schedule[250:]


def test_the_start_command_resumes_the_newest_session(tmp_path, monkeypatch, capsys):
    cfg = replace(mixed(), force_sensor=False)
    schedule = cs.build_trial_sequence(cfg, 5)
    _write_session(tmp_path, "P01_20261229_100000", cfg, 5, [(spec, "answered") for spec in schedule[:70]])
    launched = {}
    monkeypatch.setattr(start, "launch", lambda c, windowed: launched.setdefault("cfg", c) and 0)
    assert start.run(["P01", "--resume", "--yes"], data_dir=tmp_path) in (0, None) or launched
    assert launched["cfg"].resume_session == "P01_20261229_100000"
    assert "70/280 trials done, 210 to go" in capsys.readouterr().out


@pytest.mark.parametrize("condition, name", [("ea", "E"), ("v", "V"), ("cue", "EV"), ("conflict", "EVC")])
def test_one_condition_per_session_with_levels_and_sides_in_a_random_order(condition, name):
    """Ada, 30 Dec: the launcher picks one condition; inside it 7 levels x 10 trials, sides balanced, shuffled."""
    cfg = start.session_config(start.SESSION_CONFIG, "P01", condition, "right")
    trials = cs.build_trial_sequence(cfg, 4)
    assert len(trials) == 70
    assert set(collections.Counter((round(t.level_pct, 2), t.reference_side) for t in trials).values()) == {5}
    assert {trial_condition(cfg, t) for t in trials} == {name}
    assert [round(t.level_pct, 2) for t in trials] != [round(t.level_pct, 2) for t in cs.build_trial_sequence(cfg, 5)]
    practice = cs.build_practice_sequence(cfg, random.Random(0))
    # Practice: the same condition, but a conflict session practises without the shift (EV).
    assert {trial_condition(cfg, t) for t in practice} == {"EV" if name == "EVC" else name}
    assert all(trial_config(cfg, t).cue_box_shift_mm == 0.0 for t in practice)


def test_a_stopped_single_condition_session_resumes_too(tmp_path):
    cfg = replace(start.session_config(start.SESSION_CONFIG, "P01", "v", "left"), rng_seed=None)
    schedule = cs.build_trial_sequence(cfg, 8)
    _write_session(tmp_path, "P01_20261230_100000", cfg, 8, [(spec, "answered") for spec in schedule[:30]])
    resumed, done, total = resume.resume_config(tmp_path, "P01_20261230_100000")
    assert (done, total) == (30, 70) and start.condition_of(resumed) == "v"
    pending = resume.remaining(resumed, 8, resume.done_rows(resume.chain(tmp_path, "P01_20261230_100000")))
    assert [p.spec for p in pending] == schedule[30:]
