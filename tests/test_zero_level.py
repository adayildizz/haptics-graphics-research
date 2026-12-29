"""The 0% level (Ada, 29 Dec): both bars 100 mm, a 7th level with no right answer."""

from __future__ import annotations

import random

from analysis.fit_psychometric import aggregate_by_level
from experiment import constant_stimuli, lab
from experiment.start import SESSION_CONFIG, session_config
from experiment.trial import _taller_side


def test_the_design_file_has_seven_levels_with_zero_and_seventy_trials():
    cfg = session_config(SESSION_CONFIG, "P01", "ea")
    levels = constant_stimuli.compute_levels(cfg)
    assert [round(level * 100) for level in levels] == [-30, -20, -10, 0, 10, 20, 30]
    trials = constant_stimuli.build_schedule(cfg, 1)
    zero = [t for t in trials if abs(t.spec.level_pct) < 1e-12]
    assert len(trials) == 70 and len(zero) == 10
    assert all(t.spec.comparison_height_mm == t.spec.reference_height_mm == 100.0 for t in zero)
    assert sorted(t.spec.reference_side for t in zero) == ["left"] * 5 + ["right"] * 5


def test_practice_never_shows_equal_bars():
    cfg = session_config(SESSION_CONFIG, "P01", "ea")
    practice = constant_stimuli.build_practice_sequence(cfg, random.Random(0))
    assert len(practice) == 16 and all(abs(t.level_pct) > 1e-12 for t in practice)


def test_equal_bars_have_no_taller_side_so_no_answer_is_scored():
    cfg = session_config(SESSION_CONFIG, "P01", "ea")
    zero = next(t.spec for t in constant_stimuli.build_schedule(cfg, 1) if abs(t.spec.level_pct) < 1e-12)
    assert _taller_side(zero) is None


def test_the_psychometric_counts_keep_the_zero_level():
    levels, n, taller = aggregate_by_level([0.0, 0.0, 0.0, 0.1], ["left", "right", "left", "left"],
                                           ["right", "right", "left", "right"])
    assert levels == [0.0, 0.1] and n == [3, 1] and taller == [1, 1]  # comparison chosen once of three at 0%


def test_the_end_of_session_accuracy_leaves_out_equal_bars(tmp_path, monkeypatch):
    rows = [{"is_practice": "0", "correct": "1"}, {"is_practice": "0", "correct": "0"},
            {"is_practice": "0", "correct": ""}, {"is_practice": "0", "correct": "1"}]

    class Session:
        session_id, condition, cue_shape_suffix, folder, trials = "S1", "ea", "", tmp_path, True

    monkeypatch.setattr(lab, "past_sessions", lambda participant, data_dir: [Session()])
    monkeypatch.setattr(lab, "_read_rows", lambda path: rows)
    assert lab.session_result("P01", tmp_path) == "S1 (" + lab.CONDITION_LABELS["ea"] + "): 4 deneme, %67 doğru (1 eşit bar denemesi hariç)."
