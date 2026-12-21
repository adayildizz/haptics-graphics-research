"""Guidance back to the bars (hybrid-guidance): when a pull fires, which way, and how it is logged."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from experiment import render_logic as rl
from experiment.cue_link import guide_message

# Default geometry: 20 mm bars, 40 mm gap, centred on the 194 mm glass.
BARS = rl.nominal_bars(194.0, 145.0, 40.0, 20.0, 100.0, 110.0)
LEFT, RIGHT = BARS  # left x 57..77, right x 117..137; gap middle 97


def guide(**kw) -> rl.Guidance:
    return rl.Guidance(BARS, **kw)


def test_no_pull_on_above_or_near_the_bars():
    g = guide()
    for i, x in enumerate((60.0, 77.0, 80.0, 87.0, 117.0, 130.0, 147.0, 50.0, 47.0)):
        assert g.step(rl.Sample(i * 2.0, x, 5.0)) is None, x  # y 5: far above the bars, still in their columns


def test_beyond_the_threshold_it_pulls_towards_the_nearest_bar():
    pull = guide().step(rl.Sample(0.0, 40.0, 100.0))  # 17 mm left of the left bar
    assert (pull.toward, pull.direction, round(pull.distance_mm, 3)) == ("left", "right", 17.0)
    pull = guide().step(rl.Sample(0.0, 160.0, 100.0))  # 23 mm right of the right bar
    assert (pull.toward, pull.direction) == ("right", "left")
    pull = guide().step(rl.Sample(0.0, 89.0, 100.0))  # in the gap, 12 mm from the left bar
    assert (pull.toward, pull.direction) == ("left", "left")
    pull = guide().step(rl.Sample(0.0, 105.0, 100.0))  # in the gap, 12 mm from the right bar
    assert (pull.toward, pull.direction) == ("right", "right")


def test_no_pull_in_the_dead_zone_in_the_middle_of_the_gap():
    for x in (92.0, 95.0, 97.0, 99.0, 102.0):
        assert guide().step(rl.Sample(0.0, x, 100.0)) is None, x
    assert guide(dead_zone_mm=0.0).step(rl.Sample(0.0, 95.0, 100.0)) is not None


def test_pulls_are_spaced_and_only_while_the_finger_is_down():
    g = guide(min_interval_s=1.2)
    assert g.step(rl.Sample(0.0, 30.0, 50.0), down=False) is None
    assert g.step(rl.Sample(0.1, 30.0, 50.0)) is not None
    assert g.step(rl.Sample(1.0, 30.0, 50.0)) is None
    assert g.step(rl.Sample(1.31, 30.0, 50.0)) is not None


def test_the_direction_does_not_depend_on_the_heights():
    tall_left = rl.nominal_bars(194.0, 145.0, 40.0, 20.0, 130.0, 70.0)
    tall_right = rl.nominal_bars(194.0, 145.0, 40.0, 20.0, 70.0, 130.0)
    for x in (20.0, 45.0, 88.0, 106.0, 150.0, 180.0):
        a = rl.Guidance(tall_left).step(rl.Sample(0.0, x, 120.0))
        b = rl.Guidance(tall_right).step(rl.Sample(0.0, x, 120.0))
        assert (a.toward, a.direction) == (b.toward, b.direction)


def test_guide_messages_and_flip():
    assert guide_message("left") == "GUIDE_LEFT" and guide_message("right") == "GUIDE_RIGHT"
    assert guide_message("left", flip=True) == "GUIDE_RIGHT"
    with pytest.raises(ValueError):
        guide_message("up")


def test_the_firmware_knows_the_guide_messages():
    sketch = Path("firmware/esp32_cue/esp32_cue.ino").read_text()
    messages = re.search(r"MESSAGES\[\] = \{([^}]*)\}", sketch).group(1)
    names = [m.strip().strip('"') for m in messages.split(",")]
    assert names[4:] == ["GUIDE_LEFT", "GUIDE_RIGHT", "GUIDE_STOP"]
    assert "GUIDE_LEFT_INDEX = 4" in sketch and "GUIDE_RIGHT_INDEX = 5" in sketch


def test_guidance_settings_are_checked():
    from experiment.start import SESSION_CONFIG, session_config

    hybrid = session_config(SESSION_CONFIG, "P01", "hybrid", "right")
    assert (hybrid.cue_enabled, hybrid.cue_hybrid, hybrid.guidance_enabled, hybrid.guidance_hybrid) == (
        True,
        False,
        True,
        True,
    )
    assert hybrid.guidance_threshold_mm == 10.0 and hybrid.guidance_dead_zone_mm == 5.0
    guide = session_config(SESSION_CONFIG, "P01", "guide", "right")
    assert (guide.cue_enabled, guide.guidance_enabled, guide.guidance_hybrid, guide.uses_esp32) == (
        False,
        True,
        False,
        True,
    )
    for condition in ("ea", "cue"):
        cfg = session_config(SESSION_CONFIG, "P01", condition, "right")
        assert not cfg.guidance_enabled and not cfg.guidance_hybrid
    with pytest.raises(ValueError, match="cannot both be on"):
        replace(hybrid, cue_hybrid=True)
    with pytest.raises(ValueError, match="guidance_hybrid needs"):
        replace(hybrid, guidance_enabled=False)


def test_the_csv_row_says_whether_guidance_was_on():
    from experiment import main as main_module
    from experiment import trial as trial_module
    from experiment.constant_stimuli import TrialSpec
    from experiment.data_logger import TRIAL_FIELDS
    from experiment.start import SESSION_CONFIG, session_config

    assert "guidance_on" in TRIAL_FIELDS
    cfg = session_config(SESSION_CONFIG, "P01", "hybrid", "right")
    result = trial_module.TrialTimeout(elapsed_s=1.0)
    for on, expected in ((True, 1), (False, 0)):
        row = main_module._trial_row("S", cfg, TrialSpec(0.1, 110.0, 100.0, "left", guidance_on=on), 1, "timeout", result)
        assert (row["guidance_on"], row["cue_on"]) == (expected, 1)
    plain = session_config(SESSION_CONFIG, "P01", "cue", "right")
    assert main_module._trial_row("S", plain, TrialSpec(0.1, 110.0, 100.0, "left"), 1, "timeout", result)["guidance_on"] == 0


def test_a_pull_is_cut_short_when_the_finger_is_back_near_a_bar():
    g = guide()
    assert g.step(rl.Sample(0.0, 30.0, 50.0)) is not None  # pull starts 27 mm out
    assert not g.should_stop(rl.Sample(0.05, 40.0, 50.0))  # still 17 mm out
    assert g.should_stop(rl.Sample(0.10, 50.0, 50.0))  # 7 mm: within the threshold, mid-pull
    assert not g.should_stop(rl.Sample(0.12, 60.0, 50.0))  # once per pull
    g = guide()
    g.step(rl.Sample(0.0, 30.0, 50.0))
    assert not g.should_stop(rl.Sample(0.30, 60.0, 50.0))  # the 240 ms pull is already over
    g = guide()
    g.step(rl.Sample(0.0, 30.0, 50.0))
    assert g.should_stop(rl.Sample(0.05, 30.0, 50.0), down=False)  # lifted: it cannot be felt anyway
    assert not guide().should_stop(rl.Sample(0.0, 60.0, 50.0))  # no pull playing


def test_the_firmware_knows_guide_stop():
    sketch = Path("firmware/esp32_cue/esp32_cue.ino").read_text()
    assert '"GUIDE_STOP"' in sketch and "GUIDE_STOP_INDEX = 6" in sketch


def test_the_guide_condition_is_told_apart_everywhere(tmp_path):
    import json

    from experiment import lab
    from experiment.config import config_to_dict
    from experiment.constant_stimuli import build_trial_sequence
    from experiment.start import CONDITIONS, SESSION_CONFIG, condition_of, session_config

    assert list(CONDITIONS) == ["ea", "cue", "guide", "hybrid"]
    assert list(lab.CONDITION_LABELS) == ["ea", "cue", "guide", "hybrid"]
    for condition in CONDITIONS:
        cfg = session_config(SESSION_CONFIG, "P01", condition, "right")
        assert condition_of(cfg) == condition
    guide = session_config(SESSION_CONFIG, "P01", "guide", "right")
    assert all(t.guidance_on is None and t.cue_on is None for t in build_trial_sequence(guide, 3))  # every trial
    assert "Yönlendirme her denemede" in lab.design_summary(guide) and "Titreşim:" not in lab.design_summary(guide)
    assert lab.check_cue(guide, ports=[]).state == lab.FAIL  # the guidance needs the ESP32 too
    sid = "P01_20261221_100000"
    (tmp_path / f"{sid}_config.json").write_text(json.dumps(config_to_dict(guide)))
    (tmp_path / f"{sid}_trials.csv").write_text(f"session_id,is_practice,correct\n{sid},0,1\n")
    (past,) = lab.past_sessions("P01", tmp_path)
    assert (past.condition, past.cue_shape) == ("guide", "")
    assert lab.check_history("P01", "guide", []).name == "Koşul sırası"  # EA first, as for the cue


def test_without_the_cue_the_renderer_still_guides():
    from types import SimpleNamespace as NS

    from experiment import trial_render as tr
    from experiment.start import SESSION_CONFIG, session_config

    class Signal:
        error, spin_s = None, 0.001

        def submit(self, plan):
            pass

        def drain(self):
            return []

        def stop_trial(self, reason):
            return []

    class Link:
        def __init__(self):
            self.sent = []

        def send(self, message, now_s):
            self.sent.append(message)

        def drain(self):
            return []

        def flush(self, timeout_s):
            return True

    link = Link()
    tr.use_cue_link(link)
    try:
        cfg = session_config(SESSION_CONFIG, "P01", "guide", "right")
        layout = NS(left_is_comparison=True, comparison_height_mm=110.0, reference_height_mm=100.0)
        renderer = tr.TrialRenderer(cfg, NS(active_width_mm=194.0, active_height_mm=145.0), layout, Signal(), 0.0, None)
        for i in range(40):  # from far left, across the left bar's top edge and back down: no top-edge pulse
            x = 30.0 + i
            renderer.frame(i * 0.0125, (int(x), 20), x, 20.0 + i, True)
        renderer.finish("test", 0.5)
    finally:
        tr.use_cue_link(None)
    assert link.sent and all(m.startswith("GUIDE_") for m in link.sent)
