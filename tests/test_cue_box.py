"""The top-edge cue as a box at the bar's top (the professor, 29 Dec) and its lockout for fast in and out (Ada)."""

from __future__ import annotations

import pytest

from experiment import render_logic as rl
from experiment.config import CUE_SHAPES, ExperimentConfig
from experiment.cue_link import message_for
from experiment.render_logic import Sample
from experiment.trial_render import cue_for, cue_lockout_ms

# Bars 20 mm wide, 100 and 110 mm tall on the 194 x 145 mm surface: left 57-77 mm (top 45), right 117-137 (top 35).
LEFT, RIGHT = BARS = rl.nominal_bars(194.0, 145.0, 40.0, 20.0, 100.0, 110.0)
X_LEFT, X_RIGHT = 67.0, 127.0
IN_LEFT, OUT_ABOVE_LEFT, DEEP_LEFT = 50.0, 40.0, 80.0  # 5 mm into the box, 5 mm above the bar, below the box


def cfg_with(**changes) -> ExperimentConfig:
    return ExperimentConfig(base_height_mm=100.0, bar_width_mm=20.0, **changes)


def run(cue, points, hz=120.0, down=None):
    """{frame: TopCrossing} for every pattern started, and {frame: outcomes} for every crossing."""
    pulses, seen = {}, {}
    for frame, (x, y) in enumerate(points):
        pulse = cue.step(Sample(frame / hz, x, y), True if down is None else down[frame])
        if pulse is not None:
            pulses[frame] = pulse
        if cue.crossings:
            seen[frame] = [c.outcome for c in cue.crossings]
    return pulses, seen


def test_the_box_is_the_bars_top_20_mm_and_as_wide_as_the_bar():
    box = rl.cue_box(LEFT, 20.0, "inside")
    assert (box.x0, box.x1, box.y_top, box.y_bottom) == (LEFT.x0, LEFT.x1, LEFT.y_top, LEFT.y_top + 20.0)
    assert rl.cue_box(LEFT, 20.0, "above").y_bottom == LEFT.y_top
    assert rl.cue_box(LEFT, 20.0, "centered").y_top == LEFT.y_top - 10.0
    short = rl.Rect("left", 0.0, 20.0, 130.0, 145.0)
    assert rl.cue_box(short, 20.0, "inside").y_bottom == 145.0  # never taller than the bar


def test_the_pattern_repeats_while_the_finger_stays_in_the_box():
    cue = rl.TopBoxCue(BARS, lockout_s=0.13)
    points = [(X_LEFT, OUT_ABOVE_LEFT)] * 3 + [(X_LEFT, IN_LEFT)] * 120  # 1 s inside at 120 Hz
    pulses, _ = run(cue, points)
    frames = sorted(pulses)
    assert frames[0] == 3 and pulses[3].direction == "entering"
    assert all(pulses[f].direction == "inside" for f in frames[1:])
    gaps = [(b - a) / 120.0 for a, b in zip(frames, frames[1:])]
    assert all(0.13 <= g < 0.13 + 1 / 120.0 + 1e-9 for g in gaps)
    assert len(frames) == 8  # 1 s / 0.13 s
    assert message_for("left", pulses[frames[1]].direction) == "ENTER_LEFT"


def test_fast_in_and_out_never_starts_a_pattern_before_the_last_one_is_over():
    cue = rl.TopBoxCue(BARS, lockout_s=0.13)
    # In and out of the box every frame for 1 s (60 entries a second).
    points = [(X_LEFT, IN_LEFT if frame % 2 == 0 else OUT_ABOVE_LEFT) for frame in range(120)]
    pulses, seen = run(cue, points)
    frames = sorted(pulses)
    assert all((b - a) / 120.0 >= 0.13 for a, b in zip(frames, frames[1:]))
    assert all(points[f][1] == IN_LEFT for f in frames)  # nothing starts while the finger is out
    assert any("interval" in outcomes for outcomes in seen.values())  # the held-back entries are logged


def test_an_entry_during_the_lockout_is_not_kept_for_later():
    cue = rl.TopBoxCue(BARS, lockout_s=0.13)
    # In at frame 0 (pattern), out, back in at 0.05 s (held back), out again before the lockout ends and stays out.
    points = [(X_LEFT, IN_LEFT), (X_LEFT, OUT_ABOVE_LEFT)] * 3 + [(X_LEFT, OUT_ABOVE_LEFT)] * 60
    pulses, _ = run(cue, points)
    assert list(pulses) == [0]
    # Back in after the lockout: a pattern at once.
    cue = rl.TopBoxCue(BARS, lockout_s=0.13)
    points = [(X_LEFT, IN_LEFT)] + [(X_LEFT, OUT_ABOVE_LEFT)] * 20 + [(X_LEFT, IN_LEFT)]
    assert list(run(cue, points)[0]) == [0, 21]


def test_one_lockout_for_both_bars():
    cue = rl.TopBoxCue(BARS, lockout_s=0.13)
    points = [(X_LEFT, IN_LEFT), (X_RIGHT, 150.0), (X_RIGHT, 40.0)]  # left box, then straight into the right box
    pulses, seen = run(cue, points, hz=120.0)
    assert list(pulses) == [0] and seen[2] == ["interval"]


def test_deeper_in_the_bar_is_out_of_the_box_and_a_lift_stops_the_repeats():
    cue = rl.TopBoxCue(BARS, lockout_s=0.13)
    points = [(X_LEFT, IN_LEFT)] + [(X_LEFT, DEEP_LEFT)] * 60
    assert list(run(cue, points)[0]) == [0]
    cue = rl.TopBoxCue(BARS, lockout_s=0.13)
    down = [True] + [False] * 60
    assert list(run(cue, [(X_LEFT, IN_LEFT)] * 61, down=down)[0]) == [0]


def test_enter_plays_once_and_again_only_after_the_finger_has_been_away():
    cue = rl.TopBoxCue(BARS, play="enter", lockout_s=0.13, rearm_mm=3.0)
    out_near = (X_LEFT, LEFT.y_top - 1.0)  # 1 mm above the box: not re-armed
    points = [(X_LEFT, OUT_ABOVE_LEFT)] + [(X_LEFT, IN_LEFT)] * 60 + [out_near] * 30 + [(X_LEFT, IN_LEFT)] * 30
    assert list(run(cue, points)[0]) == [1]
    points += [(X_LEFT, OUT_ABOVE_LEFT)] * 30 + [(X_LEFT, IN_LEFT)]
    cue = rl.TopBoxCue(BARS, play="enter", lockout_s=0.13, rearm_mm=3.0)
    assert list(run(cue, points)[0]) == [1, len(points) - 1]


def test_the_lockout_is_the_pattern_and_the_rest_and_the_settings_pick_the_cue():
    cfg = cfg_with(cue_enabled=True)
    assert cfg.cue_zone == "box" and cfg.cue_box_mm == 20.0 and cfg.cue_box_play == "repeat"
    assert cue_lockout_ms(cfg) == 2 * 25.0 + 30.0 + 50.0
    click = cfg_with(cue_enabled=True, **CUE_SHAPES["click"])
    assert cue_lockout_ms(click) == 100.0  # 40 + 50 ms, but never under cue_min_interval_ms
    cue = cue_for(cfg, BARS)
    assert isinstance(cue, rl.TopBoxCue) and cue.lockout_s == pytest.approx(0.13)
    assert cue.boxes[0].y_bottom - cue.boxes[0].y_top == 20.0
    assert isinstance(cue_for(cfg_with(cue_enabled=True, cue_zone="line"), BARS), rl.TopEdgeCue)
    for bad in ({"cue_zone": "area"}, {"cue_box_mm": 0.0}, {"cue_box_place": "below"}, {"cue_box_play": "loop"}):
        with pytest.raises(ValueError):
            cfg_with(**bad)


def test_the_launcher_offers_20_10_and_6_mm_boxes_the_thin_ones_centred_on_the_top_edge():
    from experiment import lab, start

    default = start.session_config(start.SESSION_CONFIG, "P01", "mixed", "right", box="20")
    assert (default.cue_box_mm, default.cue_box_place, default.pilot_session) == (20.0, "centered", False)
    assert lab.check_box(default).state == lab.OK
    for name, height in (("20", 20.0), ("10", 10.0), ("6", 6.0)):
        if name == "20":
            assert cue_for(default, BARS).boxes[0].y_top == LEFT.y_top - 10.0
            continue
        cfg = start.session_config(start.SESSION_CONFIG, "P01", "mixed", "right", box=name)
        assert (cfg.cue_box_mm, cfg.cue_box_place, cfg.pilot_session) == (height, "centered", True)
        assert start.box_size_name(cfg) == name and lab.check_box(cfg).state == lab.WARN
        box = cue_for(cfg, BARS).boxes[0]
        assert (box.y_top, box.y_bottom) == (LEFT.y_top - height / 2, LEFT.y_top + height / 2)  # half above, half below


@pytest.mark.parametrize("height, place", [(20.0, "centered"), (20.0, "inside"), (10.0, "centered"), (6.0, "centered")])
def test_getting_into_the_box_from_the_side_plays_too(height, place):
    """Ada, 30 Dec: in every box size, a finger coming in sideways (from the gap or the outer side) feels it."""
    cue = rl.TopBoxCue(BARS, height_mm=height, place=place, lockout_s=0.13)
    box = cue.boxes[0]
    y = (box.y_top + box.y_bottom) / 2  # mid-height of the box, then straight across into it from the gap side
    points = [(LEFT.x1 + 10.0 - k, y) for k in range(0, 15)]
    pulses, _ = run(cue, points)
    first = min(pulses)
    assert pulses[first].direction == "entering" and points[first][0] < LEFT.x1
    cue = rl.TopBoxCue(BARS, height_mm=height, place=place, lockout_s=0.13)
    points = [(LEFT.x0 - 10.0 + k, y) for k in range(0, 15)]  # from the outer side
    assert run(cue, points)[0]
