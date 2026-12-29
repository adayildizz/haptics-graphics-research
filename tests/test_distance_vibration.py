"""The distance vibration (Ada, 29 Dec; the lab's BarDistance sketch): the wristband vibrates more the further the
finger is from the nearest bar, none inside a bar. On or off for the whole session, from the launcher."""

from __future__ import annotations

import math

import pytest

from experiment import render_logic as rl
from experiment import trial_render
from experiment.start import SESSION_CONFIG, session_config
from render_harness import polyline, run_scripted_trial
from test_cue_link import CALIBRATION, SPEC, FakeLink, config

BARS = (rl.Rect("left", 60.0, 80.0, 50.0, 145.0), rl.Rect("right", 120.0, 140.0, 30.0, 145.0))


def test_the_distance_is_zero_inside_a_bar_and_to_the_nearest_edge_outside():
    assert rl.distance_to_bars(BARS, 70.0, 100.0) == 0.0
    assert rl.distance_to_bars(BARS, 100.0, 100.0) == 20.0  # in the middle of the 40 mm gap
    assert rl.distance_to_bars(BARS, 50.0, 100.0) == 10.0  # left of the left bar
    assert rl.distance_to_bars(BARS, 70.0, 40.0) == 10.0  # above the left bar's top edge
    assert rl.distance_to_bars(BARS, 57.0, 46.0) == pytest.approx(5.0)  # off its top-left corner: 3-4-5


def _samples(vibration, points, dt=0.017, down=True):
    lines = []
    for k, (x, y) in enumerate(points):
        step = vibration.step(rl.Sample(k * dt, x, y), down)
        lines.append(None if step is None else step[0])
    return lines


def test_the_level_is_scaled_so_full_mm_is_the_firmwares_100():
    vibration = rl.DistanceVibration(BARS, full_mm=100.0, send_s=0.03)
    assert vibration.step(rl.Sample(0.0, 50.0, 100.0))[0] == "D 10"
    vibration = rl.DistanceVibration(BARS, full_mm=40.0, send_s=0.03)
    assert vibration.step(rl.Sample(0.0, 50.0, 100.0))[0] == "D 25"
    assert vibration.step(rl.Sample(1.0, 0.0, 100.0))[0] == "D 100"  # 60 mm away: capped at full


def test_lines_go_at_most_every_send_s_but_entering_and_leaving_a_bar_go_at_once():
    vibration = rl.DistanceVibration(BARS, full_mm=100.0, send_s=0.03)
    # Frames 17 ms apart, moving right from the left of the left bar into it and out again.
    xs = [40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 61, 63, 65, 67, 69, 71, 73, 75, 77, 79, 81, 83]
    lines = _samples(vibration, [(x, 100.0) for x in xs])
    sent = [(x, line) for x, line in zip(xs, lines) if line is not None]
    assert sent[0] == (40, "D 20")
    gaps = [b - a for (a, _), (b, _) in zip(sent, sent[1:])]
    assert all(gap >= 4 for gap in gaps[:3])  # every second frame at most while outside
    assert (61, "D 0") in sent  # into the bar: at once
    assert {line for x, line in sent if 61 <= x < 80} == {"D 0"}  # inside: silent, still said every 30 ms
    assert (81, "D 1") in sent  # out again: at once


def test_a_lift_stops_it_once_and_a_touch_starts_it_again():
    vibration = rl.DistanceVibration(BARS, full_mm=100.0, send_s=0.03)
    assert vibration.step(rl.Sample(0.0, 50.0, 100.0))[0] == "D 10"
    line, distance = vibration.step(rl.Sample(0.017, 50.0, 100.0), down=False)
    assert line == "STOP" and math.isnan(distance)
    assert vibration.step(rl.Sample(0.034, 50.0, 100.0), down=False) is None
    assert vibration.step(rl.Sample(0.051, 50.0, 100.0))[0] == "D 10"  # back down: at once
    assert vibration.stop() == "STOP" and vibration.stop() is None


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        rl.DistanceVibration(BARS, full_mm=0.0)
    with pytest.raises(ValueError, match="distance_full_mm"):
        config(distance_full_mm=0.0)
    with pytest.raises(ValueError, match="distance_send_ms"):
        config(distance_send_ms=500.0)


def _trial(monkeypatch, cfg):
    link = FakeLink()
    monkeypatch.setattr(trial_render, "CUE_LINK", link)
    # From the left of the left bar (x 67-77 mm, top at 135 mm) into it, then a timeout.
    scenario = dict(path=polyline([(0, 40, 140), (20, 72, 140)], 21), end="left")
    _, attempt, _, _ = run_scripted_trial(cfg, CALIBRATION, SPEC, scenario)
    return link


def test_a_session_with_it_sends_distances_and_stops_at_the_end(monkeypatch):
    link = _trial(monkeypatch, config(distance_vibration=True))
    values = [float(line[2:]) for line in link.sent if line.startswith("D ")]
    assert values[0] > 10.0 and values == sorted(values, reverse=True)  # weaker as the finger nears the bar
    assert values[-1] == 0.0  # in the bar: silent
    assert link.sent[-1] == "STOP"
    assert all(not line.startswith(("ENTER", "EXIT")) for line in link.sent)  # the cue is off in this config


def test_a_session_without_it_sends_nothing(monkeypatch):
    assert _trial(monkeypatch, config(distance_vibration=False)).sent == []


def test_the_launcher_switch_sets_it_for_the_whole_session():
    on = session_config(SESSION_CONFIG, "P03", "ea", "right", distance=True)
    off = session_config(SESSION_CONFIG, "P03", "ea", "right")
    assert on.distance_vibration and on.uses_esp32 and not on.cue_enabled
    assert not off.distance_vibration and not off.uses_esp32


def test_old_configs_with_the_guidance_pulls_still_load(tmp_path):
    from experiment.config import load_experiment_config

    text = SESSION_CONFIG.read_text() + "\nguidance_enabled: true\nguidance_preset: 9\nguidance_hybrid: false\n"
    path = tmp_path / "old.yaml"
    path.write_text(text)
    assert not load_experiment_config(path).distance_vibration
