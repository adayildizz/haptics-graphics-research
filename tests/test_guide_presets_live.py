"""A pilot chooses the guidance waveform: the launcher's bar and the 0-8 keys during the session (Ada, 21 Dec).

Two modes (Ada, 21 Dec): "ayarlamasız" is the friend's sketch as it is (preset 9, every real session);
"ayarlamalı" is the pilot's nine tug trains (0-8), picked on the bar or with the digits."""

from __future__ import annotations

from dataclasses import replace

import pygame

from experiment import lab, trial_render
from experiment import main as main_module
from experiment.input_keys import guide_preset_for_key
from experiment.start import SESSION_CONFIG, session_config
from render_harness import run_scripted_trial
from test_cue_link import CALIBRATION, SPEC, FakeLink, config, polyline


def test_only_the_main_keyboards_digits_choose_a_waveform():
    assert guide_preset_for_key(pygame.K_0, pygame) == 0 and guide_preset_for_key(pygame.K_8, pygame) == 8
    assert guide_preset_for_key(pygame.K_9, pygame) is None
    assert guide_preset_for_key(pygame.K_KP4, pygame) is None  # numpad 4 and 6 answer
    assert guide_preset_for_key(pygame.K_LEFT, pygame) is None


def test_the_bar_is_open_for_pilots_with_guidance_only(monkeypatch):
    assert lab.guide_bar_open("PILOT1", "hybrid", None) and lab.guide_bar_open("P03", "guide", "dar")
    assert lab.guide_bar_open("P03", "hybrid", None) == lab.PILOT_OPEN_FOR_ALL  # open to any code while piloting
    monkeypatch.setattr(lab, "PILOT_OPEN_FOR_ALL", False)
    assert not lab.guide_bar_open("P03", "hybrid", None)  # a real session keeps the design file's waveform
    assert not lab.guide_bar_open("PILOT1", "cue", None)  # no guidance in this condition


def test_another_waveform_from_the_bar_is_a_pilot_setting():
    design = session_config(SESSION_CONFIG, "PILOT1", "hybrid", "right")
    same = session_config(SESSION_CONFIG, "PILOT1", "hybrid", "right", guide_preset=design.guidance_preset)
    assert same == design and not design.pilot_session and design.is_pilot  # the code alone makes it a pilot
    other = session_config(SESSION_CONFIG, "PILOT1", "hybrid", "right", guide_preset=6)
    assert other.guidance_preset == 6 and other.pilot_session
    assert session_config(SESSION_CONFIG, "PILOT1", "cue", "right", guide_preset=6).guidance_preset == design.guidance_preset


def _keys_trial(monkeypatch, cfg):
    link = FakeLink()
    monkeypatch.setattr(trial_render, "CUE_LINK", link)
    monkeypatch.setattr(trial_render, "GUIDE_PRESET", 1)
    scenario = dict(path=polyline([(0, 72, 120), (20, 72, 125)], 21), end="left", keys={5: pygame.K_6, 8: pygame.K_KP3})
    _, attempt, _, _ = run_scripted_trial(cfg, CALIBRATION, SPEC, scenario)
    return link, attempt


def test_a_pilot_changes_the_waveform_live_and_it_is_logged(monkeypatch):
    cfg = config(guidance_enabled=True, participant_id="PILOT1", guidance_preset=1)  # the tunable mode
    link, attempt = _keys_trial(monkeypatch, cfg)
    assert "GUIDE_PRESET 6" in link.sent
    assert trial_render.GUIDE_PRESET == 6
    assert [p for _, kind, p in attempt.events if kind == "guidance_preset"] == [{"preset": 6}]
    row = main_module._trial_row("S", cfg, SPEC, 1, "timeout", _timeout())
    assert row["guidance_preset"] == 6


def test_a_real_session_ignores_the_digits(monkeypatch):
    cfg = config(guidance_enabled=True, participant_id="P03")
    link, attempt = _keys_trial(monkeypatch, cfg)
    assert not any(message.startswith("GUIDE_PRESET") for message in link.sent)
    assert trial_render.GUIDE_PRESET == 1
    assert not [kind for _, kind, _ in attempt.events if kind == "guidance_preset"]
    assert main_module._trial_row("S", replace(cfg, guidance_enabled=False), SPEC, 1, "timeout", _timeout())[
        "guidance_preset"
    ] == ""


def test_a_pilot_in_the_fixed_mode_keeps_the_friends_sketch(monkeypatch):
    from experiment.config import GUIDANCE_FIXED_PRESET

    cfg = config(guidance_enabled=True, participant_id="PILOT1")
    assert cfg.guidance_preset == GUIDANCE_FIXED_PRESET
    link, attempt = _keys_trial(monkeypatch, cfg)
    assert not any(message.startswith("GUIDE_PRESET") for message in link.sent)
    assert not [kind for _, kind, _ in attempt.events if kind == "guidance_preset"]


def _timeout():
    from experiment.trial import TrialTimeout

    return TrialTimeout(elapsed_s=30.0)


def test_every_preset_has_a_name_and_a_length_for_the_stop():
    from experiment.config import (
        GUIDANCE_FIXED_PRESET,
        GUIDANCE_PRESET_MS,
        GUIDANCE_PRESET_NAMES,
        GUIDANCE_PRESETS,
        GUIDANCE_TUNABLE_PRESETS,
    )

    assert len(GUIDANCE_PRESET_NAMES) == len(GUIDANCE_PRESET_MS) == GUIDANCE_PRESETS
    tunable = GUIDANCE_PRESET_MS[:GUIDANCE_TUNABLE_PRESETS]
    assert all(300 <= ms <= 450 for ms in tunable)  # the pilot's waveforms are trains of tugs
    assert GUIDANCE_PRESET_MS[GUIDANCE_FIXED_PRESET] == 240  # the friend's sketch: one 240 ms pull
