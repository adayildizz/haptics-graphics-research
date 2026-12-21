"""No key between START and the end (Ada, 21 Dec): screens go on by themselves, countdowns dit, P pauses."""

from __future__ import annotations

import sys
from pathlib import Path

import pygame
import pytest

from experiment import audio_cues, display
from experiment import main as main_module
from experiment.input_keys import OPERATOR_PAUSE
from experiment.speed_coach import SystemVoice


@pytest.fixture
def screens(monkeypatch):
    shown: list[tuple[str, str | None]] = []
    dits: list[int] = []
    monkeypatch.setattr(display, "draw_break", lambda _screen, message, hint=None: shown.append((message, hint)))
    monkeypatch.setattr(audio_cues, "play_countdown_cue", lambda: dits.append(1))
    monkeypatch.setattr(pygame.time, "wait", lambda _ms: None)
    OPERATOR_PAUSE.requested = False
    yield shown, dits
    OPERATOR_PAUSE.requested = False


def keys(monkeypatch, *pressed):
    queue = [[pygame.event.Event(pygame.KEYDOWN, key=key)] for key in pressed]
    monkeypatch.setattr(pygame.event, "get", lambda: queue.pop(0) if queue else [])


def test_a_screen_goes_on_by_itself_and_counts_down_with_dits(monkeypatch, screens):
    shown, dits = screens
    keys(monkeypatch)
    assert main_module.announce_or_exit(None, "Ready", 0.05, beep=True)
    assert shown[0] == ("Ready", "Continues by itself in 1 s.")
    assert len(dits) == 1
    assert main_module.announce_or_exit(None, "Main block")  # no wait at all
    assert len(dits) == 1  # no beep unless asked


def test_escape_stops_and_p_asks_for_a_pause(monkeypatch, screens):
    keys(monkeypatch, pygame.K_ESCAPE)
    assert not main_module.announce_or_exit(None, "Ready", 5.0)
    keys(monkeypatch, pygame.K_p)
    assert main_module.announce_or_exit(None, "Ready", 0.05)
    assert OPERATOR_PAUSE.requested


def test_the_hands_off_countdown_dits_each_second(monkeypatch, screens):
    from experiment.force_session import ForceSession

    _, dits = screens
    keys(monkeypatch)
    force = ForceSession.__new__(ForceSession)
    force.zero_s = 3.0
    force.add_hands_off = lambda *args: None
    times = iter([0.0, 0.0, 0.5, 1.2, 2.1, 2.9, 3.1])
    monkeypatch.setattr(main_module.time, "perf_counter", lambda: next(times))
    assert main_module.hands_off_step(None, force, "main")
    assert len(dits) == 3  # 3, 2, 1


def test_the_operators_pause_is_spoken_and_held_until_p(monkeypatch, screens):
    keys(monkeypatch)
    said: list[str] = []
    resumed: list[str] = []
    monkeypatch.setattr(main_module, "wait_for_resume", lambda _screen, message: resumed.append(message) or True)
    assert main_module.pause_if_asked(None, said.append, "3/60 trials done.")
    assert said == [] and resumed == []  # nothing asked
    OPERATOR_PAUSE.requested = True
    assert main_module.pause_if_asked(None, said.append, "3/60 trials done.")
    assert said == [main_module.BREAK_SPEECH, main_module.BREAK_END_SPEECH]
    assert resumed == ["Paused by the operator. 3/60 trials done."] and not OPERATOR_PAUSE.requested


def test_waiting_for_speech_keeps_the_window_answering(tmp_path):
    """speak(wait=True, while_waiting=...) calls the pump while the voice runs, then returns when it is done."""
    script = tmp_path / "slow_voice.py"
    script.write_text("import sys, time\nsys.stdin.read()\ntime.sleep(0.2)\n")
    voice = SystemVoice.__new__(SystemVoice)
    voice._command = [sys.executable, str(script)]
    voice._process = None
    voice._message_via_stdin = True
    voice._backend = "test"
    voice._failure_reported = False
    pumped: list[int] = []
    assert voice.speak("Thank you.", wait=True, while_waiting=lambda: pumped.append(1))
    assert len(pumped) >= 3  # about every 20 ms for 0.2 s
