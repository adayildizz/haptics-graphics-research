from __future__ import annotations

import numpy as np
import pytest

from experiment import masking_noise
from experiment.config import MASKING_NOISE_TYPES
from experiment.masking_noise import render_brown_noise, render_noise, render_white_noise


def test_noise_buffer_is_interleaved_and_loop_safe():
    sample_rate, channels, duration = 8_000, 2, 1.0
    samples = render_brown_noise(sample_rate, channels, duration_s=duration, seed=1)

    assert len(samples) == int(sample_rate * duration) * channels
    frames = np.frombuffer(samples.tobytes(), dtype=np.int16).reshape(-1, channels)
    # Same signal in both ears.
    assert (frames[:, 0] == frames[:, 1]).all()
    # Faded edges so the loop point never clicks; loud in the middle.
    assert abs(int(frames[0, 0])) < 50 and abs(int(frames[-1, 0])) < 50
    assert np.abs(frames[:, 0]).max() > 10_000
    assert np.abs(frames[:, 0]).max() <= 32_767


def _low_to_high_power(samples, sample_rate: int) -> float:
    """Mean power per bin in 20-200 Hz over that in 2-4 kHz."""
    mono = np.frombuffer(samples.tobytes(), dtype=np.int16).astype(float)
    spectrum = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / sample_rate)
    low = spectrum[(freqs > 20) & (freqs < 200)].mean()
    high = spectrum[(freqs > 2_000) & (freqs < 4_000)].mean()
    return low / high


def test_noise_is_brown_not_white():
    """Power should fall with frequency: low band carries far more than high band."""
    sample_rate = 8_000
    samples = render_brown_noise(sample_rate, 1, duration_s=2.0, seed=3)
    assert _low_to_high_power(samples, sample_rate) > 50


def test_white_noise_has_a_flat_spectrum():
    """Same power per bin low and high, unlike brown with the same seed."""
    sample_rate = 8_000
    white = render_white_noise(sample_rate, 1, duration_s=2.0, seed=3)
    brown = render_brown_noise(sample_rate, 1, duration_s=2.0, seed=3)
    assert 0.7 < _low_to_high_power(white, sample_rate) < 1.4
    assert _low_to_high_power(brown, sample_rate) > 50 * _low_to_high_power(white, sample_rate)


def test_white_noise_buffer_is_interleaved_and_loop_safe():
    sample_rate, channels, duration = 8_000, 2, 1.0
    samples = render_white_noise(sample_rate, channels, duration_s=duration, seed=1)

    assert len(samples) == int(sample_rate * duration) * channels
    frames = np.frombuffer(samples.tobytes(), dtype=np.int16).reshape(-1, channels)
    assert (frames[:, 0] == frames[:, 1]).all()
    assert abs(int(frames[0, 0])) < 50 and abs(int(frames[-1, 0])) < 50
    # Normalised to the same peak as brown.
    assert np.abs(frames[:, 0]).max() == pytest.approx(masking_noise.PEAK * 32_767, abs=1)


def test_noise_is_deterministic():
    assert render_brown_noise(4_000, 1, 0.5, seed=7) == render_brown_noise(4_000, 1, 0.5, seed=7)


def test_white_noise_is_deterministic():
    assert render_white_noise(4_000, 1, 0.5, seed=7) == render_white_noise(4_000, 1, 0.5, seed=7)
    assert render_white_noise(4_000, 1, 0.5, seed=7) != render_white_noise(4_000, 1, 0.5, seed=8)


def test_render_noise_picks_the_kind():
    assert MASKING_NOISE_TYPES == ("white", "brown")
    assert render_noise("white", 4_000, 1, 0.5, seed=7) == render_white_noise(4_000, 1, 0.5, seed=7)
    assert render_noise("brown", 4_000, 1, 0.5, seed=7) == render_brown_noise(4_000, 1, 0.5, seed=7)


def test_unknown_noise_kind_is_rejected():
    with pytest.raises(ValueError, match="pink"):
        render_noise("pink", 4_000, 1, 0.5)
    # start() refuses it before touching the audio device.
    with pytest.raises(ValueError, match="pink"):
        masking_noise.start(0.3, kind="pink")


class _FakeChannel:
    def __init__(self):
        self.calls = []

    def play(self, sound, loops=0, fade_ms=0):
        self.calls.append(("play", fade_ms))

    def fadeout(self, ms):
        self.calls.append(("fadeout", ms))


def test_in_trials_only_mode_the_noise_plays_from_a_trials_start_to_its_end(monkeypatch):
    from experiment import masking_noise

    channel = _FakeChannel()
    monkeypatch.setattr(masking_noise, "_channel", channel)
    monkeypatch.setattr(masking_noise, "_sound", object())
    monkeypatch.setattr(masking_noise, "_trials_only", True)
    masking_noise.trial_started()
    masking_noise.trial_ended()
    assert channel.calls == [("play", masking_noise.TRIAL_FADE_MS), ("fadeout", masking_noise.TRIAL_FADE_MS)]


def test_in_whole_session_mode_trials_leave_the_noise_alone(monkeypatch):
    from experiment import masking_noise

    channel = _FakeChannel()
    monkeypatch.setattr(masking_noise, "_channel", channel)
    monkeypatch.setattr(masking_noise, "_sound", object())
    monkeypatch.setattr(masking_noise, "_trials_only", False)
    masking_noise.trial_started()
    masking_noise.trial_ended()
    assert channel.calls == []


def test_the_noise_stops_at_the_answer_before_any_spoken_feedback(monkeypatch):
    """run_trial ends the noise before the response cue; the wrapper ends it again on every other way out."""
    import inspect

    from experiment import trial

    source = inspect.getsource(trial._run_trial)
    assert source.index("masking_noise.trial_ended()") < source.index("audio_cues.play_response_cue()")
    assert source.index("audio_cues.play_response_cue()") < source.index("feedback_speaker(")
