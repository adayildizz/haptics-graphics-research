"""Continuous masking noise for the participant's headphones.

The participant hears continuous noise that masks the sounds of the device.
Rather than relying on a phone or a separate player being set up correctly
every session, the experiment renders the noise itself and loops it on a
reserved mixer channel for the whole session, so it starts and stops with
the program and its kind and level are part of the config
(``masking_noise_type``, ``masking_noise_volume``).

White noise is the default: a flat spectrum, the same power at every
frequency. Brown noise, which the original September spec asked for, stays
selectable: it is white noise passed through a leaky integrator (a
first-order low-pass with its pole very close to 1), so the spectrum falls
~6 dB/octave, which makes it a dark hush rather than a hiss. The leak keeps
the random walk from drifting off into DC.

Both are normalised to the same peak, but white noise carries far more
energy in the band where hearing is most sensitive: it is about 10 dB louder
(A-weighted) and harsher at the same ``masking_noise_volume``, so check the
level with the headphones after switching.

One long buffer is rendered once at start-up and looped by the mixer, so no
audio work happens during trials and every session hears the same noise
(fixed seed). Its edges are faded to zero over a few milliseconds so the
loop point never clicks; at 20 s the dip is well below what anyone notices
under the masking level in use.
"""

from __future__ import annotations

from array import array

import numpy as np
import pygame

from .config import MASKING_NOISE_TYPES

LOOP_SECONDS = 20.0
EDGE_FADE_S = 0.02
LEAK = 0.995        # brown: integrator pole; closer to 1 = darker, more bass-heavy
PEAK = 0.6          # fraction of full scale after normalisation
NOISE_SEED = 20260905

_channel: pygame.mixer.Channel | None = None
_sound: pygame.mixer.Sound | None = None


def _white_samples(sample_rate: int, duration_s: float, seed: int) -> np.ndarray:
    n = max(2, int(sample_rate * duration_s))
    return np.random.default_rng(seed).standard_normal(n)


def _loop_buffer(signal: np.ndarray, sample_rate: int, channels: int) -> array:
    """Remove the mean, normalise to PEAK, fade the edges, interleave as signed 16 bit."""
    n = len(signal)
    signal = signal - signal.mean()
    signal *= PEAK / max(1e-9, float(np.max(np.abs(signal))))

    fade_n = max(1, min(n // 2, int(sample_rate * EDGE_FADE_S)))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_n))
    signal[:fade_n] *= ramp
    signal[-fade_n:] *= ramp[::-1]

    mono = np.clip(signal * 32_767.0, -32_767, 32_767).astype(np.int16)
    interleaved = np.repeat(mono, max(1, channels))
    return array("h", interleaved.tobytes())


def render_white_noise(
    sample_rate: int,
    channels: int,
    duration_s: float = LOOP_SECONDS,
    seed: int = NOISE_SEED,
) -> array:
    """Render loopable white noise as interleaved signed-16-bit samples.

    Deterministic given ``seed`` so every session hears the same thing and
    tests can check the buffer without an audio device.
    """
    return _loop_buffer(_white_samples(sample_rate, duration_s, seed), sample_rate, channels)


def render_brown_noise(
    sample_rate: int,
    channels: int,
    duration_s: float = LOOP_SECONDS,
    seed: int = NOISE_SEED,
) -> array:
    """Render loopable brown noise as interleaved signed-16-bit samples.

    Deterministic given ``seed`` so every session hears the same thing and
    tests can check the buffer without an audio device.
    """
    white = _white_samples(sample_rate, duration_s, seed)

    # Leaky integration: b[i] = LEAK * b[i-1] + w[i]. scipy's lfilter does
    # this in C; fall back to a numpy loop-free formulation if unavailable.
    try:
        from scipy.signal import lfilter

        brown = lfilter([1.0], [1.0, -LEAK], white)
    except ImportError:  # pragma: no cover - scipy is in requirements
        brown = np.empty(len(white))
        acc = 0.0
        for i, w in enumerate(white):
            acc = LEAK * acc + w
            brown[i] = acc

    return _loop_buffer(brown, sample_rate, channels)


def render_noise(
    kind: str,
    sample_rate: int,
    channels: int,
    duration_s: float = LOOP_SECONDS,
    seed: int = NOISE_SEED,
) -> array:
    """Render loopable noise of ``kind`` (one of MASKING_NOISE_TYPES)."""
    if kind == "white":
        return render_white_noise(sample_rate, channels, duration_s, seed)
    if kind == "brown":
        return render_brown_noise(sample_rate, channels, duration_s, seed)
    raise ValueError(f"unknown masking noise type {kind!r}; expected one of {MASKING_NOISE_TYPES}")


TRIAL_FADE_MS = 40  # fade in at a trial's start and out at its end, so the noise never clicks on or off
_trials_only = False


def start(volume: float, kind: str = "white", trials_only: bool = False) -> bool:
    """Start looping the noise on a reserved channel. Returns False if audio is unavailable.

    With ``trials_only`` the noise is prepared but stays silent until ``trial_started``, and goes quiet again at
    ``trial_ended``. If the noise is already running only its level changes.
    """
    global _channel, _sound, _trials_only
    _trials_only = trials_only
    if kind not in MASKING_NOISE_TYPES:
        raise ValueError(f"unknown masking noise type {kind!r}; expected one of {MASKING_NOISE_TYPES}")
    if _channel is not None:
        _channel.set_volume(volume)
        return True
    try:
        if pygame.mixer.get_init() is None:
            pygame.mixer.init(frequency=44_100, size=-16, channels=2)
        init = pygame.mixer.get_init()
        if init is None:
            raise pygame.error("mixer did not initialize")
        sample_rate, sample_format, channels = init
        if sample_format != -16:
            raise pygame.error(f"unsupported mixer sample format {sample_format}")
        # Reserve channel 0 so a burst of cue playback can never steal it.
        pygame.mixer.set_reserved(1)
        _sound = pygame.mixer.Sound(buffer=render_noise(kind, sample_rate, abs(channels)).tobytes())
        _channel = pygame.mixer.Channel(0)
        _channel.set_volume(max(0.0, min(1.0, volume)))
        if not trials_only:
            _channel.play(_sound, loops=-1)
        return True
    except (pygame.error, ValueError) as exc:
        print(f"Masking noise unavailable ({exc}).")
        _channel = None
        _sound = None
        return False


def trial_started() -> None:
    """In trials-only mode: fade the noise in as a trial starts. Otherwise nothing (it is already playing)."""
    if not _trials_only or _channel is None or _sound is None:
        return
    try:
        _channel.play(_sound, loops=-1, fade_ms=TRIAL_FADE_MS)
    except pygame.error:
        pass


def trial_ended() -> None:
    """In trials-only mode: fade the noise out once the trial has its answer (or ends otherwise)."""
    if not _trials_only or _channel is None:
        return
    try:
        _channel.fadeout(TRIAL_FADE_MS)
    except pygame.error:
        pass


def stop() -> None:
    global _channel, _sound
    if _channel is not None:
        try:
            _channel.stop()
        except pygame.error:
            pass
    _channel = None
    _sound = None
