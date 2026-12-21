"""Single-trial orchestration for the tactile bar-height 2AFC task."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any
from typing import TYPE_CHECKING

import pygame

from . import audio_cues, display, masking_noise
from .calibration import DisplayCalibration
from .config import ExperimentConfig
from .constant_stimuli import TrialSpec
from .config import GUIDANCE_FIXED_PRESET, GUIDANCE_PRESET_NAMES
from .input_keys import OPERATOR_PAUSE, guide_preset_for_key, is_exit_key, is_pause_key, response_for_key
from .signal_scheduler import SignalScheduler
from .trace_store import CursorSample
from . import trial_render
from .trial_render import TrialRenderer

if TYPE_CHECKING:
    from .speed_coach import PracticeSpeedCoach
    from .trace_recorder import AttemptTraceBuffer


@dataclass(frozen=True)
class TrialResult:
    trial_index: int
    level_pct: float
    comparison_height_mm: float
    reference_height_mm: float
    bar_width_mm: float
    reference_side: str
    response: str
    correct: bool
    is_catch: bool
    is_practice: bool
    response_time_s: float
    passes: list[dict[str, Any]] = field(default_factory=list)
    timestamp: str = ""


@dataclass(frozen=True)
class TrialAborted:
    """The trial was cut short by an exit key or a closed window.

    Returned instead of ``None`` so the caller can log the partial trial
    before shutting the session down: an abort is a real thing that
    happened to a participant, and the trial CSV should say so rather than
    the row simply being absent.
    """

    reason: str  # "exit_key" | "window_closed" | "signal_error"
    elapsed_s: float
    passes: list[dict[str, Any]] = field(default_factory=list)
    timestamp: str = ""


@dataclass(frozen=True)
class TrialTimeout:
    """Signals that a trial expired without a response (practice included).

    Carries the same exploration record an answered trial does: the passes
    show whether the participant was working the bars or idle when the
    window closed, which is the interesting question about a timeout.
    """

    elapsed_s: float
    passes: list[dict[str, Any]] = field(default_factory=list)
    timestamp: str = ""


def should_time_out(elapsed_s: float, timeout_s: float) -> bool:
    """Every trial, practice included, uses the configured response limit.

    Practice used to be unlimited, which meant participants first met the
    countdown in the main block -- the one place where running out of time
    actually costs a trial. Practicing under the same clock is the point of
    practice.
    """
    return elapsed_s >= timeout_s


class _PassTracker:
    """Tracks per-bar-crossing ("pass") rendering fidelity within a trial."""

    def __init__(self, max_sample_gap_s: float) -> None:
        self.max_sample_gap_s = max_sample_gap_s
        self.passes: list[dict[str, Any]] = []
        self.side: str | None = None
        self.start_s = 0.0
        self.entry_speed_mm_s = 0.0
        self.leading_edge_detected = True

    def start(self, side: str, now_s: float, speed_mm_s: float, sample_gap_s: float) -> None:
        self.finish(now_s)
        self.side = side
        self.start_s = now_s
        self.entry_speed_mm_s = speed_mm_s
        self.leading_edge_detected = sample_gap_s <= self.max_sample_gap_s

    def finish(self, now_s: float) -> None:
        if self.side is None:
            return
        actual_s = max(0.0, now_s - self.start_s)
        self.passes.append(
            {
                "side": self.side,
                "actual_duration_s": actual_s,
                "finger_speed_mm_s": self.entry_speed_mm_s,
                "leading_edge_detected": self.leading_edge_detected,
            }
        )
        self.side = None


def _taller_side(spec: TrialSpec) -> str:
    """The objectively taller side, given the signed level percentage."""
    if spec.level_pct > 0:
        return "right" if spec.reference_side == "left" else "left"
    return spec.reference_side


def run_trial(*args, **kwargs) -> TrialResult | TrialTimeout | TrialAborted:
    """One trial with the masking noise around it: in trials-only mode it plays from the trial's start until its
    answer, timeout or abort (``_run_trial`` stops it already at the answer, before any spoken feedback)."""
    masking_noise.trial_started()
    try:
        return _run_trial(*args, **kwargs)
    finally:
        masking_noise.trial_ended()


def _run_trial(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    calibration: DisplayCalibration,
    signal: SignalScheduler,
    cfg: ExperimentConfig,
    spec: TrialSpec,
    trial_index: int,
    fps: int,
    speed_coach: PracticeSpeedCoach | None = None,
    trace_attempt: AttemptTraceBuffer | None = None,
    feedback_speaker: Callable[[str], object] | None = None,
    total_trials: int | None = None,
) -> TrialResult | TrialTimeout | TrialAborted:
    """Run one 2AFC trial, returning a response, a timeout, or an abort.

    ``feedback_speaker`` is called with "Correct" / "Incorrect" whenever
    feedback is shown. The participant is blindfolded, so the on-screen word
    is for the operator; the spoken one is the feedback the participant
    actually gets. It is expected to block until the word has been said.
    """
    # Pilots only: the top-row digits 0-8 change the guidance waveform live (the numpad's 4 and 6 stay answers).
    live_presets = cfg.is_pilot and cfg.guidance_enabled and cfg.guidance_preset != GUIDANCE_FIXED_PRESET
    if spec.cue_on is not None:  # hybrid session: this trial's own cue setting
        cfg = replace(cfg, cue_enabled=spec.cue_on, cue_hybrid=False)
    if spec.guidance_on is not None:  # hybrid guidance: this trial's own guidance setting
        cfg = replace(cfg, guidance_enabled=spec.guidance_on, guidance_hybrid=False)
    comparison_side = "right" if spec.reference_side == "left" else "left"
    left_is_comparison = comparison_side == "left"
    layout = display.make_trial_layout(
        screen,
        calibration=calibration,
        bar_width_mm=cfg.bar_width_mm,
        reference_height_mm=spec.reference_height_mm,
        comparison_height_mm=spec.comparison_height_mm,
        left_is_comparison=left_is_comparison,
        inter_bar_gap_mm=cfg.inter_bar_gap_mm,
    )

    trial_start = time.perf_counter()
    if trace_attempt is not None:
        # Every t_us of this attempt counts from trial_start. Storing it on perf_counter lines the attempt up with
        # anything else recorded on that clock during the session, such as the force sensor's samples.
        trace_attempt.set_trial_start(trial_start)
        if spec.cue_on is not None:
            trace_attempt.add_event(t_us=0, event_type="cue_condition", payload={"cue_on": spec.cue_on})
        if spec.guidance_on is not None:
            trace_attempt.add_event(
                t_us=0, event_type="guidance_condition", payload={"guidance_on": spec.guidance_on}
            )
    last_pos = pygame.mouse.get_pos()
    # The touch frame reports a finger on the glass as the left mouse button held down.
    contact = bool(pygame.mouse.get_pressed()[0])
    last_time = trial_start
    previous_side: str | None = None
    previous_signal_on = False
    trace_sequence = 0

    if speed_coach is not None and spec.is_practice:
        speed_coach.reset_trial()

    audio_cues.play_trial_start_cue()  # the participant cannot see the new trial begin

    tracker = _PassTracker(max_sample_gap_s=3.0 / cfg.ir_sample_hz_nominal)
    renderer = TrialRenderer(cfg, calibration, layout, signal, trial_start, trace_attempt)

    def aborted(reason: str, now: float) -> TrialAborted:
        renderer.finish(reason, now)
        tracker.finish(now)
        if trace_attempt is not None:
            t_us = round((now - trial_start) * 1_000_000)
            if previous_signal_on:
                trace_attempt.add_event(t_us=t_us, event_type="signal_off", payload={"reason": reason})
            trace_attempt.add_event(t_us=t_us, event_type="aborted", payload={"reason": reason})
            trace_attempt.finish(ended_us=trace_attempt.session_elapsed_us(), outcome="aborted")
        return TrialAborted(
            reason=reason,
            elapsed_s=now - trial_start,
            passes=tracker.passes,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )

    while True:
        now = time.perf_counter()
        if renderer.error is not None:
            # Without a working signal the trial is not the experiment any more: stop here, keep what was recorded.
            return aborted("signal_error", now)
        for event in pygame.event.get():
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                contact = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                contact = False
            elif event.type == pygame.MOUSEMOTION:
                contact = bool(event.buttons[0])
            if event.type == pygame.QUIT:
                return aborted("window_closed", now)
            if event.type == pygame.KEYDOWN:
                if is_exit_key(event.key, pygame):
                    return aborted("exit_key", now)
                if is_pause_key(event.key, pygame):
                    OPERATOR_PAUSE.toggle()  # held before the next trial (main.pause_if_asked); this one goes on
                    continue
                preset = guide_preset_for_key(event.key, pygame)
                if preset is not None:
                    if live_presets:
                        trial_render.change_guide_preset(preset, now)
                        print(f"Guidance waveform {preset}: {GUIDANCE_PRESET_NAMES[preset]} (live, pilot).")
                        if trace_attempt is not None:
                            trace_attempt.add_event(
                                t_us=round((now - trial_start) * 1_000_000),
                                event_type="guidance_preset",
                                payload={"preset": preset},
                            )
                    continue
                response = response_for_key(event.key, pygame)
                if response is not None:
                    renderer.finish("response", now)
                    tracker.finish(now)
                    masking_noise.trial_ended()  # before the response cue and any spoken feedback
                    # Same cue whether the answer was right or wrong: it marks
                    # "recorded, moving on", not correctness.
                    audio_cues.play_response_cue()
                    correct = response == _taller_side(spec)
                    result = TrialResult(
                        trial_index=trial_index,
                        level_pct=spec.level_pct,
                        comparison_height_mm=spec.comparison_height_mm,
                        reference_height_mm=spec.reference_height_mm,
                        bar_width_mm=cfg.bar_width_mm,
                        reference_side=spec.reference_side,
                        response=response,
                        correct=correct,
                        is_catch=spec.is_catch,
                        is_practice=spec.is_practice,
                        response_time_s=now - trial_start,
                        passes=tracker.passes,
                        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    )
                    if trace_attempt is not None:
                        t_us = round((now - trial_start) * 1_000_000)
                        if previous_signal_on:
                            trace_attempt.add_event(
                                t_us=t_us,
                                event_type="signal_off",
                                payload={"reason": "response"},
                            )
                        trace_attempt.add_event(
                            t_us=t_us,
                            event_type="response",
                            payload={"response": response, "correct": correct},
                        )
                        trace_attempt.finish(
                            ended_us=trace_attempt.session_elapsed_us(),
                            outcome="answered",
                            response=response,
                            response_time_us=t_us,
                        )
                    if cfg.feedback or spec.is_practice:
                        display.draw_feedback(screen, correct)
                        pygame.display.flip()
                        if feedback_speaker is not None:
                            feedback_speaker("Correct" if correct else "Incorrect")
                            pygame.time.wait(250)
                        else:
                            pygame.time.wait(500)
                    return result

        elapsed_trial_s = now - trial_start
        if should_time_out(elapsed_trial_s, cfg.response_timeout_s):
            renderer.finish("timeout", now)
            tracker.finish(now)
            audio_cues.play_timeout_cue()
            if trace_attempt is not None:
                t_us = round(elapsed_trial_s * 1_000_000)
                if previous_signal_on:
                    trace_attempt.add_event(
                        t_us=t_us,
                        event_type="signal_off",
                        payload={"reason": "timeout"},
                    )
                trace_attempt.add_event(
                    t_us=t_us,
                    event_type="timeout",
                    payload={"limit_s": cfg.response_timeout_s},
                )
                trace_attempt.finish(
                    ended_us=trace_attempt.session_elapsed_us(),
                    outcome="timeout",
                )
            return TrialTimeout(
                elapsed_s=elapsed_trial_s,
                passes=tracker.passes,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            )

        pos = pygame.mouse.get_pos()
        elapsed = max(now - last_time, 1e-6)
        dx = (pos[0] - last_pos[0]) / calibration.px_per_mm_x
        dy = (pos[1] - last_pos[1]) / calibration.px_per_mm_y
        speed_mm_s = ((dx * dx + dy * dy) ** 0.5) / elapsed

        if speed_coach is not None and spec.is_practice:
            speed_coach.update(
                speed_mm_s,
                elapsed,
                now,
                in_active_area=layout.haptic_area.collidepoint(pos),
            )

        x_mm = (pos[0] - calibration.active_left_px) / calibration.px_per_mm_x
        y_mm = (pos[1] - calibration.active_top_px) / calibration.px_per_mm_y
        # ``signal_on`` is what this frame asked for; the scheduler logs when the output really switched.
        decision = renderer.frame(now, pos, x_mm, y_mm, contact)
        signal_on, active_side = decision.signal_on, decision.active_side
        if active_side is not None and active_side != previous_side:
            tracker.start(active_side, now, speed_mm_s, elapsed)
        elif active_side is None and previous_side is not None:
            tracker.finish(now)

        if trace_attempt is not None:
            t_us = round(elapsed_trial_s * 1_000_000)
            trace_attempt.add_sample(
                CursorSample(
                    sequence=trace_sequence,
                    t_us=t_us,
                    frame_dt_us=round(elapsed * 1_000_000),
                    x_px=pos[0],
                    y_px=pos[1],
                    x_mm=x_mm,
                    y_mm=y_mm,
                    speed_mm_s=speed_mm_s,
                    in_active_area=layout.haptic_area.collidepoint(pos),
                    active_side=active_side,
                    signal_on=signal_on,
                    contact=decision.finger_down,
                )
            )
            trace_sequence += 1
            if signal_on != previous_signal_on:
                trace_attempt.add_event(
                    t_us=t_us,
                    event_type="signal_on" if signal_on else "signal_off",
                    payload={"active_side": active_side},
                )
        previous_signal_on = signal_on

        display.draw_trial(
            screen,
            layout,
            bar_width_mm=cfg.bar_width_mm,
            trial_index=trial_index,
            is_practice=spec.is_practice,
            active_side=active_side,
            blind_test_mode=cfg.blind_test_mode,
            touch_pos=pos,
            remaining_time_s=max(0.0, cfg.response_timeout_s - elapsed_trial_s),
            total_trials=total_trials,
            status=(
                f"PILOT  waveform {trial_render.GUIDE_PRESET}: {GUIDANCE_PRESET_NAMES[trial_render.GUIDE_PRESET]}"
                f"{'' if cfg.guidance_enabled else ' (off this trial)'}   keys 0-8"
                if live_presets and trial_render.GUIDE_PRESET is not None
                else None
            ),
        )
        pygame.display.flip()
        previous_side = active_side
        last_pos = pos
        last_time = now
        clock.tick(fps)
