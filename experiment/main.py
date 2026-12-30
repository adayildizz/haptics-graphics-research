"""Entry point for the tactile bar-height JND experiment.

One run mode, ``constant_stimuli``: the method-of-constant-stimuli block,
with its practice block first.

``--dry-run`` simulates an ideal observer end-to-end (no pygame, no
hardware) to sanity-check that a config produces a reasonable psychometric
curve before running a live participant.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from . import calibration as calibration_module
from . import constant_stimuli, data_logger
from .config import ExperimentConfig, config_to_dict, load_experiment_config, write_config_snapshot
from .constant_stimuli import (
    TrialSpec,
    practice_passed,
    practice_required_correct,
    resolve_seed,
    trial_condition,
    trial_config,
)
from .input_keys import OPERATOR_PAUSE, is_continue_key, is_exit_key, is_pause_key

if TYPE_CHECKING:
    from .force_session import ForceSession
    from .trace_recorder import AsyncTraceRecorder

# No key is pressed between START and the end of the session (Ada, 21 Dec): every step is spoken and goes on by itself.
START_COUNTDOWN_S = 5.0  # the ready screen counts down, then the session begins
AFTER_SPEECH_S = 1.5  # a sentence that starts a block, then this much quiet before the first trial's pips
REPEAT_PRACTICE_PAUSE_S = 2.0
CUE_CONNECT_WAIT_S = 15.0  # how long the start waits for the Haptuator's ESP32 before showing the ready screen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the tactile bar-height JND experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a YAML/TOML ExperimentConfig file.")
    parser.add_argument("--participant", default=None)
    parser.add_argument("--windowed", action="store_true", help="Use a debug window instead of fullscreen.")
    parser.add_argument("--dry-run", action="store_true", help="Simulate an ideal observer; no pygame/hardware.")
    return parser.parse_args()


def _session_paths(
    cfg: ExperimentConfig, participant: str, data_dir: Path | None = None
) -> tuple[str, Path, Path]:
    """Make the session's own folder (data/participants|pilot/<code>/<date>_<time>_<condition>/) and name its files.

    The trace and force files go next to the trials CSV, so into the same folder; notes.txt is written here.
    """
    from .start import condition_of, session_notes

    data_dir = data_logger.ensure_data_dir() if data_dir is None else data_logger.ensure_data_dir(data_dir)
    session_id = f"{participant}_{time.strftime('%Y%m%d_%H%M%S')}"
    folder = data_logger.session_folder(data_dir, session_id, condition_of(cfg), pilot=cfg.pilot_session)
    folder.mkdir(parents=True)
    try:
        (folder / data_logger.NOTES_FILENAME).write_text(session_notes(cfg, session_id), encoding="utf-8")
    except Exception as exc:  # the notes are a convenience; never stop a session for them
        print(f"WARNING: could not write {data_logger.NOTES_FILENAME}: {exc}")
    trial_path = folder / f"{session_id}_trials.csv"
    config_snapshot_path = folder / f"{session_id}_config.json"
    return session_id, trial_path, config_snapshot_path


def run_dry_run(cfg: ExperimentConfig) -> int:
    """Simulate an ideal observer through the configured design; no pygame."""
    from analysis.fit_psychometric import fit_psychometric, plot_psychometric, simulate_ideal_observer

    seed = resolve_seed(cfg)
    levels = constant_stimuli.compute_levels(cfg)
    print(f"dry-run: mode={cfg.mode} seed={seed} levels={[f'{l:+.1%}' for l in levels]}")

    true_sigma = cfg.delta_max_pct / 3.0
    levels_out, n_trials, n_taller = simulate_ideal_observer(
        levels,
        trials_per_level=cfg.trials_per_level,
        true_pse=0.0,
        true_sigma=true_sigma,
        true_lapse=0.02,
        seed=seed,
    )
    fit = fit_psychometric(levels_out, n_trials, n_taller)
    data_dir = data_logger.ensure_data_dir()
    out_path = data_dir / f"dry_run_{time.strftime('%Y%m%d_%H%M%S')}.png"
    plot_psychometric(fit, out_path)
    print(
        f"dry-run fit ({fit.backend}): pse={fit.pse:+.4f} slope_sigma={fit.slope_sigma:.4f} "
        f"lapse={fit.lapse_rate:.4f} jnd={fit.jnd:.4f} (true_sigma={true_sigma:.4f})"
    )
    print(f"saved {out_path} and {out_path.with_suffix('.json')}")
    return 0


def pump_events() -> None:
    """Keep the window answering Windows while something waits (speech); key presses stay queued for later."""
    import pygame

    pygame.event.pump()


def announce_or_exit(
    screen, message: str, seconds: float = 0.0, hint: str | None = None, beep: bool = False
) -> bool:
    """Show ``message`` on the operator's screen for ``seconds`` (counted down there), then go on by itself.

    Nobody presses anything: the participant cannot see the screen. ESC (or closing the window) stops the session
    and returns False; P asks for a pause before the next trial, as during a trial. With ``beep`` each second
    counted down is a dit (audio_cues.play_countdown_cue), as in the hands-off step.
    """
    import pygame

    from . import audio_cues, display

    end = time.perf_counter() + seconds
    shown = None
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and is_exit_key(event.key, pygame)):
                return False
            if event.type == pygame.KEYDOWN and is_pause_key(event.key, pygame):
                OPERATOR_PAUSE.toggle()
        left = math.ceil(end - time.perf_counter())
        if left != shown:
            note = f"{hint}  " if hint else ""
            display.draw_break(screen, message, hint=f"{note}Continues by itself in {left} s." if left > 0 else hint)
            if beep and left > 0:
                audio_cues.play_countdown_cue()
            shown = left
        if left <= 0:
            return True
        pygame.time.wait(10)


def wait_for_resume(screen, message: str) -> bool:
    """The operator's pause: held until P (or Space/Enter) again; ESC stops the session (False)."""
    import pygame

    from . import display

    display.draw_break(screen, message, hint="P: continue.  ESC: stop the session.")
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and is_exit_key(event.key, pygame)):
                return False
            if event.type == pygame.KEYDOWN and (
                is_pause_key(event.key, pygame) or is_continue_key(event.key, pygame)
            ):
                return True
        pygame.time.wait(10)


def pause_if_asked(screen, say, done: str) -> bool:
    """Between trials: if the operator pressed P, say BREAK_SPEECH, hold until P again, say BREAK_END_SPEECH."""
    if not OPERATOR_PAUSE.requested:
        return True
    return take_break(screen, say, f"Paused by the operator. {done}")


def take_break(screen, say, message: str) -> bool:
    OPERATOR_PAUSE.requested = False
    if say is not None:
        say(BREAK_SPEECH)
    if not wait_for_resume(screen, message):
        return False
    OPERATOR_PAUSE.requested = False  # a P pressed to resume is not a new request
    if say is not None:
        say(BREAK_END_SPEECH)
    return announce_or_exit(screen, "Continuing ...", AFTER_SPEECH_S)


# Spoken to the participant, who is blindfolded (or blind) and is not spoken to by the operator during a session.
HANDS_OFF_SPEECH = "Please lift your hand off the screen."
HANDS_ON_SPEECH = "Thank you. You can touch the screen again."
PRACTICE_START_SPEECH = "Practice begins."
PRACTICE_START_FEEDBACK_SPEECH = "Practice begins. After each answer you will hear whether it was correct."
MAIN_START_SPEECH = "Practice is over. The main part begins. There is no feedback from now on."
MAIN_START_FEEDBACK_SPEECH = "Practice is over. The main part begins."
PRACTICE_REPEAT_SPEECH = "The practice block will be repeated."
BREAK_SPEECH = "Short break."
BREAK_END_SPEECH = "We continue."
SESSION_END_SPEECH = "The session is complete. Thank you."
SESSION_STOPPED_SPEECH = "The session has stopped. Please wait."


def hands_off_step(screen, force: ForceSession, block: str, speak: Callable[[str], object] | None = None) -> bool:
    """With the force sensor, right before a block: hands off the glass for ``force_zero_s``, counted down.

    The participant is blindfolded and the operator does not speak, so with ``speak`` (the system voice, waiting
    until it has finished) the step first says ``HANDS_OFF_SPEECH`` and, after the window, ``HANDS_ON_SPEECH``.
    The window starts only once the first sentence has been spoken. Only the window's start and end are noted
    (``ForceSession.add_hands_off``); the zero is computed afterwards from the quietest 0.5 s inside it. Returns
    False if the operator exits instead.
    """
    import pygame

    from . import audio_cues, display

    if speak is not None:
        display.draw_break(screen, "Hands off the screen", hint="Zeroing the force sensor.")
        speak(HANDS_OFF_SPEECH)
    start = time.perf_counter()
    end = start + force.zero_s
    shown = None
    while (now := time.perf_counter()) < end:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and is_exit_key(event.key, pygame)):
                return False
        left = math.ceil(end - now)
        if left != shown:
            display.draw_break(screen, f"Hands off the screen: {left}", hint="Zeroing the force sensor.")
            audio_cues.play_countdown_cue()  # dit, dit, dit: the participant cannot see the count (Ada, 21 Dec)
            shown = left
        pygame.time.wait(10)
    force.add_hands_off(block, start, now)
    if speak is not None:
        speak(HANDS_ON_SPEECH)
    return True


def session_voice() -> Callable[[str], object] | None:
    """The system voice for the session's spoken sentences, waiting until each is said; None if there is none."""
    from .speed_coach import SystemVoice

    voice = SystemVoice()
    if not voice.available:
        print("WARNING: no system voice; the participant hears no spoken sentences (shown on screen only).")
        return None
    return lambda message: voice.speak(message, wait=True, while_waiting=pump_events)


def start_force_sensor(screen, force: ForceSession) -> bool:
    """Starts the force reader while the session is set up; False, after saying why, if it cannot start."""
    import pygame

    from . import display
    from .force_session import ForceSensorError

    display.draw_break(screen, "Starting the force sensor ...", hint="")
    try:
        force.start()
    except ForceSensorError as exc:
        print(f"ERROR: the force sensor could not start, so the session does not start.\n{exc}")
        reason = str(exc).strip().splitlines()[-1][:110]  # the last line of a traceback says what went wrong
        display.draw_break(screen, "Force sensor error: the session does not start.", hint=reason)
        pygame.time.wait(4000)
        return False
    return True


def _trial_row(
    session_id: str,
    cfg: ExperimentConfig,
    spec: TrialSpec,
    trial_index: int,
    outcome: str,
    result: Any,
    practice_round: int = 0,
) -> dict[str, Any]:
    """Build one trial CSV row for any outcome.

    Every trial the participant was actually shown gets a row -- answered,
    timed out, exhausted, or aborted -- told apart by ``outcome``, so the CSV
    and the trace database describe the same set of events. Unanswered rows
    leave ``response`` and ``correct`` blank rather than writing 0, because a
    0 there would read as a wrong answer; ``response_time_s`` holds how long
    the trial was actually open, and the passes still describe what the
    finger was doing.
    """
    answered = outcome == "answered"
    trial_cfg = trial_config(cfg, spec)
    return {
        "session_id": session_id,
        "participant_id": cfg.participant_id,
        "dominant_hand": cfg.dominant_hand,
        "timestamp": result.timestamp,
        "trial_index": trial_index,
        "mode": cfg.mode,
        "reference_side": spec.reference_side,
        "outcome": outcome,
        "response": result.response if answered else "",
        "correct": int(result.correct) if answered and result.correct is not None else "",
        "level_pct": f"{spec.level_pct:.6f}",
        "comparison_height_mm": f"{spec.comparison_height_mm:.4f}",
        "reference_height_mm": f"{spec.reference_height_mm:.4f}",
        "bar_width_mm": f"{cfg.bar_width_mm:.4f}",
        "is_catch": int(spec.is_catch),
        "is_practice": int(spec.is_practice),
        "practice_round": practice_round,
        # The trial's condition (E, V, EV, EVC; Ada, 29 Dec) and what it switched on: the top-edge cue (1/0), the
        # electrovibration (1/0), and in EVC the reference box's shift (mm, + up; empty otherwise).
        "condition": trial_condition(cfg, spec),
        "cue_on": int(trial_cfg.cue_enabled),
        "cue_shift_mm": "" if spec.cue_shift_mm is None else f"{spec.cue_shift_mm:g}",
        "ea_on": int(trial_cfg.ea_enabled),
        "response_time_s": f"{(result.response_time_s if answered else result.elapsed_s):.4f}",
        "passes": result.passes,
    }


def _start_trace_attempt(
    trace_recorder: AsyncTraceRecorder,
    session_id: str,
    cfg: ExperimentConfig,
    spec: TrialSpec,
    *,
    trial_index: int,
    attempt_index: int,
    practice_round: int = 0,
):
    """Open a trace attempt for one presentation, practice or main.

    Practice attempts are keyed by round as well, because ``trial_index``
    restarts at 1 in every practice round and again in the main block.
    """
    from .trace_store import AttemptDefinition

    is_practice = practice_round > 0
    prefix = f"p{practice_round}:" if is_practice else ""
    return trace_recorder.start_attempt(
        f"{prefix}{trial_index}:{attempt_index}",
        AttemptDefinition(
            session_id=session_id,
            trial_index=trial_index,
            attempt_index=attempt_index,
            started_us=trace_recorder.elapsed_us(),
            level_pct=spec.level_pct,
            comparison_height_mm=spec.comparison_height_mm,
            reference_height_mm=spec.reference_height_mm,
            bar_width_mm=cfg.bar_width_mm,
            reference_side=spec.reference_side,
            is_catch=spec.is_catch,
            is_practice=is_practice,
            practice_round=practice_round,
        ),
    )


def run_constant_stimuli(
    screen,
    clock,
    calibration,
    signal,
    cfg: ExperimentConfig,
    session_id: str,
    trial_path: Path,
    seed: int,
    trace_recorder: AsyncTraceRecorder | None = None,
    force: ForceSession | None = None,
    say: Callable[[str], object] | None = None,
    data_dir: Path = data_logger.DATA_DIR,
) -> bool:
    """The practice block, then the main block. True if the main block ran to its end, False if it was left early.

    With ``force`` (the force sensor is on) each block begins with a hands-off step, and the reader is checked
    between trials: if it has stopped, the session goes on without it. With ``say`` (the system voice) the
    participant hears each transition: practice start, main block start, breaks, and the hands-off steps.
    """
    from . import trial as trial_module

    print(f"constant_stimuli rng_seed={seed}")

    import random

    rng = random.Random(seed)

    if cfg.n_practice_trials > 0 and not cfg.resume_session:  # a resumed session had its practice already
        from .speed_coach import PRACTICE_INSTRUCTION, PracticeSpeedCoach, SystemVoice

        # One system voice serves both jobs in practice: the speed coach
        # ("Faster" / "Slower" / "Good speed") and the spoken correct /
        # incorrect feedback. The participant is blindfolded, so without the
        # spoken word the practice block would give no feedback at all.
        voice = SystemVoice() if (cfg.practice_voice_feedback or cfg.practice_spoken_feedback) else None
        voice_ok = voice is not None and voice.available
        speed_coach = (
            PracticeSpeedCoach(
                cfg.ideal_finger_speed_mm_s,
                cfg.ideal_speed_tolerance_pct,
                voice.speak,
            )
            if voice_ok and cfg.practice_voice_feedback
            else None
        )
        feedback_speaker = (
            (lambda message: voice.speak_now(message, while_waiting=pump_events))
            if voice_ok and cfg.practice_spoken_feedback
            else None
        )
        required = practice_required_correct(cfg.n_practice_trials, cfg.practice_pass_fraction)
        try:
            practice_title = f"Practice trials (feedback on). Pass mark {required}/{cfg.n_practice_trials}."
            if not announce_or_exit(screen, practice_title):
                return False
            if force is not None and not hands_off_step(screen, force, "practice", say):
                return False
            if say is not None:
                say(PRACTICE_START_FEEDBACK_SPEECH if feedback_speaker is not None else PRACTICE_START_SPEECH)
            if voice_ok and cfg.practice_voice_feedback:
                voice.speak(PRACTICE_INSTRUCTION, wait=True, while_waiting=pump_events)
            if not announce_or_exit(screen, practice_title, AFTER_SPEECH_S):
                return False

            practice_round = 0
            while True:
                practice_round += 1
                practice_pending = [
                    constant_stimuli.ScheduledTrial(spec)
                    for spec in constant_stimuli.build_practice_sequence(cfg, rng)
                ]
                practice_deferred: list[constant_stimuli.ScheduledTrial] = []
                shown = 0
                n_correct = 0
                while practice_pending or practice_deferred:
                    if not practice_pending:
                        practice_pending = constant_stimuli.take_retry_round(practice_deferred, rng)
                    if not pause_if_asked(screen, say, f"Practice round {practice_round}, {shown} trials shown."):
                        return False
                    scheduled = practice_pending.pop(0)
                    scheduled.attempts += 1
                    shown += 1
                    if force is not None:
                        force.check()
                    trace_attempt = None
                    if trace_recorder is not None:
                        trace_attempt = _start_trace_attempt(
                            trace_recorder,
                            session_id,
                            cfg,
                            scheduled.spec,
                            trial_index=shown,
                            attempt_index=scheduled.attempts,
                            practice_round=practice_round,
                        )
                    result = trial_module.run_trial(
                        screen,
                        clock,
                        calibration,
                        signal,
                        cfg,
                        scheduled.spec,
                        shown,
                        fps=60,
                        speed_coach=speed_coach,
                        trace_attempt=trace_attempt,
                        feedback_speaker=feedback_speaker,
                    )
                    if isinstance(result, trial_module.TrialAborted):
                        outcome = "aborted"
                    elif isinstance(result, trial_module.TrialTimeout):
                        # Practice is timed too, so it needs the same bounded
                        # retry: re-shown at the end of the round, then let go.
                        requeued = constant_stimuli.defer_timed_out_trial(
                            scheduled, practice_deferred, cfg.max_trial_attempts
                        )
                        outcome = "timeout" if requeued else "exhausted"
                    else:
                        outcome = "answered"
                        n_correct += int(bool(result.correct))
                    data_logger.append_trial(
                        _trial_row(
                            session_id, cfg, scheduled.spec, shown, outcome, result,
                            practice_round=practice_round,
                        ),
                        trial_path,
                    )
                    if outcome == "aborted":
                        return False

                passed = practice_passed(n_correct, cfg.n_practice_trials, cfg.practice_pass_fraction)
                print(
                    f"practice round {practice_round}: {n_correct}/{cfg.n_practice_trials} correct "
                    f"(pass mark {required}) -> {'passed' if passed else 'repeat'}"
                )
                if passed:
                    break
                # Below the pass mark: the whole block runs again, freshly
                # shuffled. There is no cap on rounds by design (the
                # supervisor can always end the session with Escape).
                if voice_ok:
                    voice.speak_now(PRACTICE_REPEAT_SPEECH, while_waiting=pump_events)
                if not announce_or_exit(
                    screen,
                    f"Practice round {practice_round}: {n_correct}/{cfg.n_practice_trials} correct, "
                    f"below the pass mark of {required}. Repeating practice.",
                    REPEAT_PRACTICE_PAUSE_S,
                ):
                    return False
        finally:
            if voice is not None:
                voice.close()

    main_title = "Main block. No feedback unless configured."
    if not announce_or_exit(screen, main_title):
        return False
    if force is not None and not hands_off_step(screen, force, "main", say):
        return False
    if say is not None:
        say(MAIN_START_FEEDBACK_SPEECH if cfg.feedback else MAIN_START_SPEECH)
    if not announce_or_exit(screen, main_title, AFTER_SPEECH_S):
        return False

    pending_trials = constant_stimuli.build_schedule(cfg, seed)
    total_trials = len(pending_trials)
    deferred_trials: list[constant_stimuli.ScheduledTrial] = []
    completed_trials = 0
    exhausted_trials = 0
    if cfg.resume_session:
        # Go on where the earlier part(s) stopped (resume.py): same schedule, without the trials already done.
        from . import resume

        done = resume.done_rows(resume.chain(data_dir, cfg.resume_session))
        pending_trials = resume.remaining(cfg, seed, done)
        previously_exhausted = sum(row.get("outcome") == "exhausted" for row in done)
        completed_trials = len(done) - previously_exhausted
        total_trials -= previously_exhausted
        print(f"resuming {cfg.resume_session}: {len(done)} trials done, {len(pending_trials)} to go")
    attempt_counts: dict[int, int] = {}
    while pending_trials or deferred_trials:
        if not pending_trials:
            # The scheduled sequence is done; everything that expired is
            # replayed here, at the very end of the block. No announcement
            # screen: from the participant's side this is just the next trial,
            # so retries are not flagged as retries.
            pending_trials = constant_stimuli.take_retry_round(deferred_trials, rng)
        if not pause_if_asked(screen, say, f"{completed_trials}/{total_trials} trials done."):
            return False
        scheduled = pending_trials.pop(0)
        scheduled.attempts += 1
        spec = scheduled.spec
        trial_index = completed_trials + 1
        attempt_index = attempt_counts.get(trial_index, 0) + 1
        attempt_counts[trial_index] = attempt_index
        if force is not None:
            force.check()
        trace_attempt = None
        if trace_recorder is not None:
            trace_attempt = _start_trace_attempt(
                trace_recorder,
                session_id,
                cfg,
                spec,
                trial_index=trial_index,
                attempt_index=attempt_index,
            )
        result = trial_module.run_trial(
            screen,
            clock,
            calibration,
            signal,
            cfg,
            spec,
            trial_index,
            fps=60,
            trace_attempt=trace_attempt,
            total_trials=total_trials,
        )
        if isinstance(result, trial_module.TrialAborted):
            data_logger.append_trial(
                _trial_row(session_id, cfg, spec, trial_index, "aborted", result),
                trial_path,
            )
            print(f"session aborted mid-trial ({result.reason})")
            return False
        if isinstance(result, trial_module.TrialTimeout):
            requeued = constant_stimuli.defer_timed_out_trial(
                scheduled, deferred_trials, cfg.max_trial_attempts
            )
            if not requeued:
                exhausted_trials += 1
                total_trials -= 1
                print(
                    f"trial exhausted after {scheduled.attempts} unanswered attempts "
                    f"(level {spec.level_pct:+.1%})"
                )
            data_logger.append_trial(
                _trial_row(
                    session_id,
                    cfg,
                    spec,
                    trial_index,
                    "timeout" if requeued else "exhausted",
                    result,
                ),
                trial_path,
            )
            continue

        data_logger.append_trial(
            _trial_row(session_id, cfg, spec, trial_index, "answered", result),
            trial_path,
        )
        completed_trials += 1

        if (
            cfg.break_every_n_trials
            and completed_trials % cfg.break_every_n_trials == 0
            and completed_trials < total_trials
        ):
            # A planned break: like the operator's pause, it ends when the operator presses P.
            if not take_break(screen, say, f"Break. {completed_trials}/{total_trials} trials done."):
                return False

    print(f"constant_stimuli complete: {completed_trials} answered, {exhausted_trials} exhausted")
    return True


def run() -> int:
    args = parse_args()
    cfg = load_experiment_config(args.config)
    participant = args.participant or cfg.participant_id or time.strftime("%Y%m%d_%H%M%S")

    if args.dry_run:
        return run_dry_run(cfg)

    import pygame

    from . import audio_cues, display, masking_noise, stimulus, trial_render
    from .signal_scheduler import SignalScheduler, exit_cleanly_on_sigterm
    from .trial_render import MODE as RENDER_MODE

    pygame.init()
    # Synthesize the response/timeout cues now: building one costs tens of
    # thousands of Python-level sine evaluations, which would drop frames if
    # it happened lazily inside the first trial.
    audio_cues.preload()
    # Masking noise (white by default, see masking_noise_type) keeps the participant from hearing the rig (relay
    # clicks, the Haptuator, the operator's keyboard). With masking_noise_trials_only (the default) it plays only
    # while a trial runs, so spoken sentences and feedback are heard without it; otherwise it runs from here until
    # the session ends, and cues and speech play over it on other mixer channels.
    if cfg.masking_noise:
        masking_noise.start(cfg.masking_noise_volume, cfg.masking_noise_type, cfg.masking_noise_trials_only)
    clock = pygame.time.Clock()
    session_id, trial_path, config_snapshot_path = _session_paths(cfg, participant)

    screen = display.init_window(fullscreen=not args.windowed)
    current_calibration = calibration_module.make_configured_ir_frame_calibration(screen.get_size())
    print(
        "Using display calibration "
        f"({current_calibration.source}): "
        f"{current_calibration.active_width_mm:.2f} mm x "
        f"{current_calibration.active_height_mm:.2f} mm, "
        f"{current_calibration.px_per_mm_x:.4f} px/mm X, "
        f"{current_calibration.px_per_mm_y:.4f} px/mm Y"
    )

    resolved_seed = resolve_seed(cfg)
    # render_mode is no longer a setting; it stays in the snapshot so sessions remain comparable with older ones.
    snapshot_extra = {"session_id": session_id, "resolved_rng_seed": resolved_seed, "render_mode": RENDER_MODE}
    write_config_snapshot(cfg, config_snapshot_path, extra=snapshot_extra)

    trace_recorder = None
    trace_path = trial_path.parent / f"{session_id}_trace.sqlite3"
    if cfg.mode == "constant_stimuli" and cfg.record_main_trace:
        from .trace_recorder import AsyncTraceRecorder

        trace_recorder = AsyncTraceRecorder(trace_path)
        trace_config = config_to_dict(cfg)
        trace_config["resolved_rng_seed"] = resolved_seed
        trace_config["render_mode"] = RENDER_MODE
        trace_recorder.create_session(
            session_id=session_id,
            participant_id=participant,
            started_at=datetime.now().astimezone().isoformat(),
            config=trace_config,
            calibration=asdict(current_calibration),
            app_version="ea-demo-trace-v1",
        )
        print(f"Main-trial trace enabled: {trace_path}")

    force = None
    if cfg.force_sensor:
        from .force_session import ForceSession, force_file_path

        assert trace_recorder is not None  # the config refuses the force sensor without the trace
        force = ForceSession(cfg, trace_recorder, force_file_path(trace_path.parent, session_id))

    instrument = stimulus.connect_hardware(cfg)
    # Without the generator the session still runs, but nothing switches the EA signal: if the generator's output was
    # left on, the friction is the same everywhere and the bars cannot be felt (Ada, 21 Dec). Say so where it is seen.
    if instrument is None:
        ea_status = "\nEA: signal generator NOT CONNECTED - no bars to feel! Check its LAN cable, then restart."
        print("WARNING: signal generator not connected: this session has NO electroadhesion control.")
    else:
        ea_status = "\nEA: signal generator connected."
    snapshot_extra["signal_generator_connected"] = instrument is not None
    write_config_snapshot(cfg, config_snapshot_path, extra=snapshot_extra)
    # From here until close() below, the scheduler thread is the only thing that switches the output.
    signal = SignalScheduler(stimulus.device_for(instrument), watchdog_s=cfg.signal_watchdog_ms / 1000.0).start()
    exit_cleanly_on_sigterm()
    print(
        f"Render mode: {RENDER_MODE} (watchdog {cfg.signal_watchdog_ms:g} ms, "
        f"busy-wait margin {1000.0 * (signal.spin_s or 0.0):.1f} ms)"
    )
    cue_link = None
    cue_status = ""
    if cfg.uses_esp32:  # the top-edge cue: one link to the ESP32
        from .cue_link import CueLink, cue_setup_for, describe, transport_for

        where = describe(cfg.cue_connection, cfg.cue_port, cfg.cue_device_name)
        pattern = cue_setup_for(cfg)  # BarTopCues' P and V lines, or the PATTERN line (cue_preset 0)
        print(f"Haptuator cue: connecting to the ESP32 over {where} ...")
        cue_link = CueLink(
            transport_for(cfg.cue_connection, cfg.cue_port, cfg.cue_device_name),
            pattern=pattern,
        ).start()
        trial_render.use_cue_link(cue_link)
        # The link keeps trying in the background; a session that starts without it runs on with EA only. It sends
        # the pattern first on every connection, so once connected, pattern_status is that connection's answer.
        # The start screen gives the cue its own line; the console says more.
        if cue_link.wait_connected(CUE_CONNECT_WAIT_S):
            status = cue_link.pattern_status
            cue_status = f"\nCue: connected, pattern {pattern.short()} - {status.label()}."
            print(f"Haptuator cue: connected over {where}. Pattern {pattern.long()}: {status.explanation()}.")
            if not status.confirmed:
                print(f"WARNING: the Haptuator cue pattern is not confirmed ({pattern.line}).")
            if status.limited:
                cue_status += " LIMITED: played lower than asked."
                print(f"WARNING: the ESP32 plays the cue lower than asked (its peak limit): {status.detail}")
        else:
            cue_status = f"\nCue: NOT connected! Pattern {pattern.short()} is sent when it connects."
            print(f"WARNING: Haptuator cue not connected ({cue_link.last_error or 'timed out'}); still trying.")
        # The pattern sent at each connection and the ESP32's answer, in the session record.
        snapshot_extra["cue_pattern_log"] = cue_link.pattern_log()
        write_config_snapshot(cfg, config_snapshot_path, extra=snapshot_extra)
        if trace_recorder is not None:
            trace_recorder.set_metadata("cue_pattern_log", json.dumps(cue_link.pattern_log()))

    say = session_voice()

    def stopped() -> None:
        if say is not None:
            say(SESSION_STOPPED_SPEECH)

    try:
        if force is not None and not start_force_sensor(screen, force):
            stopped()
            return 1
        # The operator's last look before it starts by itself: what is connected, and ESC to stop instead.
        OPERATOR_PAUSE.requested = False
        if not announce_or_exit(
            screen,
            f"Ready to begin ({cfg.mode}, render: {RENDER_MODE}). "
            f"Base height {cfg.base_height_mm:g} mm, width {cfg.bar_width_mm:g} mm.{ea_status}{cue_status}",
            START_COUNTDOWN_S,
            hint="ESC: stop.  P: pause before the next trial.",
            beep=True,  # five dits: the participant hears the session about to begin (Ada, 21 Dec)
        ):
            return 0

        completed = run_constant_stimuli(
            screen,
            clock,
            current_calibration,
            signal,
            cfg,
            session_id,
            trial_path,
            resolved_seed,
            trace_recorder=trace_recorder,
            force=force,
            say=say,
        )

        if signal.error is not None:
            stopped()
            print(f"ERROR: the signal scheduler failed ({signal.error!r}); the session was aborted.")
            display.draw_break(screen, f"Signal error: session aborted. Data saved in {trial_path.parent.name}/")
            pygame.display.flip()
            pygame.time.wait(1500)
            return 1
        if not completed:
            stopped()
            display.draw_break(screen, f"Session stopped early. Data saved in {trial_path.parent.name}/")
            pygame.display.flip()
            pygame.time.wait(1500)
            return 0
        display.draw_break(screen, f"Session complete. Data saved in {trial_path.parent.name}/")
        pygame.display.flip()
        if say is not None:
            say(SESSION_END_SPEECH)
        pygame.display.flip()
        pygame.time.wait(1500)
        return 0
    finally:
        signal.close()
        if cue_link is not None:
            trial_render.use_cue_link(None)
            cue_link.close()
            if trace_recorder is not None:  # again, with any reconnection during the session
                trace_recorder.set_metadata("cue_pattern_log", json.dumps(cue_link.pattern_log()))
        stimulus.close_hardware(instrument)
        if force is not None:
            force.stop()  # only now: the signal is off; its summary goes to the trace before that is closed
        masking_noise.stop()
        pygame.quit()
        if trace_recorder is not None:
            trace_error = trace_recorder.close()
            if trace_error is None:
                print(f"Trace saved: {trace_path}")
            else:
                print(f"WARNING: Trace recording failed ({trace_error})")


if __name__ == "__main__":
    sys.exit(run())
