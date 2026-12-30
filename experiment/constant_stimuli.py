"""Method-of-constant-stimuli level generation and trial scheduling.

No pygame dependency: this module is pure data/logic so it can be unit
tested and reused by the analysis and dry-run tooling.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

import numpy as np

from .config import TRIAL_CONDITIONS, ExperimentConfig


@dataclass(frozen=True)
class TrialSpec:
    level_pct: float             # signed offset from base, e.g. -0.30 .. +0.30
    comparison_height_mm: float
    reference_height_mm: float
    reference_side: str          # "left" or "right"
    is_catch: bool = False
    is_practice: bool = False
    cue_on: bool | None = None   # hybrid sessions only: the top-edge cue in this trial; None = the session's setting
    cue_shift_mm: float | None = None  # EV conflict only: the reference box's shift in this trial, + is up
    condition: str | None = None  # mixed sessions: this trial's condition (config.TRIAL_CONDITIONS); None = the session's


def compute_levels(cfg: ExperimentConfig) -> list[float]:
    """Symmetric percentage offsets around the base height.

    ``levels = linspace(-delta_max_pct, +delta_max_pct, n_levels)``, with the
    0% level dropped unless ``include_zero_level`` is set. For an odd
    ``n_levels`` the midpoint of the linspace is exactly 0 and gets dropped
    (or kept) by that rule; for an even ``n_levels`` no point is ever exactly
    0, so nothing is dropped.
    """
    raw = np.linspace(-cfg.delta_max_pct, cfg.delta_max_pct, cfg.n_levels)
    levels = [float(x) for x in raw if cfg.include_zero_level or abs(x) > 1e-12]
    return levels


def comparison_height_mm(base_height_mm: float, level_pct: float) -> float:
    return base_height_mm * (1.0 + level_pct)


def _side_assignment(n: int, rng: random.Random) -> list[str]:
    """Half "left", half "right", counterbalanced within a level.

    For odd n, the leftover trial's side is picked at random (still
    deterministic given the seeded rng).
    """
    half = n // 2
    sides = ["left"] * half + ["right"] * half
    if n % 2:
        sides.append(rng.choice(["left", "right"]))
    rng.shuffle(sides)
    return sides


def cue_assignment(
    sides_by_level: dict[float, list[str]], rng: random.Random
) -> dict[float, list[bool | None]]:
    """Hybrid sessions: which trials get the top-edge cue, in step with ``sides_by_level``.

    Within every level, half of the reference-left trials and half of the reference-right trials get the cue. When
    a side has an odd count the extra cue goes to left in some levels and to right in others, alternating over the
    levels in a random order, so the session as a whole stays balanced too (e.g. 6 levels x 5 left + 5 right:
    3/2 or 2/3 per level, 15 + 15 overall). Positions within a level are shuffled.
    """
    levels = list(sides_by_level)
    rng.shuffle(levels)
    result: dict[float, list[bool | None]] = {}
    for i, level in enumerate(levels):
        sides = sides_by_level[level]
        flags: list[bool | None] = [False] * len(sides)
        for side, extra in (("left", i % 2 == 0), ("right", i % 2 == 1)):
            positions = [k for k, s in enumerate(sides) if s == side]
            n_on = len(positions) // 2 + (len(positions) % 2 if extra else 0)
            for k in rng.sample(positions, n_on):
                flags[k] = True
        result[level] = flags
    return result


def practice_levels(cfg: ExperimentConfig) -> list[float]:
    """The signed levels practice draws from: the easy end of the real design.

    Practice teaches the response mapping, so it uses levels the main block
    will actually present -- just the ones with the largest height
    difference, where the judgment is least ambiguous. It used to hard-code
    ``±delta_max_pct``, which is only ever the single most extreme level; if
    a design has 10/20/30% steps, the participant would practise at 30% and
    then meet 20% for the first time under test conditions.

    ``practice_easiest_levels`` counts *magnitudes*, taken from the largest
    down, and each contributes both of its signs -- so 2 magnitudes of a
    10/20/30% design give the four signed levels ±20% and ±30%. Asking for
    more magnitudes than the design has simply uses all of them.

    A 0% level is never included even when ``include_zero_level`` is set:
    practice runs with feedback on, and at 0% there is no answer that can
    honestly be called correct.
    """
    magnitudes = sorted(
        {abs(level) for level in compute_levels(cfg) if abs(level) > 1e-12},
        reverse=True,
    )
    chosen = magnitudes[: cfg.practice_easiest_levels]
    return sorted([-magnitude for magnitude in chosen] + list(chosen))


def build_practice_sequence(cfg: ExperimentConfig, rng: random.Random) -> list[TrialSpec]:
    """Easy practice trials; the caller is expected to force feedback on.

    Trials are split as evenly as the count allows across the signed
    practice levels, with any remainder going to a random subset so no level
    is systematically short. Order is blocked the same way the main block is
    -- one presentation of each level per block, shuffled within it -- so
    practice never runs several trials of one level back to back.
    """
    levels = practice_levels(cfg)
    if not levels or cfg.n_practice_trials < 1:
        return []

    base, remainder = divmod(cfg.n_practice_trials, len(levels))
    remaining = {level: base for level in levels}
    for level in rng.sample(levels, remainder):
        remaining[level] += 1

    sides_by_level = {level: _side_assignment(remaining[level], rng) for level in levels}
    cue_by_level = cue_assignment(sides_by_level, rng) if cfg.cue_hybrid else None
    used = {level: 0 for level in levels}

    trials: list[TrialSpec] = []
    while any(remaining.values()):
        block = [level for level in levels if remaining[level]]
        rng.shuffle(block)
        for level in block:
            trials.append(
                TrialSpec(
                    level_pct=level,
                    comparison_height_mm=comparison_height_mm(cfg.base_height_mm, level),
                    reference_height_mm=cfg.base_height_mm,
                    reference_side=sides_by_level[level][used[level]],
                    is_catch=False,
                    is_practice=True,
                    cue_on=cue_by_level[level][used[level]] if cue_by_level else None,
                )
            )
            remaining[level] -= 1
            used[level] += 1
    if cfg.mixed_conditions and cfg.practice_conditions:
        # The practice conditions in turn, as evenly as the count allows, in a random order (Ada, 29 Dec).
        names = [cfg.practice_conditions[i % len(cfg.practice_conditions)] for i in range(len(trials))]
        rng.shuffle(names)
        trials = [replace(spec, condition=name) for spec, name in zip(trials, names)]
    return trials


def practice_required_correct(n_practice_trials: int, pass_fraction: float) -> int:
    """How many practice trials must be answered correctly for the block to pass.

    ``ceil(fraction * n)``: with 16 trials and 0.75 that is 12, so a score of
    11/16 (68.75%) repeats the block and 12/16 (75%) passes it. Ceil rather
    than round so that "at least 75%" means exactly that.
    """
    return math.ceil(pass_fraction * n_practice_trials - 1e-9)


def practice_passed(n_correct: int, n_practice_trials: int, pass_fraction: float) -> bool:
    """True if the practice block met the pass criterion and need not repeat.

    Only *correct answers* count: a trial that timed out (or was exhausted)
    counts against the participant exactly like a wrong answer, since the
    block's job is to show they can do the task within the response window.
    """
    return n_correct >= practice_required_correct(n_practice_trials, pass_fraction)


def trial_config(cfg: ExperimentConfig, spec: TrialSpec) -> ExperimentConfig:
    """The settings one trial runs with: the session's, with this trial's condition (mixed sessions), hybrid cue and
    conflict shift applied."""
    changes: dict = {}
    if spec.condition is not None:
        changes.update(TRIAL_CONDITIONS[spec.condition], cue_conflict=spec.condition == "EVC")
    if spec.cue_on is not None:  # hybrid session: this trial's own cue setting
        changes.update(cue_enabled=spec.cue_on, cue_hybrid=False)
    changes["cue_box_shift_mm"] = spec.cue_shift_mm or 0.0
    return replace(cfg, **changes)


def trial_condition(cfg: ExperimentConfig, spec: TrialSpec) -> str:
    """The trial's condition in the paper's names (E, V, EV, EVC); a hybrid trial is E or EV."""
    if spec.condition is not None:
        return spec.condition
    trial = trial_config(cfg, spec)
    if not trial.ea_enabled:
        return "V"
    if not trial.cue_enabled:
        return "E"
    # A conflict session's practice runs without the shift (Ada, 30 Dec): that is EV.
    return "EVC" if trial.cue_conflict and spec.cue_shift_mm else "EV"


def _mixed_sequence(cfg: ExperimentConfig, rng: random.Random) -> list[TrialSpec]:
    """Every condition's trials in one session (Ada, 29 Dec), blocked like the single-condition block.

    Each block holds every condition x level ``sweeps_per_block`` times, shuffled, so conditions and levels are spread
    evenly over the session; reference sides are half left and half right within every condition x level. No catch
    trials (the design has none).
    """
    levels = compute_levels(cfg)
    cells = [(condition, level) for condition in cfg.conditions for level in levels]
    sides = {cell: _side_assignment(cfg.trials_per_level, rng) for cell in cells}
    used = {cell: 0 for cell in cells}
    trials: list[TrialSpec] = []
    for _ in range(cfg.trials_per_level // cfg.sweeps_per_block):
        block: list[TrialSpec] = []
        for cell in cells:
            for _ in range(cfg.sweeps_per_block):
                condition, level = cell
                block.append(
                    TrialSpec(
                        level_pct=level,
                        comparison_height_mm=comparison_height_mm(cfg.base_height_mm, level),
                        reference_height_mm=cfg.base_height_mm,
                        reference_side=sides[cell][used[cell]],
                        is_catch=False,
                        cue_shift_mm=cfg.cue_conflict_mm if condition == "EVC" else None,
                        condition=condition,
                    )
                )
                used[cell] += 1
        rng.shuffle(block)
        trials.extend(block)
    return trials


def build_trial_sequence(cfg: ExperimentConfig, seed: int) -> list[TrialSpec]:
    """Build the main-block trial sequence, randomized within blocks.

    Order is randomized *inside* blocks that each hold ``sweeps_per_block``
    presentations of every level, rather than by one permutation of the whole
    set. Both give each level its configured number of trials and both are
    unbiased on average, but a single global shuffle leaves level confounded
    with time-on-task in any one session: measured over 2000 seeds of the
    default design, a level's trials split between the first and second half
    of the block by 4.6 on average and by as much as 10-0 -- every one of its
    trials in one half. 84% of sessions came out at 4-6 or worse. A session
    lasts ~20 minutes, over which fatigue, learning, and the skin's coupling
    to the surface all drift, so that imbalance lands directly on the
    threshold estimate. Blocking makes the split exactly even by
    construction, and caps same-level runs at two.

    Catch trials are spread one per block for the same reason: shuffled in
    globally, 28% of sessions put four or more of the six in the same third
    of the session and 23% left a third with none, which is a poor way to
    sample attention across a session.

    Deterministic given ``seed``: same seed + config always produces the same
    order.
    """
    rng = random.Random(seed)
    if cfg.mixed_conditions:
        return _mixed_sequence(cfg, rng)
    levels = compute_levels(cfg)

    # Sides stay counterbalanced per level across the whole block, not per
    # sub-block: each level still gets half left and half right overall.
    sides_by_level = {level: _side_assignment(cfg.trials_per_level, rng) for level in levels}
    cue_by_level = cue_assignment(sides_by_level, rng) if cfg.cue_hybrid else None
    used = {level: 0 for level in levels}

    def _spec(level: float, side: str, is_catch: bool, cue_on: bool | None = None) -> TrialSpec:
        shift = cfg.cue_conflict_mm if cfg.cue_conflict else None  # fixed for now (Ada, 29 Dec)
        return TrialSpec(
            level_pct=level,
            comparison_height_mm=comparison_height_mm(cfg.base_height_mm, level),
            reference_height_mm=cfg.base_height_mm,
            reference_side=side,
            is_catch=is_catch,
            cue_on=cue_on,
            cue_shift_mm=shift,
        )

    blocks: list[list[TrialSpec]] = []
    for _ in range(cfg.trials_per_level // cfg.sweeps_per_block):
        block: list[TrialSpec] = []
        for level in levels:
            for _ in range(cfg.sweeps_per_block):
                cue_on = cue_by_level[level][used[level]] if cue_by_level else None
                block.append(_spec(level, sides_by_level[level][used[level]], is_catch=False, cue_on=cue_on))
                used[level] += 1
        rng.shuffle(block)
        blocks.append(block)

    n_main = sum(len(block) for block in blocks)
    n_catch = round(cfg.catch_trial_pct * n_main)
    catch_levels = [-cfg.delta_max_pct, cfg.delta_max_pct]
    catch_sides = _side_assignment(n_catch, rng)
    # Walk the blocks in a shuffled order so the catch trials land in
    # different blocks each session, wrapping if there are more than blocks.
    block_order = list(range(len(blocks)))
    rng.shuffle(block_order)
    for i in range(n_catch):
        block = blocks[block_order[i % len(blocks)]]
        block.insert(
            rng.randrange(len(block) + 1),
            _spec(
                catch_levels[i % len(catch_levels)],
                catch_sides[i],
                is_catch=True,
                cue_on=(i // 2) % 2 == 0 if cfg.cue_hybrid else None,  # alternates with and without per sign
            ),
        )

    return [spec for block in blocks for spec in block]


def resolve_seed(cfg: ExperimentConfig) -> int:
    """Return the rng seed to actually use, generating and logging one if unset."""
    if cfg.rng_seed is not None:
        return cfg.rng_seed
    return random.SystemRandom().randrange(0, 2**32 - 1)


@dataclass
class ScheduledTrial:
    """A spec plus how many times it has already been put in front of the participant.

    Mutable on purpose: ``attempts`` is what bounds the retry loop (see
    ``defer_timed_out_trial``), so it has to travel with the trial as it
    moves between the pending queue and the retry pool.
    """

    spec: TrialSpec
    attempts: int = 0


def build_schedule(cfg: ExperimentConfig, seed: int) -> list[ScheduledTrial]:
    """``build_trial_sequence`` wrapped in per-trial attempt bookkeeping."""
    return [ScheduledTrial(spec) for spec in build_trial_sequence(cfg, seed)]


def defer_timed_out_trial(
    scheduled: ScheduledTrial,
    deferred: list[ScheduledTrial],
    max_attempts: int,
) -> bool:
    """Move an expired trial to the retry pool, shown after the whole block.

    Returns ``True`` if it was queued for another attempt, ``False`` if it
    has now used up ``max_attempts`` presentations and must be abandoned.

    That cap is what makes the session terminate. Retrying an unanswered
    trial is otherwise unbounded: a participant who has walked away, or a
    ``response_timeout_s`` set too short for the task, would keep feeding
    the same trials back into the queue forever. With the cap, the whole
    session presents at most ``len(schedule) * max_attempts`` trials no
    matter how many go unanswered, and an abandoned trial simply costs one
    observation at its level rather than stalling the run.
    """
    if scheduled.attempts >= max_attempts:
        return False
    deferred.append(scheduled)
    return True


def take_retry_round(deferred: list[ScheduledTrial], rng: random.Random) -> list[ScheduledTrial]:
    """Drain the retry pool into a freshly shuffled round, emptying ``deferred``.

    Reshuffling matters: replaying in timeout order would present the
    missed trials in a systematic sequence rather than a random one.
    """
    round_trials = list(deferred)
    deferred.clear()
    rng.shuffle(round_trials)
    return round_trials
