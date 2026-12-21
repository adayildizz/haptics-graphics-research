"""Cross-keyboard participant controls for the live experiment."""

from __future__ import annotations

from typing import Any, Literal

CONTINUE_LABEL = "SPACE / ENTER"
EXIT_LABEL = "ESC"
LEFT_LABEL = "LEFT ARROW / NUMPAD 4"
RIGHT_LABEL = "RIGHT ARROW / NUMPAD 6"


def is_continue_key(key: int, pygame_module: Any) -> bool:
    """Space and the main keyboard's Enter. Not numpad Enter.

    Numpad Enter sits directly below the response keys -- on most keyboards
    it is the tall key under 6 -- so a participant reaching for a response
    by touch can hit it. It does nothing during a trial, but it advances
    the break and start screens, which are the supervisor's to advance.
    Between this and Escape-only exit, the numpad now carries exactly two
    live keys: 4 and 6.
    """
    return key in (pygame_module.K_SPACE, pygame_module.K_RETURN)


def is_exit_key(key: int, pygame_module: Any) -> bool:
    """Escape only, on the main keyboard.

    Numpad 0 used to exit as well, which put the abort key directly under
    the hand a participant is already using: the response keys are numpad 4
    and 6, found by touch from the nub on 5, and 0 is the wide key on the
    row below them. A blindfolded participant reaching for a response can
    land on it and end the session. Escape is across the keyboard, out of
    reach of that hand, and is the supervisor's key anyway.
    """
    return key == pygame_module.K_ESCAPE


PAUSE_LABEL = "P"


def is_pause_key(key: int, pygame_module: Any) -> bool:
    """P, the operator's pause: asked for at any time, it takes effect after the trial that is running."""
    return key == pygame_module.K_p


class OperatorPause:
    """Whether the operator asked for a pause (P), to be held before the next trial. One per process."""

    def __init__(self) -> None:
        self.requested = False

    def toggle(self) -> None:
        self.requested = not self.requested
        print(f"Operator pause {'asked for: after this trial' if self.requested else 'cancelled'} (P).")


OPERATOR_PAUSE = OperatorPause()


def guide_preset_for_key(key: int, pygame_module: Any) -> int | None:
    """The main keyboard's 0-8 (not the numpad's): a pilot's live guidance waveform; None for any other key."""
    for preset in range(9):
        if key == getattr(pygame_module, f"K_{preset}"):
            return preset
    return None


def response_for_key(key: int, pygame_module: Any) -> Literal["left", "right"] | None:
    if key in (pygame_module.K_LEFT, pygame_module.K_KP4):
        return "left"
    if key in (pygame_module.K_RIGHT, pygame_module.K_KP6):
        return "right"
    return None
