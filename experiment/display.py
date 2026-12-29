"""Pygame drawing utilities for the 2AFC bar-height experiment."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pygame

from .input_keys import CONTINUE_LABEL, EXIT_LABEL, LEFT_LABEL, RIGHT_LABEL

from .calibration import DisplayCalibration
from .config import SCREEN_HEIGHT, SCREEN_WIDTH, USE_FULLSCREEN

Color = tuple[int, int, int]

# "Soft dark" look (Ada, 21 Dec, option A): calm in a dark lab, readable for the operator.
BACKGROUND: Color = (22, 25, 31)
PANEL: Color = (30, 34, 42)  # the touch surface
PANEL_ACTIVE: Color = (36, 41, 51)  # its half under the finger (visible mode)
PANEL_EDGE: Color = (70, 78, 92)
DIVIDER: Color = (52, 58, 70)
BAR_REF: Color = (96, 165, 230)
BAR_COMPARISON: Color = (92, 196, 140)
BAR_OUTLINE: Color = (230, 235, 240)
TEXT: Color = (236, 240, 246)
MUTED: Color = (140, 150, 166)
CHIP: Color = (40, 46, 58)  # behind the key labels and the timer
CHIP_ALERT: Color = (150, 52, 52)  # the timer's last seconds
PILOT_TEXT: Color = (240, 170, 70)  # an operator line that only a pilot session shows
HAPTIC_BORDER: Color = PANEL_EDGE
FEEDBACK_CORRECT: Color = (92, 196, 140)
FEEDBACK_INCORRECT: Color = (228, 100, 100)
TOUCH_POINT: Color = (255, 120, 80)
TOUCH_GUIDE_BG: Color = BACKGROUND
TOUCH_GUIDE_STRIPE: Color = (206, 214, 226)  # the touchable columns in blind test mode
CORNER_PX = 18  # the touch surface's rounded corners
COLUMN_CORNER_PX = 10


@dataclass(frozen=True)
class TrialLayout:
    left_bar: pygame.Rect
    right_bar: pygame.Rect
    haptic_area: pygame.Rect
    left_is_comparison: bool
    reference_height_mm: float
    comparison_height_mm: float
    bar_width_mm: float


def active_rect(calibration: DisplayCalibration) -> pygame.Rect:
    return pygame.Rect(
        calibration.active_left_px,
        calibration.active_top_px,
        calibration.active_width_px,
        calibration.active_height_px,
    )


def countdown_seconds(remaining_time_s: float) -> int:
    """Round remaining time up so the counter starts at the full limit."""
    return max(0, math.ceil(remaining_time_s))


def trial_counter_text(is_practice: bool, trial_index: int, total_trials: int | None = None) -> str:
    """"Trial 12/66" when the block size is known, otherwise just "Trial 12"."""
    label = "Practice" if is_practice else "Trial"
    return f"{label} {trial_index}/{total_trials}" if total_trials else f"{label} {trial_index}"


def init_window(
    fullscreen: bool = USE_FULLSCREEN,
    size: tuple[int, int] | None = None,
) -> pygame.Surface:
    pygame.display.set_caption("Height JND 2AFC Experiment")
    if fullscreen:
        return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    return pygame.display.set_mode(size or (SCREEN_WIDTH, SCREEN_HEIGHT))


def make_trial_layout(
    screen: pygame.Surface,
    calibration: DisplayCalibration,
    bar_width_mm: float,
    reference_height_mm: float,
    comparison_height_mm: float,
    left_is_comparison: bool,
    inter_bar_gap_mm: float,
) -> TrialLayout:
    width_px = max(1, round(bar_width_mm * calibration.px_per_mm_x))
    gap_px = max(1, round(inter_bar_gap_mm * calibration.px_per_mm_x))
    reference_px = max(1, round(reference_height_mm * calibration.px_per_mm_y))
    comparison_px = max(1, round(comparison_height_mm * calibration.px_per_mm_y))
    haptic_area = active_rect(calibration)
    baseline_y = haptic_area.bottom

    center_x = haptic_area.left + haptic_area.width // 2
    left_center_x = center_x - gap_px // 2 - width_px // 2
    right_center_x = center_x + gap_px // 2 + width_px // 2

    left_height_px = comparison_px if left_is_comparison else reference_px
    right_height_px = reference_px if left_is_comparison else comparison_px
    left_bar = pygame.Rect(0, 0, width_px, left_height_px)
    right_bar = pygame.Rect(0, 0, width_px, right_height_px)
    left_bar.midbottom = (left_center_x, baseline_y)
    right_bar.midbottom = (right_center_x, baseline_y)
    return TrialLayout(
        left_bar=left_bar,
        right_bar=right_bar,
        haptic_area=haptic_area,
        left_is_comparison=left_is_comparison,
        reference_height_mm=reference_height_mm,
        comparison_height_mm=comparison_height_mm,
        bar_width_mm=bar_width_mm,
    )


def short_key_label(label: str) -> str:
    """ "LEFT ARROW / NUMPAD 4" -> "← / 4": the key labels on the trial screen, from input_keys."""
    return label.replace("LEFT ARROW", "←").replace("RIGHT ARROW", "→").replace("NUMPAD ", "")


def format_time_left(remaining_time_s: float) -> str:
    seconds = countdown_seconds(remaining_time_s)
    return f"{seconds // 60}:{seconds % 60:02d}"


def _chip(screen: pygame.Surface, text: pygame.Surface, center: tuple[int, int], color: Color, pad=(24, 12)) -> None:
    rect = text.get_rect(center=center)
    pygame.draw.rect(screen, color, rect.inflate(2 * pad[0], 2 * pad[1]), border_radius=rect.height)
    screen.blit(text, rect)


def draw_trial(
    screen: pygame.Surface,
    layout: TrialLayout,
    bar_width_mm: float,
    trial_index: int,
    is_practice: bool,
    active_side: str | None = None,
    blind_test_mode: bool = False,
    touch_pos: tuple[int, int] | None = None,
    remaining_time_s: float | None = None,
    total_trials: int | None = None,
    status: str | None = None,
) -> None:
    width, height = screen.get_size()
    area = layout.haptic_area
    screen.fill(BACKGROUND)
    pygame.draw.rect(screen, PANEL, area, border_radius=CORNER_PX)

    if blind_test_mode:
        # The touchable columns are shown as full-height stripes (so finding them isn't a blind fumble), but the
        # height bars themselves are never drawn -- height is the thing being tested, so it must be judged by touch
        # alone, not read off the screen.
        for bar in (layout.left_bar, layout.right_bar):
            stripe = pygame.Rect(bar.left, area.top, bar.width, area.height)
            pygame.draw.rect(screen, TOUCH_GUIDE_STRIPE, stripe, border_radius=COLUMN_CORNER_PX)
    else:
        if active_side in ("left", "right"):
            half = pygame.Rect(area.left, area.top, area.width // 2, area.height)
            outer = "left"
            if active_side == "right":
                half.left, outer = area.centerx, "right"
            corners = {f"border_top_{outer}_radius": CORNER_PX, f"border_bottom_{outer}_radius": CORNER_PX}
            pygame.draw.rect(screen, PANEL_ACTIVE, half, **corners)
        pygame.draw.line(screen, DIVIDER, (area.centerx, area.top + 12), (area.centerx, area.bottom - 12), 2)
        for bar, comparison in ((layout.left_bar, layout.left_is_comparison), (layout.right_bar, not layout.left_is_comparison)):
            color = BAR_COMPARISON if comparison else BAR_REF
            pygame.draw.rect(screen, color, bar, border_top_left_radius=COLUMN_CORNER_PX, border_top_right_radius=COLUMN_CORNER_PX)
    pygame.draw.rect(screen, PANEL_EDGE, area, 2, border_radius=CORNER_PX)

    title_font = pygame.font.SysFont("Arial", 40, bold=True)
    chip_font = pygame.font.SysFont("Arial", 30, bold=True)
    body_font = pygame.font.SysFont("Arial", 24)
    header_y = max(24, area.top // 2)

    title = title_font.render("Which bar is taller?", True, TEXT)
    screen.blit(title, title.get_rect(center=(width // 2, header_y)))

    counter = trial_counter_text(is_practice, trial_index, total_trials)
    info = body_font.render(f"{counter}   ·   bar {bar_width_mm:g} mm", True, MUTED)
    screen.blit(info, info.get_rect(midleft=(30, header_y)))
    if status:  # an operator's line under the header (none at the moment; kept for pilot notes)
        line = body_font.render(status, True, PILOT_TEXT if "PILOT" in status else MUTED)
        screen.blit(line, line.get_rect(midleft=(30, header_y + 34)))

    if remaining_time_s is not None:
        alert = countdown_seconds(remaining_time_s) <= 5
        timer = chip_font.render(format_time_left(remaining_time_s), True, TEXT)
        _chip(screen, timer, (width - 30 - timer.get_width() // 2 - 24, header_y), CHIP_ALERT if alert else CHIP)

    keys_y = area.bottom + (height - area.bottom) // 3
    for cx, text in (
        (width // 4, f"\u25c4  LEFT   {short_key_label(LEFT_LABEL)}"),
        (width * 3 // 4, f"RIGHT   {short_key_label(RIGHT_LABEL)}  \u25ba"),
    ):
        _chip(screen, chip_font.render(text, True, TEXT), (cx, keys_y), CHIP)

    hint = body_font.render(f"Explore both sides, then answer.   {EXIT_LABEL} exits safely.", True, MUTED)
    screen.blit(hint, hint.get_rect(center=(width // 2, height - max(24, (height - area.bottom) // 5))))

    if touch_pos is not None:
        pygame.draw.circle(screen, TOUCH_POINT, touch_pos, 14, 4)
        pygame.draw.circle(screen, TOUCH_POINT, touch_pos, 4)


def draw_feedback(screen: pygame.Surface, correct: bool) -> None:
    width, height = screen.get_size()
    font = pygame.font.SysFont("Arial", 36, bold=True)
    color = FEEDBACK_CORRECT if correct else FEEDBACK_INCORRECT
    text = font.render("Correct" if correct else "Incorrect", True, color)
    screen.blit(text, text.get_rect(center=(width // 2, height // 2)))


def draw_break(screen: pygame.Surface, message: str, hint: str | None = None) -> None:
    """A message screen; ``hint`` replaces the line under it, which by default says how to continue or exit.

    ``message`` may have several lines ("\\n"): the last one sits where a one-line message does, the others above it.
    """
    screen.fill(BACKGROUND)
    font = pygame.font.SysFont("Arial", 30, bold=True)
    subfont = pygame.font.SysFont("Arial", 22)
    if hint is None:
        hint = f"Press {CONTINUE_LABEL} to continue, or {EXIT_LABEL} to exit."
    hint_line = subfont.render(hint, True, MUTED)
    for above, line in enumerate(reversed(message.split("\n"))):
        text = font.render(line, True, TEXT)
        y = screen.get_height() // 2 - 24 - above * font.get_linesize()
        screen.blit(text, text.get_rect(center=(screen.get_width() // 2, y)))
    screen.blit(hint_line, hint_line.get_rect(center=(screen.get_width() // 2, screen.get_height() // 2 + 24)))
    pygame.display.flip()
