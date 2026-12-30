"""Hardware/rig constants plus the single experiment-design config source.

Rig geometry (signal generator address, IR frame mapping, physical surface
padding) is fixed hardware truth that is measured once and not varied per
session, so it stays as plain module constants here. Everything the
supervisor might reasonably want to change between sessions --- stimulus
geometry, the constant-stimuli design, task behavior --- lives in
``ExperimentConfig`` and is loaded from a YAML file. No experiment parameter
may be hard-coded outside that dataclass.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

# --- Hardware (signal generator) ---
CARRIER_FREQUENCY = 125       # Hz
PEAK_VOLTAGE = 4.0            # Vpp, before external amplification
MIN_VOLTAGE = 0.0             # V when the electroadhesion signal is off
DISABLE_OUTPUT_WHEN_OFF = True
OFFSET_V = 0
WAVE_SQUARE = "SQU"
VISA_ADDRESS = "TCPIP0::169.254.2.20::inst0::INSTR"

# --- Display/input calibration ---
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720
USE_FULLSCREEN = True
FPS = 60

# The IR frame maps directly to the full 1920 x 1080 display.
IR_FRAME_WIDTH_MM = 249.0
IR_FRAME_HEIGHT_MM = 187.0
IR_FRAME_SCREEN_WIDTH_PX = 1920
IR_FRAME_SCREEN_HEIGHT_PX = 1080

# Force sensor card: the terminal configurations force_daq.NidaqmxForceSource knows.
FORCE_TERMINALS = ("diff", "rse", "nrse", "default")
FORCE_QUIET_WINDOW_S = 0.5  # the zero comes from the quietest stretch this long (force_measure.QUIET_WINDOW_S)

# Masking noise in the headphones: the kinds experiment.masking_noise can render.
MASKING_NOISE_TYPES = ("white", "brown")

# Physical touch surface placement inside the IR frame.
HAPTIC_SURFACE_WIDTH_MM = 194.0
HAPTIC_SURFACE_HEIGHT_MM = 145.0
HAPTIC_SURFACE_LEFT_PADDING_MM = 23.0
HAPTIC_SURFACE_TOP_PADDING_MM = 16.0

# Haptuator pulse pattern, sent to the ESP32 as a PATTERN line (experiment.cue_link). The firmware refuses anything
# outside these limits, so they are kept in step with firmware/esp32_cue/esp32_cue.ino; change both together.
CUE_FREQUENCY_RANGE_HZ = (90.0, 1000.0)  # the Haptuator's rated range; above ~500 Hz it becomes audible
CUE_PULSE_COUNT_RANGE = (1, 4)
CUE_RAMP_MS = 5.0  # fixed in the firmware: each pulse starts and ends with a smooth ramp this long
CUE_PULSE_MS_RANGE = (2 * CUE_RAMP_MS, 100.0)  # both ramps must fit in a pulse
CUE_GAP_MS_RANGE = (0.0, 100.0)  # not used when there is one pulse
CUE_PATTERN_MAX_MS = 250.0  # what the firmware's sample buffer holds
# Fraction of the amplifier's full scale. With the MAX98357A's GAIN pin floating (9 dB), full scale is
# 10^((2.1 + 9) / 20) = 3.59 V rms, 5.08 V peak, across the Haptuator: 0.2 gives about 2.0 V peak to peak, 0.295 about
# 3.0 V (Ada, 30 Dec: up from 2 V to 3 V). The limit is 0.3 (3.05 V peak to peak), here and AMPLITUDE_MAX in the
# firmware together. These are computed: check the voltage across the Haptuator with the oscilloscope before a
# participant wears it (the Haptuator's limit is 3.0 V).
CUE_AMPLITUDE_MAX = 0.3
# Decaying click (Ada, 20 Dec: the lab's other ESP32 sketch, as a second mode): cue_decay_ms above 0 shapes each pulse
# as a 2 ms rise, exp(-t / cue_decay_ms) and a 5 ms fade at the end (fixed in the firmware). 0 keeps flat bursts.
CUE_DECAY_MS_RANGE = (1.0, 100.0)
# BarTopCues (firmware/BarTopCues, Ada's lab colleague, 30 Dec): 15 ready-made cues, picked with "P <n>", played at
# "V <level>" V rms. Its table, in the firmware's order: name, frequency (Hz), pulse (ms), pulses, gap (ms). Keep it
# the same as the firmware's presets[] (tests/test_bar_top_cues.py compares them). cue_preset 0 sends the PATTERN line
# instead (firmware/esp32_cue); BarTopCues refuses that line above 0.20 of full scale.
CUE_PRESETS = (
    ("Original click", 150.0, 40.0, 1, 0.0),
    ("Soft click", 150.0, 10.0, 1, 0.0),
    ("Short click", 150.0, 10.0, 1, 0.0),
    ("Sharp click", 300.0, 10.0, 1, 0.0),
    ("High click", 450.0, 10.0, 1, 0.0),
    ("Low tap", 90.0, 30.0, 1, 0.0),
    ("Long click", 150.0, 30.0, 1, 0.0),
    ("Long sharp click", 300.0, 30.0, 1, 0.0),
    ("Rounded click", 200.0, 20.0, 1, 0.0),
    ("Double click", 300.0, 10.0, 2, 30.0),
    ("Double tap", 150.0, 30.0, 2, 10.0),
    ("Lab double", 200.0, 25.0, 2, 30.0),
    ("Impact", 90.0, 150.0, 1, 0.0),
    ("Wrist buzz", 230.0, 100.0, 1, 0.0),
    ("High buzz", 300.0, 80.0, 1, 0.0),
)
# The firmware's own limits, kept as they are until Ada decides (30 Dec): V 0..0.60 V rms, and every sample at most
# 0.60 V peak (1 dB margin); a level it cannot reach is played lower and reported as LIMITED.
CUE_LEVEL_MAX_VRMS = 0.60
CUE_LEVEL_DEFAULT_VRMS = 0.20  # the firmware's start-up level


def cue_preset_total_ms(number: int) -> float:
    """How long BarTopCues' cue ``number`` (1-15) lasts: its pulses and the gaps between them."""
    _, _, pulse_ms, count, gap_ms = CUE_PRESETS[number - 1]
    return cue_pattern_total_ms(count, pulse_ms, gap_ms)


# The two shapes the launcher offers. "pulses" is the design file's pattern; "click" is the other sketch's
# 150 Hz, 40 ms, 13 ms decay click, at its 5000 / 32767 = 0.15 of full scale.
CUE_SHAPES = {
    "pulses": {"cue_frequency_hz": 200.0, "cue_pulse_count": 2, "cue_pulse_ms": 25.0, "cue_gap_ms": 30.0,
               "cue_amplitude": 0.295, "cue_decay_ms": 0.0, "cue_preset": 0},  # ~3.0 V peak to peak (30 Dec)
    "click": {"cue_frequency_hz": 150.0, "cue_pulse_count": 1, "cue_pulse_ms": 40.0, "cue_gap_ms": 0.0,
              "cue_amplitude": 0.15, "cue_decay_ms": 13.0, "cue_preset": 0},
}
# BarTopCues' cues as launcher shapes "P1".."P15" (30 Dec). The two above need firmware/esp32_cue.
CUE_SHAPES.update({f"P{number}": {"cue_preset": number} for number in range(1, len(CUE_PRESETS) + 1)})


# Per-trial settings of each condition of the paper's table (Ada, 29 Dec). EVC also moves the reference box by
# cue_conflict_mm (constant_stimuli.trial_config).
TRIAL_CONDITIONS = {
    "E": {"ea_enabled": True, "cue_enabled": False},
    "V": {"ea_enabled": False, "cue_enabled": True},
    "EV": {"ea_enabled": True, "cue_enabled": True},
    "EVC": {"ea_enabled": True, "cue_enabled": True},
}


def cue_pattern_total_ms(pulse_count: int, pulse_ms: float, gap_ms: float) -> float:
    """How long a pulse pattern lasts: every pulse, and a gap between each two."""
    return pulse_count * pulse_ms + (pulse_count - 1) * gap_ms


def check_cue_pattern(
    frequency_hz: float, pulse_count: int, pulse_ms: float, gap_ms: float, amplitude: float, decay_ms: float = 0.0
) -> None:
    """Raise ValueError, naming the setting, if the ESP32 would refuse this pulse pattern."""
    low, high = CUE_FREQUENCY_RANGE_HZ
    if not low <= frequency_hz <= high:
        raise ValueError(
            f"cue_frequency_hz must be {low:g}-{high:g} Hz (the Haptuator's rated range), got {frequency_hz!r}"
        )
    low, high = CUE_PULSE_COUNT_RANGE
    if isinstance(pulse_count, bool) or not isinstance(pulse_count, int) or not low <= pulse_count <= high:
        raise ValueError(f"cue_pulse_count must be a whole number from {low} to {high}, got {pulse_count!r}")
    low, high = CUE_PULSE_MS_RANGE
    if not low <= pulse_ms <= high:
        raise ValueError(
            f"cue_pulse_ms must be {low:g}-{high:g} ms (each pulse holds two {CUE_RAMP_MS:g} ms ramps), "
            f"got {pulse_ms!r}"
        )
    low, high = CUE_GAP_MS_RANGE
    if not low <= gap_ms <= high:
        raise ValueError(f"cue_gap_ms must be {low:g}-{high:g} ms, got {gap_ms!r}")
    low, high = CUE_DECAY_MS_RANGE
    if not (decay_ms == 0 or low <= decay_ms <= high):
        raise ValueError(f"cue_decay_ms must be 0 (flat bursts) or {low:g}-{high:g} ms, got {decay_ms!r}")
    if not 0 < amplitude <= CUE_AMPLITUDE_MAX:
        raise ValueError(
            f"cue_amplitude must be above 0 and at most {CUE_AMPLITUDE_MAX:g} (the limit stays until the voltage "
            f"across the Haptuator is checked with the oscilloscope), got {amplitude!r}"
        )
    total_ms = cue_pattern_total_ms(pulse_count, pulse_ms, gap_ms)
    if total_ms > CUE_PATTERN_MAX_MS:
        raise ValueError(
            f"the cue pattern lasts {total_ms:g} ms (cue_pulse_count x cue_pulse_ms + gaps); "
            f"the ESP32 holds at most {CUE_PATTERN_MAX_MS:g} ms"
        )


@dataclass(frozen=True)
class ExperimentConfig:
    """The single source of experiment-design parameters.

    Loaded from a YAML file via ``load_experiment_config``; never
    hand-edited constants scattered through the code. Every field the
    supervisor is likely to tune lives here.
    """

    # Stimulus geometry (mm)
    base_height_mm: float
    bar_width_mm: float
    inter_bar_gap_mm: float = 40.0  # >= 3.0 (BANA 3.4.3.13; Tang & Beebe 1998)

    # Constant-stimuli design
    delta_max_pct: float = 0.30
    n_levels: int = 6
    include_zero_level: bool = False
    trials_per_level: int = 10
    sweeps_per_block: int = 1
    catch_trial_pct: float = 0.10

    # Task
    feedback: bool = False
    n_practice_trials: int = 16
    practice_easiest_levels: int = 2
    break_every_n_trials: int = 30
    response_timeout_s: float = 30.0
    max_trial_attempts: int = 3
    practice_voice_feedback: bool = True
    practice_spoken_feedback: bool = True
    practice_pass_fraction: float = 0.75
    ideal_finger_speed_mm_s: float = 100.0
    ideal_speed_tolerance_pct: float = 0.30
    record_main_trace: bool = True

    # Audio environment
    masking_noise: bool = True
    masking_noise_type: str = "white"  # "white" | "brown" (MASKING_NOISE_TYPES)
    masking_noise_volume: float = 0.30
    # True: the noise plays only while a trial runs (the participant exploring), and is silent during spoken
    # sentences, feedback and transitions (Ada, 20 Dec). False: the whole session, as before.
    masking_noise_trials_only: bool = True
    # Set by the launcher and experiment.start when a pilot setting is used (a --levels set, or a noise level other
    # than the design file's): the session's files then go to data/pilot/ (data_logger.session_folder).
    pilot_session: bool = False

    # Display
    blind_test_mode: bool = False  # hide the bars/columns entirely; find them by touch only

    # Rendering (README: Rendering Method)
    signal_watchdog_ms: float = 100.0

    # Electrovibration (EA) on the bars. False only in the V condition (Ada, 29 Dec: E, V, EV, EV conflict): the
    # Haptuator's box cue alone; the renderer then never switches the signal on.
    ea_enabled: bool = True

    # Haptuator top-edge cue, sent to the ESP32 (README: Top-edge cue; firmware/esp32_cue)
    cue_enabled: bool = False
    # Hybrid condition (Ada, 20 Dec): with cue_enabled, the cue is on in a random half of the trials, balanced per
    # level and per reference side (constant_stimuli.cue_assignment); each trial's cue_on is logged.
    cue_hybrid: bool = False
    cue_connection: str = "usb"  # "usb" (the cable) | "bluetooth"
    cue_port: str = "auto"  # USB: the serial port, e.g. "COM5", or "auto" to find the ESP32
    cue_device_name: str = "EA-CUE"  # Bluetooth: the ESP32's name
    # Where the cue plays (the professor, 29 Dec): "box", a box as wide as the bar and cue_box_mm tall at its top, where
    # the pattern repeats while the finger is in it; or "line", the earlier pulse on crossing the top edge.
    cue_zone: str = "box"
    cue_box_mm: float = 20.0
    # centered (Ada, 30 Dec): half above the top edge, half below | inside: the bar's top cue_box_mm | above: over it
    cue_box_place: str = "centered"
    cue_box_play: str = "repeat"  # repeat: again and again while inside | enter: once on getting in
    # After each pattern, this long with nothing new: a pattern always plays to its end and two never touch (Ada, 29 Dec).
    cue_box_rest_ms: float = 50.0
    # EV conflict (Ada, 29 Dec): in the conflict trials the reference bar's box is moved cue_conflict_mm up (+) or down
    # (-), always the same, so the vibration puts the reference's top somewhere else than the EA does. TEMPORARY: the
    # professor has not decided the shift yet (Ada asks at the meeting). Each trial's shift is logged (cue_shift_mm).
    cue_conflict: bool = False  # a whole session of conflict trials (start: conflict); mixed sessions set it per trial
    cue_conflict_mm: float = 10.0
    cue_box_shift_mm: float = 0.0  # set per trial: the reference box's shift, + is up

    # The conditions of the paper's table (Ada, 29 Dec), mixed: every condition's trials in one session, in a random
    # order, balanced per condition x level x reference side (constant_stimuli.build_trial_sequence). E: EA only.
    # V: the Haptuator's box alone, EA off. EV: both. EVC: EV with the reference box moved cue_conflict_mm.
    mixed_conditions: bool = False
    # Set by start --resume / the launcher (resume.py): the session this one goes on with; practice is skipped and only
    # the trials not done yet run, numbered as in the whole session.
    resume_session: str = ""
    conditions: list[str] = field(default_factory=lambda: ["E", "V", "EV", "EVC"])
    practice_conditions: list[str] = field(default_factory=lambda: ["E", "V", "EV"])  # with feedback: no conflict
    cue_rearm_mm: float = 3.0
    cue_corner_mm: float = 1.0
    cue_jump_mm: float = 20.0
    cue_min_interval_ms: float = 100.0
    # The pulse pattern the PC sends to the ESP32 at connect; limits above (CUE_*). Placeholders: nothing is decided.
    cue_frequency_hz: float = 200.0
    cue_pulse_count: int = 2
    cue_pulse_ms: float = 25.0
    cue_gap_ms: float = 30.0  # between two pulses
    cue_amplitude: float = 0.295  # fraction of the amplifier's full scale (~3.0 V peak to peak), at most CUE_AMPLITUDE_MAX
    cue_decay_ms: float = 0.0  # 0: flat bursts; above 0: decaying click (CUE_SHAPES["click"]); needs new firmware
    # BarTopCues (30 Dec): its cue 1-15 (CUE_PRESETS) and level in V rms, sent as "P <n>" and "V <level>" in place
    # of the PATTERN line. 0: the PATTERN line above (firmware/esp32_cue; also every session before 30 Dec).
    cue_preset: int = 0
    cue_level_vrms: float = CUE_LEVEL_DEFAULT_VRMS

    @property
    def is_pilot(self) -> bool:
        """A pilot session: a pilot setting was used, or the participant code starts with PILOT or TEST."""
        from .data_logger import is_pilot_code

        return self.pilot_session or is_pilot_code(self.participant_id)

    @property
    def uses_esp32(self) -> bool:
        """Whether the session talks to the ESP32 (the top-edge cue)."""
        return self.cue_enabled

    # Hardware
    carrier_freq_hz: float = 125.0
    voltage_peak: float = 4.0
    ir_sample_hz_nominal: float = 100.0

    # Force sensor (README: Force sensor in a session). Off: the session runs exactly as without it.
    force_sensor: bool = False
    force_cal_file: str = "FT05411.cal"  # the sensor's ATI calibration; relative to the repository root, or absolute
    force_device: str = "Dev1"  # the NI card, as NI MAX names it
    force_first_channel: int = 0  # the six gauges are wired to ai<first> .. ai<first + 5>
    force_terminal: str = "diff"  # one of FORCE_TERMINALS
    force_range_v: float = 10.0  # input range, +- volts
    force_zero_s: float = 3.0  # length of each hands-off step (before practice, before the main block)
    force_fake: bool = False  # the fake source instead of the card: tests, or trying the flow without the card

    # Bookkeeping
    rng_seed: int | None = None
    participant_id: str = ""
    dominant_hand: str = ""  # "left" | "right" | "" (not recorded)
    mode: str = "constant_stimuli"  # the only mode; kept so existing configs that name it still load

    def __post_init__(self) -> None:
        if self.inter_bar_gap_mm < 3.0:
            raise ValueError("inter_bar_gap_mm must be >= 3.0 mm (BANA 3.4.3.13)")
        if self.delta_max_pct <= 0:
            raise ValueError("delta_max_pct must be > 0")
        if self.n_levels < 2:
            raise ValueError("n_levels must be >= 2")
        if self.trials_per_level < 1:
            raise ValueError("trials_per_level must be >= 1")
        if self.practice_easiest_levels < 1:
            raise ValueError("practice_easiest_levels must be >= 1")
        if self.sweeps_per_block < 1:
            raise ValueError("sweeps_per_block must be >= 1")
        if self.trials_per_level % self.sweeps_per_block:
            raise ValueError(
                f"trials_per_level ({self.trials_per_level}) must be divisible by "
                f"sweeps_per_block ({self.sweeps_per_block}), so every block is balanced"
            )
        if self.response_timeout_s <= 0:
            raise ValueError("response_timeout_s must be > 0")
        if self.max_trial_attempts < 1:
            raise ValueError("max_trial_attempts must be >= 1")
        if self.ideal_finger_speed_mm_s <= 0:
            raise ValueError("ideal_finger_speed_mm_s must be > 0")
        if not 0 <= self.ideal_speed_tolerance_pct < 1:
            raise ValueError("ideal_speed_tolerance_pct must be >= 0 and < 1")
        if not 0 <= self.practice_pass_fraction <= 1:
            raise ValueError("practice_pass_fraction must be between 0 and 1")
        if not 0 <= self.masking_noise_volume <= 1:
            raise ValueError("masking_noise_volume must be between 0 and 1")
        if self.masking_noise_type not in MASKING_NOISE_TYPES:
            raise ValueError(
                f"masking_noise_type must be one of {MASKING_NOISE_TYPES}, got {self.masking_noise_type!r}"
            )
        if self.signal_watchdog_ms <= 0:
            raise ValueError("signal_watchdog_ms must be > 0")
        if self.force_sensor and not self.record_main_trace:
            raise ValueError(
                "force_sensor needs record_main_trace: true; the trace is what lines the force data up with the finger"
            )
        if self.force_terminal not in FORCE_TERMINALS:
            raise ValueError(f"force_terminal must be one of {FORCE_TERMINALS}, got {self.force_terminal!r}")
        if self.force_first_channel < 0:
            raise ValueError("force_first_channel must be >= 0")
        if self.force_range_v <= 0:
            raise ValueError("force_range_v must be > 0")
        if self.force_zero_s < FORCE_QUIET_WINDOW_S:
            raise ValueError(
                f"force_zero_s must be at least {FORCE_QUIET_WINDOW_S:g} s, the quiet stretch the zero is taken from"
            )
        if self.cue_connection not in ("usb", "bluetooth"):
            raise ValueError("cue_connection must be 'usb' or 'bluetooth'")
        if self.cue_hybrid and not self.cue_enabled:
            raise ValueError("cue_hybrid needs cue_enabled: true (the cue is on in half of the trials)")
        if self.uses_esp32 and self.cue_connection == "usb" and not self.cue_port.strip():
            raise ValueError("cue_port must not be empty for a USB cue: a port name such as COM5, or 'auto'")
        if self.uses_esp32 and self.cue_connection == "bluetooth" and not self.cue_device_name.strip():
            raise ValueError("cue_device_name must not be empty for a Bluetooth cue")
        if self.cue_zone not in ("box", "line"):
            raise ValueError("cue_zone must be 'box' or 'line'")
        if self.cue_box_mm <= 0:
            raise ValueError("cue_box_mm must be > 0")
        if self.cue_box_place not in ("inside", "above", "centered"):
            raise ValueError("cue_box_place must be 'inside', 'above' or 'centered'")
        if self.cue_box_play not in ("repeat", "enter"):
            raise ValueError("cue_box_play must be 'repeat' or 'enter'")
        if not 0 <= self.cue_box_rest_ms <= 1000:
            raise ValueError("cue_box_rest_ms must be 0-1000 ms")
        if self.cue_conflict and not (self.cue_enabled and self.cue_zone == "box"):
            raise ValueError("cue_conflict needs cue_enabled: true and cue_zone: box (the box is what moves)")
        for name in [*self.conditions, *self.practice_conditions]:
            if name not in TRIAL_CONDITIONS:
                raise ValueError(f"unknown condition {name!r}: use {', '.join(TRIAL_CONDITIONS)}")
        if self.mixed_conditions and (not self.conditions or len(set(self.conditions)) != len(self.conditions)):
            raise ValueError("conditions must list each condition once")
        if self.mixed_conditions and self.cue_hybrid:
            raise ValueError("mixed_conditions and cue_hybrid cannot both be on")
        if self.mixed_conditions and self.cue_zone != "box" and {"V", "EV", "EVC"} & set(self.conditions):
            raise ValueError("the V, EV and EVC conditions need cue_zone: box")
        if self.cue_conflict and self.cue_hybrid:
            raise ValueError("cue_conflict and cue_hybrid cannot both be on")
        if self.cue_conflict_mm <= 0:
            raise ValueError("cue_conflict_mm must be > 0")
        if not (self.ea_enabled or self.cue_enabled):
            raise ValueError("ea_enabled false needs cue_enabled true: a session with no cue at all")
        if self.cue_rearm_mm < 0 or self.cue_corner_mm < 0:
            raise ValueError("cue_rearm_mm and cue_corner_mm must be >= 0")
        if self.cue_jump_mm <= 0:
            raise ValueError("cue_jump_mm must be > 0")
        if self.cue_min_interval_ms <= 0:
            raise ValueError("cue_min_interval_ms must be > 0: there is one Haptuator, one pulse at a time")
        check_cue_pattern(
            self.cue_frequency_hz,
            self.cue_pulse_count,
            self.cue_pulse_ms,
            self.cue_gap_ms,
            self.cue_amplitude,
            self.cue_decay_ms,
        )
        if isinstance(self.cue_preset, bool) or not isinstance(self.cue_preset, int) or not (
            0 <= self.cue_preset <= len(CUE_PRESETS)
        ):
            raise ValueError(f"cue_preset must be 0 (PATTERN line) or 1-{len(CUE_PRESETS)}, got {self.cue_preset!r}")
        if not 0 < self.cue_level_vrms <= CUE_LEVEL_MAX_VRMS:
            raise ValueError(
                f"cue_level_vrms must be above 0 and at most {CUE_LEVEL_MAX_VRMS:g} V rms (BarTopCues' limit), "
                f"got {self.cue_level_vrms!r}"
            )
        pattern_ms = cue_pattern_total_ms(self.cue_pulse_count, self.cue_pulse_ms, self.cue_gap_ms)
        if not self.cue_preset and pattern_ms >= self.cue_min_interval_ms:
            raise ValueError(
                f"the cue pattern lasts {pattern_ms:g} ms (cue_pulse_count x cue_pulse_ms + gaps), so it must be "
                f"shorter than cue_min_interval_ms ({self.cue_min_interval_ms:g} ms): one pattern has to end "
                "before the next can start"
            )
        if self.dominant_hand not in ("", "left", "right"):
            raise ValueError("dominant_hand must be 'left', 'right', or empty")
        if self.mode == "staircase_pilot":
            raise ValueError("mode 'staircase_pilot' was removed; only 'constant_stimuli' is left")
        if self.mode != "constant_stimuli":
            raise ValueError(f"unknown mode: {self.mode!r}")


def _load_raw_config(path: Path) -> dict[str, Any]:
    text = path.read_text()
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        return yaml.safe_load(text) or {}
    if path.suffix.lower() == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib  # type: ignore[no-redef]

        return tomllib.loads(text)
    raise ValueError(f"unsupported config format: {path.suffix}")


REMOVED_KEYS = frozenset(
    {
        # The distance vibration (29 Dec) stays on main; the experiment branch has the conditions table instead.
        "distance_vibration",
        "distance_full_mm",
        "distance_send_ms",
        "staircase_dh_start_pct",
        "staircase_dh_min_pct",
        "staircase_dh_step_pct",
        "staircase_n_reversals",
        "staircase_n_reversals_averaged",
        # The other render modes and their settings, kept on the render-modes branch.
        "render_mode",
        "predict_window_samples",
        "predict_horizon_factor",
        "predict_horizon_max_ms",
        "predict_min_speed_mm_s",
        "latency_compensation_ms",
        # The guidance pulls (21 Dec), replaced by the distance vibration (29 Dec).
        "guidance_enabled",
        "guidance_hybrid",
        "guidance_threshold_mm",
        "guidance_dead_zone_mm",
        "guidance_min_interval_ms",
        "guidance_flip",
        "guidance_preset",
    }
)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load an ``ExperimentConfig`` from a YAML or TOML file."""
    raw = _load_raw_config(Path(path))
    # Removed settings (the staircase pilot, the other render modes); configs the GUI saved before still carry them.
    raw = {key: value for key, value in raw.items() if key not in REMOVED_KEYS}
    known = {f.name for f in fields(ExperimentConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
    return ExperimentConfig(**raw)


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    return asdict(cfg)


def write_config_snapshot(cfg: ExperimentConfig, path: str | Path, extra: dict[str, Any] | None = None) -> None:
    """Persist the fully-resolved config (with the actual rng_seed used) as JSON."""
    payload = config_to_dict(cfg)
    if extra:
        payload.update(extra)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True))
