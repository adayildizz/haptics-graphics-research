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
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

# --- Hardware (signal generator) ---
CARRIER_FREQUENCY = 125       # Hz
PEAK_VOLTAGE = 4.0            # Vpp, before external amplification
MIN_VOLTAGE = 0.0             # V when the electroadhesion signal is off
DISABLE_OUTPUT_WHEN_OFF = True
GUIDANCE_PRESETS = 10  # firmware/esp32_cue: GUIDE_PRESETS
GUIDANCE_FIXED_PRESET = 9  # the lab guidance sketch as it is: "fixed" mode, and every real session
GUIDANCE_TUNABLE_PRESETS = 9  # 0-8: the pilot's tug trains ("tunable" mode: the launcher's bar and the keys 0-8)
# The presets (firmware GUIDE[], 21 Dec: every pull a train of tugs, made to feel clearly left or right): short names
# for the launcher and the operator's screen, and each pull's total length (tugs and gaps), which is how long a
# GUIDE_STOP can still end it.
GUIDANCE_PRESET_NAMES = (
    "50 Hz, 0,20 V, 3 çekiş (referans)",
    "50 Hz, 2× güç, 3 çekiş",
    "40 Hz, 2× güç, 3 çekiş",
    "30 Hz, 2× güç, 3 çekiş",
    "50 Hz keskin basamak, 2× güç",
    "40 Hz, 2× güç, 5 hızlı çekiş",
    "40 Hz, 2× güç, 2 uzun çekiş",
    "75 Hz + harmonik 90°, 2× güç",
    "50 Hz, 3× güç, 3 çekiş (tavan)",
    "arkadaşın kodu: 75 Hz, kesintisiz 240 ms",
)
GUIDANCE_PRESET_MS = (340, 340, 325, 400, 340, 410, 380, 340, 340, 240)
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
# Fraction of the amplifier's full scale. Raise it (here and AMPLITUDE_MAX in the firmware) only after measuring the
# voltage across the Haptuator with the oscilloscope and keeping it under 3.0 V.
CUE_AMPLITUDE_MAX = 0.2
# Decaying click (Ada, 20 Dec: the lab's other ESP32 sketch, as a second mode): cue_decay_ms above 0 shapes each pulse
# as a 2 ms rise, exp(-t / cue_decay_ms) and a 5 ms fade at the end (fixed in the firmware). 0 keeps flat bursts.
CUE_DECAY_MS_RANGE = (1.0, 100.0)
# The two shapes the launcher offers. "pulses" is the design file's pattern; "click" is the other sketch's
# 150 Hz, 40 ms, 13 ms decay click, at its 5000 / 32767 = 0.15 of full scale.
CUE_SHAPES = {
    "pulses": {"cue_frequency_hz": 200.0, "cue_pulse_count": 2, "cue_pulse_ms": 25.0, "cue_gap_ms": 30.0,
               "cue_amplitude": 0.2, "cue_decay_ms": 0.0},
    "click": {"cue_frequency_hz": 150.0, "cue_pulse_count": 1, "cue_pulse_ms": 40.0, "cue_gap_ms": 0.0,
              "cue_amplitude": 0.15, "cue_decay_ms": 13.0},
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

    # Haptuator top-edge cue, sent to the ESP32 (README: Top-edge cue; firmware/esp32_cue)
    cue_enabled: bool = False
    # Hybrid condition (Ada, 20 Dec): with cue_enabled, the cue is on in a random half of the trials, balanced per
    # level and per reference side (constant_stimuli.cue_assignment); each trial's cue_on is logged.
    cue_hybrid: bool = False
    cue_connection: str = "usb"  # "usb" (the cable) | "bluetooth"
    cue_port: str = "auto"  # USB: the serial port, e.g. "COM5", or "auto" to find the ESP32
    cue_device_name: str = "EA-CUE"  # Bluetooth: the ESP32's name
    cue_rearm_mm: float = 3.0
    cue_corner_mm: float = 1.0
    cue_jump_mm: float = 20.0
    cue_min_interval_ms: float = 100.0
    # The pulse pattern the PC sends to the ESP32 at connect; limits above (CUE_*). Placeholders: nothing is decided.
    cue_frequency_hz: float = 200.0
    cue_pulse_count: int = 2
    cue_pulse_ms: float = 25.0
    cue_gap_ms: float = 30.0  # between two pulses
    cue_amplitude: float = 0.20  # fraction of the amplifier's full scale, at most CUE_AMPLITUDE_MAX
    cue_decay_ms: float = 0.0  # 0: flat bursts; above 0: decaying click (CUE_SHAPES["click"]); needs new firmware

    # Guidance back to the bars (Ada, 21 Dec; the lab's other "hybrid" sketch): when the finger is more than
    # guidance_threshold_mm to the side of both bars, the Haptuator on the wristband plays an asymmetric "pull"
    # towards the nearest bar (GUIDE_LEFT / GUIDE_RIGHT to the ESP32). Same link as the top-edge cue.
    guidance_enabled: bool = False
    # Hybrid guidance: with guidance_enabled, guidance is on in a random half of the trials, balanced per level and
    # reference side like cue_hybrid (the top-edge cue stays on in every trial); each trial's guidance_on is logged.
    guidance_hybrid: bool = False
    guidance_threshold_mm: float = 10.0  # sideways distance from the nearest bar's column before a pull
    guidance_dead_zone_mm: float = 5.0  # no pull this close to the middle of the gap, where "nearest" flips
    guidance_min_interval_ms: float = 1200.0  # between two pulls (the other sketch's cooldown)
    guidance_flip: bool = False  # swap left and right, if the pull is felt the wrong way round on the wrist
    # The pull (firmware GUIDE[], GUIDE_PRESET): 9, the default, is the lab guidance sketch as it is ("ayarlamasız");
    # 0-8 are the pilot's tug trains ("ayarlamalı": the launcher's bar and, live, the keys 0-8).
    guidance_preset: int = GUIDANCE_FIXED_PRESET

    @property
    def is_pilot(self) -> bool:
        """A pilot session: a pilot setting was used, or the participant code starts with PILOT or TEST."""
        from .data_logger import is_pilot_code

        return self.pilot_session or is_pilot_code(self.participant_id)

    @property
    def uses_esp32(self) -> bool:
        """Whether the session talks to the ESP32: for the top-edge cue, the guidance, or both (one link)."""
        return self.cue_enabled or self.guidance_enabled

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
        if self.guidance_hybrid and not self.guidance_enabled:
            raise ValueError("guidance_hybrid needs guidance_enabled: true (guidance is on in half of the trials)")
        if self.guidance_hybrid and self.cue_hybrid:
            raise ValueError("cue_hybrid and guidance_hybrid cannot both be on: one thing varies per trial")
        if not 0 <= self.guidance_preset < GUIDANCE_PRESETS:
            raise ValueError(f"guidance_preset must be 0-{GUIDANCE_PRESETS - 1} (the firmware's presets)")
        if self.guidance_threshold_mm <= 0 or self.guidance_dead_zone_mm < 0 or self.guidance_min_interval_ms <= 0:
            raise ValueError("guidance_threshold_mm and guidance_min_interval_ms must be > 0, guidance_dead_zone_mm >= 0")
        if self.cue_hybrid and not self.cue_enabled:
            raise ValueError("cue_hybrid needs cue_enabled: true (the cue is on in half of the trials)")
        if self.uses_esp32 and self.cue_connection == "usb" and not self.cue_port.strip():
            raise ValueError("cue_port must not be empty for a USB cue: a port name such as COM5, or 'auto'")
        if self.uses_esp32 and self.cue_connection == "bluetooth" and not self.cue_device_name.strip():
            raise ValueError("cue_device_name must not be empty for a Bluetooth cue")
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
        pattern_ms = cue_pattern_total_ms(self.cue_pulse_count, self.cue_pulse_ms, self.cue_gap_ms)
        if pattern_ms >= self.cue_min_interval_ms:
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
