from __future__ import annotations

import json

import pytest

from experiment.config import ExperimentConfig, load_experiment_config, write_config_snapshot

DEFAULT_CONFIG = "experiment/configs/default.yaml"


def test_load_default_yaml_config():
    cfg = load_experiment_config("experiment/configs/default.yaml")
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.base_height_mm == 10.0
    assert cfg.delta_max_pct == 0.30
    assert cfg.response_timeout_s == 30.0
    assert cfg.practice_voice_feedback is True
    assert cfg.ideal_finger_speed_mm_s == 100.0
    assert cfg.ideal_speed_tolerance_pct == 0.30
    assert cfg.record_main_trace is True
    assert cfg.mode == "constant_stimuli"
    # The briefing: six real levels at +-10/20/30 (odd n drops 0%), no break
    # screens, 16 practice trials passed at 12, spoken feedback, masking noise
    # (white since 12 Dec; brown, the September spec, is still selectable).
    assert cfg.n_levels == 7
    assert cfg.break_every_n_trials == 0
    assert cfg.n_practice_trials == 16
    assert cfg.practice_pass_fraction == 0.75
    assert cfg.practice_spoken_feedback is True
    assert cfg.masking_noise is True
    assert cfg.masking_noise_type == "white"
    assert cfg.dominant_hand == ""


def test_masking_noise_type_defaults_to_white_and_is_validated():
    assert ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0).masking_noise_type == "white"
    brown = ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, masking_noise_type="brown")
    assert brown.masking_noise_type == "brown"
    with pytest.raises(ValueError, match="masking_noise_type"):
        ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, masking_noise_type="pink")


def test_dominant_hand_is_validated():
    ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, dominant_hand="left")
    with pytest.raises(ValueError):
        ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, dominant_hand="both")
    with pytest.raises(ValueError):
        ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, masking_noise_volume=1.5)


def test_non_positive_response_timeout_rejected():
    with pytest.raises(ValueError):
        ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, response_timeout_s=0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"ideal_finger_speed_mm_s": 0},
        {"ideal_speed_tolerance_pct": -0.1},
        {"ideal_speed_tolerance_pct": 1.0},
    ],
)
def test_invalid_practice_speed_config_rejected(overrides):
    values = {"base_height_mm": 10.0, "bar_width_mm": 10.0, **overrides}
    with pytest.raises(ValueError):
        ExperimentConfig(**values)


def test_the_removed_staircase_pilot_is_refused_and_its_old_settings_are_ignored(tmp_path):
    old = tmp_path / "last_used.yaml"
    old.write_text(
        "base_height_mm: 100.0\nbar_width_mm: 20.0\nstaircase_dh_start_pct: 2.0\nstaircase_n_reversals: 12\n"
    )
    cfg = load_experiment_config(old)  # a config the GUI saved before the removal still loads
    assert cfg.mode == "constant_stimuli" and cfg.bar_width_mm == 20.0
    pilot = tmp_path / "pilot.yaml"
    pilot.write_text("base_height_mm: 100.0\nbar_width_mm: 20.0\nmode: staircase_pilot\n")
    with pytest.raises(ValueError, match="staircase_pilot.*removed"):
        load_experiment_config(pilot)


def test_unknown_config_key_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("base_height_mm: 10.0\nbar_width_mm: 10.0\ntypo_field: 1\n")
    with pytest.raises(ValueError):
        load_experiment_config(bad)


def test_changing_yaml_changes_config_with_zero_code_edits(tmp_path):
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "base_height_mm: 20.0\nbar_width_mm: 5.0\ninter_bar_gap_mm: 6.0\n"
        "delta_max_pct: 0.15\nn_levels: 4\ntrials_per_level: 20\n"
    )
    cfg = load_experiment_config(custom)
    assert cfg.base_height_mm == 20.0
    assert cfg.delta_max_pct == 0.15
    assert cfg.n_levels == 4
    assert cfg.trials_per_level == 20


def test_the_watchdog_setting_defaults_reaches_the_config_snapshot_and_is_validated(tmp_path):
    cfg = load_experiment_config(DEFAULT_CONFIG)
    assert cfg.signal_watchdog_ms == 100.0
    snapshot = tmp_path / "config.json"
    write_config_snapshot(cfg, snapshot)
    assert json.loads(snapshot.read_text())["signal_watchdog_ms"] == 100.0
    with pytest.raises(ValueError):
        ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, signal_watchdog_ms=0)


def test_the_removed_render_mode_settings_are_ignored_in_a_saved_config(tmp_path):
    old = tmp_path / "last_used.yaml"
    old.write_text(
        "base_height_mm: 100.0\nbar_width_mm: 20.0\nrender_mode: predictive\npredict_window_samples: 3\n"
        "predict_horizon_factor: 1.5\npredict_horizon_max_ms: 25.0\npredict_min_speed_mm_s: 5.0\n"
        "latency_compensation_ms: 0.0\n"
    )
    cfg = load_experiment_config(old)  # a config the GUI saved before the removal still loads
    assert cfg.bar_width_mm == 20.0 and not hasattr(cfg, "render_mode")


# --- force sensor ------------------------------------------------------------------------------


def test_the_force_sensor_is_off_by_default_with_the_lab_card_settings():
    cfg = load_experiment_config(DEFAULT_CONFIG)
    assert cfg.force_sensor is False and cfg.force_fake is False
    assert (cfg.force_cal_file, cfg.force_device, cfg.force_first_channel) == ("FT05411.cal", "Dev1", 0)
    assert (cfg.force_terminal, cfg.force_range_v, cfg.force_zero_s) == ("diff", 10.0, 3.0)


def test_the_force_sensor_needs_the_trace():
    ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, force_sensor=True)
    with pytest.raises(ValueError, match="record_main_trace"):
        ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, force_sensor=True, record_main_trace=False)
    ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, record_main_trace=False)  # no sensor: no trace needed


@pytest.mark.parametrize(
    "bad",
    [
        {"force_terminal": "differential"},
        {"force_first_channel": -1},
        {"force_range_v": 0.0},
        {"force_zero_s": 0.4},  # shorter than the quiet stretch the zero is taken from
    ],
)
def test_the_force_card_settings_are_validated(bad):
    with pytest.raises(ValueError):
        ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, **bad)


def test_the_force_settings_agree_with_the_reader_and_the_zero():
    from experiment import config, force_daq, force_measure

    assert set(config.FORCE_TERMINALS) == set(force_daq._TERMINAL_NAMES)
    assert config.FORCE_QUIET_WINDOW_S == force_measure.QUIET_WINDOW_S


# --- Haptuator pulse pattern (sent to the ESP32; firmware/esp32_cue) -----------------------------------------------

FIRMWARE = "firmware/esp32_cue/esp32_cue.ino"


def cue_config(**overrides) -> ExperimentConfig:
    return ExperimentConfig(base_height_mm=10.0, bar_width_mm=10.0, **overrides)


def test_the_cue_pattern_defaults_are_the_firmwares_built_in_pattern():
    import re
    from pathlib import Path

    cfg = cue_config()
    defaults = (
        cfg.cue_frequency_hz,
        cfg.cue_pulse_count,
        cfg.cue_pulse_ms,
        cfg.cue_gap_ms,
        cfg.cue_amplitude,
        cfg.cue_decay_ms,
    )
    assert defaults == (200.0, 2, 25.0, 30.0, 0.295, 0.0)  # the constants the firmware had before the PATTERN line
    sketch = Path(FIRMWARE).read_text()
    built_in = re.search(r"DEFAULT_PATTERN = \{([^}]*)\}", sketch).group(1)
    assert tuple(float(value.strip().rstrip("f")) for value in built_in.split(",")) == defaults


def test_the_cue_pattern_limits_match_the_firmware():
    import re
    from pathlib import Path

    from experiment import config

    sketch = Path(FIRMWARE).read_text()

    def constant(name: str) -> float:
        return float(re.search(rf"\b{name} = ([0-9.]+)f?;", sketch).group(1))

    assert config.CUE_FREQUENCY_RANGE_HZ == (constant("MIN_FREQUENCY_HZ"), constant("MAX_FREQUENCY_HZ"))
    assert config.CUE_PULSE_COUNT_RANGE == (1, constant("MAX_PULSE_COUNT"))
    assert config.CUE_RAMP_MS == constant("RAMP_MS")
    assert config.CUE_PULSE_MS_RANGE == (2 * constant("RAMP_MS"), constant("MAX_PULSE_MS"))
    assert config.CUE_GAP_MS_RANGE == (0.0, constant("MAX_GAP_MS"))
    assert config.CUE_PATTERN_MAX_MS == constant("MAX_PATTERN_MS")
    assert config.CUE_DECAY_MS_RANGE == (constant("MIN_DECAY_MS"), constant("MAX_DECAY_MS"))
    assert config.CUE_AMPLITUDE_MAX == constant("AMPLITUDE_MAX") == 0.3


def test_the_default_yaml_lists_the_cue_pattern():
    import yaml

    with open(DEFAULT_CONFIG) as handle:
        raw = yaml.safe_load(handle)
    keys = ("cue_frequency_hz", "cue_pulse_count", "cue_pulse_ms", "cue_gap_ms", "cue_amplitude")
    assert tuple(raw[key] for key in keys) == (200.0, 2, 25.0, 30.0, 0.295)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"cue_frequency_hz": 89.9}, "cue_frequency_hz"),
        ({"cue_frequency_hz": 1000.1}, "cue_frequency_hz"),
        ({"cue_frequency_hz": float("nan")}, "cue_frequency_hz"),
        ({"cue_pulse_count": 0}, "cue_pulse_count"),
        ({"cue_pulse_count": 5}, "cue_pulse_count"),
        ({"cue_pulse_count": 2.0}, "cue_pulse_count"),
        ({"cue_pulse_count": True}, "cue_pulse_count"),
        ({"cue_pulse_ms": 9.9}, "cue_pulse_ms"),
        ({"cue_pulse_ms": 100.1}, "cue_pulse_ms"),
        ({"cue_gap_ms": -0.1}, "cue_gap_ms"),
        ({"cue_gap_ms": 100.1}, "cue_gap_ms"),
        ({"cue_amplitude": 0.0}, "cue_amplitude"),
        ({"cue_amplitude": 0.31}, "cue_amplitude"),
        # Longer than the firmware's buffer, even with a long enough interval.
        ({"cue_pulse_count": 4, "cue_pulse_ms": 100.0, "cue_gap_ms": 100.0, "cue_min_interval_ms": 1000.0}, "250"),
    ],
)
def test_the_cue_pattern_ranges_are_checked(bad, message):
    with pytest.raises(ValueError, match=message):
        cue_config(**bad)


def test_the_cue_pattern_limits_themselves_are_accepted():
    cue_config(cue_frequency_hz=90.0, cue_pulse_ms=10.0, cue_amplitude=0.2)
    cue_config(cue_frequency_hz=1000.0, cue_pulse_count=1, cue_pulse_ms=99.0, cue_gap_ms=100.0)  # gap unused
    cue_config(cue_pulse_count=4, cue_pulse_ms=40.0, cue_gap_ms=30.0, cue_min_interval_ms=300.0)  # 250 ms exactly


def test_the_cue_pattern_must_end_before_the_next_can_start():
    with pytest.raises(ValueError, match="shorter than cue_min_interval_ms"):
        cue_config(cue_pulse_count=3)  # 3 x 25 + 2 x 30 = 135 ms, against 100 ms
    with pytest.raises(ValueError, match="lasts 100 ms"):
        cue_config(cue_pulse_ms=35.0)  # 2 x 35 + 30 = 100 ms: not shorter
    cue_config(cue_pulse_count=3, cue_min_interval_ms=150.0)



def test_the_two_cue_shapes_are_valid_and_the_first_is_the_design_files():
    from dataclasses import replace

    from experiment.config import CUE_SHAPES

    assert list(CUE_SHAPES)[:2] == ["pulses", "click"]
    assert list(CUE_SHAPES)[2:] == [f"P{n}" for n in range(1, 16)]  # BarTopCues (30 Dec)
    for values in CUE_SHAPES.values():
        replace(cue_config(), **values)  # passes validation, incl. shorter than cue_min_interval_ms
    cfg = cue_config()
    assert {key: getattr(cfg, key) for key in CUE_SHAPES["pulses"]} == CUE_SHAPES["pulses"]
    # The other ESP32 sketch: 150 Hz, 40 ms, 13 ms decay, 5000 of 32767 (0.15).
    assert CUE_SHAPES["click"]["cue_decay_ms"] == 13.0
    assert round(5000 / 32767, 2) == CUE_SHAPES["click"]["cue_amplitude"]


def test_cue_decay_ms_is_zero_or_in_range():
    import pytest
    from dataclasses import replace

    for bad in (-1.0, 0.5, 101.0):
        with pytest.raises(ValueError, match="cue_decay_ms"):
            replace(cue_config(), cue_decay_ms=bad)
