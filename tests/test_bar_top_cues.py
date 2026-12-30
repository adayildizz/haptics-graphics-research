"""BarTopCues (firmware/BarTopCues, 30 Dec): the PC picks one of its 15 cues with "P <n>" and its level with "V <v>".

The replies below are the firmware's own, from compiling it on the PC with stand-ins for the ESP32's headers."""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from pathlib import Path

import pytest

from experiment.config import CUE_PRESETS, ExperimentConfig, load_experiment_config
from experiment.cue_link import (
    PATTERN_CONFIRMED,
    PATTERN_ERROR,
    PATTERN_IGNORED,
    CuePattern,
    CuePreset,
    cue_setup_for,
    is_firmware_line,
    is_pattern_reply,
    set_pattern,
)
from experiment.trial_render import cue_lockout_ms

REPO_ROOT = Path(__file__).resolve().parent.parent
SKETCH = REPO_ROOT / "firmware" / "BarTopCues" / "BarTopCues.ino"
SESSION_CONFIG = REPO_ROOT / "experiment" / "configs" / "session.yaml"

STATUS_P4 = "P4 Sharp click | 300 Hz | linear fall | 1 x 10 ms | requested 0.200 Vrms | est 0.200 Vrms / 0.451 Vpk"
STATUS_P4_LIMITED = (
    "P4 Sharp click | 300 Hz | linear fall | 1 x 10 ms | requested 0.600 Vrms | est 0.237 Vrms / 0.535 Vpk LIMITED"
)


def status_reply(data: bytes, state={"p": 4, "v": 0.2}) -> str:
    """BarTopCues' answer to a P or V line: its status line."""
    op, value = data.decode("ascii").split()
    if op == "P":
        state["p"] = int(value)
    else:
        state["v"] = float(value)
    name, hz, ms, count, gap = CUE_PRESETS[state["p"] - 1]
    return f"P{state['p']} {name} | {hz:g} Hz | x | {count} x {ms:g} ms | requested {state['v']:.3f} Vrms | est 0.1 Vrms / 0.4 Vpk"


class Transport:
    reads_replies = True

    def __init__(self, reply=status_reply) -> None:
        self.written: list[bytes] = []
        self.reply = reply
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        self._connected = True

    async def write(self, data: bytes) -> None:
        self.written.append(data)

    async def send_pattern(self, data: bytes, reply_timeout_s: float) -> str | None:
        self.written.append(data)
        return self.reply(data) if callable(self.reply) else self.reply

    async def disconnect(self) -> None:
        self._connected = False


def test_the_cue_table_is_the_firmwares():
    text = SKETCH.read_text()
    block = text[text.index("const Cue presets[] = {") : text.index("};", text.index("const Cue presets[]"))]
    rows = re.findall(r'\{"([^"]+)",\s*\w+,\s*([\d.]+),\s*([\d.]+),\s*(\d+),\s*([\d.]+),\s*[\d.]+\}', block)
    assert [(name, float(hz), float(on), int(count), float(gap)) for name, hz, on, count, gap in rows] == list(
        CUE_PRESETS
    )
    assert "MAX_RMS_V = 0.60" in text  # the level limit the PC checks too (config.CUE_LEVEL_MAX_VRMS)


def test_the_preset_lines_and_texts():
    preset = CuePreset(4, 0.2)
    assert preset.lines == ("P 4", "V 0.2") and preset.line == "P 4 / V 0.2"
    assert preset.short() == "P4 Sharp click (300 Hz, 10 ms), 0.2 V rms"
    assert CuePreset(10, 0.35).short() == "P10 Double click (300 Hz, 2 x 10 ms), 0.35 V rms"
    assert [CuePreset(n, 0.2).total_ms for n in (1, 4, 10, 11, 12, 13)] == [40, 10, 50, 70, 80, 150]
    for bad in ((0, 0.2), (16, 0.2), (4, 0.0), (4, 0.61)):
        with pytest.raises(ValueError):
            CuePreset(*bad)


def test_the_settings_pick_the_preset_or_the_pattern_line():
    cfg = load_experiment_config(SESSION_CONFIG)
    assert (cfg.cue_preset, cfg.cue_level_vrms) == (4, 0.2)  # the design file: BarTopCues' start-up cue and level
    assert cue_setup_for(cfg) == CuePreset(4, 0.2)
    assert isinstance(cue_setup_for(replace(cfg, cue_preset=0)), CuePattern)
    assert ExperimentConfig.__dataclass_fields__["cue_preset"].default == 0  # older snapshots: the PATTERN line
    for bad in ({"cue_preset": 16}, {"cue_preset": -1}, {"cue_preset": True}, {"cue_level_vrms": 0.0},
                {"cue_level_vrms": 0.61}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            replace(cfg, **bad)


def test_the_box_lockout_follows_the_picked_cue():
    cfg = load_experiment_config(SESSION_CONFIG)
    rest, least = cfg.cue_box_rest_ms, cfg.cue_min_interval_ms
    assert cue_lockout_ms(replace(cfg, cue_preset=13)) == 150 + rest  # Impact, the longest
    assert cue_lockout_ms(replace(cfg, cue_preset=14)) == 100 + rest
    assert cue_lockout_ms(replace(cfg, cue_preset=4)) == max(10 + rest, least)
    assert cue_lockout_ms(replace(cfg, cue_preset=0)) == max(80 + rest, least)  # the PATTERN line's 2 x 25 + 30


def test_the_firmwares_replies_are_read():
    preset = CuePreset(4, 0.2)
    assert preset.parse_reply(STATUS_P4, 1).state == PATTERN_CONFIRMED
    assert not preset.parse_reply(STATUS_P4, 1).limited
    limited = CuePreset(4, 0.6).parse_reply(STATUS_P4_LIMITED, 1)
    assert limited.confirmed and limited.limited
    assert preset.parse_reply(STATUS_P4_LIMITED, 0).confirmed  # after P only the cue is checked; V comes next
    assert preset.parse_reply(STATUS_P4_LIMITED, 1).state == PATTERN_ERROR  # another level
    assert CuePreset(5, 0.2).parse_reply(STATUS_P4, 0).state == PATTERN_ERROR  # another cue
    assert preset.parse_reply("ERROR use V 0 to V 0.60. Level unchanged.", 1).state == PATTERN_ERROR
    assert preset.parse_reply('ignored (usb): "P 4"', 0).state == PATTERN_IGNORED  # firmware/esp32_cue
    assert preset.parse_reply(None, 0).state == "no reply"
    for line in (STATUS_P4, "ERROR use P 1 to P 15.", "Unknown command. Send LIST.", "PATTERN ERROR invalid parameters"):
        assert is_pattern_reply(line)
    assert not is_pattern_reply("ENTER_LEFT at 0 us via usb | P4 Sharp click 300 Hz | est 0.200 Vrms 0.451 Vpk")
    # Found on a USB port: its answer to PING, its start-up line or its status.
    for line in ("ERROR use P 1 to P 15.", "Ready. Send LIST. Floating GAIN 9 dB, peak limit 0.60 V, 1 dB margin.",
                 STATUS_P4):
        assert is_firmware_line(line)


def test_the_cue_then_the_level_are_sent_and_confirmed():
    transport = Transport()
    status = asyncio.run(set_pattern(transport, CuePreset(13, 0.3)))
    assert transport.written == [b"P 13\n", b"V 0.3\n"]
    assert status.confirmed and status.detail.startswith("P13 Impact")
    refused = Transport(reply="ERROR use P 1 to P 15.")
    status = asyncio.run(set_pattern(refused, CuePreset(13, 0.3)))
    assert refused.written == [b"P 13\n"] and status.state == PATTERN_ERROR  # stops at the first refusal


def test_the_launcher_offers_the_fifteen_cues():
    from experiment import lab
    from experiment.start import cue_shape_name, session_config

    assert list(lab.CUE_SHAPE_LABELS)[:15] == [f"P{n}" for n in range(1, 16)]
    assert lab.CUE_SHAPE_LABELS["P12"] == "P12 Lab double (200 Hz, 2 × 25 ms)"
    assert lab.CUE_SHAPE_LABELS["pulses"].endswith("eski firmware")
    cfg = session_config(SESSION_CONFIG, "P03", "cue", "right", None, "P13")
    assert (cfg.cue_preset, cue_shape_name(cfg)) == (13, "P13")
    assert "Titreşim: P13 Impact, P 13 / V 0.2" in lab.design_summary(cfg)
    old = session_config(SESSION_CONFIG, "P03", "cue", "right", None, "click")
    assert old.cue_preset == 0 and cue_shape_name(old) == "click"
