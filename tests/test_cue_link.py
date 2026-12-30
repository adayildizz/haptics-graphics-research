"""The Haptuator cue: the link against fake transports (USB, Bluetooth), and the trial loop sending top-edge cues."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import threading
import time
import types
from dataclasses import replace
from pathlib import Path

import pytest
from render_harness import polyline, run_scripted_trial

from experiment import data_logger
from experiment import main as main_module
from experiment import trial_render
from experiment.calibration import make_configured_ir_frame_calibration
from experiment.config import ExperimentConfig, load_experiment_config
from experiment.constant_stimuli import TrialSpec
from experiment import cue_link as cue_link_module
from experiment.cue_link import (
    PATTERN_CONFIRMED,
    PATTERN_ERROR,
    PATTERN_IGNORED,
    PATTERN_NO_REPLY,
    PATTERN_NOT_SENT,
    PATTERN_UNCHECKED,
    TRY_CANDIDATES,
    BleakTransport,
    CueLink,
    CuePattern,
    CueRecord,
    PatternStatus,
    SerialTransport,
    find_esp32_port,
    message_for,
    parse_pattern_reply,
    parse_try_args,
    set_pattern,
    transport_for,
    try_patterns,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "experiment" / "configs" / "default.yaml"
CALIBRATION = make_configured_ir_frame_calibration((1920, 1080))
# Left bar (reference, 10 mm): x 67-77 mm, top edge at y = 135 mm. Right bar (12 mm): x 117-127 mm, top at 133 mm.
SPEC = TrialSpec(level_pct=0.2, comparison_height_mm=12.0, reference_height_mm=10.0, reference_side="left")
DEFAULT_PATTERN = CuePattern(200.0, 2, 25.0, 30.0, 0.295)  # ~3.0 V peak to peak (30 Dec)
DEFAULT_LINE = b"PATTERN 200 2 25 30 0.295\n"


def firmware_reply(data: bytes) -> str:
    """What the new firmware answers to a valid PATTERN line: "PATTERN OK <values> (<total> ms)"."""
    values = data.decode("ascii").split()[1:]
    _, count, pulse, gap, _ = (float(value) for value in values)
    return f"PATTERN OK {' '.join(values)} ({count * pulse + (count - 1) * gap:g} ms)"


class FakeTransport:
    """Stands in for a link: counts connections and keeps what is written, PATTERN lines included, in order.

    ``reply`` answers a PATTERN line: by default as the new firmware does; None for no answer (old firmware).
    """

    reads_replies = True

    def __init__(
        self,
        fail_connects: int = 0,
        fail_writes: int = 0,
        write_delay_s: float = 0.0,
        reply=firmware_reply,
        pattern_delay_s: float = 0.0,
    ) -> None:
        self.connects = 0
        self.written: list[bytes] = []
        self.fail_connects = fail_connects
        self.fail_writes = fail_writes
        self.write_delay_s = write_delay_s
        self.reply = reply
        self.pattern_delay_s = pattern_delay_s
        self.disconnected = False
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        self.connects += 1
        if self.connects <= self.fail_connects:
            raise ConnectionError("no device")
        self._connected = True

    async def write(self, data: bytes) -> None:
        if self.write_delay_s:
            await asyncio.sleep(self.write_delay_s)
        if self.fail_writes:
            self.fail_writes -= 1
            self._connected = False
            raise OSError("link lost")
        self.written.append(data)

    async def send_pattern(self, data: bytes, reply_timeout_s: float) -> str | None:
        if self.pattern_delay_s:
            await asyncio.sleep(self.pattern_delay_s)
        self.written.append(data)
        return self.reply(data) if callable(self.reply) else self.reply

    async def disconnect(self) -> None:
        self._connected = False
        self.disconnected = True


class FakeLink:
    """Stands in for the CueLink in a trial: every message counts as written at once."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self._records: list[CueRecord] = []

    def send(self, message: str, now_s: float) -> None:
        self.sent.append(message)
        self._records.append(CueRecord(message, now_s, now_s, now_s))

    def flush(self, timeout_s: float = 1.0) -> bool:
        return True

    def drain(self) -> list[CueRecord]:
        records, self._records = self._records, []
        return records


class FakeSerial:
    """Stands in for pyserial's Serial: keeps its settings at open, what is written, and input-buffer resets.

    ``answers`` maps a written line to the bytes the ESP32 sends back; ``stale`` is waiting before anything is written.
    """

    answers: dict[bytes, bytes] = {}
    stale = b""

    def __init__(self, opened: list) -> None:
        self._opened = opened
        self.port = None
        self.baudrate = None
        self.timeout = None
        self.write_timeout = None
        self.dtr = True  # pyserial's defaults
        self.rts = True
        self.is_open = False
        self.lines_at_open: tuple[bool, bool] | None = None
        self.written: list[bytes] = []
        self.input_resets = 0
        self._input = b""

    def open(self) -> None:
        self.lines_at_open = (self.dtr, self.rts)
        self.is_open = True
        self._input = self.stale
        self._opened.append(self)

    def write(self, data: bytes) -> int:
        self.written.append(data)
        self._input += self.answers.get(data, b"")
        return len(data)

    def reset_input_buffer(self) -> None:
        self.input_resets += 1
        self._input = b""

    @property
    def in_waiting(self) -> int:
        return len(self._input)

    def read(self, size: int = 1) -> bytes:
        data, self._input = self._input[:size], self._input[size:]
        return data

    def close(self) -> None:
        self.is_open = False


def fake_pyserial(monkeypatch, ports) -> list[FakeSerial]:
    """Install a fake ``serial`` package listing ``ports``; returns the ports it opens, in order."""
    opened: list[FakeSerial] = []
    serial_module = types.ModuleType("serial")
    tools_module = types.ModuleType("serial.tools")
    list_ports_module = types.ModuleType("serial.tools.list_ports")
    serial_module.Serial = lambda: FakeSerial(opened)
    list_ports_module.comports = lambda: ports
    tools_module.list_ports = list_ports_module
    serial_module.tools = tools_module
    monkeypatch.setitem(sys.modules, "serial", serial_module)
    monkeypatch.setitem(sys.modules, "serial.tools", tools_module)
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", list_ports_module)
    return opened


def port(device: str, vid: int | None):
    return types.SimpleNamespace(device=device, vid=vid)


def wait_until(condition, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


@pytest.fixture
def make_link():
    links: list[CueLink] = []

    def make(transport: FakeTransport, **kwargs) -> CueLink:
        link = CueLink(transport, retry_s=0.01, **kwargs).start()
        links.append(link)
        return link

    yield make
    for link in links:
        link.close()


def config(**overrides) -> ExperimentConfig:
    return replace(load_experiment_config(CONFIG_PATH), **overrides)


def test_messages_name_the_direction_and_the_bar():
    assert message_for("left", "entering") == "ENTER_LEFT"
    assert message_for("left", "leaving") == "EXIT_LEFT"
    assert message_for("right", "entering") == "ENTER_RIGHT"
    assert message_for("right", "leaving") == "EXIT_RIGHT"


def test_a_message_goes_out_as_one_text_line(make_link):
    transport = FakeTransport()
    link = make_link(transport)
    assert link.wait_connected(2.0)
    link.send("EXIT_LEFT", time.perf_counter())
    assert link.flush(2.0)
    (record,) = link.drain()
    assert transport.written == [b"EXIT_LEFT\n"]
    assert record.message == "EXIT_LEFT" and record.error is None
    assert record.queued_s <= record.write_start_s <= record.write_end_s


def test_a_message_while_not_connected_is_recorded_and_never_sent_later(make_link):
    transport = FakeTransport(fail_connects=10**6)
    link = make_link(transport)
    link.send("ENTER_RIGHT", 1.0)
    (record,) = link.drain()
    assert record.error == "not connected" and record.write_start_s is None
    wait_until(lambda: transport.connects >= 2)  # it keeps trying in the background
    assert link.last_error.startswith("connect failed")
    assert transport.written == []


def test_after_a_failed_write_the_link_connects_again(make_link):
    transport = FakeTransport(fail_writes=1)
    link = make_link(transport)
    assert link.wait_connected(2.0)
    link.send("ENTER_LEFT", time.perf_counter())
    assert link.flush(2.0)
    (failed,) = link.drain()
    assert failed.error.startswith("write failed")
    wait_until(lambda: transport.connects == 2 and link.connected)
    link.send("EXIT_LEFT", time.perf_counter())
    assert link.flush(2.0)
    assert [record.error for record in link.drain()] == [None]
    assert transport.written == [b"EXIT_LEFT\n"]


def test_a_message_that_waits_too_long_is_dropped_not_sent_late(make_link):
    transport = FakeTransport(write_delay_s=0.15)
    link = make_link(transport, max_age_s=0.1)
    assert link.wait_connected(2.0)
    link.send("ENTER_LEFT", time.perf_counter())
    link.send("EXIT_LEFT", time.perf_counter())  # waits behind the first, slow write
    assert link.flush(2.0)
    assert [(r.message, r.error) for r in link.drain()] == [("ENTER_LEFT", None), ("EXIT_LEFT", "too late")]
    assert transport.written == [b"ENTER_LEFT\n"]


def test_close_stops_the_thread_and_disconnects():
    transport = FakeTransport()
    link = CueLink(transport, retry_s=0.01).start()
    assert link.wait_connected(2.0)
    link.close()
    assert not any(t.name == "cue-link" and t.is_alive() for t in threading.enumerate())
    assert transport.disconnected
    link.send("EXIT_LEFT", 1.0)
    assert link.drain()[0].error == "not connected"


def test_auto_finds_the_esp32_among_the_serial_ports():
    ports = [port("COM3", 0x8087), port("COM7", 0x303A), port("COM9", None)]  # e.g. a Bluetooth modem, the ESP32
    assert find_esp32_port(ports, probe=lambda name: pytest.fail("the C3 needs no probe")) == "COM7"
    with pytest.raises(ConnectionError, match=r"no ESP32 found on USB \(tried: COM3\)"):
        find_esp32_port([port("COM3", 0x8087)], probe=lambda name: False)
    with pytest.raises(ConnectionError, match="no USB serial port at all"):
        find_esp32_port([port("COM1", None)], probe=lambda name: False)


def test_auto_finds_a_board_with_a_usb_serial_chip_by_asking_the_firmware():
    asked = []

    def probe(name):
        asked.append(name)
        return name == "COM5"

    ports = [port("COM9", None), port("COM3", 0x8087), port("COM5", 0x1A86)]  # COM5: a CH340 board
    assert find_esp32_port(ports, probe=probe) == "COM5"
    assert asked == ["COM5"]  # known chips are asked first; ports without a USB ID never
    assert find_esp32_port([port("COM3", 0x8087), port("COM4", 0x2341)], probe=lambda n: n == "COM4") == "COM4"
    # no answer (e.g. the board was still restarting), but one CP210x board is plugged in: use it
    assert find_esp32_port([port("COM3", 0x8087), port("COM6", 0x10C4)], probe=lambda n: False) == "COM6"
    with pytest.raises(ConnectionError, match="COM6, COM8"):
        find_esp32_port([port("COM6", 0x10C4), port("COM8", 0x10C4)], probe=lambda n: False)


def test_firmware_lines_are_recognised_for_any_version():
    from experiment.cue_link import is_firmware_line

    assert is_firmware_line('ignored (usb): "PING"')
    assert is_firmware_line("EA-CUE ready on USB and Bluetooth; pattern 200 2 25 30 0.2 (80 ms), until the PC sends PATTERN")
    assert not is_firmware_line("OK")


def test_the_settings_choose_usb_or_bluetooth():
    usb = transport_for("usb", "COM5", "EA-CUE")
    assert isinstance(usb, SerialTransport) and usb.port == "COM5"
    bluetooth = transport_for("bluetooth", "auto", "EA-CUE")
    assert isinstance(bluetooth, BleakTransport) and bluetooth.device_name == "EA-CUE"
    with pytest.raises(ValueError, match="unknown cue connection"):
        transport_for("wifi")


def test_over_usb_a_message_goes_out_as_one_text_line_without_resetting_the_esp32(monkeypatch, make_link):
    opened = fake_pyserial(monkeypatch, [port("COM3", 0x8087), port("COM7", 0x303A)])
    link = make_link(SerialTransport("auto"))
    assert link.wait_connected(2.0)
    link.send("ENTER_RIGHT", time.perf_counter())
    assert link.flush(2.0)
    assert [record.error for record in link.drain()] == [None]
    (serial_port,) = opened
    assert serial_port.port == "COM7"
    assert serial_port.lines_at_open == (False, False)  # DTR and RTS low from the start: no reset
    assert serial_port.written == [b"ENTER_RIGHT\n"]
    assert serial_port.input_resets == 1  # the ESP32's log line is discarded, never left to pile up


def test_over_usb_a_named_port_is_used_as_given(monkeypatch, make_link):
    opened = fake_pyserial(monkeypatch, [])  # nothing listed: a named port is not looked up
    link = make_link(SerialTransport("COM5"))
    assert link.wait_connected(2.0)
    assert opened[0].port == "COM5"


def test_without_the_esp32_on_usb_the_link_says_why_and_keeps_trying(monkeypatch, make_link):
    fake_pyserial(monkeypatch, [port("COM3", 0x8087)])
    monkeypatch.setattr(cue_link_module, "PROBE_TIMEOUT_S", 0.1)  # COM3 is asked, and does not answer
    link = make_link(SerialTransport("auto"))
    wait_until(lambda: link.last_error is not None)
    assert "no ESP32 found on USB (tried: COM3)" in link.last_error
    assert not link.connected


def test_a_top_edge_crossing_down_and_up_sends_enter_and_exit(monkeypatch):
    link = FakeLink()
    monkeypatch.setattr(trial_render, "CUE_LINK", link)
    # From 15 mm above the left bar's top edge down into the bar, then back up.
    scenario = dict(path=polyline([(0, 72, 120), (20, 72, 140), (40, 72, 120)], 41), end="left")
    _, attempt, _, _ = run_scripted_trial(config(cue_enabled=True, cue_zone="line"), CALIBRATION, SPEC, scenario)
    assert link.sent == ["ENTER_LEFT", "EXIT_LEFT"]
    crossings = [payload for _, kind, payload in attempt.events if kind == "cue_crossing"]
    assert [(c["bar"], c["direction"], c["outcome"]) for c in crossings] == [
        ("left", "entering", "pulse"),
        ("left", "leaving", "pulse"),
    ]
    sent = [payload for _, kind, payload in attempt.events if kind == "cue_sent"]
    assert [s["message"] for s in sent] == ["ENTER_LEFT", "EXIT_LEFT"]
    assert all(s["write_end_us"] >= s["write_start_us"] >= s["queued_us"] for s in sent)


def test_the_box_cue_plays_enter_while_the_finger_is_in_the_bars_top(monkeypatch):
    link = FakeLink()
    monkeypatch.setattr(trial_render, "CUE_LINK", link)
    # The same path into the left bar and back: by default the cue is the box at the bar's top (the professor, 29 Dec).
    scenario = dict(path=polyline([(0, 72, 120), (20, 72, 140), (40, 72, 120)], 41), end="left")
    _, attempt, _, _ = run_scripted_trial(config(cue_enabled=True), CALIBRATION, SPEC, scenario)
    assert link.sent and set(link.sent) == {"ENTER_LEFT"}
    crossings = [payload for _, kind, payload in attempt.events if kind == "cue_crossing"]
    assert crossings[0]["direction"] == "entering" and crossings[0]["outcome"] == "pulse"


def test_leaving_a_bar_through_its_side_sends_nothing(monkeypatch):
    link = FakeLink()
    monkeypatch.setattr(trial_render, "CUE_LINK", link)
    scenario = dict(path=polyline([(0, 72, 140), (20, 90, 140)], 21), end="left")
    _, attempt, _, _ = run_scripted_trial(config(cue_enabled=True, cue_zone="line"), CALIBRATION, SPEC, scenario)
    assert link.sent == []
    assert not [kind for _, kind, _ in attempt.events if kind.startswith("cue_")]


def test_with_the_cue_off_nothing_is_sent_even_across_the_top_edge(monkeypatch):
    link = FakeLink()
    monkeypatch.setattr(trial_render, "CUE_LINK", link)
    scenario = dict(path=polyline([(0, 72, 120), (20, 72, 140), (40, 72, 120)], 41), end="left")
    _, attempt, _, _ = run_scripted_trial(config(), CALIBRATION, SPEC, scenario)
    assert link.sent == []
    assert not [kind for _, kind, _ in attempt.events if kind.startswith("cue_")]


def test_the_cue_settings_are_checked():
    default = config()
    assert default.cue_enabled is False  # the default config leaves the cue off
    assert (default.cue_connection, default.cue_port) == ("usb", "auto")
    with pytest.raises(ValueError, match="cue_min_interval_ms"):
        config(cue_min_interval_ms=0.0)
    with pytest.raises(ValueError, match="cue_connection"):
        config(cue_connection="wifi")
    with pytest.raises(ValueError, match="cue_port"):
        config(cue_enabled=True, cue_connection="usb", cue_port=" ")
    with pytest.raises(ValueError, match="cue_device_name"):
        config(cue_enabled=True, cue_connection="bluetooth", cue_device_name=" ")
    config(cue_enabled=True, cue_connection="usb", cue_device_name="")  # the Bluetooth name is not needed for USB


def test_main_opens_the_cue_link_names_it_on_the_start_screen_and_closes_it(monkeypatch, tmp_path, capsys):
    from experiment import signal_scheduler, stimulus

    cue_config = tmp_path / "cue.yaml"
    cue_config.write_text(
        CONFIG_PATH.read_text().replace("cue_enabled: false", "cue_enabled: true").replace("cue_preset: 4", "cue_preset: 0")
    )  # the PATTERN line (firmware/esp32_cue); BarTopCues' P and V lines: test_bar_top_cues.py
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr("sys.argv", ["experiment.main", "--config", str(cue_config), "--participant", "T1", "--windowed"])
    monkeypatch.setattr(stimulus, "connect_hardware", lambda _cfg: None)
    monkeypatch.setattr(data_logger, "ensure_data_dir", lambda: tmp_path)
    monkeypatch.setattr(signal_scheduler, "exit_cleanly_on_sigterm", lambda: None)
    transport = FakeTransport()
    asked: list[tuple] = []
    monkeypatch.setattr(cue_link_module, "transport_for", lambda *args: asked.append(args) or transport)
    shown: list[str] = []
    monkeypatch.setattr(main_module, "announce_or_exit", lambda _screen, message, *_a, **_k: shown.append(message) or False)

    assert main_module.run() == 0

    assert asked == [("usb", "auto", "EA-CUE")]  # the default settings: the USB cable, port found automatically
    out = capsys.readouterr().out
    assert "connected over USB (auto)" in out
    assert "Pattern 2 x 25 ms, 30 ms apart, at 200 Hz, amplitude 0.295 (80 ms in all): confirmed by the ESP32" in out
    assert shown[0].endswith("\nCue: connected, pattern 2 x 25 ms at 200 Hz, 0.295 - confirmed.")
    # no signal generator here: the start screen and the console say the session has no EA control
    assert "EA: signal generator NOT CONNECTED" in shown[0] and "NO electroadhesion control" in out
    (snapshot_path,) = tmp_path.rglob("T1_*_config.json")
    assert json.loads(snapshot_path.read_text())["signal_generator_connected"] is False
    assert transport.written == [b"PATTERN 200 2 25 30 0.295\n"]  # the default settings' pattern, sent at connect
    assert transport.connects == 1 and transport.disconnected
    assert not any(t.name == "cue-link" and t.is_alive() for t in threading.enumerate())
    assert trial_render.CUE_LINK is None
    # The session record: the five settings in the config snapshot and the trace, and what became of the pattern.
    (snapshot_path,) = tmp_path.rglob("T1_*_config.json")
    snapshot = json.loads(snapshot_path.read_text())
    assert [snapshot[key] for key in ("cue_frequency_hz", "cue_pulse_count", "cue_pulse_ms", "cue_gap_ms")] == [
        200.0,
        2,
        25.0,
        30.0,
    ]
    assert snapshot["cue_amplitude"] == 0.295
    (logged,) = snapshot["cue_pattern_log"]
    assert (logged["line"], logged["state"]) == ("PATTERN 200 2 25 30 0.295", "confirmed")
    assert logged["detail"] == "PATTERN OK 200 2 25 30 0.295 (80 ms)"
    (trace_path,) = tmp_path.rglob("T1_*_trace.sqlite3")
    with sqlite3.connect(trace_path) as db:
        (value,) = db.execute("SELECT value FROM trace_metadata WHERE key = 'cue_pattern_log'").fetchone()
        (config_json,) = db.execute("SELECT config_json FROM sessions").fetchone()
    assert [entry["state"] for entry in json.loads(value)] == ["confirmed"]
    assert json.loads(config_json)["cue_pulse_ms"] == 25.0


def test_main_says_when_the_esp32_does_not_confirm_the_pattern(monkeypatch, tmp_path, capsys):
    from experiment import signal_scheduler, stimulus

    cue_config = tmp_path / "cue.yaml"
    cue_config.write_text(
        CONFIG_PATH.read_text().replace("cue_enabled: false", "cue_enabled: true").replace("cue_preset: 4", "cue_preset: 0")
    )  # the PATTERN line (firmware/esp32_cue); BarTopCues' P and V lines: test_bar_top_cues.py
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr("sys.argv", ["experiment.main", "--config", str(cue_config), "--participant", "T2", "--windowed"])
    monkeypatch.setattr(stimulus, "connect_hardware", lambda _cfg: None)
    monkeypatch.setattr(data_logger, "ensure_data_dir", lambda: tmp_path)
    monkeypatch.setattr(signal_scheduler, "exit_cleanly_on_sigterm", lambda: None)
    transport = FakeTransport(reply=None)  # old firmware: no answer
    monkeypatch.setattr(cue_link_module, "transport_for", lambda *args: transport)
    shown: list[str] = []
    monkeypatch.setattr(main_module, "announce_or_exit", lambda _screen, message, *_a, **_k: shown.append(message) or False)

    assert main_module.run() == 0

    out = capsys.readouterr().out
    assert "NOT confirmed: no reply (old firmware?); the ESP32 then plays its built-in pattern" in out
    assert "WARNING: the Haptuator cue pattern is not confirmed (PATTERN 200 2 25 30 0.295)" in out
    assert shown[0].endswith("Cue: connected, pattern 2 x 25 ms at 200 Hz, 0.295 - NOT confirmed (old firmware?).")
    (snapshot_path,) = tmp_path.rglob("T2_*_config.json")
    assert [entry["state"] for entry in json.loads(snapshot_path.read_text())["cue_pattern_log"]] == ["no reply"]


def test_main_sends_bar_top_cues_preset_and_warns_when_it_is_limited(monkeypatch, tmp_path, capsys):
    from experiment import signal_scheduler, stimulus

    cue_config = tmp_path / "cue.yaml"
    cue_config.write_text(CONFIG_PATH.read_text().replace("cue_enabled: false", "cue_enabled: true"))
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr("sys.argv", ["experiment.main", "--config", str(cue_config), "--participant", "T3", "--windowed"])
    monkeypatch.setattr(stimulus, "connect_hardware", lambda _cfg: None)
    monkeypatch.setattr(data_logger, "ensure_data_dir", lambda: tmp_path)
    monkeypatch.setattr(signal_scheduler, "exit_cleanly_on_sigterm", lambda: None)
    limited = "P4 Sharp click | 300 Hz | linear fall | 1 x 10 ms | requested 0.200 Vrms | est 0.150 Vrms / 0.535 Vpk LIMITED"
    transport = FakeTransport(reply=lambda data: limited)  # BarTopCues' status line, below its peak limit
    monkeypatch.setattr(cue_link_module, "transport_for", lambda *args: transport)
    shown: list[str] = []
    monkeypatch.setattr(main_module, "announce_or_exit", lambda _screen, message, *_a, **_k: shown.append(message) or False)

    assert main_module.run() == 0

    assert transport.written[:2] == [b"P 4\n", b"V 0.2\n"]  # never a PATTERN line
    out = capsys.readouterr().out
    assert "Pattern BarTopCues P4 Sharp click (300 Hz, 10 ms), 0.2 V rms (10 ms in all): confirmed" in out
    assert "WARNING: the ESP32 plays the cue lower than asked" in out
    assert "Cue: connected, pattern P4 Sharp click (300 Hz, 10 ms), 0.2 V rms - confirmed. LIMITED" in shown[0]
    (snapshot_path,) = tmp_path.rglob("T3_*_config.json")
    (logged,) = json.loads(snapshot_path.read_text())["cue_pattern_log"]
    assert logged["line"] == "P 4 / V 0.2" and logged["state"] == "confirmed"


# --- The pulse pattern, set from the PC -------------------------------------------------------------------------


def test_the_pattern_line_carries_the_five_values_in_order():
    assert DEFAULT_PATTERN.line == "PATTERN 200 2 25 30 0.295"
    assert CuePattern(150.5, 1, 40.0, 0.0, 0.125).line == "PATTERN 150.5 1 40 0 0.125"
    assert DEFAULT_PATTERN.total_ms == 80.0 and CuePattern(150.0, 1, 40.0, 0.0, 0.2).total_ms == 40.0
    assert DEFAULT_PATTERN.short() == "2 x 25 ms at 200 Hz, 0.295"
    assert DEFAULT_PATTERN.long() == "2 x 25 ms, 30 ms apart, at 200 Hz, amplitude 0.295 (80 ms in all)"
    assert CuePattern(150.0, 1, 40.0, 0.0, 0.2).long() == "1 x 40 ms at 150 Hz, amplitude 0.2 (40 ms in all)"
    assert CuePattern.from_config(config()) == DEFAULT_PATTERN  # the default settings: the firmware's built-in one
    with pytest.raises(ValueError, match="cue_frequency_hz"):  # the same limits as the config, from one place
        CuePattern(50.0, 2, 25.0, 30.0, 0.2)


def test_a_pattern_goes_out_first_on_every_connection(make_link):
    transport = FakeTransport(fail_writes=1)
    link = make_link(transport, pattern=DEFAULT_PATTERN)
    assert link.wait_connected(2.0)
    assert link.pattern_status == PatternStatus(PATTERN_CONFIRMED, "PATTERN OK 200 2 25 30 0.295 (80 ms)")
    assert transport.written == [DEFAULT_LINE]
    link.send("ENTER_LEFT", time.perf_counter())  # this write fails, and the link connects again
    assert link.flush(2.0)
    wait_until(lambda: transport.connects == 2 and link.connected)
    link.send("EXIT_LEFT", time.perf_counter())
    assert link.flush(2.0)
    assert transport.written == [DEFAULT_LINE, DEFAULT_LINE, b"EXIT_LEFT\n"]
    log = link.pattern_log()
    assert [(entry["line"], entry["state"]) for entry in log] == [("PATTERN 200 2 25 30 0.295", "confirmed")] * 2
    assert log[0]["at_s"] <= log[1]["at_s"]


def test_no_message_goes_ahead_of_the_pattern_and_sending_never_waits_for_it(make_link):
    transport = FakeTransport(pattern_delay_s=0.3)
    link = make_link(transport, pattern=DEFAULT_PATTERN)
    wait_until(lambda: transport.connects == 1)
    assert not link.connected and link.pattern_status.state == PATTERN_NOT_SENT
    start = time.perf_counter()
    link.send("ENTER_LEFT", start)
    assert time.perf_counter() - start < 0.05
    assert [(r.message, r.error) for r in link.drain()] == [("ENTER_LEFT", "not connected")]
    assert link.wait_connected(2.0)
    assert transport.written == [DEFAULT_LINE]


def test_a_pattern_the_esp32_does_not_confirm_does_not_stop_the_cue(make_link):
    transport = FakeTransport(reply=None)  # old firmware: no answer
    link = make_link(transport, pattern=DEFAULT_PATTERN)
    assert link.wait_connected(2.0)
    assert link.pattern_status.state == PATTERN_NO_REPLY and not link.pattern_status.confirmed
    link.send("EXIT_LEFT", time.perf_counter())
    assert link.flush(2.0)
    assert [r.error for r in link.drain()] == [None]
    assert transport.written == [DEFAULT_LINE, b"EXIT_LEFT\n"]


@pytest.mark.parametrize(
    ("reply", "state", "detail"),
    [
        ("PATTERN OK 200 2 25 30 0.295 (80 ms)", PATTERN_CONFIRMED, "PATTERN OK 200 2 25 30 0.295 (80 ms)"),
        (
            "PATTERN OK 150 1 40 0 0.2 (40 ms)",
            PATTERN_ERROR,
            "the ESP32 confirmed other values: PATTERN OK 150 1 40 0 0.2 (40 ms)",
        ),
        (
            "PATTERN ERROR amplitude must be above 0 and at most 0.1",
            PATTERN_ERROR,
            "amplitude must be above 0 and at most 0.1",
        ),
        ('ignored (usb): "PATTERN 200 2 25 30 0.295"', PATTERN_IGNORED, 'ignored (usb): "PATTERN 200 2 25 30 0.295"'),
        (None, PATTERN_NO_REPLY, "no answer in time"),
        ("PATTERN OK two 2 25 30 0.2 (80 ms)", PATTERN_ERROR, "unexpected answer: PATTERN OK two 2 25 30 0.2 (80 ms)"),
    ],
)
def test_the_esp32s_answer_to_a_pattern_line_is_understood(reply, state, detail):
    assert parse_pattern_reply(reply, DEFAULT_PATTERN) == PatternStatus(state, detail)


def test_the_start_screen_says_plainly_whether_the_pattern_is_confirmed():
    assert PatternStatus(PATTERN_CONFIRMED).label() == "confirmed"
    assert PatternStatus(PATTERN_NO_REPLY).label() == "NOT confirmed (old firmware?)"
    assert PatternStatus(PATTERN_IGNORED).label() == "NOT confirmed (old firmware?)"
    assert PatternStatus(PATTERN_ERROR, "busy").label() == "REFUSED by the ESP32"
    assert "busy" in PatternStatus(PATTERN_ERROR, "busy").explanation()
    assert PatternStatus(PATTERN_UNCHECKED).label() == "not confirmed (Bluetooth gives no reply)"


def test_over_usb_the_answer_is_read_past_log_lines_and_older_lines_are_dropped(monkeypatch, make_link):
    opened = fake_pyserial(monkeypatch, [port("COM7", 0x303A)])
    monkeypatch.setattr(FakeSerial, "stale", b"PATTERN OK 150 1 40 0 0.2 (40 ms)\r\n")  # from an earlier try-out
    answer = b"connected\r\nPATTERN OK 200 2 25 30 0.295 (80 ms)\r\n"
    monkeypatch.setattr(FakeSerial, "answers", {DEFAULT_LINE: answer})
    link = make_link(SerialTransport("auto"), pattern=DEFAULT_PATTERN)
    assert link.wait_connected(2.0)
    assert link.pattern_status.state == PATTERN_CONFIRMED
    link.send("ENTER_RIGHT", time.perf_counter())
    assert link.flush(2.0)
    (serial_port,) = opened
    assert serial_port.written == [DEFAULT_LINE, b"ENTER_RIGHT\n"]
    assert serial_port.lines_at_open == (False, False)


def test_over_usb_old_firmware_shows_as_ignored_or_as_no_reply(monkeypatch, make_link):
    fake_pyserial(monkeypatch, [port("COM7", 0x303A)])
    monkeypatch.setattr(FakeSerial, "answers", {DEFAULT_LINE: b'ignored (usb): "PATTERN 200 2 25 30 0.295"\r\n'})
    link = make_link(SerialTransport("auto"), pattern=DEFAULT_PATTERN)
    assert link.wait_connected(2.0)
    assert link.pattern_status.state == PATTERN_IGNORED
    monkeypatch.setattr(FakeSerial, "answers", {})
    silent = make_link(SerialTransport("auto"), pattern=DEFAULT_PATTERN, reply_timeout_s=0.05)
    assert silent.wait_connected(2.0)
    assert silent.pattern_status.state == PATTERN_NO_REPLY


def test_over_bluetooth_the_pattern_is_written_with_response_and_not_confirmed():
    class FakeClient:
        is_connected = True

        def __init__(self) -> None:
            self.writes: list[tuple] = []

        async def write_gatt_char(self, uuid, data, response):
            self.writes.append((uuid, data, response))

    transport = BleakTransport()
    transport._client = FakeClient()
    status = asyncio.run(set_pattern(transport, DEFAULT_PATTERN))
    assert status.state == PATTERN_UNCHECKED
    assert transport._client.writes == [(cue_link_module.CUE_UUID, DEFAULT_LINE, True)]


def test_try_out_arguments_and_the_two_default_candidates():
    args = parse_try_args([])
    assert args.pattern == [CuePattern(200.0, 2, 25.0, 30.0, 0.295), CuePattern(150.0, 1, 40.0, 0.0, 0.2)]
    assert list(TRY_CANDIDATES) == args.pattern
    assert (args.connection, args.port, args.repeat, args.pause) == ("usb", "auto", 3, 1.5)
    patterns = ["--pattern", "200,2,25,30,0.295", "--pattern", "150, 1, 40, 0, 0.2"]
    args = parse_try_args(["--port", "COM5", *patterns, "--repeat", "2", "--pause", "0.5"])
    assert args.pattern == [DEFAULT_PATTERN, CuePattern(150.0, 1, 40.0, 0.0, 0.2)]
    assert (args.port, args.repeat, args.pause) == ("COM5", 2, 0.5)
    assert parse_try_args(["--bluetooth"]).connection == "bluetooth"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--pattern", "50,2,25,30,0.2"], "cue_frequency_hz"),
        (["--pattern", "200,2,25,30,0.31"], "cue_amplitude"),
        (["--pattern", "200,2,25"], "expected five or six values"),
        (["--pattern", "200,2.5,25,30,0.2"], "whole number"),
        (["--repeat", "0"], "--repeat"),
        (["--pause", "-1"], "--pause"),
    ],
)
def test_try_out_refuses_bad_arguments(argv, message, capsys):
    with pytest.raises(SystemExit):
        parse_try_args(argv)
    assert message in capsys.readouterr().err


def test_try_out_sends_each_pattern_and_then_plays_it(capsys):
    transport = FakeTransport()
    assert asyncio.run(try_patterns(transport, list(TRY_CANDIDATES), 2, 0.0, 1.0)) == 0
    play = b"ENTER_LEFT\n"
    assert transport.written == [DEFAULT_LINE, play, play, b"PATTERN 150 1 40 0 0.2\n", play, play]
    assert transport.disconnected
    out = capsys.readouterr().out
    assert "Pattern 1 of 2: 2 x 25 ms, 30 ms apart, at 200 Hz, amplitude 0.295 (80 ms in all). confirmed" in out
    assert "Pattern 2 of 2: 1 x 40 ms at 150 Hz, amplitude 0.2 (40 ms in all). confirmed" in out


def test_try_out_stops_at_old_firmware_and_skips_a_refused_pattern(capsys):
    old = FakeTransport(reply=None)
    assert asyncio.run(try_patterns(old, list(TRY_CANDIDATES), 2, 0.0, 1.0)) == 1
    assert old.written == [DEFAULT_LINE]  # nothing played: it would be the built-in pattern, not the one asked for
    assert "Put the new firmware on it first" in capsys.readouterr().out
    refusing = FakeTransport(reply=lambda _data: "PATTERN ERROR amplitude must be above 0 and at most 0.1")
    assert asyncio.run(try_patterns(refusing, list(TRY_CANDIDATES), 2, 0.0, 1.0)) == 1
    assert refusing.written == [DEFAULT_LINE, b"PATTERN 150 1 40 0 0.2\n"]
    assert capsys.readouterr().out.count("Skipped.") == 2


def test_try_out_without_the_esp32_fails_cleanly(capsys):
    assert asyncio.run(try_patterns(FakeTransport(fail_connects=1), list(TRY_CANDIDATES), 1, 0.0, 1.0)) == 1
    assert "FAIL: not connected (no device)" in capsys.readouterr().out


def test_the_cli_runs_the_try_out_under_try(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cue_link_module.main(["try", "--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "python -m experiment.cue_link try" in out and "restarts" in out


def test_the_supervisor_form_has_the_five_pattern_settings():
    from experiment import gui

    rows = {attr: kind for _, group in gui.FIELD_GROUPS for attr, _, kind in group}
    keys = ("cue_frequency_hz", "cue_pulse_count", "cue_pulse_ms", "cue_gap_ms", "cue_amplitude")
    assert [rows[key] for key in keys] == ["float", "int", "float", "float", "float"]
    help_text = " ".join(gui.FIELD_HELP[key] for key in rows if key.startswith("cue_"))
    assert "İki darbe arası en az (ms)" in help_text and "python -m experiment.cue_link try" in help_text
    assert "osiloskop" in gui.FIELD_HELP["cue_amplitude"]


CLICK = CuePattern(150.0, 1, 40.0, 0.0, 0.15, 13.0)  # config.CUE_SHAPES["click"]


def test_the_decaying_click_adds_its_decay_as_a_sixth_value():
    assert CLICK.line == "PATTERN 150 1 40 0 0.15 13"
    assert DEFAULT_PATTERN.line == "PATTERN 200 2 25 30 0.295"  # flat bursts: five values, old firmware takes them
    assert CLICK.short() == "click 40 ms (decay 13 ms) at 150 Hz, 0.15"
    assert CLICK.long() == "1 x 40 ms decaying click (decay 13 ms) at 150 Hz, amplitude 0.15 (40 ms in all)"
    from experiment.cue_link import parse_pattern

    assert parse_pattern("150,1,40,0,0.15,13") == CLICK
    with pytest.raises(ValueError, match="cue_decay_ms"):
        CuePattern(150.0, 1, 40.0, 0.0, 0.15, 0.5)


def test_the_click_from_the_launcher_reaches_the_esp32():
    from dataclasses import replace

    from experiment.config import CUE_SHAPES

    assert CuePattern.from_config(replace(config(), **CUE_SHAPES["click"])) == CLICK


@pytest.mark.parametrize(
    ("reply", "state"),
    [
        ("PATTERN OK 150 1 40 0 0.15 13 (40 ms)", PATTERN_CONFIRMED),
        ("PATTERN OK 150 1 40 0 0.15 (40 ms)", PATTERN_ERROR),  # decay dropped: it would play a flat burst
        ("PATTERN OK 150 1 40 0 0.15 12 (40 ms)", PATTERN_ERROR),
        ("PATTERN ERROR expected 5 values: frequency_hz pulse_count pulse_ms gap_ms amplitude", PATTERN_ERROR),
    ],
)
def test_the_esp32s_answer_to_a_click_is_understood(reply, state):
    assert parse_pattern_reply(reply, CLICK).state == state


def test_a_flat_pattern_is_not_confirmed_by_a_click_answer():
    assert parse_pattern_reply("PATTERN OK 200 2 25 30 0.2 5 (80 ms)", DEFAULT_PATTERN).state == PATTERN_ERROR


def test_the_advanced_form_opens_on_the_design_file_and_hides_the_launchers_settings(tmp_path, monkeypatch):
    from experiment import gui, start
    from experiment.config import load_experiment_config

    assert gui.DEFAULT_CONFIG_PATH == start.SESSION_CONFIG
    design = load_experiment_config(start.SESSION_CONFIG)
    assert gui._load_initial_config() == design
    path = tmp_path / "overrides.yaml"
    path.write_text("base_height_mm: 90.0\n")
    monkeypatch.setattr(gui, "ADVANCED_OVERRIDES", path)
    assert gui._load_initial_config(advanced=True).base_height_mm == 90.0
    assert gui._load_initial_config().base_height_mm == design.base_height_mm
    shown = {attr for _, rows in gui._shown_groups(True) for attr, _, _ in rows}
    assert not shown & start.LAUNCHER_KEYS and "blind_test_mode" in shown and "base_height_mm" in shown


def test_auto_connects_to_a_board_behind_a_usb_serial_chip(monkeypatch, make_link):
    """A CH340 board: the firmware answers the probe, the link opens it, waits for it, and the pattern is confirmed."""
    monkeypatch.setattr(FakeSerial, "answers", {b"PING\n": b'ignored (usb): "PING"\n'})
    opened = fake_pyserial(monkeypatch, [port("COM1", None), port("COM5", 0x1A86)])
    link = make_link(SerialTransport("auto"))
    wait_until(lambda: link.connected)
    assert [serial.port for serial in opened] == ["COM5", "COM5"]  # the probe, then the session's own connection
    assert all(serial.lines_at_open == (False, False) for serial in opened)
    assert opened[0].is_open is False  # the probe closed its port
    assert opened[1].written[0] == b"PING\n"  # waited for the board before anything else


def test_a_session_sends_only_the_pattern_before_any_message(make_link):
    transport = FakeTransport()
    link = make_link(transport, pattern=DEFAULT_PATTERN)
    wait_until(lambda: link.connected)
    assert transport.written == [b"PATTERN 200 2 25 30 0.295\n"]
