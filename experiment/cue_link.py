"""Link to the ESP32 that plays the top-edge cue on the Haptuator (firmware/esp32_cue): USB cable or Bluetooth LE."""

# One thread owns the link and runs its own asyncio loop, as bleak needs one. The trial loop only hands messages
# over and never waits for the link. pyserial (USB) and bleak (Bluetooth) are imported only when a session actually
# connects that way, so neither is needed for sessions without the cue.

from __future__ import annotations

import argparse
import asyncio
import math
import re
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from typing import Protocol

from .config import CUE_LEVEL_MAX_VRMS, CUE_PRESETS, check_cue_pattern, cue_pattern_total_ms, cue_preset_total_ms

CONNECTIONS = ("usb", "bluetooth")
DEVICE_NAME = "EA-CUE"
CUE_UUID = "03c34c2a-b29f-4040-b812-5778ed2507cd"  # the ESP32's CUE characteristic; see firmware/esp32_cue/README.md
ESPRESSIF_USB_VID = 0x303A  # the ESP32-C3's own USB port reports this vendor ID
# Other ESP32 boards reach USB through a USB-serial chip, which reports its own maker's vendor ID instead.
USB_SERIAL_CHIPS = {0x1A86: "CH340/CH9102", 0x10C4: "CP210x", 0x0403: "FTDI"}
PROBE_TIMEOUT_S = 2.5  # per port: long enough for a board that restarts when its port is opened (~1 s) to answer
PROBE_LINE = b"PING\n"  # not a message: esp32_cue answers 'ignored (usb): "PING"', BarTopCues "ERROR use P 1 to P 15."; neither plays
USB_BAUD = 115200  # ignored by the ESP32-C3's own USB port, which runs at USB speed
USB_WRITE_TIMEOUT_S = 0.05
SCAN_TIMEOUT_S = 10.0
RETRY_S = 2.0
MAX_AGE_S = 0.1  # a message still unsent after this long is dropped: its pulse would be felt in the wrong place
POLL_S = 0.5  # how often a quiet link checks that it is still connected
REPLY_TIMEOUT_S = 0.5  # USB: how long to wait for the ESP32's answer to a PATTERN line


def message_for(bar: str, direction: str) -> str:
    """The text the ESP32 expects for a top-edge crossing: ENTER_LEFT, EXIT_LEFT, ENTER_RIGHT or EXIT_RIGHT.

    The box cue's repeats ("inside") play as ENTER: the finger is in the bar's top box.
    """
    verb = {"entering": "ENTER", "inside": "ENTER", "leaving": "EXIT"}[direction]
    return f"{verb}_{bar.upper()}"


@dataclass(frozen=True)
class CuePattern:
    """The pulse pattern the ESP32 plays for each cue; checked against the firmware's limits (config.CUE_*)."""

    frequency_hz: float
    pulse_count: int
    pulse_ms: float
    gap_ms: float  # between two pulses; not used when there is one
    amplitude: float  # fraction of the amplifier's full scale
    decay_ms: float = 0.0  # 0: flat bursts; above 0: decaying click (config.CUE_SHAPES)

    def __post_init__(self) -> None:
        check_cue_pattern(
            self.frequency_hz, self.pulse_count, self.pulse_ms, self.gap_ms, self.amplitude, self.decay_ms
        )

    @classmethod
    def from_config(cls, cfg) -> CuePattern:
        return cls(
            cfg.cue_frequency_hz,
            cfg.cue_pulse_count,
            cfg.cue_pulse_ms,
            cfg.cue_gap_ms,
            cfg.cue_amplitude,
            cfg.cue_decay_ms,
        )

    @property
    def is_click(self) -> bool:
        return self.decay_ms > 0

    @property
    def total_ms(self) -> float:
        return cue_pattern_total_ms(self.pulse_count, self.pulse_ms, self.gap_ms)

    @property
    def values(self) -> str:
        """The values in the PATTERN line's order: "200 2 25 30 0.2"; a click adds its decay: "150 1 40 0 0.15 13".

        Flat bursts send five values, so firmware without the click still takes them."""
        values = f"{self.frequency_hz:g} {self.pulse_count} {self.pulse_ms:g} {self.gap_ms:g} {self.amplitude:g}"
        return f"{values} {self.decay_ms:g}" if self.is_click else values

    @property
    def line(self) -> str:
        """The text that sets this pattern on the ESP32 (without the newline): "PATTERN 200 2 25 30 0.2"."""
        return f"PATTERN {self.values}"

    @property
    def lines(self) -> tuple[str, ...]:
        return (self.line,)

    def parse_reply(self, reply: str | None, step: int) -> PatternStatus:
        return parse_pattern_reply(reply, self)

    def short(self) -> str:
        """For the start screen: "2 x 25 ms at 200 Hz, 0.2" or "click 40 ms (decay 13 ms) at 150 Hz, 0.15"."""
        if self.is_click:
            count = f"{self.pulse_count} x " if self.pulse_count > 1 else ""
            return (
                f"{count}click {self.pulse_ms:g} ms (decay {self.decay_ms:g} ms) at {self.frequency_hz:g} Hz, "
                f"{self.amplitude:g}"
            )
        return f"{self.pulse_count} x {self.pulse_ms:g} ms at {self.frequency_hz:g} Hz, {self.amplitude:g}"

    def long(self) -> str:
        """For the console: "2 x 25 ms, 30 ms apart, at 200 Hz, amplitude 0.2 (80 ms in all)"."""
        apart = f", {self.gap_ms:g} ms apart," if self.pulse_count > 1 else ""
        shape = f" decaying click (decay {self.decay_ms:g} ms)" if self.is_click else ""
        return (
            f"{self.pulse_count} x {self.pulse_ms:g} ms{shape}{apart} at {self.frequency_hz:g} Hz, "
            f"amplitude {self.amplitude:g} ({self.total_ms:g} ms in all)"
        )


_STATUS = re.compile(r"P(\d+) .*\| requested (\S+) Vrms \| est (\S+) Vrms / (\S+) Vpk( LIMITED)?")


@dataclass(frozen=True)
class CuePreset:
    """BarTopCues' cue ``number`` (config.CUE_PRESETS) at ``level_vrms``: set with "P <n>", then "V <level>"."""

    number: int
    level_vrms: float

    def __post_init__(self) -> None:
        if not 1 <= self.number <= len(CUE_PRESETS):
            raise ValueError(f"cue_preset must be 1-{len(CUE_PRESETS)}, got {self.number!r}")
        if not 0 < self.level_vrms <= CUE_LEVEL_MAX_VRMS:
            raise ValueError(f"cue_level_vrms must be above 0 and at most {CUE_LEVEL_MAX_VRMS:g}, got {self.level_vrms!r}")

    @classmethod
    def from_config(cls, cfg) -> CuePreset:
        return cls(cfg.cue_preset, cfg.cue_level_vrms)

    @property
    def name(self) -> str:
        return CUE_PRESETS[self.number - 1][0]

    @property
    def total_ms(self) -> float:
        return cue_preset_total_ms(self.number)

    @property
    def lines(self) -> tuple[str, ...]:
        return (f"P {self.number}", f"V {self.level_vrms:g}")

    @property
    def line(self) -> str:
        """Both lines, for logs and the start screen: "P 4 / V 0.2"."""
        return " / ".join(self.lines)

    def short(self) -> str:
        """For the start screen: "P4 Sharp click (300 Hz, 10 ms), 0.2 V rms"."""
        _, hz, pulse_ms, count, gap_ms = CUE_PRESETS[self.number - 1]
        pulses = f"{count} x {pulse_ms:g} ms" if count > 1 else f"{pulse_ms:g} ms"
        return f"P{self.number} {self.name} ({hz:g} Hz, {pulses}), {self.level_vrms:g} V rms"

    def long(self) -> str:
        return f"BarTopCues {self.short()} ({self.total_ms:g} ms in all)"

    def parse_reply(self, reply: str | None, step: int) -> PatternStatus:
        """What the answer to ``lines[step]`` says. BarTopCues answers each with its status line:
        "P4 Sharp click | ... | requested 0.200 Vrms | est 0.200 Vrms / 0.451 Vpk" (and " LIMITED" when it plays
        lower than asked)."""
        if reply is None:
            return PatternStatus(PATTERN_NO_REPLY, "no answer in time")
        if reply.startswith("ignored") or reply.startswith("Unknown command"):
            return PatternStatus(PATTERN_IGNORED, reply)
        if reply.startswith("ERROR"):
            return PatternStatus(PATTERN_ERROR, reply)
        match = _STATUS.fullmatch(reply)
        if match is None:
            return PatternStatus(PATTERN_ERROR, f"unexpected answer: {reply}")
        if int(match.group(1)) != self.number:
            return PatternStatus(PATTERN_ERROR, f"the ESP32 has another cue: {reply}")
        if step == len(self.lines) - 1 and not math.isclose(float(match.group(2)), self.level_vrms, abs_tol=5e-4):
            return PatternStatus(PATTERN_ERROR, f"the ESP32 has another level: {reply}")
        return PatternStatus(PATTERN_CONFIRMED, reply)


def cue_setup_for(cfg) -> CuePattern | CuePreset:
    """What the PC sends at connect: BarTopCues' cue and level (cue_preset 1-15), or the PATTERN line (0)."""
    return CuePreset.from_config(cfg) if cfg.cue_preset else CuePattern.from_config(cfg)


# The pattern currently in the firmware, and a single longer, lower pulse: the try-out's two candidates by default.
TRY_CANDIDATES = (CuePattern(200.0, 2, 25.0, 30.0, 0.295), CuePattern(150.0, 1, 40.0, 0.0, 0.2))
# The launcher's two shapes (config.CUE_SHAPES), for "python -m experiment.cue_link try --pattern ...":
# pulses 200,2,25,30,0.2 and click 150,1,40,0,0.15,13.

# What became of a PATTERN line (PatternStatus.state).
PATTERN_NOT_SENT = "not sent"  # not connected yet
PATTERN_CONFIRMED = "confirmed"  # the ESP32 answered PATTERN OK with the values sent
PATTERN_ERROR = "error"  # the ESP32 answered PATTERN ERROR (or confirmed other values); it keeps the pattern it had
PATTERN_IGNORED = "ignored"  # the ESP32 reported the line as unknown: old firmware, which plays its built-in pattern
PATTERN_NO_REPLY = "no reply"  # nothing came back over USB in time: old firmware, most likely
PATTERN_UNCHECKED = "unchecked"  # sent over Bluetooth, where the ESP32's answer goes to its serial monitor only

_PATTERN_OK = re.compile(r"PATTERN OK (\S+) (\S+) (\S+) (\S+) (\S+)(?: (\S+))? \((\S+) ms\)")


@dataclass(frozen=True)
class PatternStatus:
    state: str  # one of PATTERN_*
    detail: str = ""  # the ESP32's answer, or why there is none

    @property
    def confirmed(self) -> bool:
        return self.state == PATTERN_CONFIRMED

    @property
    def limited(self) -> bool:
        """BarTopCues confirmed the cue but plays it lower than asked (its 0.60 V peak limit)."""
        return self.confirmed and self.detail.endswith(" LIMITED")

    def label(self) -> str:
        """For the start screen."""
        return {
            PATTERN_NOT_SENT: "not sent yet",
            PATTERN_CONFIRMED: "confirmed",
            PATTERN_ERROR: "REFUSED by the ESP32",
            PATTERN_IGNORED: "NOT confirmed (old firmware?)",
            PATTERN_NO_REPLY: "NOT confirmed (old firmware?)",
            PATTERN_UNCHECKED: "not confirmed (Bluetooth gives no reply)",
        }[self.state]

    def explanation(self) -> str:
        """For the console: what the ESP32 is playing as a result."""
        return {
            PATTERN_NOT_SENT: "not sent yet; it is sent when the ESP32 connects",
            PATTERN_CONFIRMED: "confirmed by the ESP32",
            PATTERN_ERROR: f"REFUSED by the ESP32 ({self.detail}); it keeps the pattern it had",
            PATTERN_IGNORED: "NOT confirmed: the ESP32 ignored the line (old firmware); it plays its built-in pattern",
            PATTERN_NO_REPLY: "NOT confirmed: no reply (old firmware?); the ESP32 then plays its built-in pattern",
            PATTERN_UNCHECKED: "sent over Bluetooth, not confirmed (the ESP32's answer goes to its serial monitor)",
        }[self.state]


def is_pattern_reply(line: str) -> bool:
    """Whether a line from the ESP32 answers a setup line: PATTERN OK / ERROR, old firmware's "ignored", or
    BarTopCues' answer to P and V (its status line, an ERROR, or "Unknown command")."""
    return line.startswith(
        (
            "PATTERN OK",
            "PATTERN ERROR",
            "ignored (usb)",
            "ERROR",
            "Unknown command",
        )
    ) or _STATUS.fullmatch(line) is not None


def parse_pattern_reply(reply: str | None, sent: CuePattern) -> PatternStatus:
    """What the ESP32's answer (None: no answer in time) says about the pattern ``sent``."""
    if reply is None:
        return PatternStatus(PATTERN_NO_REPLY, "no answer in time")
    if reply.startswith("PATTERN ERROR"):
        return PatternStatus(PATTERN_ERROR, reply[len("PATTERN ERROR") :].strip() or reply)
    if reply.startswith("ignored"):
        return PatternStatus(PATTERN_IGNORED, reply)
    match = _PATTERN_OK.fullmatch(reply)
    if match is None:
        return PatternStatus(PATTERN_ERROR, f"unexpected answer: {reply}")
    try:
        echoed = [float(value) for value in match.groups()[:5]]
        echoed.append(float(match.group(6)) if match.group(6) is not None else 0.0)  # no decay: flat bursts
    except ValueError:
        return PatternStatus(PATTERN_ERROR, f"unexpected answer: {reply}")
    expected = [sent.frequency_hz, sent.pulse_count, sent.pulse_ms, sent.gap_ms, sent.amplitude, sent.decay_ms]
    if not all(math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-6) for a, b in zip(echoed, expected)):
        return PatternStatus(PATTERN_ERROR, f"the ESP32 confirmed other values: {reply}")
    return PatternStatus(PATTERN_CONFIRMED, reply)


@dataclass(frozen=True)
class CueRecord:
    """One message the trial loop handed over, and what became of it."""

    message: str  # without the newline
    queued_s: float  # the caller's clock (perf_counter) when it was handed over
    write_start_s: float | None  # perf_counter; None if it was never written
    write_end_s: float | None
    error: str | None = None  # None: written to the link


class Transport(Protocol):
    reads_replies: bool  # whether send_pattern can read the ESP32's answer

    @property
    def is_connected(self) -> bool: ...

    async def connect(self) -> None: ...

    async def write(self, data: bytes) -> None: ...

    async def send_pattern(self, data: bytes, reply_timeout_s: float) -> str | None:
        """Write a PATTERN line; the ESP32's answer to it, or None if none came (or none can be read)."""
        ...

    async def disconnect(self) -> None: ...


async def set_pattern(
    transport: Transport, pattern: CuePattern | CuePreset, reply_timeout_s: float = REPLY_TIMEOUT_S
) -> PatternStatus:
    """Send ``pattern``'s line(s) over a connected ``transport`` and say what became of them (the first that
    failed, or the last answer)."""
    status = PatternStatus(PATTERN_UNCHECKED)
    for step, line in enumerate(pattern.lines):
        reply = await transport.send_pattern(f"{line}\n".encode("ascii"), reply_timeout_s)
        if not transport.reads_replies:
            continue
        status = pattern.parse_reply(reply, step)
        if not status.confirmed:
            return status
    return status


class BleakTransport:
    """The ESP32 over Bluetooth LE, found by its advertised name."""

    reads_replies = False  # the ESP32 answers a PATTERN line on its serial monitor only

    def __init__(self, device_name: str = DEVICE_NAME, scan_timeout_s: float = SCAN_TIMEOUT_S) -> None:
        self.device_name = device_name
        self.scan_timeout_s = scan_timeout_s
        self._client = None

    @property
    def is_connected(self) -> bool:
        return self._client is not None and self._client.is_connected

    async def connect(self) -> None:
        from bleak import BleakClient, BleakScanner

        device = await BleakScanner.find_device_by_name(self.device_name, timeout=self.scan_timeout_s)
        if device is None:
            raise ConnectionError(f"no Bluetooth device named {self.device_name!r} found")
        client = BleakClient(device)
        await client.connect()
        self._client = client

    async def write(self, data: bytes) -> None:
        # Without response: the PC does not wait for the ESP32 to acknowledge each message.
        await self._client.write_gatt_char(CUE_UUID, data, response=False)

    async def send_pattern(self, data: bytes, reply_timeout_s: float) -> str | None:
        # With response: the write is acknowledged, and a line longer than one packet is still delivered whole.
        await self._client.write_gatt_char(CUE_UUID, data, response=True)
        return None

    async def disconnect(self) -> None:
        if self._client is not None:
            await self._client.disconnect()


def usb_candidates(ports) -> list:
    """The USB serial ports that may be the ESP32, most likely first: Espressif's own USB, then known USB-serial chips,
    then any other USB port. Ports without a USB vendor ID (COM1, Bluetooth serial links) are never the ESP32."""
    usb = [port for port in ports if getattr(port, "vid", None) is not None]

    def rank(port) -> int:
        if port.vid == ESPRESSIF_USB_VID:
            return 0
        return 1 if port.vid in USB_SERIAL_CHIPS else 2

    return sorted(usb, key=rank)


def is_firmware_line(line: str) -> bool:
    """Whether a line comes from the cue firmware (any version): its start-up line, or its answer to any line."""
    return (
        line.startswith(("ignored (usb)", "PATTERN OK", "PATTERN ERROR", "ERROR use P", "Ready. Send LIST"))
        or "ready on USB" in line
        or _STATUS.fullmatch(line) is not None
    )


def probe_port(name: str, timeout_s: float | None = None) -> bool:
    """Whether the cue firmware answers on serial port ``name``: sends PING (twice, in case the board was restarting)
    and waits for a firmware line. Never raises; a port that cannot be opened is not the ESP32 (or is in use)."""
    try:
        import serial

        port = serial.Serial()
        port.port = name
        port.baudrate = USB_BAUD
        port.timeout = 0.05
        port.write_timeout = 0.2
        port.dtr = False  # as in SerialTransport: on the ESP32-C3's own USB port, toggling these resets the chip
        port.rts = False
        port.open()
    except Exception:
        return False
    if timeout_s is None:
        timeout_s = PROBE_TIMEOUT_S
    try:
        start = time.perf_counter()
        port.write(PROBE_LINE)
        resent = False
        pending = b""
        while time.perf_counter() - start < timeout_s:
            if not resent and time.perf_counter() - start > timeout_s / 2:
                port.write(PROBE_LINE)
                resent = True
            pending += port.read(port.in_waiting or 1)
            while b"\n" in pending:
                raw, pending = pending.split(b"\n", 1)
                if is_firmware_line(raw.decode("ascii", "replace").strip()):
                    return True
        return False
    except Exception:
        return False
    finally:
        try:
            port.close()
        except Exception:
            pass


def find_esp32_port(ports, probe=probe_port) -> str:
    """The serial port of the ESP32 among ``ports`` (pyserial's port list).

    The ESP32-C3's own USB port is recognised by Espressif's vendor ID at once. Any other USB serial port (a board
    with a CH340/CP210x/FTDI chip, or an unknown one) is asked with ``probe`` whether the cue firmware answers there;
    the first that answers is it. If none answers but exactly one known USB-serial chip is plugged in, that one is used.
    """
    candidates = usb_candidates(ports)
    for port in candidates:
        if port.vid == ESPRESSIF_USB_VID:
            return port.device
    for port in candidates:
        if probe(port.device):
            return port.device
    chips = [port for port in candidates if port.vid in USB_SERIAL_CHIPS]
    if len(chips) == 1:
        return chips[0].device
    tried = ", ".join(port.device for port in candidates) or "no USB serial port at all"
    raise ConnectionError(
        f"no ESP32 found on USB (tried: {tried}); is the cable a data cable, the board plugged in, "
        "and the serial monitor closed?"
    )


class SerialTransport:
    """The ESP32 over the USB cable, as a serial port: ``port`` is a name such as COM5, or "auto" to find it."""

    reads_replies = True

    def __init__(self, port: str = "auto") -> None:
        self.port = port
        self._serial = None

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and self._serial.is_open

    async def connect(self) -> None:
        import serial
        from serial.tools import list_ports

        ports = list_ports.comports()
        name = find_esp32_port(ports) if self.port == "auto" else self.port
        # A board behind a USB-serial chip may restart when its port is opened: wait for its start-up line below.
        restarts = any(p.device == name and getattr(p, "vid", None) != ESPRESSIF_USB_VID for p in ports)
        port = serial.Serial()
        port.port = name
        port.baudrate = USB_BAUD
        port.timeout = 0
        port.write_timeout = USB_WRITE_TIMEOUT_S
        # Both control lines stay low from the start: on the ESP32-C3's own USB port, toggling them resets the chip.
        port.dtr = False
        port.rts = False
        port.open()
        self._serial = port
        if restarts:
            await self._wait_until_ready(PROBE_TIMEOUT_S)

    async def _wait_until_ready(self, timeout_s: float) -> None:
        """Wait (at most ``timeout_s``) until the firmware prints a line, so the PATTERN line is not lost in a restart."""
        self._serial.write(PROBE_LINE)
        deadline = time.perf_counter() + timeout_s
        pending = b""
        while time.perf_counter() < deadline:
            chunk = self._serial.read(self._serial.in_waiting or 1)
            if not chunk:
                await asyncio.sleep(0.02)
                continue
            pending += chunk
            while b"\n" in pending:
                raw, pending = pending.split(b"\n", 1)
                if is_firmware_line(raw.decode("ascii", "replace").strip()):
                    return
            if b"ready on USB" in pending or b"Ready. Send LIST" in pending:
                return

    async def write(self, data: bytes) -> None:
        self._serial.write(data)
        # The ESP32 answers with a log line per message; nothing here needs it, so it is discarded.
        self._serial.reset_input_buffer()

    async def send_pattern(self, data: bytes, reply_timeout_s: float) -> str | None:
        self._serial.reset_input_buffer()  # older log lines; the answer is the first reply-like line after the write
        self._serial.write(data)
        deadline = time.perf_counter() + reply_timeout_s
        pending = b""
        while time.perf_counter() < deadline:
            chunk = self._serial.read(self._serial.in_waiting or 1)  # timeout 0: returns at once
            if not chunk:
                await asyncio.sleep(0.005)
                continue
            pending += chunk
            while b"\n" in pending:
                raw, pending = pending.split(b"\n", 1)
                line = raw.decode("ascii", "replace").strip()
                if is_pattern_reply(line):
                    return line
        return None

    async def disconnect(self) -> None:
        if self._serial is not None:
            self._serial.close()


def transport_for(connection: str, port: str = "auto", device_name: str = DEVICE_NAME) -> Transport:
    """The link the settings ask for: "usb" (``port``) or "bluetooth" (``device_name``)."""
    if connection == "usb":
        return SerialTransport(port)
    if connection == "bluetooth":
        return BleakTransport(device_name)
    raise ValueError(f"unknown cue connection {connection!r}; expected one of {CONNECTIONS}")


def describe(connection: str, port: str = "auto", device_name: str = DEVICE_NAME) -> str:
    """Where the link goes, for the console: "USB (auto)" or "Bluetooth (EA-CUE)"."""
    return f"USB ({port})" if connection == "usb" else f"Bluetooth ({device_name})"


class CueLink:
    """Sends cue messages from its own thread, so the trial loop never waits for the link.

    Connects in the background and connects again after a drop. A message handed over while the link is down is
    not kept for later, and neither is one that could not be written within ``max_age_s``: a late pulse would be
    felt in the wrong place. Both are recorded with the reason instead.

    With a ``pattern``, every connection starts by sending it, before any message: the link counts as connected
    only once that is done. ``pattern_status`` says what became of the last one, and ``pattern_log`` keeps every
    one. A pattern that is not confirmed does not stop the cue: the ESP32 then plays the pattern it has.
    """

    def __init__(
        self,
        transport: Transport,
        *,
        pattern: CuePattern | None = None,
        retry_s: float = RETRY_S,
        max_age_s: float = MAX_AGE_S,
        reply_timeout_s: float = REPLY_TIMEOUT_S,
    ) -> None:
        self._transport = transport
        self._pattern = pattern
        self._retry_s = retry_s
        self._max_age_s = max_age_s
        self._reply_timeout_s = reply_timeout_s
        self.pattern_status = PatternStatus(PATTERN_NOT_SENT)
        self._pattern_log: list[dict] = []
        self._loop = asyncio.new_event_loop()
        self._queue: asyncio.Queue | None = None
        self._stop: asyncio.Event | None = None
        self._connected = threading.Event()
        self._connected_since = 0.0
        self._cond = threading.Condition()
        self._records: list[CueRecord] = []
        self._pending = 0
        self._closed = False
        self.last_error: str | None = None
        self._thread = threading.Thread(target=self._run, name="cue-link", daemon=True)

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def start(self) -> CueLink:
        self._thread.start()
        return self

    def wait_connected(self, timeout_s: float) -> bool:
        return self._connected.wait(timeout_s)

    def pattern_log(self) -> list[dict]:
        """One entry per connection: the PATTERN line, what became of it, and when (``at_s``, perf_counter)."""
        with self._cond:
            return [dict(entry) for entry in self._pattern_log]

    def send(self, message: str, now_s: float) -> None:
        """Hand one message over (without the newline); returns at once."""
        with self._cond:
            if self._closed or not self._connected.is_set():
                self._records.append(CueRecord(message, now_s, None, None, "not connected"))
                return
            self._pending += 1
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, (message, now_s, time.perf_counter()))
        except RuntimeError:  # the loop has already closed
            self._record(CueRecord(message, now_s, None, None, "closed"))

    def flush(self, timeout_s: float = 1.0) -> bool:
        """Wait until every message handed over has been written or dropped."""
        with self._cond:
            return self._cond.wait_for(lambda: self._pending == 0, timeout_s)

    def drain(self) -> list[CueRecord]:
        with self._cond:
            records, self._records = self._records, []
        return records

    def close(self, timeout_s: float = 3.0) -> None:
        with self._cond:
            self._closed = True
        if self._thread.is_alive():
            try:
                self._loop.call_soon_threadsafe(self._request_stop)
            except RuntimeError:
                pass
            self._thread.join(timeout_s)

    def _request_stop(self) -> None:
        if self._stop is not None:
            self._stop.set()

    def _record(self, record: CueRecord) -> None:
        with self._cond:
            self._records.append(record)
            self._pending -= 1
            self._cond.notify_all()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        finally:
            self._loop.close()

    async def _main(self) -> None:
        self._queue = asyncio.Queue()
        self._stop = asyncio.Event()
        while not self._stop.is_set() and not self._closed:
            try:
                if not await self._until_stop(self._transport.connect()):
                    break
            except Exception as exc:
                self.last_error = f"connect failed: {exc}"
                await self._until_stop(asyncio.sleep(self._retry_s))
                continue
            if self._pattern is not None:
                try:
                    if not await self._until_stop(self._send_pattern()):
                        break
                except Exception as exc:
                    self.last_error = f"pattern not sent: {exc}"
                    try:
                        await self._transport.disconnect()
                    except Exception:
                        pass
                    await self._until_stop(asyncio.sleep(self._retry_s))
                    continue
            self.last_error = None
            self._connected_since = time.perf_counter()
            self._connected.set()
            try:
                await self._serve()
            finally:
                self._connected.clear()
                self._drop_queued("link dropped")
        try:
            await self._transport.disconnect()
        except Exception:
            pass
        self._drop_queued("closed")

    async def _until_stop(self, awaitable) -> bool:
        """Run ``awaitable`` unless a stop comes first; False if it was stopped."""
        task = asyncio.ensure_future(awaitable)
        stop = asyncio.ensure_future(self._stop.wait())
        done, _ = await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
        stop.cancel()
        if task not in done:
            task.cancel()
            return False
        task.result()  # raises what the awaitable raised
        return True

    async def _send_pattern(self) -> None:
        status = await set_pattern(self._transport, self._pattern, self._reply_timeout_s)
        entry = {"line": self._pattern.line, "state": status.state, "detail": status.detail}
        entry["at_s"] = time.perf_counter()
        with self._cond:
            self._pattern_log.append(entry)
        self.pattern_status = status

    async def _serve(self) -> None:
        stop = asyncio.ensure_future(self._stop.wait())
        try:
            while self._transport.is_connected:
                get = asyncio.ensure_future(self._queue.get())
                done, _ = await asyncio.wait({get, stop}, timeout=POLL_S, return_when=asyncio.FIRST_COMPLETED)
                if get not in done:
                    get.cancel()
                    if stop in done:
                        return
                    continue
                message, queued_s, handed_s = get.result()
                if handed_s < self._connected_since:
                    self._record(CueRecord(message, queued_s, None, None, "link dropped"))
                    continue
                if time.perf_counter() - handed_s > self._max_age_s:
                    self._record(CueRecord(message, queued_s, None, None, "too late"))
                    continue
                start_s = time.perf_counter()
                try:
                    await self._transport.write(f"{message}\n".encode("ascii"))
                except Exception as exc:
                    self.last_error = f"write failed: {exc}"
                    self._record(CueRecord(message, queued_s, start_s, time.perf_counter(), self.last_error))
                    return
                self._record(CueRecord(message, queued_s, start_s, time.perf_counter()))
        finally:
            stop.cancel()

    def _drop_queued(self, reason: str) -> None:
        while self._queue is not None and not self._queue.empty():
            message, queued_s, _ = self._queue.get_nowait()
            self._record(CueRecord(message, queued_s, None, None, reason))


def _add_link_arguments(parser: argparse.ArgumentParser) -> None:
    link_choice = parser.add_mutually_exclusive_group()
    link_choice.add_argument("--usb", dest="connection", action="store_const", const="usb", help="over the USB cable")
    link_choice.add_argument(
        "--bluetooth", dest="connection", action="store_const", const="bluetooth", help="over Bluetooth LE"
    )
    parser.set_defaults(connection="usb")
    parser.add_argument("--port", default="auto", help="USB: the serial port, e.g. COM5 (default: find it)")
    parser.add_argument("--device", default=DEVICE_NAME, help="Bluetooth: the ESP32's name")
    parser.add_argument("--connect-timeout-s", type=float, default=20.0)


def parse_pattern(text: str) -> CuePattern:
    """A --pattern value: "frequency_hz,pulse_count,pulse_ms,gap_ms,amplitude[,decay_ms]", e.g. "200,2,25,30,0.2"
    or the decaying click "150,1,40,0,0.15,13"."""
    parts = [part.strip() for part in text.split(",")]
    if len(parts) not in (5, 6):
        raise argparse.ArgumentTypeError(
            f"{text!r}: expected five or six values, frequency_hz,pulse_count,pulse_ms,gap_ms,amplitude[,decay_ms]"
        )
    try:
        frequency_hz, pulse_ms, gap_ms, amplitude = (float(parts[i]) for i in (0, 2, 3, 4))
        pulse_count = int(parts[1])
        decay_ms = float(parts[5]) if len(parts) == 6 else 0.0
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: not numbers (pulse_count is a whole number)") from None
    try:
        return CuePattern(frequency_hz, pulse_count, pulse_ms, gap_ms, amplitude, decay_ms)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r}: {exc}") from None


def parse_try_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m experiment.cue_link try",
        description=(
            "Try pulse patterns on the Haptuator by feel, to choose the cue_* pattern settings. For each pattern: "
            "send it to the ESP32, wait for its answer, then play it --repeat times, --pause seconds apart. "
            "Nothing is restored afterwards: the ESP32 keeps the last pattern until it restarts, and every session "
            "sends its own pattern (from its settings) when it connects. Close any serial monitor first."
        ),
    )
    _add_link_arguments(parser)
    parser.add_argument(
        "--pattern",
        type=parse_pattern,
        action="append",
        metavar="F,N,P,G,A",
        help=(
            "frequency_hz,pulse_count,pulse_ms,gap_ms,amplitude; give it once per pattern. Default: "
            "200,2,25,30,0.2 (the current placeholder) and 150,1,40,0,0.2 (one 40 ms pulse at 150 Hz)"
        ),
    )
    parser.add_argument("--repeat", type=int, default=3, help="times each pattern is played (default: 3)")
    parser.add_argument("--pause", type=float, default=1.5, help="seconds between two plays (default: 1.5)")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if args.pause < 0:
        parser.error("--pause must not be negative")
    if args.pattern is None:
        args.pattern = list(TRY_CANDIDATES)
    return args


async def try_patterns(
    transport: Transport, patterns: list[CuePattern], repeat: int, pause_s: float, connect_timeout_s: float
) -> int:
    """Send each pattern, then play it ``repeat`` times; 1 if the ESP32 refused or ignored one, else 0."""
    try:
        await asyncio.wait_for(transport.connect(), connect_timeout_s)
    except Exception as exc:
        print(f"FAIL: not connected ({str(exc) or 'timed out'})")
        return 1
    play = f"{message_for('left', 'entering')}\n".encode("ascii")  # any of the four messages plays the pattern
    refused = 0
    try:
        for number, pattern in enumerate(patterns, 1):
            status = await set_pattern(transport, pattern)
            print(f"Pattern {number} of {len(patterns)}: {pattern.long()}. {status.explanation()}.")
            if status.state in (PATTERN_IGNORED, PATTERN_NO_REPLY):
                print("Stopped: this ESP32 does not take patterns. Put the new firmware on it first.")
                return 1
            if status.state == PATTERN_ERROR:
                refused += 1
                print("  Skipped.")
                continue
            print(f"  Playing it {repeat} times, {pause_s:g} s apart.")
            for count in range(repeat):
                await transport.write(play)
                print(f"    {count + 1}/{repeat}")
                await asyncio.sleep(pause_s)
        print("Done. The ESP32 keeps the last pattern until it restarts; a session sends its own when it connects.")
        return 1 if refused else 0
    finally:
        try:
            await transport.disconnect()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["try"]:
        args = parse_try_args(argv[1:])
        print(f"Looking for the ESP32 over {describe(args.connection, args.port, args.device)} ...")
        transport = transport_for(args.connection, args.port, args.device)
        return asyncio.run(try_patterns(transport, args.pattern, args.repeat, args.pause, args.connect_timeout_s))

    parser = argparse.ArgumentParser(
        prog="python -m experiment.cue_link",
        description=(
            "Send test cues to the ESP32. The Haptuator should pulse once per message, with the pattern the ESP32 "
            "has (this check sends none)."
        ),
        epilog="To try pulse patterns by feel: python -m experiment.cue_link try --help",
    )
    _add_link_arguments(parser)
    parser.add_argument("--count", type=int, default=10, help="messages to send")
    parser.add_argument("--interval-ms", type=float, default=500.0, help="time between messages")
    args = parser.parse_args(argv)

    link = CueLink(transport_for(args.connection, args.port, args.device)).start()
    try:
        print(f"Looking for the ESP32 over {describe(args.connection, args.port, args.device)} ...")
        if not link.wait_connected(args.connect_timeout_s):
            print(f"FAIL: not connected ({link.last_error or 'timed out'})")
            return 1
        print(f"Connected. Sending {args.count} messages; the Haptuator should pulse once for each.")
        cycle = [message_for(bar, direction) for bar in ("left", "right") for direction in ("entering", "leaving")]
        for i in range(args.count):
            link.send(cycle[i % len(cycle)], time.perf_counter())
            print(f"  {i + 1:>3} {cycle[i % len(cycle)]}")
            time.sleep(args.interval_ms / 1000.0)
        link.flush(2.0)
        records = link.drain()
        written = [r for r in records if r.error is None]
        failed = [r for r in records if r.error is not None]
        if written:
            delays_ms = [1000.0 * (r.write_end_s - r.queued_s) for r in written]
            print(
                f"Written: {len(written)}/{args.count}. Hand-over to written on the PC: "
                f"median {statistics.median(delays_ms):.1f} ms, max {max(delays_ms):.1f} ms."
            )
        for record in failed:
            print(f"  not sent: {record.message} ({record.error})")
        print("This is the PC side only. The delay to the pulse itself is measured with the oscilloscope.")
        return 0 if len(written) == args.count else 1
    finally:
        link.close()


if __name__ == "__main__":
    sys.exit(main())
