# ESP32 cue receiver

The ESP32 side of the top-edge cue (`TopEdgeCue` in `experiment/render_logic.py`). Each time the cue fires, that
is, each time the finger crosses a bar's top edge (entering or leaving), the experiment PC sends one short text
message. The ESP32 then plays a pulse on the **Haptuator Mark II** through a **MAX98357A** amplifier. The PC also
sets the pulse pattern, with a `PATTERN` line each time it connects (see *Pulse pattern* below). On the PC,
`experiment/cue_link.py` sends them during a session with `cue_enabled` set, `python -m experiment.cue_link`
sends test messages, and `python -m experiment.cue_link try` plays candidate patterns
(`experiment/README.md`, *Top-edge cue (Haptuator)*). A phone can send them too, over Bluetooth (see the check at
the end).

**Re-flash the ESP32 once with this version** (*Setup and upload* below). An ESP32 with the earlier version
ignores the `PATTERN` line and plays its built-in pattern; the PC then says the pattern is NOT confirmed.

The board is an **ESP32-C3 Super Mini**. The PC connects to it directly, in one of two ways; the ESP32 always
listens on both, and the PC's `cue_connection` setting picks one:

- **USB** (the default): the Type-C data cable from the board to the PC. The PC needs no Bluetooth, and the cable
  also powers the board.
- **Bluetooth LE**: wireless, as `EA-CUE`. The PC needs Bluetooth.

The Arduino tools below are only used to put this program on the board; there is no Arduino board in between.

On every valid message the ESP32:

- plays the pulse pattern on the Haptuator;
- raises **GPIO 5** (`MARK_PIN`) for 2 ms, for the oscilloscope;
- lights the blue LED (GPIO 8) for 0.1 s;
- prints the message on the serial monitor (115200 baud), for example `EXIT_LEFT at 5123456 us via usb`.

## Message format

The same text messages over either link. Over USB, one line each, ending in a newline (`\n`). Over Bluetooth, one
message per write, where the newline may be left out.

| Message | Sent when the finger crosses the top edge of | ESP32 |
| --- | --- | --- |
| `ENTER_LEFT` | the left bar, going down into the bar | plays the pulse |
| `EXIT_LEFT` | the left bar, going up out of the bar | plays the pulse |
| `ENTER_RIGHT` | the right bar, going down into the bar | plays the pulse |
| `EXIT_RIGHT` | the right bar, going up out of the bar | plays the pulse |
| no message | the finger stays on one side of the top edge, or leaves a bar through its side | nothing |
| `PATTERN …` | sent by the PC right after it connects, before any other message | sets the pattern and answers |
| `GUIDE_LEFT`, `GUIDE_RIGHT` | hybrid guidance: the finger strayed sideways from the bars | plays the 240 ms asymmetric pull towards that side |
| `GUIDE_STOP` | hybrid guidance: the finger is back near a bar while a pull still plays | ends the pull |
| `GUIDE_PRESET <0-9>` | once per connection, with guidance on (`guidance_preset`) | chooses the pull's waveform; answers `GUIDE_PRESET OK <n>` |

The PC sends at most one message per crossing. `TopEdgeCue` decides when: a bar is not re-armed until the finger
is 3 mm away from its top edge, two messages are at least 100 ms apart, and a jump longer than 20 mm is taken as a
lift, not a crossing. Anything else that arrives is ignored and reported on the serial monitor.

The four crossing messages have no sequence number and no reply, so the PC cannot tell whether one was lost.
Latency is measured with the oscilloscope: GPIO 5 or the Haptuator signal against the EA signal. Only `PATTERN`
gets a reply (below).

## Pulse pattern

The pattern is a number of sine bursts (pulses) with a gap between each two. Each pulse starts and ends with a
smooth 5 ms ramp (`RAMP_MS`, fixed), so it does not click. The PC sets it with one text line, over USB or
Bluetooth like the other messages:

```
PATTERN <frequency_hz> <pulse_count> <pulse_ms> <gap_ms> <amplitude> [<decay_ms>]
PATTERN 200 2 25 30 0.2
PATTERN 150 1 40 0 0.15 13
```

| Value | Allowed | |
| --- | --- | --- |
| `frequency_hz` | 90–1000 Hz | the Haptuator's rated range; the datasheet's response peaks near 110 Hz; above about 500 Hz it becomes audible |
| `pulse_count` | 1–4 | a whole number |
| `pulse_ms` | 10–100 ms | each pulse; at least the two 5 ms ramps |
| `gap_ms` | 0–100 ms | between two pulses; not used when `pulse_count` is 1 |
| `amplitude` | above 0, at most 0.2 | fraction of the amplifier's full scale (`AMPLITUDE_MAX`) |
| `decay_ms` | left out or 0, or 1–100 ms | 0: flat bursts with the 5 ms ramps. Above 0: a **decaying click** instead: each pulse rises linearly in 2 ms, falls as `exp(-t / decay_ms)` and fades linearly to zero in its last 5 ms |

The decaying click is the shape of the lab's other ESP32 sketch (150 Hz, one 40 ms click, 2 ms attack, 13 ms decay,
5 ms fade, 5000 / 32767 = 0.15 of full scale). The launcher offers both shapes ("Titreşim deseni"); the second line
above is its click. That sketch's other differences (any byte triggers, 45 ms cooldown, 16 kHz) are not taken
over; its pins are (see *Haptuator and amplifier*). Firmware from before the click answers a six-value line with `PATTERN ERROR expected 5 values`:
upload this sketch before trying the click.

The whole pattern, `pulse_count × pulse_ms + (pulse_count − 1) × gap_ms`, may last at most 250 ms (what the
sample buffer holds). The PC checks the same limits before it sends a pattern (`CUE_*` in `experiment/config.py`),
and also that the pattern is shorter than the 100 ms (`cue_min_interval_ms`) that `TopEdgeCue` keeps between two
messages, so one pattern ends before the next can start. Change the limits in both places together.

The ESP32 answers on the serial port (the USB cable, and the serial monitor) with one line:

- `PATTERN OK 200 2 25 30 0.2 (80 ms)`: the five values as it read them and the pattern's length (for a click
  the decay too: `PATTERN OK 150 1 40 0 0.15 13 (40 ms)`). It plays this pattern from the next message on.
- `PATTERN ERROR <reason>`, for example `PATTERN ERROR amplitude must be above 0 and at most 0.2`: nothing
  changes; the pattern it had stays.

The PC reads this answer over USB. Over Bluetooth it cannot: the answer goes to the serial monitor only, and the PC
reports the pattern as sent but not confirmed.

The new pattern is built between two plays, never while one is playing, and takes effect in the order the lines
arrived: a message sent after the `PATTERN` line plays the new pattern. Building takes some milliseconds, which is
why the PC sends the pattern when it connects and not during a trial.

Until a `PATTERN` line arrives, after every restart, the ESP32 plays its built-in pattern, `DEFAULT_PATTERN` at
the top of the sketch: the same as before the `PATTERN` line existed. **These values are placeholders. Nothing is
decided yet.** The PC's defaults (`cue_*` in `experiment/configs/default.yaml`) are the same.

| Value | Built in | |
| --- | --- | --- |
| `frequency_hz` | 200 Hz | |
| `pulse_count` | 2 | |
| `pulse_ms` | 25 ms | |
| `gap_ms` | 30 ms | |
| `amplitude` | 0.2 | |

The built-in pattern lasts 80 ms.

**Amplitude limit.** `AMPLITUDE_MAX` is 0.2 for now. Raise it only after measuring the voltage across the Haptuator
with the oscilloscope (at most **3.0 V**), and raise `CUE_AMPLITUDE_MAX` in `experiment/config.py` with it.

## Haptuator and amplifier

The Haptuator Mark II (TL002-09-A) is a voice coil: 5.5 Ω, at most **3.0 V** and 0.5 A, rated 90–1000 Hz. It is
driven like a small loudspeaker. **Never connect it to an ESP32 pin directly.** The pin cannot supply the current
and would be damaged. The ESP32-C3 has no analog audio output, so the sketch sends the signal digitally (I2S) to
the MAX98357A.

| ESP32-C3 Super Mini | MAX98357A |
| --- | --- |
| GPIO 4 | BCLK |
| GPIO 3 | LRC |
| GPIO 2 | DIN |
| 5V (or the battery) | Vin |
| GND | GND |
| | `+` and `−` outputs → the Haptuator's two pins |

Leave the amplifier's GAIN and SD pins unconnected. To use other pins, change `I2S_BCLK_PIN`, `I2S_LRC_PIN` and
`I2S_DIN_PIN` at the top of the sketch. These are the pins of the lab's other click sketch (since 20 Dec; before,
BCLK 5, LRC 6, DIN 7 and the mark on GPIO 4), so the same board runs both without rewiring.

The pulse pattern is set by the PC (*Pulse pattern* above).

**Before putting the Haptuator on a finger:** play a pulse and measure the voltage across the Haptuator with the
oscilloscope. It must stay under 3.0 V; `AMPLITUDE_MAX` (0.2) is raised only after that check.

## Setup and upload on the lab PC (Windows, PowerShell)

Once per computer: install the Arduino command line tool. Then **open a new PowerShell window**, so that the
`arduino-cli` command is found.

```powershell
winget install --id ArduinoSA.CLI -e
```

Once per computer: install the ESP32 board package (a few hundred MB).

```powershell
arduino-cli core update-index --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core install esp32:esp32 --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
```

Plug the ESP32 in by USB and find its port (`COM3`, `COM5`, ...):

```powershell
arduino-cli board list
```

Each time: in the repository folder, set the port, then compile, upload and open the serial monitor. Change
`COM5` to the port shown above. `nologo_esp32c3_super_mini` is the ESP32 core's own entry for this board. With it,
the serial monitor works over the board's USB port with no other setting.

```powershell
$PORT = "COM5"
$FQBN = "esp32:esp32:nologo_esp32c3_super_mini"
arduino-cli compile --fqbn $FQBN firmware/esp32_cue
arduino-cli upload -p $PORT --fqbn $FQBN firmware/esp32_cue
arduino-cli monitor -p $PORT --config baudrate=115200
```

The monitor should print `EA-CUE ready on USB and Bluetooth; pattern 200 2 25 30 0.2 (80 ms), until the PC sends
PATTERN`. If it shows nothing, the line was probably printed before the monitor opened. Close the monitor with Ctrl+C. **It must be closed during
a session over USB:** a serial port can be open in one program only.

- **No port appears, or the upload cannot connect:** hold the **BOOT** button while plugging the USB cable in,
  release it, and upload again. Then press **RST** (or plug the cable in again) to start the program. The board
  has no separate USB-serial chip, so no driver is needed.
- **Pins:** GPIO 4, 3 and 2 go to the amplifier (BCLK, LRC, DIN), and GPIO 5 is the oscilloscope mark. GPIO 2,
  8 and 9 decide how the chip starts: GPIO 2 is only the amplifier's DIN input here, which does not pull it,
  so the board still starts normally; if it ever does not, unplug DIN while uploading. GPIO 8 drives the LED and
  GPIO 9 is the BOOT button.

The Arduino IDE works as well: install **esp32 by Espressif Systems** from its Boards Manager, open
`esp32_cue.ino`, choose the board **Nologo ESP32C3 Super Mini** and its port, upload, and open the Serial Monitor
at 115200 baud.

## Bluetooth LE layout

| | UUID | |
| --- | --- | --- |
| Service | `cfdd2bb4-1857-421a-9450-e9c8a92ea3f9` | advertised, device name `EA-CUE` |
| CUE | `03c34c2a-b29f-4040-b812-5778ed2507cd` | PC → ESP32, write with or without response |

## Check over USB, from the serial monitor

With the board plugged in and the serial monitor open (Arduino IDE, or `arduino-cli monitor` above):

1. Type `EXIT_LEFT` and send it with a newline. In the Arduino IDE, set the line ending to "New Line".
2. Expected: the Haptuator gives a double pulse, the LED lights briefly, and the monitor prints
   `EXIT_LEFT at … us via usb`.
3. Send `HELLO`. Expected: `ignored (usb): "HELLO"`, and the Haptuator stays still.
4. Send `PATTERN 150 1 40 0 0.2`. Expected: `PATTERN OK 150 1 40 0 0.2 (40 ms)`. Send `EXIT_LEFT` again: now a
   single, longer pulse.
5. Send `PATTERN 150 1 40 0 0.5`. Expected: `PATTERN ERROR amplitude must be above 0 and at most 0.2`, and the
   next `EXIT_LEFT` still gives the single pulse.
6. Send `PATTERN 200 2 25 30 0.2` to go back to the built-in pattern (or press RST).

Close the monitor afterwards, before the PC checks `python -m experiment.cue_link` and
`python -m experiment.cue_link try`.

## Check with a phone, over Bluetooth

With nRF Connect (Android or iOS):

1. Scan, find `EA-CUE`, connect.
2. On the CUE characteristic (`03c34c2a-…`), write the text (UTF-8) `EXIT_LEFT`.
3. Expected: the Haptuator gives a double pulse, the LED lights briefly, and the serial monitor prints
   `EXIT_LEFT at … us via bluetooth`.
4. Write `ENTER_RIGHT`. Expected: the same, with `ENTER_RIGHT at … us via bluetooth`.
5. Write `HELLO`. Expected: `ignored (bluetooth): "HELLO"`, and the Haptuator stays still.
6. Write `PATTERN 150 1 40 0 0.2` (as a write request, with response). Expected: the serial monitor prints
   `PATTERN OK 150 1 40 0 0.2 (40 ms)`, and the next `EXIT_LEFT` gives a single pulse.

Disconnect the phone afterwards: the ESP32 takes one Bluetooth connection at a time.

## Not done yet

- Choosing the pulse pattern and the amplitude (`python -m experiment.cue_link try` is for that).
- Trying the `PATTERN` line on the ESP32 itself. The sketch compiles, and its parsing and pattern building were
  run on a computer, but not yet on the board, the amplifier and the Haptuator.
- Trying the PC side with the ESP32. It is written, but so far tested only against fake USB and Bluetooth links.
- For Bluetooth: a request for a short connection interval. The PC (Windows) picks the interval, and the latency
  measurement will show whether asking for a shorter one is worth it.


## Guidance pull (hybrid-guidance)

`GUIDE_LEFT` and `GUIDE_RIGHT` play a pull on the same Haptuator: a train of short tugs of an asymmetric wave,
`GUIDE_LEFT` with sign −1, `GUIDE_RIGHT` with +1, as the lab guidance sketch's `L` and `R`. The pull was not felt
clearly enough to the left or right (Ada, 21 Dec), so there are two modes, chosen in the launcher:

- **Ayarlamasız (fixed), preset 9, the default.** The lab guidance sketch as it is: 75 Hz + 0.4 × 150 Hz, one
  continuous 240 ms pull at 0.20 V rms. Every real session uses it.
- **Ayarlamalı (tunable, pilot only), presets 0–8.** Nine trains of tugs that vary what most likely makes the
  direction felt: level, frequency, sharpness of the asymmetry, and rhythm. A pilot picks one on the launcher's bar
  and can change it live with the keys 0–8.

The PC sends the choice with `GUIDE_PRESET <n>` (`guidance_preset` in the design file, 9 by default):

| Preset | Wave | Level | Tugs |
| --- | --- | --- | --- |
| 0 | 50 Hz ramp (5 ms step to +0.6, 15 ms ramp to −1.0; the lab sketch's) | 0.20 V rms | 3 × 80 ms, 50 ms apart |
| 1 | 50 Hz ramp | 0.40 V rms | 3 × 80 ms / 50 ms |
| 2 | 40 Hz ramp | 0.40 | 3 × 75 / 50 |
| 3 | 30 Hz ramp | 0.40 | 3 × 100 / 50 |
| 4 | 50 Hz ramp with a sharper step (2.5 ms) | 0.40 | 3 × 80 / 50 |
| 5 | 40 Hz ramp | 0.40 | 5 × 50 / 40 |
| 6 | 40 Hz ramp | 0.40 | 2 × 150 / 80 |
| 7 | 75 Hz + 0.4 × 150 Hz at 90° (the lab sketch's tone preset) | 0.40 | 3 × 80 / 50 |
| 8 | 50 Hz ramp | 0.60 | 3 × 80 / 50 |
| 9 | 75 Hz + 0.4 × 150 Hz in phase (the lab sketch as it is; fixed mode) | 0.20 | 1 × 240, continuous |

Each tug of 0–8 is a whole number of cycles and starts on a zero crossing, so it starts and ends without a click; every
wave has zero mean. 0.60 V rms of the ramp is about 1.1 V peak, well under the Haptuator's 3.0 V; check it once on
the oscilloscope before using preset 8. Only one sketch runs on the ESP32 at a time, so this one carries both the
top-edge cue and the guidance; the guidance sketch itself is not needed on the board. The pull is played in 10 ms
pieces and stops as soon as another message waits, so a top-edge pulse is never held up by more than about 10 ms.
The PC also sends `GUIDE_STOP` when the finger comes back within the 10 mm threshold before the pull is over, so
there is never a pull near the bars. The 1.2 s
cooldown of that sketch is kept on the PC (`guidance_min_interval_ms`). 30–75 Hz is below the Haptuator's rated
90–1000 Hz: the pull comes from the asymmetry, so check by hand that it is felt, and which way.
