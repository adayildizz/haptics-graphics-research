# BarTopCues: the top-edge cue firmware (30 Dec)

`BarTopCues.ino` is the lab's sketch, as it came (Ada's lab colleague, 30 Dec). Upload it to the ESP32 that drives the
Haptuator in place of `firmware/esp32_cue` (Arduino IDE, ESP32 Arduino core 3.x; on the C3, enable USB CDC On Boot).

It holds 15 ready-made cues (`LIST` prints them). The PC still decides the box (its size, and when the cue plays);
at connect it sends only:

| Line | What it does |
| --- | --- |
| `P <n>` | picks cue 1-15 (`cue_preset`, the launcher's "4. Titreşim" list) |
| `V <level>` | its level in V rms, 0-0.60 (`cue_level_vrms`, 0.20 by default) |
| `ENTER_LEFT` / `ENTER_RIGHT` | plays the picked cue (the box's every pattern) |

The firmware answers `P` and `V` with its status line; the start screen shows whether it confirmed the cue and level,
and says LIMITED if the firmware plays it lower than asked. Its own limits stay as they are: every sample at most
0.60 V peak (1 dB margin). That is far below the 0.295 PATTERN setting of `firmware/esp32_cue` (~3 V peak to peak):
measure across the Haptuator with the oscilloscope.

Things to know:

- A new `ENTER_*` starts the cue again from the beginning (no queue). The PC's box lockout is the picked cue's length
  plus `cue_box_rest_ms` (at least `cue_min_interval_ms`), so a cue always finishes first. The longest, P13 Impact,
  is 150 ms.
- It refuses a `PATTERN` line above 0.20 of full scale, so `cue_preset: 0` (the PATTERN line) needs
  `firmware/esp32_cue`. The launcher marks those two shapes "eski firmware".
- USB only: it has no Bluetooth. The PC finds it on USB by its answer to `PING` ("ERROR use P 1 to P 15.", which
  changes nothing).
- Its distance tone (`D`) stays in the sketch; the experiment branch never sends `D`, so it stays silent.
