# Tactile Bar Graph Perception Experiment

Psychophysics experiment measuring the JND (just noticeable difference) for tactile bar height on an electroadhesion haptic display, using the method of constant stimuli. The goal is to characterize tactile height discrimination without visual information, enabling data access for non-visual users.

## Hardware

| Component | Specification |
|-----------|---------------|
| Tactile display | Electroadhesion, 4V peak, 125 Hz carrier frequency |
| Position sensor | Nexio NIB170BP infrared frame, ~100 Hz |
| Interface | IR frame presents as virtual mouse via OS driver |
| Force sensor | ATI Nano17 (FT05411) under the glass, ATI DAQ F/T box, NI PCI-6034E card; recorded through a session with `force_sensor: true` |

## Experimental Design: Method of Constant Stimuli

One base (reference) height and one bar width are fixed per session (a "configuration"). Comparison heights are placed symmetrically around the base at fixed percentage offsets (`±delta_max_pct` by default), with a fixed number of trials per level -- no staircase, no reversals. Every parameter of this design is a field on `ExperimentConfig` (see `config.py`), loaded from a YAML/TOML file; nothing about the design is hard-coded.

- `levels = linspace(-delta_max_pct, +delta_max_pct, n_levels)`, dropping the 0% level unless `include_zero_level` is set.
- `comparison_height_mm = base_height_mm * (1 + level)`.
- `trials_per_level` reps per level, plus `catch_trial_pct` extra easy (±`delta_max_pct`) trials as a lapse/attention check.
- Reference/comparison side (left/right) is counterbalanced within each level, across the whole block rather than within each sub-block.
- Trial order is randomized **within blocks**, not by one shuffle of the whole set. Each block holds `sweeps_per_block` presentations of every level (default 1, so blocks of `n_levels`), and order is shuffled inside the block. The seeded RNG makes this reproducible; the seed actually used is always logged, even when `rng_seed` is left unset (a fresh one is drawn and recorded).

### Why blocked, not one global shuffle

Both schemes give each level its configured number of trials and both are unbiased *on average*. The difference is what happens within a single session, which is what a threshold is estimated from. Measured over 2000 seeds of the default design (6 levels x 10 trials + 6 catch):

| | one global shuffle | blocked (default) |
| --- | --- | --- |
| A level's trials split between first and second half | 4.6 apart on average, worst 10-0 | exactly even, always |
| Sessions with a 4-6 split or worse | 84% | 0% |
| Longest run of the same level | up to 6 | 2 |
| Same level within a 10-trial window | up to 7 | 3 |
| Four or more catch trials in one third of the session | 28% | 0% |
| A third of the session with no catch trial at all | 23% | 5% |

A session runs ~20 minutes, over which fatigue, learning, and the skin's coupling to the surface all drift. A global shuffle leaves level confounded with time-on-task by exactly that much, and the drift lands on the threshold estimate. Blocking removes the confound by construction and caps same-level runs at two (one at each side of a block boundary).

Catch trials are placed one per block, at a random position inside it, for the same reason: sampling attention across the session works poorly if a quarter of sessions leave a third of the session unsampled.

`sweeps_per_block: 2` gives blocks of 12 instead of 6. Balance is still exact and runs cap at 4; the trade is that with blocks of exactly one sweep the last trial of a block is in principle determined by the preceding five. That is not a realistic concern for a blindfolded 2AFC height judgment, but the wider block is there if a design wants it. `trials_per_level` must be divisible by `sweeps_per_block`.

Both bars are rendered simultaneously on a split screen. Bar interior = signal ON, exterior = OFF.

## Rendering Method

The signal is on exactly while the latest position sample is inside a bar, and
off otherwise. This is the only rule on `main`; nothing is predicted and no
switch is timed between samples. The earlier rules are kept on the
`render-modes` branch for comparison: `predictive` (switch at the instant the
finger's velocity says it will cross an edge) and `timed_legacy` (stay on for
`bar_width / entry speed` after entry, after Sun et al. 2023). The start screen,
the console and the session's config snapshot still name the rule (`position`),
so sessions stay comparable with ones recorded under the other rules.

**The signal follows position only.** Contact (the frame's touch flag, see
*Contact* under the movement trace) is recorded but not used for the signal.
The frame sometimes reports a lift, for up to about 2 s, while the finger is
still on the glass; switching off on a lift turned those into dropouts the
participant could feel, and a finger that is really lifted cannot feel the
signal anyway. So a lift inside a bar leaves the signal on, as the cursor keeps
reporting its last position. On touching down again the rule starts afresh,
because the cursor has jumped; a switch at that moment is logged with edge
`touch`.

All four edges of a bar are treated alike (left, right, top, bottom), from any
direction. The finger is tested against the bars at their **configured
millimetre size**; what is drawn on the operator's screen is the pixel-rounded
rectangle (up to one pixel different).

**Who switches the output.** One scheduler thread (`signal_scheduler.py`) is the
only code that writes `OUTP ON` / `OUTP OFF` to the generator during a session.
The trial loop sends it a plan every frame; a newer plan replaces the pending
one. Decisions are made once per frame (60 per second), from the position read
in that frame, so a switch can only happen at a frame.

Settings (in the YAML config and the supervisor form):

```yaml
signal_watchdog_ms: 100.0     # no plan from the trial loop for this long -> signal off
```

A config saved before the other rules were removed still loads: its
`render_mode`, `predict_*` and `latency_compensation_ms` keys are ignored.

Each bar crossing ("pass") is logged per trial with its entry speed and time in
the bar.

### Before the first real session: timing check

The scheduler aims to start each planned write within 1 ms of its planned
instant (95th percentile). That depends on the computer. On the lab PC, run:

```
python -m experiment.signal_scheduler
```

It uses a fake device and contacts no generator. It reports the planned-to-write
delay with the main loop idle and under the trial's own drawing loop, and ends
with `PASS` or `FAIL`. If it fails, do not run a session; the fallback is to
move the scheduler into its own process. The delay inside the generator
(output relay, carrier phase) is not part of this figure and has to be measured
with an oscilloscope.

### Before the first real session: input check

```
python -m experiment.input_probe
```

Opens a fullscreen window for 15 s (no generator, no trial). Slide one finger
around, lift it and touch again a few times. It reports how many position
reports per second reach the program and answers three questions: are position
reports kept apart rather than merged into one per frame (judged against the
loop rate it measured; it cannot tell whether every report the frame produced
arrived), is contact reported as a mouse-button press, and is it reported as
touch events. The summary is also
saved to `experiment/data/input_probe_<time>.json`. The answers decide whether
recording a contact flag and sampling per report are worth adding.

### Before the first real session: Haptuator cue check

Only for sessions with `cue_enabled` (see *Top-edge cue (Haptuator)* below).
Once per computer, in the experiment's Python: `pyserial` for the USB cable
(the default), `bleak` for Bluetooth.

```
python -m pip install pyserial bleak
```

Put the program on the ESP32 first (since 30 Dec `firmware/BarTopCues/README.md`: the lab's 15 cues, picked in the launcher; before, `firmware/esp32_cue/README.md`), plug it in
with the Type-C data cable, close any serial monitor, then:

```
python -m experiment.cue_link
```

It finds the ESP32 on USB and sends ten messages, half a second apart. The
Haptuator should pulse once for each. It reports how many were written and how
long the PC took to hand each one over. That is the PC side only: the delay to
the pulse itself is measured with the oscilloscope, on the ESP32's GPIO 5 or the
Haptuator signal against the EA signal.

- `--port COM5` names the port, if it is not found by itself.
- `--bluetooth` sends over Bluetooth instead, to `EA-CUE` (`--device` for
  another name).
- `--count` and `--interval-ms` change the defaults.

This check sends no pattern: the Haptuator plays whatever pattern the ESP32
has (its built-in one after a restart).

To choose the pulse pattern by feel:

```
python -m experiment.cue_link try --port auto --pattern 200,2,25,30,0.2 --pattern 150,1,40,0,0.2 --repeat 3 --pause 1.5
```

Each `--pattern` is `frequency_hz,pulse_count,pulse_ms,gap_ms,amplitude`
(the five `cue_*` pattern settings below, with the same limits). For each one
in turn it sends the pattern, prints it with the ESP32's answer, and plays it
`--repeat` times, `--pause` seconds apart. Without `--pattern` it tries those
two: the current placeholder (a double 25 ms pulse at 200 Hz) and a single
40 ms pulse at 150 Hz. It goes over USB unless `--bluetooth` is given, and
stops if the ESP32 does not take patterns (the earlier firmware). It restores
nothing afterwards: the ESP32 keeps the last pattern tried until it restarts,
and every session sends its own pattern when it connects. Put the chosen values
into the session's settings.

### Safety

The output is switched off when a trial ends, when the session ends, when the
scheduler hits an error (the session then ends as `aborted`, with everything
recorded so far on disk), when the trial loop sends no plan for
`signal_watchdog_ms`, and when the program exits normally, through an exception,
Ctrl+C or a closed window. **If the process is killed or crashes, the output can
stay on.** That was already true before this change. The operator must then
switch the generator's output off by hand.

### Known limits

- **Every switch is late.** A switch happens at the first frame that shows the
  finger past an edge, so it comes up to one frame interval (about 17 ms, i.e.
  1.7 mm at 100 mm/s) after the crossing. At the top edge the lag has a
  direction: an upward exit stays on above the top (the bar feels taller), a
  downward entry starts below it (the bar feels shorter).
- **A short visit can be missed.** A finger that clips a bar's corner between
  two frames is never seen inside it, and that visit gives no signal.
- **Not every IR update is seen.** The position is read once per frame, so about
  40% of the frame's ~100 Hz updates are never read, and a position is 0-10 ms
  old when read. That age adds to the lag above.
- **Practice speed guidance uses the two-point speed**, which swings between
  about 55 and 127 mm/s for a true 100 mm/s for the same reason. It was left as
  it is.
- **The scheduler is occasionally late.** On the development Mac about one
  switch in a few hundred started 2-11 ms late (the operating system, or a
  pygame call in the main loop that holds the interpreter lock), although the
  95th percentile stayed far below 1 ms. The timing check prints the count.
- **The carrier limits edge precision.** One period of the 125 Hz carrier is
  8 ms, which is 0.8 mm at 100 mm/s.

## Force sensor

An ATI Nano17 force/torque sensor (serial FT05411, calibration SI-12-0.12)
sits under the glass. ATI's DAQ F/T box turns its six strain gauges into six
voltages, which the NI PCI-6034E card in the lab PC samples (device `Dev1`,
inputs `ai0`-`ai5`, differential). A session can record it from start to end
(see *Force sensor in a session*); the trial loop itself never reads it.

- `force_daq.py`: the **force reader**, a process of its own that reads the
  card at 1 kHz, writes every sample (raw volts) to its own SQLite file and
  publishes the newest one for the experiment (`ForceReader.latest()`).
  `load_force(path)` reads a file back.
- `ati_calibration.py`: reads the sensor's ATI calibration file (`.cal`) and
  turns six gauge voltages minus their zero into Fx, Fy, Fz (N) and Tx, Ty, Tz.
- `force_session.py`: the force sensor during a session (start, hands-off
  steps, a reader that stops, stop); used by `main.py`.

Lab protocol for the stage 2 checks, step by step (in Turkish): [`force_lab_protocol.md`](force_lab_protocol.md).

### Force sensor in a session

Switch it on with `force_sensor: true` (in the panel: **Kuvvet sensörü**, tab
*Donanım / İşleme*, next to the calibration file). The movement trace must be on
as well (`record_main_trace: true`), because it is what lines the force data up
with the finger; the config refuses the sensor without it. With the switch off a
session runs exactly as before. The card settings stay in the config file:
`force_device` (`Dev1`), `force_first_channel` (0: `ai0`-`ai5`), `force_terminal`
(`diff`), `force_range_v` (10), and `force_zero_s` (3 s, the hands-off steps).
`force_cal_file` (`FT05411.cal`) is relative to the repository root, or a full
path. `force_fake: true` uses the fake source instead of the card, to try the
flow on a computer without it.

What changes in the session:

- **Start.** While the session is set up, before *Ready to begin*, the screen
  says *Starting the force sensor ...* and the reader process starts (a few
  seconds on Windows). It reads the calibration file first. If either fails the
  session does not start: the reason is on the screen and, in full, in the
  console, and the program exits with code 1.
- **Hands-off steps.** Right after the operator continues from the *Practice
  trials* screen and from the *Main block* screen, the screen shows *Hands off
  the screen* with a countdown of `force_zero_s` seconds. Make sure the
  participant's hands are off the glass before pressing Space there. Escape
  exits as on the other screens. Only the start and end of each step are noted;
  the zero is computed afterwards from the quietest 0.5 s inside it.
- **During the trials** nothing reads the sensor. Between trials the program
  checks that the reader is still running. If it has stopped, the session goes
  on: a warning is printed once and the trace notes it; the force data end there.
- **End.** After the signal is switched off, the reader is stopped; it writes
  its last samples and its summary is printed and noted in the trace.

Files, next to the trace in `experiment/data/`:

- `<session_id>_force.sqlite3`: every raw sample (six gauge volts, 1000 per
  second) with times on `time.perf_counter`; no calibration is applied
  (`force_daq.load_force` reads it back).
- `<session_id>_trace.sqlite3` as before, plus `force_*` rows in
  `trace_metadata` (JSON where not plain text): `force_file`, `force_cal_file`,
  `force_card` (source, card settings, rate, the calibration's serial),
  `force_hands_off` (`block`, `start_s`, `end_s` of each step),
  `force_reader_summary` (samples, reads, clock offset, error) and, only if
  something went wrong, `force_reader_problem` (when it was noticed, samples
  so far, the error).

**Clock.** The reader times its samples on the experiment's `time.perf_counter`
(both processes read the same system clock; the reader measures and removes the
small offset between them at start). The trace keeps every attempt's start on the same clock
(`attempts.trial_start_s`, trace schema 4), so a cursor sample or event is at
`trial_start_s + t_us / 1e6`, to the microsecond. The force samples' times come
from a line through all reads of the card (`force_daq.fit_sample_times`), which
the card's own clock and its drift fix to within half a millisecond over half an
hour in the tests. What is left, the delays of the IR frame and of the force
chain themselves, is what `analysis.force_sync` measures.

### Checking a session: `analysis.force_sync`

```
python -m analysis.force_sync experiment/data/P01_<time>_trace.sqlite3 --out experiment/data/force_sync
```

It finds the force file and the `.cal` file from the trace (the `.cal` as
configured, else by name in the repository root or next to the trace), takes
the zero from the hands-off steps (each sample uses the latest step before it),
turns the volts into forces through the calibration and nothing else, and uses
the press force Fn = -Fz. Every difference is IR minus force, so a positive
number means the IR frame is later.

- **(a) Touch timing.** A press starts when Fn rises above 0.03 N and ends when
  it falls below 0.015 N. Each `contact_down` / `contact_up` of the trace is
  paired with the nearest press start / end within 0.3 s; it prints how many
  paired, the median and the interquartile range.
- **(b) Position.** While Fn > 0.1 N the torques give where the finger
  presses, in the sensor's axes: x = Ty / Fn, y = -Tx / Fn (mm). These are
  compared with the IR position of every finger-down cursor sample, shifted by
  a lag from -150 to +150 ms; at each lag a similarity transform (rotation,
  scale, shift, and a mirror if that fits better) is fitted. It prints the lag
  with the smallest residual, that residual's RMS in mm (and the one at lag 0),
  and the transform: the sensor's rotation against the screen, whether it is
  mirrored, the scale (should be about 1) and where the sensor axis is on the
  screen.

With `--out` it also writes `<session>_force_sync.csv` (each contact event, its
paired force time and the difference) and `<session>_force_sync.png` (the time
differences, the residual over the lag, and both paths at the best lag).

### Force check

```
python -m experiment.force_measure --label weights --cal PATH\TO\FT05411.cal
```

(`--fake` instead of the card options tries the tool without a card.) It runs
in the console (no window) in three steps, saying what
to do: hands off the screen for `--zero-s` s (default 3), recording for
`--seconds` (default 30), hands off again. The zero of each hands-off step is
each gauge's mean over the quietest 0.5 s of it, because hands often come back
early; the noise there is printed. While recording it prints, four times a
second and averaged over the last 0.2 s, the press force Fn = |Fz|, the
lateral force Ft = sqrt(Fx² + Fy²) and Fx, Fy, Fz with their signs. Put known
weights on the glass to check them: 50 g is 0.49 N. At the end it prints the
drift: the end zero minus the start zero. **The sign of Fz depends on how the
sensor is mounted**; the weight test shows which one it is. Without `--cal`
every value is in uncalibrated volts, and the tool says so.

**EA on and off while recording.** With `--ea-every S` the tool switches the
EA signal by itself during the recording: off for the first S seconds, then on,
off, on, ... every S seconds, and off during both hands-off steps and at the
end. It sets the generator up as the experiment does (`--config`, default
`default.yaml`: carrier and voltage) and switches it through the same handle
the experiment gives its scheduler. Each live line ends with `EA ON` / `EA off`,
and every switch (when it was due and when the generator had taken it, on the
samples' clock) is in the summary under `ea`. If the generator cannot be
reached it stops with `GENERATOR ERROR`. `--fake-generator` runs the schedule
without the generator. If the process is killed, switch the output off by hand.

Other options: `--device Dev1 --first-channel 0 --terminal diff|rse|nrse|default
--range-v 10 --data-dir DIR`. Files, in `experiment/data/` by default:

- `force_<label>_<time>_force.sqlite3`: every raw sample, as the reader wrote it;
- `force_<label>_<time>_summary.json`: settings, the `.cal` file name, serial
  and part number, both zeros (volts), noise, drift, the start and end of each
  step on the samples' clock, the sample count and any reader error.

The file keeps raw volts; the calibration is applied when reading back.

### Timing check with the reader running

```
python -m experiment.signal_scheduler --with-force
```

The timing check from above, with the force reader reading the card for its
whole length (the same card options as above; `--fake-force` uses the fake
source instead). Afterwards it prints the reader's sample count and any error.
PASS and FAIL mean the same as without it.

### Setup on the lab PC

- `pip install nidaqmx` in the experiment's Python.
- The NI-DAQmx driver from NI. **Check before upgrading it**: the PCI-6034E is
  an old E Series card that newer driver versions may no longer support.
- The device name (`Dev1`) is the one NI MAX shows for the card.

## Procedure

Each session runs as a single participant-facing fullscreen flow. The
participant is blindfolded and wears headphones; the screen is for the
operator. **Nothing is pressed between START and the end** (Ada, 21 Dec): every
step is spoken to the participant and goes on by itself, the operator's screen
counting it down. **Escape** safely exits at any point (as does closing the
window), and **P** asks for a pause: it is taken after the trial that is running
(“Short break.”) and held until P again (“We continue.”). Both are operator keys,
deliberately out of reach of the participant's answering hand.
The task is two-alternative forced choice (2AFC): two bars are rendered
side-by-side and the participant decides which is **taller**.

The participant explores with the **index finger of the dominant hand** and
answers with the **other hand** on the arrow keys, which the operator places on
the side of the non-exploring hand. Record which hand explores in
`dominant_hand` (`left` / `right`); it is written to every trial row and the
config snapshot so exploration strategies can be compared by hand.

From the moment the program starts until it exits, **continuous masking noise**
(`masking_noise`, level `masking_noise_volume`) plays in the headphones from a
reserved mixer channel, masking the rig; the cues and the practice voice play
over it (`experiment/masking_noise.py`). It is **white noise** by default;
`masking_noise_type: brown` switches to the brown noise of the original
September spec. Both are normalised to the same peak, but white noise is
about 10 dB louder (A-weighted) and harsher at the same `masking_noise_volume`,
so check the level with the headphones after switching.

1. **Start screen.** The session opens on a "Ready to begin" screen showing the
   mode, the base height/width, and whether the signal generator and the ESP32
   are connected. It counts down 5 s with a short beep each second, then begins.
   With the force sensor, each block starts with the hands-off step: “Please lift
   your hand off the screen.”, 3 s counted down with a beep each second, then
   “Thank you. You can touch the screen again.” After each block's spoken
   sentence there are 1.5 s of quiet before the first trial's pips.
2. **Practice block** (skipped if `n_practice_trials == 0`). `n_practice_trials`
   easy trials drawn from the `practice_easiest_levels` largest level magnitudes
   (with the default design: ±20% and ±30%), **feedback forced on**, under the
   same response limit as the main block (unanswered practice trials are re-shown
   at the end of the round, subject to the same `max_trial_attempts` cap).
   Because the participant is blindfolded, feedback is **spoken**
   (`practice_spoken_feedback`: “Correct” / “Incorrect”) as well as shown on
   screen for the operator. Optional spoken speed coaching says “Faster,”
   “Good speed,” or “Slower” after a stable speed reading; it is disabled
   throughout the main block. Voice output uses native Windows SAPI through
   PowerShell on Windows, `say` on macOS, and `espeak` or `spd-say` on Linux.

   **Pass mark.** A round passes when at least
   `ceil(practice_pass_fraction × n_practice_trials)` trials were answered
   correctly (default 0.75 × 16 = **12**); timed-out trials count as wrong. Below
   that, the operator sees the score, the participant hears “The practice block
   will be repeated,” and after 2 s a freshly shuffled round runs. There is no cap on rounds
   (the operator can always end the session with Escape). Every practice row in
   the CSV and every practice attempt in the trace carries its `practice_round`.
3. **Main block.** The full shuffled constant-stimuli sequence (levels + catch
   trials, interleaved). **Feedback is off** here unless `feedback: true` is set.
   With the default `break_every_n_trials: 0` the block runs **continuously**:
   no break screens, nothing for the participant to talk about, matching the
   briefing. Set it to a positive number to pause on a break prompt every that
   many answered trials (resumed with **P**, as the operator's pause).
4. **End screen.** A "Session complete" message confirms data was saved.

Within a single trial the participant slides a finger across the touch surface to
explore the two bars. The electroadhesion signal is delivered over the **bar
interior only** (interior = ON, exterior = OFF), so each bar is felt as a raised
region whose width is governed by the timing method above. When ready, the
participant responds with either keyboard layout:

- **Left arrow** (or **Numpad 4**, which carries the ◀ legend on a numpad) — the
  left bar felt taller.
- **Right arrow** (or **Numpad 6**, ▶) — the right bar felt taller.
- **Escape** (main keyboard, operator only) — safely exit the experiment. Numpad
  0 and Numpad Enter do nothing, so a stray press by the answering hand cannot
  end the session.
- **P** (operator only) — pause after this trial; P again continues.

Every trial, **practice included**, runs under the same response limit
(`response_timeout_s`, 30 seconds by default), with a visible countdown that turns
red for the final five seconds — practice is where the participant should first
meet the clock, not the main block. Two short synthesized cues mark the two ways a
trial can end (`experiment/audio_cues.py`):

- **Answer registered** — a brief rising blip. Identical for correct and incorrect
  answers, so it never leaks feedback in the no-feedback main block; it only means
  "recorded, moving on".
- **Time expired** — a soft descending chime: slow attack, falling interval, long
  release. Deliberately an invitation back to the task rather than an alarm.

An unanswered trial is **not** dropped and **not** replaced on the spot. It is
deferred to a retry pool that is replayed, reshuffled, once the whole scheduled
sequence has been shown, so the session still collects the configured number of
responses. The handover into that retry round is silent — no announcement screen,
no break prompt — so from the participant's side a repeated trial is just the next
trial.

`max_trial_attempts` (default 3, first showing included) is what keeps the retry
loop finite: it caps how many times any one trial is presented, so total
presentations are bounded by `n_trials * max_trial_attempts` no matter how many go
unanswered. A trial that uses up its attempts is recorded as `exhausted` — logged
to the console and left in the trace database as a `timeout` attempt, costing one
observation at its level rather than stalling the run. The curve fit only ever
consumes `answered` rows, so none of this reaches the psychometric estimate.

Response time is logged per completed trial for reference. Which side holds the
reference vs. the comparison is counterbalanced within each level, and a response
is scored correct when it matches the objectively taller side.

### Blind test variant

Setting `blind_test_mode: true` hides the bars visually so they can be located
**by touch alone** — no on-screen rectangles, only the haptic signal and a touch
cursor. This enforces the study's premise of height discrimination *without*
visual information, and is the condition of interest for non-visual data access;
leave it `false` for sighted-guided piloting and rig checks.

## Repository Structure

```
experiment/
├── main.py              # Entry point: the constant-stimuli session, or --dry-run
├── config.py            # Rig constants + ExperimentConfig (the single design-parameter source)
├── constant_stimuli.py  # Level generation + trial scheduling (no pygame dependency)
├── stimulus.py          # Generator connection and the VISA write helpers
├── render_logic.py      # Pure render decisions: bars, the position rule, top-edge cue (no pygame, no VISA)
├── signal_scheduler.py  # The one thread that switches the output; watchdog; timing benchmark
├── cue_link.py          # USB / Bluetooth link to the ESP32 that plays the top-edge cue; lab check, pattern try-out
├── trial_render.py      # Per-trial glue: sample -> plan -> scheduler -> trace events
├── input_probe.py       # Rig check: position reports per second, and whether contact is reported
├── force_daq.py         # Force reader process: the NI card at 1 kHz, every sample to SQLite, newest in shared memory
├── ati_calibration.py   # ATI .cal file: gauge voltages to Fx, Fy, Fz, Tx, Ty, Tz
├── force_measure.py     # Force check on the console: zero, noise, live forces, drift
├── force_session.py     # The force sensor during a session: start, hands-off steps, stop, facts in the trace
├── trial.py             # Single trial logic, per-pass logging
├── display.py           # Pygame UI and screen layout
├── data_logger.py       # CSV/JSON logging
├── configs/             # Example YAML configs (default.yaml)
├── organize_data.py     # Moves older, flat session files into the grouped data folder
└── data/                # Output: participants/<code>/<date>_<time>_<condition>/, pilot/<code>/...

analysis/
├── fit_psychometric.py  # Psychometric-function fitting (psignifit preferred, scipy MLE fallback),
│                         # plotting, ideal-observer simulation. No pygame dependency; runs standalone
│                         # on saved CSVs.
├── trace_movement.py    # Per-attempt finger animations (GIF/MP4)
├── exploration_maps/    # Visit-count and dwell-time maps per trial and per participant
├── exploration_timeline/ # Time-coloured finger paths and region-over-time strips per trial and session
├── render_replay/       # Replays a recording through the position rule; edge errors in mm; top-edge cue sweep
└── force_sync.py        # Force sensor vs IR frame: touch timing and position lag of a session

firmware/
└── esp32_cue/           # ESP32-C3 sketch: receives the top-edge cue over USB or Bluetooth, plays it on the Haptuator
└── BarTopCues/          # the lab's sketch (30 Dec): 15 ready-made cues, picked with P <n>, level V <v rms>; USB only

tests/                   # pytest: level generation, scheduling, psychometric-fit recovery
```

## Configuration (`ExperimentConfig`, loaded from YAML)

```yaml
base_height_mm: 10.0
bar_width_mm: 10.0
inter_bar_gap_mm: 40.0   # >= 3.0 mm (BANA 3.4.3.13; Tang & Beebe 1998)

delta_max_pct: 0.30
n_levels: 7               # odd -> the 0% midpoint is dropped: ±10/±20/±30, six real levels
include_zero_level: false
trials_per_level: 10
sweeps_per_block: 1       # each block holds this many of every level
catch_trial_pct: 0.10

feedback: false
n_practice_trials: 16
practice_easiest_levels: 2       # practice draws from the 2 largest magnitudes: ±20%, ±30%
practice_pass_fraction: 0.75     # 16 trials -> at least 12 correct or the block repeats
practice_spoken_feedback: true   # spoken Correct/Incorrect (the participant is blindfolded)
break_every_n_trials: 0          # 0 = no break screens; the main block runs continuously
response_timeout_s: 30.0  # response time limit, practice trials included
max_trial_attempts: 3     # first showing + retries; bounds the retry loop
practice_voice_feedback: true
ideal_finger_speed_mm_s: 100.0
ideal_speed_tolerance_pct: 0.30
record_main_trace: true   # practice attempts are traced too, tagged is_practice / practice_round

masking_noise: true       # continuous masking noise in the headphones for the whole session
masking_noise_type: white # white | brown
masking_noise_volume: 0.30

blind_test_mode: false   # true -> hide bars, locate them by touch only (no visual)

force_sensor: false       # true -> record the force sensor through the session (needs record_main_trace)
force_cal_file: "FT05411.cal"  # relative to the repository root, or absolute
force_device: "Dev1"      # the card settings: not in the panel
force_first_channel: 0
force_terminal: "diff"
force_range_v: 10.0
force_zero_s: 3.0         # each hands-off step, before practice and before the main block

rng_seed: null           # null -> random, but the resolved seed is always logged
participant_id: ""
dominant_hand: ""        # "left" | "right": the exploring hand; arrow keys go under the other
mode: constant_stimuli   # the only mode
```

Run with:

```
python -m experiment.main --config experiment/configs/default.yaml --participant P01
python -m experiment.main --config experiment/configs/default.yaml --dry-run         # ideal-observer sanity check, no pygame/hardware
```

Fit a saved session:

```
python -m analysis.fit_psychometric experiment/data/participants/P01/*/P01_*_trials.csv --out fit.png
```

Animate the finger path of every main-block trial from the session's trace (see
*Movement trace* below; heat maps come from `analysis/exploration_maps`):

```
python -m analysis.trace_movement animate experiment/data/participants/P01/<session folder>/P01_<ts>_trace.sqlite3 --out out/P01/anim
```

### Data folder

Each session gets its own folder (Ada, 21 Dec), and every file of the session goes there, named as before
with the session id (`<code>_<YYYYMMDD>_<HHMMSS>`) first:

```
experiment/data/
├── participants/                  # real sessions
│   └── P03/
│       ├── 2026-12-21_1430_ea/    # <date>_<time>_<condition>
│       │   ├── P03_20261221_143005_trials.csv
│       │   ├── P03_20261221_143005_config.json
│       │   ├── P03_20261221_143005_trace.sqlite3 (+ -wal/-shm while it is open)
│       │   ├── P03_20261221_143005_force.sqlite3
│       │   └── notes.txt          # what was run (summary, code version) + room for the operator's notes
│       └── 2026-12-21_1515_cue/
└── pilot/                         # pilots, kept apart: same layout
    └── PILOT1/...
```

A session is a pilot when its code starts with `PILOT` or `TEST`, or when the launcher used a pilot setting
(a `--levels` set, or a noise level other than the design file's); `pilot_session` in the config snapshot
says which. Older sessions that wrote their files flat into `data/` are moved into this layout with
`python -m experiment.organize_data` (lists only) and then `--apply` (moves; deletes nothing). The
launcher, the replay tab and the analysis scripts search the whole folder, so both layouts are read.

### Trial log (`<session_id>_trials.csv`)

Every trial the participant was actually shown gets a row — practice included,
unanswered included — told apart by the **`outcome`** column:

| `outcome` | meaning | in the trace DB |
| --- | --- | --- |
| `answered` | a response was given; the only rows the curve fit consumes | `answered` |
| `timeout` | the response window closed and the trial was deferred for another attempt | `timeout` |
| `exhausted` | the last attempt allowed by `max_trial_attempts` also expired | `timeout` |
| `aborted` | the exit key, a closed window or a signal failure ended the trial, and with it the session | `aborted` |

The vocabulary lines up with the trace database's per-attempt `outcome`, so the
CSV and the replay recordings describe the same set of events. The one refinement
is `exhausted`: whether a timeout was the *last* allowed attempt is a scheduling
fact rather than a property of the attempt itself, so the trace still stores it as
`timeout`.

On every non-`answered` row `response` and `correct` are left **blank** rather than
`0`: no judgment was made, and a `0` would read as a wrong answer. `response_time_s`
holds how long the trial was actually open, and `passes_json` still describes what
the finger was doing — so "was the participant exploring or idle?" stays answerable
from the CSV alone, without opening the trace database.

Practice rows carry `is_practice = 1`. `analysis/fit_psychometric.py` skips both
practice and non-`answered` rows, so the psychometric fit is unaffected by any of
this. CSVs written before the column existed load as `answered` (they only ever
contained answered trials).

### Movement trace

With `record_main_trace: true`, each constant-stimuli session also creates
`<session_id>_trace.sqlite3` in its session folder (see *Data folder*). It records every attempt of
every **practice and main-block** trial, including attempts that end in timeout
or abort; practice attempts are tagged `is_practice = 1` with their
`practice_round`, main-block attempts have `is_practice = 0`. Cursor samples (screen px and surface mm, speed,
side, signal state, ~60 Hz) are accumulated in small in-memory batches and
SQLite writes run on a dedicated worker thread, so the real-time trial loop
never performs disk I/O. The trace is intended for the offline replay,
animation and heat-map tools; none of those run during an experiment.

`cursor_samples.signal_on` is the state **the frame asked for**, sampled together
with the position. It does not show when the output actually switched. The real
switches are in `trace_events` (no schema change; times in microseconds from the
start of the trial, taken from `time.perf_counter()`):

| `event_type` | Written | Payload |
| --- | --- | --- |
| `signal_write` | once per switch of the output | `kind` (`plan`: decided at a frame, or the reason the trial ended), `on`, `planned_us`, `write_start_us`, `write_end_us`, `bar`, `edge` (`left`, `right`, `top`, `bottom`), `x_mm`, `y_mm`, `vx_mm_s`, `vy_mm_s` (0 or empty: no velocity is estimated), `mode` (`position`) |
| `signal_watchdog` | each time the watchdog switches the signal off | the same |
| `sample_stats` | once per trial | sample count, interval min / median / p95 / max in ms, number and share of samples whose position had not changed, the scheduler's busy-wait margin, `mode` |
| `signal_on`, `signal_off` | when the frame-level state changes | as before |
| `contact_down`, `contact_up` | when the finger touches or leaves the glass | `active_side` |

A trial is not closed until every write returned by the scheduler is in the trace.

**Contact (trace schema 3).** The touch frame reports a finger on the glass as the
left mouse button held down. `cursor_samples.contact` records it per sample, and
`contact_down` / `contact_up` events mark the changes. A device that never
reports touch would otherwise look like a finger that is never down, so contact
is only trusted once the device has reported a touch at least once in the
session. Until then `contact` is written as 1 (unknown), and the program prints
a warning at the end of the first trial. The signal does not use contact either
way. `sample_stats` says which case applied
(`device_reports_touch`). Recordings from schemas 1 and 2 have no `contact`
column and still load; opening one for writing adds the newer columns in place.
`analysis/exploration_maps` uses the column instead of its lift-off estimate
whenever it is present.

**Trial clock (trace schema 4).** Every `t_us` of an attempt (cursor samples and
events) counts from the moment `run_trial` started, `trial_start`. Schema 4 keeps
that moment as `attempts.trial_start_s`, on `time.perf_counter()`, so a sample's
time on that clock is `trial_start_s + t_us / 1e6`. The force sensor's file uses
the same clock, which is how the two line up (see *Force sensor in a session*).
Older traces load as before, with `trial_start_s` empty. `trace_metadata` also
holds session-level facts as key/value rows (the `force_*` keys, see *Force
sensor in a session*).

#### Per-trial animation (`analysis/trace_movement.py`)

```
python -m analysis.trace_movement animate TRACE [--trial N] [--include-practice] [--speed 2] [--fps 30] [--format gif|mp4] --out DIR
```

`animate` writes one GIF (or MP4, if `ffmpeg` is on the PATH) per attempt: the
two bars to scale in surface millimetres (reference blue, comparison green,
taller side named in the title), the full path so far in grey, the last second
in red, and the fingertip as a marker that is green while the electroadhesion
signal is on. The HUD shows time, speed and the side being touched.
While the trace's `contact` flag says the finger is lifted, the path breaks,
the marker is hidden and the HUD says `finger LIFTED`; without the break, a
lift and a touch elsewhere would show as a stroke between the two points.
Traces recorded before the flag existed (schema v3) are drawn as finger down
throughout. Use `--speed 0.5` to play at half speed.

#### Exploration maps (`analysis/exploration_maps/`)

```
python -m analysis.exploration_maps DATA [--participant ID|all] [--cell-mm 2] [--margin-mm 10] [--out DIR]
       [--normalize per-trial|none] [--freeze-mm 0.5] [--freeze-ms 200] [--jump-mm 10]
       [--keep-end-freeze] [--include-practice]
```

`DATA` is one `*_trace.sqlite3` file or a folder of them. The script only reads
the trace (opened read-only) and does not import the experiment package. For
every trial it writes one figure with two panels, **visit count | dwell time**,
in screen coordinates with both bars outlined, plus the raw grid as CSV. For
every participant it writes one aggregated figure in a **reference/comparison
frame**: trials whose reference bar was on the right are mirrored, so the
reference bar is always on the left and every comparison height is dashed on
the right. Output goes to `<data folder>/exploration_maps/<participant>/<session>/`;
`trials.csv` there lists what was excluded from each trial.

- **Visits** count entries into a cell. The straight segment between two
  samples is rasterised, so a fast movement does not skip cells and consecutive
  samples in one cell add nothing.
- **Dwell** sums real time from the sample timestamps, split across the cells a
  segment crosses in proportion to the length inside each. The dwell map plus
  the time spent outside the grid equals the in-contact time of the trial.
- **Contact.** The trace has no touch flag, so lift-off is estimated: a *freeze*
  is the finger staying within `--freeze-mm` of one point for `--freeze-ms`. A
  freeze before the first movement is excluded, as is one followed by a
  single-step jump of `--jump-mm` (the finger was in the air). A freeze that
  continues smoothly is a resting finger and counts as dwell. The freeze that
  lasts until the response is excluded unless `--keep-end-freeze` is given, and
  is reported either way. Jump segments are always excluded. If a `contact`
  column is ever added to `cursor_samples`, it is used instead. Every figure
  title names the method and the milliseconds excluded.
- **Aggregation** defaults to `--normalize per-trial`: each trial's map is
  divided by its own total before averaging, so long trials do not dominate.
  `none` gives plain sums. Only finished main-block trials are pooled.

The supervisor GUI runs this for the session that just ended (see below).

#### Exploration timeline (`analysis/exploration_timeline/`)

```
python -m analysis.exploration_timeline DATA [--participant ID|all] [--band-mm 4] [--overhang-mm 4]
       [--arrow-every-mm 20] [--margin-mm 10] [--include-practice] [--out DIR]
```

The heat maps show where the finger went but not in which order. This tool
shows the order. `DATA` is one `*_trace.sqlite3` file or a folder of them,
opened read-only. Output goes to
`<data folder>/exploration_timeline/<participant>/<session>/`:

- **One figure per trial.** Left: the finger path over the bars, coloured from
  blue (trial start) to red (response), with start and end marked and an
  arrowhead every `--arrow-every-mm` of path. The line breaks while the finger
  is lifted. Right: one lane per region with the stretches of time the finger
  spent there; the total time and the number of entries are printed beside
  each lane.
- **`overview.png`.** One strip per trial, in recording order, on a shared
  time axis. Colour says which bar: solid for its top edge, hatched for the
  rest of that bar's regions.
- **`segments.csv`.** Every run of consecutive samples in one region: start,
  end, duration. A run lasts until the next run starts.

Every sample falls in exactly one region; the first matching rule wins:

1. *no contact*: the trace's `contact` column says the finger is lifted. A
   recording without the column (before schema 3) is taken as finger down
   throughout, so a cursor left where the finger last was shows up as time in
   that region even if nothing touched the screen.
2. *off the active surface*: outside the haptic area, e.g. below the bars'
   baseline.
3. *top edge, inside / outside* (per bar): within `--band-mm` below or above the
   top edge. The band reaches `--overhang-mm` past the corners.
4. *side edge, inside / outside* (per bar): within `--band-mm` of a side edge.
5. *body*: inside the bar. *above*: over the bar, above the top band.
6. *between the bars*, at any height; otherwise *outer sides*.

Regions are named by role (reference, comparison), not by screen side.
"Inside" regions are where the signal is on.

The 4 mm band default is set for 20 mm bars. A moving finger travels a median
2–2.6 mm between two frame reports, and a band narrower than that step is
often jumped over; at 4 mm about 9 in 10 edge crossings leave a sample in the
band. On 10 mm bars the two 4 mm side bands leave only a 2 mm body, so run
recordings with 10 mm bars with `--band-mm 2.5 --overhang-mm 2.5`.

#### Render replay (`analysis/render_replay/`)

```
python -m analysis.render_replay TRACE [--out DIR]
python -m analysis.render_replay --synthetic [--out DIR]
```

Runs the position rule's decision code (`experiment/render_logic.py`, the same
module the trial loop uses, and nothing else from the experiment package) over
recorded finger positions. For every bar edge the finger crossed it reports how
far past the edge the finger was when the rule switched the signal, in mm (+ = after the crossing). The top edge is reported as its effect
on felt height: **upward exit, + = the bar feels taller; downward entry, - = the
bar feels shorter**. If the signal was still on when the finger came back in,
the figure is the furthest the finger got outside and the case is counted under
"never off". The table gives median, 5%, 95% and largest value per edge type,
the number of visits the rule missed altogether, and the time it had the signal
on away from any bar. The `mode` column is always `position`; the replay of the
other rules is on the `render-modes` branch.

**Lifts.** As in the trial loop (`TrialRenderer.frame`), the signal follows
position only: a lift does not switch it off, and the contact flag is not used
for the signal. A recording with a `contact` column (schema 3) uses that column
to judge the switches, not to make them. The column already holds the trial
loop's decision (contact trusted only once the device has reported a touch), so
it is used as recorded. The true path is split at each lift: nothing is drawn
or extrapolated across the jump from the lift point, an end of a visit that a
lift or a touchdown cut short gets no edge error, and time off the glass is not
judged. A signal still on at a touchdown counts from the touchdown for the visit
there. Above the table the tool prints the number of lifts,
the time lifted, and how many visits began with a touchdown or ended with a lift
inside a bar. Recordings without the column (schemas 1 and 2) are replayed as if
the finger never lifted.

`--synthetic` uses a built-in session with a known finger path and what a 60 Hz
loop polling a 100 Hz frame would record of it, and prints two tables: judged
as a recording would be, and judged against the finger path itself.

What the figures do not include:

- The recording's `signal_on` column is sampled in the same frame as the
  position, so it cannot show a delay. The figures come from replaying the
  decisions, with the true path taken as straight lines between samples.
- How old a position already was when it was read is invisible in a recording.
  Only the second synthetic table shows it.
- A lift the touch frame does not report is invisible too: the cursor's jump is
  then taken for a movement.
- Switches are assumed to happen at their planned instant. Scheduler lateness,
  the VISA write and the generator's own delay are not included; the last two
  need an oscilloscope.

Open the interactive replay browser with:

```bash
python -m experiment.replay
```

The left panel lists trace databases and their attempts in chronological order.
Select an attempt, then use **Play/Pause**, **Restart**, or the clickable timeline.
The left/right arrow keys seek by one second and Space toggles playback.
While the trace's `contact` flag says the finger is lifted, the cursor dot is
hidden and the bottom line says `Finger lifted`. A deterministic
`demo_replay_trace.sqlite3` recording is created automatically so the browser
can be evaluated before real participant traces are available. Pass
`--no-demo` to hide that recording.

#### Top-edge cue (Haptuator)

**The box (the professor, 29 Dec; the default, `cue_zone: box`).** The cue now
plays in a box as wide as the bar and `cue_box_mm` = 20 mm tall at its top
(`cue_box_place`: `centered` on the top edge, 10 mm above and 10 mm below, by
default since 30 Dec; `inside`, the bar's top 20 mm, or `above`). The decision is `TopBoxCue` in `render_logic.py`. With
`cue_box_play: repeat` (the default) the pulse pattern plays as soon as the
finger gets into the box, and again and again while it stays there; out of the
box, or with the finger lifted, nothing new starts. `enter` plays it once per
entry instead. After each pattern nothing new is sent for the pattern's length
and `cue_box_rest_ms` (50 ms; never less than `cue_min_interval_ms`): a pattern
always plays to its end and two never run into each other, however fast the
finger goes in and out (Ada, 29 Dec). An entry during that time is not kept for
later; when it is over, a pattern starts only if the finger is in a box then.
The time is shared by both bars (one Haptuator). The ESP32 gets `ENTER_LEFT` or
`ENTER_RIGHT` for every pattern, so the firmware is unchanged. Each pattern is a
`cue_crossing` event, direction `entering` (first in the box) or `inside` (a
repeat); an entry held back is one with outcome `interval`. `cue_zone: line`
keeps the earlier cue, described below.

A short vibration pulse on the Haptuator Mark II when the finger crosses a
bar's top edge, entering or leaving. The decision is `TopEdgeCue` in
`render_logic.py`. With `cue_enabled` set, every trial runs it and sends each
pulse as a text message (`ENTER_LEFT`, `EXIT_LEFT`, `ENTER_RIGHT`,
`EXIT_RIGHT`) to an ESP32-C3, over the USB cable or over Bluetooth LE. The
ESP32 plays the pattern on the Haptuator through a MAX98357A amplifier
(`cue_link.py`, `firmware/esp32_cue/`). The PC sets the pulse pattern on the
ESP32 each time it connects (the `cue_*` pattern settings below); the values are
still placeholders. Since 30 Dec the ESP32 runs `firmware/BarTopCues`: with
`cue_preset` 1-15 (the launcher's "4. Titreşim" list) the PC sends `P <n>` and
`V <cue_level_vrms>` instead of the PATTERN line, and the box lockout follows
that cue's length. The rules:

- **Detected, not predicted.** The crossing is found on the straight step
  between two samples, and the pulse fires at the sample that shows it. A pulse
  can come late, but never for a crossing that did not happen. The interpolated
  crossing time and point are kept, so the lateness can be measured.
- **Both directions.** A downward entry and an upward exit both fire, with the
  same pattern, tagged `entering` or `leaving`.
- **Corner tolerance `c`.** The top edge counts `c` mm beyond each side of the
  bar, so a diagonal pass over a top corner fires. Leaving through a side
  without crossing the top line does not.
- **Re-arm distance `d`.** A bar that fired is disarmed until the finger is at
  least `d` mm from its extended top edge. At the first sample and at every
  touchdown, a bar is armed if and only if the finger is that far away. Each bar
  has its own state.
- **Lifts.** Nothing fires while the finger is lifted, and the step to a
  touchdown is never a crossing.
- **Jump guard `J`.** A finger-down step longer than `J` mm is taken as a lift
  and a touchdown. The touch frame can miss a short lift, and an actuator on the
  finger is felt in the air too.
- **One actuator.** Pulses are at least `min_interval` apart, whichever bar
  they are for, and one crossing gives one pulse at most. Where two extended
  edges overlap (equal heights, gap under `2c`), the crossing is the nearer
  bar's.
- The bars are the configured ones, whatever the render mode. Practice and
  catch trials get pulses as well.

Defaults: `d` = 3 mm, `c` = 1 mm, `J` = 20 mm, and `min_interval` = 100 ms,
which is a placeholder until the pulse pattern is chosen.

**In a session.** The settings are:

- `cue_enabled`: off by default;
- `cue_connection`: `usb` (the default; the Type-C data cable, no Bluetooth
  needed) or `bluetooth`;
- `cue_port`: for USB, `auto` or a port name such as `COM5`. `auto` takes the
  ESP32-C3's own USB port at once (Espressif's vendor ID); otherwise it asks every
  USB serial port, boards with a CH340/CP210x/FTDI chip first, whether the cue
  firmware answers (`PING`, which any firmware version answers and which plays
  nothing), and uses the first that does. The error names the ports it tried. No
  other program, such as a serial monitor, may
  have the port open;
- `cue_device_name`: for Bluetooth, `EA-CUE`;
- `cue_rearm_mm`, `cue_corner_mm`, `cue_jump_mm` and `cue_min_interval_ms`:
  `d`, `c`, `J` and `min_interval`;
- the pulse pattern: `cue_frequency_hz` (90–1000 Hz; above about 500 Hz it
  becomes audible), `cue_pulse_count` (1–4), `cue_pulse_ms` (10–100 ms, each
  pulse with a 5 ms ramp at each end), `cue_gap_ms` (0–100 ms, between two
  pulses) and `cue_amplitude` (fraction of the amplifier's full scale, above 0
  and at most 0.2 until the voltage across the Haptuator has been measured with
  the oscilloscope; at most 3.0 V). Defaults: 200 Hz, 2 × 25 ms, 30 ms apart,
  0.2, the firmware's built-in pattern. The whole pattern,
  `cue_pulse_count × cue_pulse_ms + (cue_pulse_count − 1) × cue_gap_ms` (80 ms
  by default), must be shorter than `cue_min_interval_ms` and at most 250 ms;
  the config refuses anything else. **Not decided yet**: the try-out command
  above, `python -m experiment.cue_link try`, is for choosing them.

All of them are on the supervisor form as well.

At the start, the session connects to the ESP32 and waits up to 15 s for it.
On every connection, the first thing it sends is the pattern, as a line
`PATTERN 200 2 25 30 0.2` (the five values in that order;
`firmware/esp32_cue/README.md`, *Pulse pattern*). Over USB it then waits up to
0.5 s for the ESP32's answer, `PATTERN OK …` or `PATTERN ERROR <reason>`; the
link counts as connected, and messages go out, only after that. The ESP32 must
have been flashed once with the firmware that knows this line: the earlier
firmware ignores it and plays its built-in pattern. The start screen gets a
second line, for example
`Cue: connected, pattern 2 x 25 ms at 200 Hz, 0.2 - confirmed.`, or
`NOT confirmed (old firmware?)` when there was no answer (or the earlier
firmware's `ignored` line), `REFUSED by the ESP32` after `PATTERN ERROR`, and
over Bluetooth, which cannot read the answer, `not confirmed`. The
console says the same at more length. A pattern that is not confirmed does not
stop the cue. Without a link the start screen says `Cue: NOT connected!`; the
session runs on with EA only, and the link keeps trying in the background.
Sending never holds up the trial loop. A message is dropped rather than sent
late if the link is down, or if it is still waiting 100 ms after the trial loop
handed it over: a late pulse would be felt in the wrong place.

The session record keeps the pattern: the five settings are in the config
snapshot (`<session_id>_config.json`) and in the trace's session config like
every other setting, and `cue_pattern_log` lists each connection's `PATTERN`
line, what became of it (`state`: `confirmed`, `error`, `ignored`, `no reply` or
`unchecked`), the ESP32's answer (`detail`) and when (`at_s`, on
`time.perf_counter`). It is in the config snapshot as of the start screen, and
in the trace's `trace_metadata`, written again at the end with any reconnection.

The trace of each attempt gets:

- a `cue_crossing` event for every top-edge crossing, with its outcome
  (`pulse`, `disarmed`, `interval` or `jump`);
- a `cue_sent` or `cue_failed` event for every message.

```
python -m analysis.render_replay --pulses TRACE [TRACE ...] [--out DIR] [--rearm 2,3,5] [--corner 0,1,2,3]
       [--jump 10,20,30] [--min-interval-ms 100]
```

Replays the cue over recorded traces for every combination of the listed
values. For each setting it prints: pulses per trial (main, catch and practice
apart); true top-edge crossings that got no pulse and why, with the path
travelled since the pulse that disarmed the bar; pulses that exist only because
of the tolerance; jump-guard hits and how many would have fired; how far past
the top line the finger was at the firing sample (median and 95%, entering and
leaving apart); pulses within 300 ms of one at the same bar; and the
entering/leaving split. `--out` writes the table and every crossing as CSV.
Recordings with and without a contact column are reported apart. Without one,
the finger is taken to be on the glass throughout, so only the jump guard
separates lifts. Not included: how old a position was when it was read, the
loop's own delay, and the driver's and actuator's delays.

Why these defaults (recordings of 14 October with contact, 158 trials):

- `J` = 20: every top crossing on a 10–20 mm step (26) went on in the same
  direction at the next step, with no lift within 10 frames, so these were fast
  strokes, not glitches. `J` = 10 would drop them all. The three longer steps
  that cross a top edge are two relocations of 190–250 mm and a 29 mm jump
  against the direction of travel. The price: such fast entries are seen late
  (95th percentile 9.9 mm below the top, against 4.0 mm with `J` = 10).
- `c` = 1: it fires for 19 passes through a corner (the finger inside the bar
  within 3 frames of the crossing), `c` = 2 for 20. Pulses with the finger not
  in the bar within those frames grow faster: 19 at `c` = 1, 32 at `c` = 2, 42
  at `c` = 3. At the smallest gap the configuration allows (3 mm), extended
  edges of 1 mm never overlap.
- `d` = 3: half the pulses fire with the finger 1.5 mm or more past the top
  line. With `d` = 2, 38% fire at least 2 mm past it, so the bar re-arms at
  once; with `d` = 3, 17% fire at least 3 mm past it. 21 of 336 true crossings
  get no pulse because that bar's last pulse disarmed it, after a median 3.5 mm
  of travel since that pulse (`d` = 2: 10, `d` = 5: 34).

### Supervisor launcher (GUI)

`experiment/gui.py` is a small Tkinter control panel for the supervisor, so
repeat sessions don't require re-typing config values or CLI flags by hand:

```
python -m experiment.gui
```

It opens pre-filled with the design file (`experiment/configs/session.yaml`,
the file the lab launcher uses), so a field nobody touched holds the session's
value; **Varsayılana Sıfırla** goes back to it. (It used to open on
`.last_used.yaml` or `default.yaml`, which put 10 mm bars and blind test mode
off into the form.) Apply writes the form values to `.last_used.yaml`, hides
the panel, and launches the participant-facing pygame
screen (`experiment.main`) as a subprocess; the panel reappears automatically
once that session ends.

After the session process has exited, the panel starts
`analysis.exploration_maps` on that session's trace in the background and
reports the result in the status line. Maps and a `<session>_maps.log` go to
`experiment/data/exploration_maps/`; a failure only leaves that log.

The **Past Recordings** tab lists saved trace databases and their attempts in
chronological order. Selecting an attempt opens Play/Pause, Restart, and
timeline controls and renders the replay directly inside the launcher window;
it does not create a separate Pygame window. Replay modules are loaded only
when that tab is opened and playback is stopped before an experiment starts.
Answered attempts show the selected side (Left or Right), prefixed by a check
mark for a correct response or a cross for an incorrect response. With
Auto-next enabled, the player waits briefly at the end of an attempt and then
continues with the next attempt in chronological order.

## Key References

- Sun et al. (2023). Investigating the minimum perceived linewidth of electroadhesion devices. *Displays*, 76, 102342.
- Holmes & Tamè (2023). Two-point discrimination. *(methodology rationale for separated bar design)*
- Tang & Beebe (1998). *(inter-bar spacing baseline)*

## Starting a session

**The conditions (the paper's table).** Since 30 Dec (Ada) the operator picks one condition per session in the launcher (`python -m experiment.start P01 ea|v|cue|conflict`); inside it the 7 levels × 10 trials and the reference side come in a random order (70 trials), and a conflict session practises with EV (no shift). The order between conditions is the operator's (no order check any more). The 29 Dec design below, all four mixed trial by trial (`mixed`), is still there from the command line: the conditions are **E**, electroadhesion only; **V**, the Haptuator's box cue alone with the electroadhesion off (`ea_enabled: false` for that trial: the renderer never switches the signal on); **EV**, both; **EVC** (EV conflict), EV with the reference bar's cue box moved `cue_conflict_mm` up (10 mm, TEMPORARY until the professor decides; negative moves it down). The conditions are listed in `conditions`, and their per-trial settings are `config.TRIAL_CONDITIONS`. With 7 levels × 10 trials that is 4 × 70 = 280 main trials, in blocks of 28 that hold every condition × level once, shuffled, with the reference side half left and half right within each condition × level. Practice uses E, V and EV only (`practice_conditions`), because practice gives feedback. A break comes every 70 trials (`break_every_n_trials`; P goes on). The trials CSV has `condition`, `ea_on`, `cue_on` and `cue_shift_mm` per trial, and `analysis/fit_psychometric.py --by-condition` fits one curve per condition. **Box size (Ada, 30 Dec):** the cue box is centred on the bar's top edge, half above and half below (`cue_box_place: centered`); its height can be tried at 20 mm (the design file: 10 mm above + 10 mm below), 10 mm or 6 mm from the launcher's "Kutucuk yüksekliği" or `--box 20|10|6`; the thin ones make the session a pilot. In every size the box plays when the finger comes in from any side. **Resuming:** a session that stopped part-way goes on with `python -m experiment.start P01 --resume` or the launcher's "Yarım kalan oturumu sürdür" box. That starts a new session with the same design and seed, skips practice and runs only the trials not done yet, numbered as in the whole session; its snapshot names the earlier part in `resume_session` (`resume.py`). The distance vibration of 29 Dec stays on `main` and is not on this branch; the ESP32 firmware is the same for both. Single-condition sessions are still there for pilots (`ea`, `v`, `cue` = EV, `conflict`). In the lab, double-click `Deneyi Baslat.bat` in the repository folder (`Deneyi Baslat.command` on a Mac), or run `python -m experiment.lab`. It opens one small window: participant code, the four conditions (nothing to choose) with the resume box, exploring hand, a readiness list (earlier sessions of this participant, calibration file, NI card, ESP32 on USB) and a START button that stays grey while a check is red. After the session the window comes back with the number of main trials and the percent correct. The window also asks for the vibration shape ("Titreşim deseni"): the design file's double pulse (200 Hz, 2 × 25 ms, the default) or the decaying click of the lab's other ESP32 sketch (150 Hz, 40 ms, 13 ms decay, 0.15; `cue_decay_ms` above 0, needs the current firmware). The choice changes only the `cue_*` pattern values, is shown with its `PATTERN` line before the start, and is saved in the config snapshot. A bar sets the masking noise level for the pilot's listening test ("Dinle" plays it for 3 s at that level); it starts at the design file's `masking_noise_volume`, any other value shows an orange PİLOT warning (and a question at the start), and the level used is saved in the config snapshot. The full form is behind "Gelişmiş ayarlar" and is only for rig checks and pilots. Opened from there (`python -m experiment.gui --advanced`) it starts at the design file's values, leaves out what the launcher sets itself (participant, hand, condition, noise level), and **Apply starts nothing**: it saves only the settings changed in it to `experiment/configs/.advanced_overrides.yaml` (not versioned) and goes back to the launcher. Closing it without Apply keeps nothing. The launcher then uses those changes on top of the design file, lists them as an orange "Gelişmiş ayarlar" warning (and asks at the start), and "Gelişmiş değişiklikleri sil" goes back to the design file alone.

The same thing from a terminal, one command per session:

```bash
python -m experiment.start P01 --hand right            # E, V, EV and EVC trials mixed
python -m experiment.start P01 --resume                 # go on with P01's newest session where it stopped
python -m experiment.start P01 ea --hand right          # one condition only (pilots): ea, v, cue, conflict
```

The design comes from `configs/session.yaml` (base 100 mm, width 20 mm, force sensor on; the levels are not final). The command changes only `participant_id` and the condition settings (`mixed_conditions`, `cue_enabled`, `ea_enabled`, `cue_conflict`), so the conditions cannot differ in anything else; they are saved in the session's config snapshot.

Before anything starts it prints a summary: participant, condition, base height and bar width, the levels, practice trials per round, main trials (with the catch trials), response timeout, masking noise type and volume, force sensor with its calibration file and whether that file exists, cue with its connection and port, and `blind_test_mode`. It refuses to start if the force sensor is on and the calibration file is missing, and warns if `data/` already holds sessions of this participant ID. Press Enter to start or Ctrl+C to cancel. Options: `--levels normal|dar|cok-dar|genis` (a pilot level set: ±10/20/30, ±5/10/15, ±4/8/12 or ±13.3/26.7/40 %; without it the design file's levels are used, and the launcher takes the same flag, e.g. `Deneyi Baslat.bat --levels dar`), `--windowed` (a debug window), `--yes` (no Enter), `--config PATH` (another design file). The session itself runs through `experiment.main`, exactly as from the GUI.

### What the participant hears

The participant is blindfolded (or blind) and the operator does not talk during a session, so every transition is heard, through the system voice (Windows SAPI, `say` on macOS) or a synthesized tone:

| When | What |
| --- | --- |
| Practice starts | "Practice begins." (with spoken feedback on: "... After each answer you will hear whether it was correct.") |
| Each trial starts | two short equal pips (C5), and the masking noise fades in (40 ms) |
| The participant explores | the masking noise only; with `masking_noise_trials_only: true` (default) it plays only from the trial's start to its answer, timeout or stop, so no sentence or feedback is spoken over it |
| An answer is recorded | the rising response blip; in practice also "Correct" / "Incorrect" |
| Time runs out | the soft falling timeout chime (no warning before it: nothing interrupts the participant while exploring) |
| Practice is repeated | "The practice block will be repeated." |
| Before each block, with the force sensor | "Please lift your hand off the screen.", the zeroing window, then "Thank you. You can touch the screen again." |
| Main block starts | "Practice is over. The main part begins. There is no feedback from now on." |
| A break (only with `break_every_n_trials`) | "Short break." ... "We continue." |
| The session ends | "The session is complete. Thank you." |
| The session stops early (Escape, signal or force sensor error) | "The session has stopped. Please wait." |

Without a system voice the console warns once and the sentences are shown on screen only.
