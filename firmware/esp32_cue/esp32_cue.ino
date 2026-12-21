// ESP32 side of the top-edge cue: receives cue messages from the experiment PC and plays a pulse on the Haptuator
// through a MAX98357A amplifier. The messages come over the USB cable or over Bluetooth LE; both are always open,
// and the PC's settings decide which one it uses.
//
// The PC sends one text line each time the finger crosses a bar's top edge: ENTER_LEFT, EXIT_LEFT, ENTER_RIGHT or
// EXIT_RIGHT. On each one the ESP32 sends the pulse pattern to the amplifier over I2S, raises MARK_PIN (for the
// oscilloscope), lights the board LED, and prints the message on the serial monitor. The PC sets the pattern with
// one more line, PATTERN (see handlePattern); until one arrives, the ESP32 plays DEFAULT_PATTERN. The pattern values
// are placeholders until the lab chooses them. The wiring is in README.md.
//
// Guidance back to the bars (hybrid-guidance): GUIDE_LEFT and GUIDE_RIGHT play an asymmetric "pull", a train of
// short tugs felt one way; the sign gives the direction. The waveform, level and rhythm are one of nine presets
// (GUIDE below), chosen with a GUIDE_PRESET line (see handleGuidePreset). Any message that arrives while a pull plays
// cuts it short, so a top-edge pulse is never held up by one. GUIDE_STOP only does that: the PC sends it when the
// finger is back near a bar mid-pull.
//
// Written for the ESP32-C3 Super Mini and the ESP32 Arduino core 3.x. On another board, check the pins and
// LED_ACTIVE_LOW.

#include <BLEDevice.h>
#include <BLEServer.h>
#include <ESP_I2S.h>
#include <math.h>

static const char *DEVICE_NAME = "EA-CUE";
static const char *SERVICE_UUID = "cfdd2bb4-1857-421a-9450-e9c8a92ea3f9";
static const char *CUE_UUID = "03c34c2a-b29f-4040-b812-5778ed2507cd";  // PC -> ESP32: one message per write

static const char *MESSAGES[] = {"ENTER_LEFT", "EXIT_LEFT", "ENTER_RIGHT", "EXIT_RIGHT", "GUIDE_LEFT", "GUIDE_RIGHT",
                                 "GUIDE_STOP"};
static const int GUIDE_LEFT_INDEX = 4;
static const int GUIDE_RIGHT_INDEX = 5;
static const int GUIDE_STOP_INDEX = 6;  // plays nothing; arriving, it ends a pull that is playing
static const size_t MESSAGE_COUNT = sizeof(MESSAGES) / sizeof(MESSAGES[0]);

static const int MARK_PIN = 5;  // high for MARK_US from each valid message's arrival, for the oscilloscope
static const uint32_t MARK_US = 2000;
static const uint32_t LED_MS = 100;
static const bool LED_ACTIVE_LOW = true;  // the Super Mini's blue LED (GPIO 8) lights when its pin is low

// Haptuator Mark II (TL002-09-A): 5.5 ohm, at most 3.0 V and 0.5 A, rated 90-1000 Hz. It is driven like a
// loudspeaker, by the amplifier. A GPIO pin cannot drive it.
// The lab board's wiring (Ada, 20 Dec: the same pins as the lab's other click sketch, so the board needs no
// rewiring). GPIO 2 is a strapping pin: it only listens (the amplifier's DIN), which leaves the boot as it is.
static const int I2S_BCLK_PIN = 4;  // MAX98357A BCLK
static const int I2S_LRC_PIN = 3;   // MAX98357A LRC
static const int I2S_DIN_PIN = 2;   // MAX98357A DIN
static constexpr uint32_t SAMPLE_RATE_HZ = 48000;

// The pattern: pulseCount sine bursts of pulseMs each, gapMs apart. Two shapes:
//  - decayMs 0 (bursts): each burst starts and ends with a smooth RAMP_MS ramp and is flat in between.
//  - decayMs > 0 (decaying click, after the lab's other click sketch): a CLICK_ATTACK_MS linear rise, then
//    exp(-t / decayMs), and a CLICK_FADE_MS linear fade to zero at the end.
// The PC sends its own with a PATTERN line; DEFAULT_PATTERN plays until one arrives (after every restart).
struct Pattern {
  float frequencyHz;
  int pulseCount;
  float pulseMs;
  float gapMs;      // between two pulses; not used when there is one
  float amplitude;  // fraction of the amplifier's full scale
  float decayMs;    // 0: flat bursts; above 0: decaying click with this time constant
};
// Placeholders. Nothing is decided yet.
static const Pattern DEFAULT_PATTERN = {200.0f, 2, 25.0f, 30.0f, 0.2f, 0.0f};
static constexpr uint32_t RAMP_MS = 5;  // fixed
static constexpr float CLICK_ATTACK_MS = 2.0f;  // decaying click: fixed, as in the other sketch
static constexpr float CLICK_FADE_MS = 5.0f;

// What a PATTERN line may ask for. The PC checks the same limits before it sends one (CUE_* in
// experiment/config.py): change both together.
static constexpr float MIN_FREQUENCY_HZ = 90.0f;  // the Haptuator's rated range; above ~500 Hz it becomes audible
static constexpr float MAX_FREQUENCY_HZ = 1000.0f;
static constexpr int MAX_PULSE_COUNT = 4;
static constexpr float MIN_PULSE_MS = 2 * RAMP_MS;  // the two ramps must fit in a pulse
static constexpr float MAX_PULSE_MS = 100.0f;
static constexpr float MAX_GAP_MS = 100.0f;
static constexpr float MIN_DECAY_MS = 1.0f;  // decayMs is 0 (bursts) or in MIN_DECAY_MS-MAX_DECAY_MS
static constexpr float MAX_DECAY_MS = 100.0f;
static constexpr uint32_t MAX_PATTERN_MS = 250;  // what the sample buffer holds
// Fraction of the amplifier's full scale. Raise it only after measuring the voltage across the Haptuator with the
// oscilloscope (at most 3.0 V) at this amplitude, and raise CUE_AMPLITUDE_MAX on the PC with it.
static constexpr float AMPLITUDE_MAX = 0.2f;

// The guidance pull (Ada, 21 Dec: it must feel clearly left or right, and be tugs, not one continuous buzz): a train
// of short tugs with silence between them. Each preset sets the waveform of one cycle, its frequency and level, and
// the train's rhythm; GUIDE_LEFT plays it with sign -1, GUIDE_RIGHT with +1 (the PC can swap them). Levels are
// across the Haptuator with the MAX98357A's GAIN pin floating (9 dB); 0.60 Vrms of the ramp is ~1.1 V peak, well
// under the Haptuator's 3.0 V. Each tug is a whole number of cycles. experiment/config.py (GUIDANCE_PRESET_*) names
// the same presets and their total length: change both together.
static constexpr int GUIDE_PRESETS = 10;
// 9 is the lab guidance sketch as it is (its default: 75 Hz + 0.4 x 150 Hz at 0 deg, 240 ms without a break, 0.20 Vrms):
// the launcher's "fixed" mode and every real session. 0-8 are the pilot's tug trains ("tunable" mode).
static constexpr int GUIDE_DEFAULT_PRESET = 9;
enum GuideShape : uint8_t { RAMP, TONES };
struct GuidePreset {
  GuideShape shape;
  float hz;        // cycles per second
  float stepFrac;  // RAMP: the sharp step's share of the cycle (the rest ramps back); 0.25 is the lab sketch's.
                   // TONES: the second harmonic's phase in degrees
  float vrms;      // level across the Haptuator
  int tugs;        // tugs per pull
  float tugMs;     // each tug, rounded to whole cycles
  float gapMs;     // silence between two tugs
};
static const GuidePreset GUIDE[GUIDE_PRESETS] = {
    {RAMP, 50.0f, 0.25f, 0.20f, 3, 80.0f, 50.0f},    // 0: reference, the lab sketch's ramp and level
    {RAMP, 50.0f, 0.25f, 0.40f, 3, 80.0f, 50.0f},    // 1: twice the level
    {RAMP, 40.0f, 0.25f, 0.40f, 3, 75.0f, 50.0f},    // 2: lower frequency
    {RAMP, 30.0f, 0.25f, 0.40f, 3, 100.0f, 50.0f},   // 3: lower still
    {RAMP, 50.0f, 0.125f, 0.40f, 3, 80.0f, 50.0f},   // 4: sharper step (2.5 ms)
    {RAMP, 40.0f, 0.25f, 0.40f, 5, 50.0f, 40.0f},    // 5: quick, frequent tugs
    {RAMP, 40.0f, 0.25f, 0.40f, 2, 150.0f, 80.0f},   // 6: slow, long tugs
    {TONES, 75.0f, 90.0f, 0.40f, 3, 80.0f, 50.0f},   // 7: 75 Hz + 0.4 x 150 Hz at 90 deg (the lab sketch's), stronger
    {RAMP, 50.0f, 0.25f, 0.60f, 3, 80.0f, 50.0f},    // 8: three times the level: the ceiling
    {TONES, 75.0f, 0.0f, 0.20f, 1, 240.0f, 0.0f},    // 9: the lab sketch as it is: one 240 ms pull, no break
};
static constexpr uint32_t GUIDE_MAX_CYCLE_FRAMES = SAMPLE_RATE_HZ / 30;  // the lowest frequency's cycle
static constexpr uint32_t GUIDE_CHUNK_FRAMES = SAMPLE_RATE_HZ / 100;  // 10 ms: how often a pull checks for a message
static constexpr float GUIDE_GAIN_DB = 9.0f;
static int16_t guideCycles[GUIDE_PRESETS][GUIDE_MAX_CYCLE_FRAMES];  // one cycle per preset, built at start: ~29 kB
static uint32_t guideCycleFrames[GUIDE_PRESETS];
static volatile int guidePreset = GUIDE_DEFAULT_PRESET;
static int16_t guideChunk[2 * GUIDE_CHUNK_FRAMES];

// Each pulse's and gap's length is rounded to whole frames, at most half a frame up each: the margin covers that.
static constexpr size_t MAX_PATTERN_FRAMES = SAMPLE_RATE_HZ * MAX_PATTERN_MS / 1000 + 2 * MAX_PULSE_COUNT;
static int16_t samples[2 * MAX_PATTERN_FRAMES];  // stereo frames, the same sample on both channels
static size_t patternFrames = 0;                 // the active pattern's length in samples[]

// One item for the player task: play the active pattern for a message, or switch to a new pattern. Both go
// through the same queue, so a pattern changes only between two plays, in the order the lines arrived.
static constexpr int8_t NEW_PATTERN = -1;
struct PlayerItem {
  int8_t message;   // index into MESSAGES, or NEW_PATTERN
  Pattern pattern;  // for NEW_PATTERN only
};

static I2SClass i2s;
static QueueHandle_t pulses = nullptr;  // PlayerItems, at most two waiting
static char usbLine[64];                // the USB line being received, up to its newline
static size_t usbLength = 0;
static bool usbOverflow = false;
static volatile bool markHigh = false;
static volatile uint32_t markSinceUs = 0;
static volatile bool ledOn = false;
static volatile uint32_t ledSinceMs = 0;

static void setLed(bool on) {
#ifdef LED_BUILTIN
  digitalWrite(LED_BUILTIN, on != LED_ACTIVE_LOW ? HIGH : LOW);
#endif
}

// Index into MESSAGES, or -1 if the text is none of them.
static int messageIndex(const char *text, size_t length) {
  for (size_t i = 0; i < MESSAGE_COUNT; i++) {
    if (strlen(MESSAGES[i]) == length && memcmp(MESSAGES[i], text, length) == 0) {
      return (int)i;
    }
  }
  return -1;
}

static size_t framesFor(float ms) {
  return (size_t)lroundf(ms * (SAMPLE_RATE_HZ / 1000.0f));
}

static size_t patternFrameCount(const Pattern &p) {
  return p.pulseCount * framesFor(p.pulseMs) + (p.pulseCount - 1) * framesFor(p.gapMs);
}

static float patternMs(const Pattern &p) {
  return p.pulseCount * p.pulseMs + (p.pulseCount - 1) * p.gapMs;
}

// Whether the ESP32 can play p; if not, writes why into reason. The PC checks the same limits.
static bool patternIsValid(const Pattern &p, char *reason, size_t reasonSize) {
  // Written so that a NaN fails every check.
  if (!(p.frequencyHz >= MIN_FREQUENCY_HZ && p.frequencyHz <= MAX_FREQUENCY_HZ)) {
    snprintf(reason, reasonSize, "frequency_hz must be %g-%g", MIN_FREQUENCY_HZ, MAX_FREQUENCY_HZ);
  } else if (p.pulseCount < 1 || p.pulseCount > MAX_PULSE_COUNT) {
    snprintf(reason, reasonSize, "pulse_count must be 1-%d", MAX_PULSE_COUNT);
  } else if (!(p.pulseMs >= MIN_PULSE_MS && p.pulseMs <= MAX_PULSE_MS)) {
    snprintf(reason, reasonSize, "pulse_ms must be %g-%g", MIN_PULSE_MS, MAX_PULSE_MS);
  } else if (!(p.gapMs >= 0.0f && p.gapMs <= MAX_GAP_MS)) {
    snprintf(reason, reasonSize, "gap_ms must be 0-%g", MAX_GAP_MS);
  } else if (!(p.decayMs == 0.0f || (p.decayMs >= MIN_DECAY_MS && p.decayMs <= MAX_DECAY_MS))) {
    snprintf(reason, reasonSize, "decay_ms must be 0 (bursts) or %g-%g", MIN_DECAY_MS, MAX_DECAY_MS);
  } else if (!(p.amplitude > 0.0f && p.amplitude <= AMPLITUDE_MAX)) {
    snprintf(reason, reasonSize, "amplitude must be above 0 and at most %g", AMPLITUDE_MAX);
  } else if (patternMs(p) > MAX_PATTERN_MS + 0.01f || patternFrameCount(p) > MAX_PATTERN_FRAMES) {
    snprintf(reason, reasonSize, "the pattern lasts %g ms; at most %lu", patternMs(p), (unsigned long)MAX_PATTERN_MS);
  } else {
    return true;
  }
  return false;
}

// Fills samples[] with p and returns its length in frames. Only where nothing is playing samples[]: in setup before
// the player task starts, and in the player task between two plays. p must be valid.
static size_t buildPattern(const Pattern &p) {
  const size_t total = patternFrameCount(p);
  if (total > MAX_PATTERN_FRAMES) {
    return 0;  // never, for a valid pattern; silence rather than writing past the buffer
  }
  const size_t pulseFrames = framesFor(p.pulseMs);
  const size_t gapFrames = framesFor(p.gapMs);
  const size_t rampFrames = SAMPLE_RATE_HZ * RAMP_MS / 1000;
  size_t frame = 0;
  for (int pulse = 0; pulse < p.pulseCount; pulse++) {
    if (pulse > 0) {
      memset(&samples[2 * frame], 0, 2 * sizeof(int16_t) * gapFrames);
      frame += gapFrames;
    }
    const size_t attackFrames = framesFor(CLICK_ATTACK_MS);
    const size_t fadeFrames = framesFor(CLICK_FADE_MS);
    for (size_t n = 0; n < pulseFrames; n++, frame++) {
      float envelope = 1.0f;
      if (p.decayMs > 0.0f) {
        envelope = expf(-(1000.0f * n / SAMPLE_RATE_HZ) / p.decayMs);
        if (n < attackFrames) {
          envelope *= (float)n / attackFrames;
        }
        if (pulseFrames - n < fadeFrames) {
          envelope *= (float)(pulseFrames - n) / fadeFrames;
        }
      } else if (n < rampFrames) {
        envelope = 0.5f * (1.0f - cosf((float)PI * n / rampFrames));
      } else if (n >= pulseFrames - rampFrames) {
        envelope = 0.5f * (1.0f - cosf((float)PI * (pulseFrames - n) / rampFrames));
      }
      const float value = p.amplitude * envelope * sinf(2.0f * (float)PI * p.frequencyHz * n / SAMPLE_RATE_HZ);
      const int16_t sample = (int16_t)lroundf(value * 32767.0f);
      samples[2 * frame] = sample;
      samples[2 * frame + 1] = sample;
    }
  }
  return frame;
}

// One cycle of a preset, its RMS scaled to the preset's level, rotated to start near zero so a tug starts and ends
// without a click.
//  RAMP: a sharp step up to h for stepFrac of the cycle, then a linear ramp from h down to -1, with
//        h = (1 - stepFrac) / (1 + stepFrac) so the mean is zero (h = 0.6 for the lab sketch's 0.25).
//  TONES: sin(x) + 0.4 sin(2x + phase), the lab sketch's 75 Hz presets (phase in stepFrac, in degrees).
static void buildGuideCycle(int preset) {
  const GuidePreset &g = GUIDE[preset];
  const uint32_t n = (uint32_t)lroundf(SAMPLE_RATE_HZ / g.hz);
  static float y[GUIDE_MAX_CYCLE_FRAMES];
  float sumSq = 0.0f;
  for (uint32_t i = 0; i < n; i++) {
    float v;
    if (g.shape == RAMP) {
      const uint32_t stepFrames = (uint32_t)lroundf(n * g.stepFrac);
      const float h = (1.0f - g.stepFrac) / (1.0f + g.stepFrac);
      v = i < stepFrames ? h : h - (1.0f + h) * (i - stepFrames + 0.5f) / (n - stepFrames);
    } else {
      const float x = 2.0f * (float)PI * i / n;
      v = sinf(x) + 0.4f * sinf(2.0f * x + g.stepFrac * (float)PI / 180.0f);
    }
    y[i] = v;
    sumSq += v * v;
  }
  float mean = 0.0f;
  for (uint32_t i = 0; i < n; i++) mean += y[i];
  mean /= n;  // ~0 by design; removed exactly so no DC reaches the Haptuator
  uint32_t start = 0;
  float best = 1e9f;
  for (uint32_t i = 0; i < n; i++) {
    const float edge = fabsf((y[i] - mean) + (y[(i + 1) % n] - mean));
    if (edge < best && (y[(i + 1) % n] - mean) <= 0.0f) {  // a falling zero crossing: the tug starts on the ramp
      best = edge;
      start = (i + 1) % n;
    }
  }
  const float fullScaleVrms = powf(10.0f, (2.1f + GUIDE_GAIN_DB) / 20.0f);
  const float pcmRms = g.vrms * 32768.0f / (sqrtf(2.0f) * fullScaleVrms);
  const float scale = pcmRms / sqrtf(sumSq / n - mean * mean);
  float error = 0.0f;
  for (uint32_t i = 0; i < n; i++) {
    const float value = scale * (y[(i + start) % n] - mean) + error;
    guideCycles[preset][i] = (int16_t)lroundf(value);
    error = value - guideCycles[preset][i];
  }
  guideCycleFrames[preset] = n;
}

static void buildGuideWaves() {
  for (int preset = 0; preset < GUIDE_PRESETS; preset++) {
    buildGuideCycle(preset);
  }
}

// Writes `frames` of the cycle (or silence) in 10 ms chunks; false as soon as another item waits, so the next cue
// plays at once.
static bool playGuideFrames(const int16_t *cycle, uint32_t cycleFrames, uint32_t frames, int sign) {
  for (uint32_t position = 0; position < frames;) {
    uint32_t n = 0;
    for (; n < GUIDE_CHUNK_FRAMES && position < frames; n++, position++) {
      const int16_t sample = cycle == nullptr ? 0 : (int16_t)(sign * cycle[position % cycleFrames]);
      guideChunk[2 * n] = sample;
      guideChunk[2 * n + 1] = sample;
    }
    i2s.write(guideChunk, 2 * sizeof(int16_t) * n);
    if (uxQueueMessagesWaiting(pulses) > 0) {
      return false;
    }
  }
  return true;
}

// One pull: the preset's train of tugs.
static void playGuide(int sign) {
  const int preset = guidePreset;
  const GuidePreset &g = GUIDE[preset];
  const uint32_t cycleFrames = guideCycleFrames[preset];
  long cycles = lroundf(g.tugMs * g.hz / 1000.0f);
  if (cycles < 1) cycles = 1;
  const uint32_t tugFrames = (uint32_t)cycles * cycleFrames;
  const uint32_t gapFrames = (uint32_t)lroundf(g.gapMs * SAMPLE_RATE_HZ / 1000.0f);
  for (int tug = 0; tug < g.tugs; tug++) {
    if (tug > 0 && !playGuideFrames(nullptr, 1, gapFrames, sign)) {
      return;
    }
    if (!playGuideFrames(guideCycles[preset], cycleFrames, tugFrames, sign)) {
      return;
    }
  }
}

// Plays the active pattern once per queued message, and switches patterns between two plays. Its own task, so that
// the BLE callback never waits for the amplifier. i2s.write returns once it has copied the samples out to the I2S
// buffers, so samples[] can be rebuilt right after it, even while the last pattern is still sounding.
static void playerTask(void *) {
  PlayerItem item;
  for (;;) {
    if (xQueueReceive(pulses, &item, portMAX_DELAY) != pdTRUE) {
      continue;
    }
    if (item.message == NEW_PATTERN) {
      patternFrames = buildPattern(item.pattern);
    } else if (item.message == GUIDE_LEFT_INDEX || item.message == GUIDE_RIGHT_INDEX) {
      playGuide(item.message == GUIDE_LEFT_INDEX ? -1 : 1);
    } else if (item.message == GUIDE_STOP_INDEX) {
      // nothing to play: its arrival has already ended the pull
    } else if (patternFrames > 0) {
      i2s.write(samples, 2 * sizeof(int16_t) * patternFrames);
    }
  }
}

// "PATTERN <frequency_hz> <pulse_count> <pulse_ms> <gap_ms> <amplitude> [<decay_ms>]", e.g. "PATTERN 200 2 25 30 0.2"
// (flat bursts) or "PATTERN 150 1 40 0 0.15 13" (decaying click). Checks it, hands it to the player task (so it plays
// from the next message on) and answers on the serial port with one line: "PATTERN OK <the values, decay_ms only
// when above 0> (<total> ms)" or "PATTERN ERROR <reason>". A refused pattern changes nothing.
static void handlePattern(const char *text, size_t length) {
  char reason[96];
  char line[96];
  Pattern p = {};
  bool ok = false;
  if (length >= sizeof(line)) {
    snprintf(reason, sizeof(reason), "line too long");
  } else {
    memcpy(line, text, length);
    line[length] = '\0';
    char *fields[7];
    int fieldCount = 0;
    char *save = nullptr;
    strtok_r(line, " ", &save);  // "PATTERN"
    for (char *token = strtok_r(nullptr, " ", &save); token != nullptr; token = strtok_r(nullptr, " ", &save)) {
      if (fieldCount < 7) {
        fields[fieldCount] = token;
      }
      fieldCount++;
    }
    if (fieldCount != 5 && fieldCount != 6) {
      snprintf(reason, sizeof(reason), "expected 5 or 6 values: frequency_hz pulse_count pulse_ms gap_ms amplitude [decay_ms]");
    } else {
      char *ends[6];
      p.frequencyHz = strtof(fields[0], &ends[0]);
      const long count = strtol(fields[1], &ends[1], 10);
      p.pulseMs = strtof(fields[2], &ends[2]);
      p.gapMs = strtof(fields[3], &ends[3]);
      p.amplitude = strtof(fields[4], &ends[4]);
      p.decayMs = fieldCount == 6 ? strtof(fields[5], &ends[5]) : 0.0f;
      int bad = -1;
      for (int i = 0; i < fieldCount && bad < 0; i++) {
        if (ends[i] == fields[i] || *ends[i] != '\0') {
          bad = i;
        }
      }
      if (bad == 1) {
        snprintf(reason, sizeof(reason), "pulse_count must be a whole number");
      } else if (bad >= 0) {
        snprintf(reason, sizeof(reason), "not a number: \"%.20s\"", fields[bad]);
      } else {
        p.pulseCount = (count >= 1 && count <= MAX_PULSE_COUNT) ? (int)count : 0;  // 0 fails the check below
        ok = patternIsValid(p, reason, sizeof(reason));
      }
    }
  }
  if (ok) {
    PlayerItem item = {};
    item.message = NEW_PATTERN;
    item.pattern = p;
    if (xQueueSend(pulses, &item, 0) != pdTRUE) {
      snprintf(reason, sizeof(reason), "busy: two items already waiting; send it again");
      ok = false;
    }
  }
  if (!ok) {
    Serial.printf("PATTERN ERROR %s\n", reason);
    return;
  }
  if (p.decayMs > 0.0f) {
    Serial.printf("PATTERN OK %g %d %g %g %g %g (%g ms)\n", p.frequencyHz, p.pulseCount, p.pulseMs, p.gapMs,
                  p.amplitude, p.decayMs, patternMs(p));
  } else {
    Serial.printf("PATTERN OK %g %d %g %g %g (%g ms)\n", p.frequencyHz, p.pulseCount, p.pulseMs, p.gapMs, p.amplitude,
                  patternMs(p));
  }
}

// "GUIDE_PRESET <0-8>": the waveform of the following guidance pulls. Answers "GUIDE_PRESET OK <n>" or
// "GUIDE_PRESET ERROR <reason>". Takes effect from the next pull (one that is playing keeps its waveform).
static void handleGuidePreset(const char *text, size_t length) {
  char line[32];
  if (length >= sizeof(line)) {
    Serial.println("GUIDE_PRESET ERROR line too long");
    return;
  }
  memcpy(line, text, length);
  line[length] = '\0';
  char *end = nullptr;
  const char *value = line + 12;  // after "GUIDE_PRESET"
  const long preset = strtol(value, &end, 10);
  if (end == value || *end != '\0' || preset < 0 || preset >= GUIDE_PRESETS) {
    Serial.printf("GUIDE_PRESET ERROR expected a whole number 0-%d, got \"%.10s\"\n", GUIDE_PRESETS - 1, value);
    return;
  }
  guidePreset = (int)preset;
  Serial.printf("GUIDE_PRESET OK %d\n", guidePreset);
}

static bool isGuidePresetLine(const char *text, size_t length) {
  return length > 13 && memcmp(text, "GUIDE_PRESET ", 13) == 0;
}

static bool isPatternLine(const char *text, size_t length) {
  return length >= 7 && memcmp(text, "PATTERN", 7) == 0 && (length == 7 || text[7] == ' ');
}

// One message, from either link. Plays the pulse for a known message and takes a PATTERN line; anything else is
// reported and ignored.
static void handleMessage(const char *text, size_t length, uint32_t receivedUs, const char *source) {
  // The newline may be left out, so that a phone app can send the bare word.
  while (length > 0 && (text[length - 1] == '\n' || text[length - 1] == '\r')) {
    length--;
  }
  if (isPatternLine(text, length)) {
    handlePattern(text, length);
    return;
  }
  if (isGuidePresetLine(text, length)) {
    handleGuidePreset(text, length);
    return;
  }
  const int index = messageIndex(text, length);
  if (index < 0) {
    Serial.printf("ignored (%s): \"%.*s\"\n", source, (int)(length < 40 ? length : 40), text);
    return;
  }
  // The mark first: its rising edge is the arrival time the oscilloscope compares with the EA signal.
  digitalWrite(MARK_PIN, HIGH);
  markSinceUs = receivedUs;
  markHigh = true;
  PlayerItem item = {};
  item.message = (int8_t)index;
  const bool dropped = xQueueSend(pulses, &item, 0) != pdTRUE;
  setLed(true);
  ledSinceMs = millis();
  ledOn = true;
  Serial.printf("%s at %lu us via %s%s\n", MESSAGES[index], (unsigned long)receivedUs, source,
                dropped ? " (pulse dropped: two already waiting)" : "");
}

// The same messages over the USB cable: one line each, ending in a newline. A line too long to be one is ignored.
static void readUsb() {
  while (Serial.available() > 0) {
    const int c = Serial.read();
    if (c == '\n') {
      if (usbOverflow) {
        Serial.println("ignored (usb): line too long");
      } else {
        handleMessage(usbLine, usbLength, micros(), "usb");
      }
      usbLength = 0;
      usbOverflow = false;
    } else if (usbLength < sizeof(usbLine)) {
      usbLine[usbLength++] = (char)c;
    } else {
      usbOverflow = true;
    }
  }
}

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *server) override {
    Serial.println("connected");
  }

  void onDisconnect(BLEServer *server) override {
    Serial.println("disconnected; advertising again");
    BLEDevice::startAdvertising();
  }
};

class CueCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic *characteristic) override {
    // One message per write.
    const uint32_t receivedUs = micros();
    handleMessage((const char *)characteristic->getData(), characteristic->getLength(), receivedUs, "bluetooth");
  }
};

void setup() {
  Serial.begin(115200);
#if ARDUINO_USB_MODE && ARDUINO_USB_CDC_ON_BOOT
  // Serial is the USB cable. A PC that sends cues over it need not read these lines: never wait for it to.
  Serial.setTxTimeoutMs(0);
#endif
  pinMode(MARK_PIN, OUTPUT);
  digitalWrite(MARK_PIN, LOW);
#ifdef LED_BUILTIN
  pinMode(LED_BUILTIN, OUTPUT);
  setLed(false);
#endif

  patternFrames = buildPattern(DEFAULT_PATTERN);
  buildGuideWaves();
  i2s.setPins(I2S_BCLK_PIN, I2S_LRC_PIN, I2S_DIN_PIN);
  if (!i2s.begin(I2S_MODE_STD, SAMPLE_RATE_HZ, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO)) {
    Serial.println("I2S did not start: the Haptuator will stay still");
  }
  pulses = xQueueCreate(2, sizeof(PlayerItem));
  xTaskCreate(playerTask, "haptuator", 4096, nullptr, 5, nullptr);

  BLEDevice::init(DEVICE_NAME);
  BLEServer *server = BLEDevice::createServer();
  server->setCallbacks(new ServerCallbacks());
  BLEService *service = server->createService(SERVICE_UUID);
  BLECharacteristic *cue = service->createCharacteristic(
      CUE_UUID, BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_WRITE_NR);
  cue->setCallbacks(new CueCallbacks());
  service->start();

  BLEAdvertising *advertising = BLEDevice::getAdvertising();
  advertising->addServiceUUID(SERVICE_UUID);
  advertising->setScanResponse(true);
  BLEDevice::startAdvertising();
  const Pattern &p = DEFAULT_PATTERN;
  Serial.printf("%s ready on USB and Bluetooth; pattern %g %d %g %g %g (%g ms), until the PC sends PATTERN; "
                "guidance preset %d\n",
                DEVICE_NAME, p.frequencyHz, p.pulseCount, p.pulseMs, p.gapMs, p.amplitude, patternMs(p), guidePreset);
}

void loop() {
  readUsb();
  if (markHigh && micros() - markSinceUs >= MARK_US) {
    digitalWrite(MARK_PIN, LOW);
    markHigh = false;
  }
  if (ledOn && millis() - ledSinceMs >= LED_MS) {
    setLed(false);
    ledOn = false;
  }
  delay(1);
}
