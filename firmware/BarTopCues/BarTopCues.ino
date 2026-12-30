// ESP32 Arduino 3.x, USB serial 115200, newline. C3: enable USB CDC On Boot.
// LIST | P 4 | V 0.20 | STATUS | PLAY | STOP. P and V cancel a current cue.
// ENTER_LEFT, EXIT_LEFT, ENTER_RIGHT, EXIT_RIGHT and PLAY all start the same cue.
// D 35 or bare 35 sets distance. No update for 300 ms silences the distance tone.
// Assumes a MAX98357A with floating GAIN. Verify the filtered differential output.
#include <Arduino.h>
#include "driver/i2s_std.h"
#include <math.h>
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#if CONFIG_IDF_TARGET_ESP32C3
constexpr int PIN_BCLK = 4, PIN_LRC = 3, PIN_DIN = 2;
#elif CONFIG_IDF_TARGET_ESP32
constexpr int PIN_BCLK = 26, PIN_LRC = 25, PIN_DIN = 27;
#else
#error Select ESP32C3 Dev Module or ESP32 Dev Module.
#endif

constexpr int RATE = 48000, BLOCK = RATE / 1000, MARK_PIN = 5;
constexpr float GAIN_DB = 9.0f, MARGIN_DB = 1.0f;
constexpr float MAX_PEAK_V = 0.60f, DISTANCE_MAX = 0.20f;
constexpr double MAX_RMS_V = 0.60;
const float voltsPerCount = sqrtf(2.0f) * powf(10.0f, (2.1f + GAIN_DB) / 20) / 32768;
const int peakCounts = floorf(MAX_PEAK_V / (voltsPerCount * powf(10.0f, MARGIN_DB / 20)));

enum Shape { DECAY, TRIANGLE_ENV, LINEAR_DOWN, HANN_ENV, BUZZ };
struct Cue {
  const char *name;
  Shape shape;
  float hz, onMs;
  int count;
  float gapMs, tauMs;
};

// Name, envelope, frequency, on time, repetitions, silent gap, decay constant.
const Cue presets[] = {
  {"Original click",  DECAY,         150,  40, 1,  0, 13},
  {"Soft click",      TRIANGLE_ENV,  150,  10, 1,  0,  0},
  {"Short click",     LINEAR_DOWN,   150,  10, 1,  0,  0},
  {"Sharp click",     LINEAR_DOWN,   300,  10, 1,  0,  0},
  {"High click",      LINEAR_DOWN,   450,  10, 1,  0,  0},
  {"Low tap",         LINEAR_DOWN,    90,  30, 1,  0,  0},
  {"Long click",      LINEAR_DOWN,   150,  30, 1,  0,  0},
  {"Long sharp click",LINEAR_DOWN,   300,  30, 1,  0,  0},
  {"Rounded click",   HANN_ENV,      200,  20, 1,  0,  0},
  {"Double click",    LINEAR_DOWN,   300,  10, 2, 30,  0},
  {"Double tap",      LINEAR_DOWN,   150,  30, 2, 10,  0},
  {"Lab double",      BUZZ,          200,  25, 2, 30,  0},
  {"Impact",          DECAY,          90, 150, 1,  0, 25},
  {"Wrist buzz",      BUZZ,          230, 100, 1,  0,  0},
  {"High buzz",       BUZZ,          300,  80, 1,  0,  0}
};
constexpr int N_PRESETS = sizeof(presets) / sizeof(presets[0]);
const char *shapes[] = {"exp", "triangle", "linear fall", "Hann", "5 ms fades"};
int selected = 4;
Cue cue = presets[selected - 1];
float requestV = 0.20f, estimatedRms = 0, estimatedPeak = 0;
float legacyFraction = 1.0f;
bool limited = false;
int16_t pulse[150 * BLOCK];
int onFrames, slotFrames, totalFrames, pos = -1;

i2s_chan_handle_t tx = nullptr;
constexpr int CYCLE = RATE / 200;
float distanceSine[CYCLE], distanceTarget = 0, distanceGain = 0;
int distancePhase = 0;
uint32_t distanceTime = 0, markedAt = 0;
bool marked = false;
#if CONFIG_IDF_TARGET_ESP32C3
constexpr int BLUE_LED_PIN = 8;  // Super Mini, active low
bool ledOn = false;
#endif

float envelope(int n) {
  float u = float(n) / onFrames;
  float edge = float(min(n, onFrames - n)) / BLOCK;
  switch (cue.shape) {
    case LINEAR_DOWN: return 1 - u;
    case TRIANGLE_ENV: return 1 - fabsf(2 * u - 1);
    case HANN_ENV: return 0.5f - 0.5f * cosf(TWO_PI * u);
    case DECAY:
      return expf(-float(n) / (BLOCK * cue.tauMs)) *
             fminf(1, float(n) / (2 * BLOCK)) * fminf(1, float(onFrames - n) / (5 * BLOCK));
    default: return edge >= 5 ? 1 : 0.5f - 0.5f * cosf(PI * edge / 5);
  }
}

// Normalize one complete ON pulse. Silent gaps never boost the voltage.
void prepareCue() {
  pos = -1;
  onFrames = lroundf(cue.onMs * BLOCK);
  slotFrames = onFrames + lroundf(cue.gapMs * BLOCK);
  totalFrames = onFrames + (cue.count - 1) * slotFrames;
  int peak = 0;
  int64_t sum = 0;
  for (int i = 0; i < onFrames; ++i) {
    int a = lroundf(32767 * envelope(i) * sinf(TWO_PI * cue.hz * i / RATE));
    pulse[i] = a;
    peak = max(peak, abs(a));
    sum += a * a;
  }
  float wanted = requestV / (voltsPerCount * sqrtf(float(sum) / onFrames));
  float scale = fminf(wanted, fminf(legacyFraction, float(peakCounts) / peak));
  limited = scale < wanted;
  peak = 0;
  sum = 0;
  for (int i = 0; i < onFrames; ++i) {
    int a = int(pulse[i] * scale);
    pulse[i] = a;
    peak = max(peak, abs(a));
    sum += a * a;
  }
  estimatedPeak = peak * voltsPerCount;
  estimatedRms = sqrtf(float(sum) / onFrames) * voltsPerCount;
}

void describe(int id, const Cue &p) {
  Serial.printf("P%d %s | %g Hz | %s", id, p.name, p.hz, shapes[p.shape]);
  if (p.tauMs) Serial.printf(" tau %g ms", p.tauMs);
  Serial.printf(" | %d x %g ms", p.count, p.onMs);
  if (p.count > 1) Serial.printf(" | %g ms gap", p.gapMs);
}

void status() {
  describe(selected, cue);
  Serial.printf(" | requested %.3f Vrms | est %.3f Vrms / %.3f Vpk%s\n",
                requestV, estimatedRms, estimatedPeak, limited ? " LIMITED" : "");
}

void listCues() {
  for (int i = 0; i < N_PRESETS; i++) {
    describe(i + 1, presets[i]);
    Serial.println();
  }
  Serial.println("P 1..15 | V 0..0.60 Vrms | PLAY | STOP | STATUS | D 0..100");
  Serial.println("ENTER_LEFT EXIT_LEFT ENTER_RIGHT EXIT_RIGHT all play the selected cue.");
  status();
}

void mute() {
  pos = -1;
  distanceTarget = distanceGain = 0;
  distancePhase = 0;
}

void trigger(const char *event) {
  if (!requestV) { Serial.println("Muted. Set V above 0."); return; }
  const bool restart = pos >= 0;
  markedAt = micros();
  digitalWrite(MARK_PIN, HIGH);
  marked = true;
#if CONFIG_IDF_TARGET_ESP32C3
  digitalWrite(BLUE_LED_PIN, LOW);
  ledOn = true;
#endif
  pos = 0;
  distanceGain = 0;
  distancePhase = 0;
  Serial.printf("%s at %lu us via usb | %sP%d %s %g Hz | est %.3f Vrms %.3f Vpk%s\n",
                event, (unsigned long)markedAt, restart ? "restart " : "", selected,
                cue.name, cue.hz, estimatedRms, estimatedPeak, limited ? " LIMITED" : "");
}

// Existing PC syntax: PATTERN hz count on_ms gap_ms fraction [tau_ms].
// Its old digital fraction can only reduce the level set by V.
void customPattern(const double *a, int n) {
  if ((n != 5 && n != 6) || a[0] < 90 || a[0] > 1000 ||
      a[1] < 1 || a[1] > 4 || a[1] != floor(a[1]) ||
      a[2] < 10 || a[2] > 100 || a[3] < 0 || a[3] > 100 ||
      a[4] <= 0 || a[4] > 0.20 || (a[5] != 0 && (a[5] < 1 || a[5] > 100)) ||
      a[1] * a[2] + (a[1] - 1) * a[3] > 250) {
    Serial.println("PATTERN ERROR invalid parameters");
    return;
  }
  selected = 0;
  cue = {"Custom", a[5] ? DECAY : BUZZ, float(a[0]), float(a[2]), int(a[1]), float(a[3]), float(a[5])};
  legacyFraction = a[4];
  prepareCue();
  Serial.printf("PATTERN OK %g %d %g %g %g", cue.hz, cue.count, cue.onMs, cue.gapMs, legacyFraction);
  if (cue.tauMs) Serial.printf(" %g", cue.tauMs);
  Serial.printf(" (%g ms)\n", float(totalFrames) / BLOCK);
  status();
}

void command(char *s) {
  while (isspace(*s)) ++s;
  size_t len = strlen(s);
  while (len && isspace(s[len - 1])) s[--len] = 0;
  if (!len) return;
  if (!strcmp(s, "STOP")) { mute(); Serial.println("Stopped"); return; }
  if (!strcmp(s, "LIST") || !strcmp(s, "?")) { listCues(); return; }
  if (!strcmp(s, "STATUS")) { status(); return; }
  if (!strcmp(s, "PLAY") || !strcmp(s, "L") || !strcmp(s, "R") ||
      !strcmp(s, "ENTER_LEFT") || !strcmp(s, "ENTER_RIGHT") ||
      !strcmp(s, "EXIT_LEFT") || !strcmp(s, "EXIT_RIGHT")) {
    trigger(s);
    return;
  }

  char op = *s;
  bool pattern = !strncmp(s, "PATTERN ", 8);
  if (pattern) s += 8;
  else if (!strncmp(s, "PRESET ", 7)) s += 7;
  else if (op == 'V' || op == 'P' || op == 'D') s++;
  else if (isdigit(op) || op == '.' || op == '-') op = 'D';
  else { Serial.println("Unknown command. Send LIST."); return; }

  double a[6] = {};
  int n = 0;
  while (*s) {
    while (isspace(*s)) ++s;
    if (!*s) break;
    char *end;
    double value = strtod(s, &end);
    if (n == 6 || end == s || !isfinite(value) || (*end && !isspace(*end))) {
      n = -1;
      break;
    }
    a[n++] = value;
    s = end;
  }
  if (pattern && n != 1) { customPattern(a, n); return; }
  if (op == 'D') {
    distanceTarget = n == 1 && a[0] >= 0 && requestV > 0 ? fmin(a[0] / 100, 1.0) : 0;
    distanceTime = millis();
    return;
  }
  if (op == 'V') {
    if (n != 1 || a[0] < 0 || a[0] > MAX_RMS_V) {
      Serial.println("ERROR use V 0 to V 0.60. Level unchanged.");
      return;
    }
    requestV = a[0];
    distanceGain = fminf(distanceGain, requestV);
    if (!requestV) mute();
  } else {
    if (n != 1 || a[0] < 1 || a[0] > N_PRESETS || a[0] != floor(a[0])) {
      Serial.println("ERROR use P 1 to P 15.");
      return;
    }
    selected = int(a[0]);
    cue = presets[selected - 1];
    legacyFraction = 1;
  }
  prepareCue();
  status();
}

void readUsb() {
  static char line[96];
  static size_t used = 0;
  for (int i = 0; i < 128 && Serial.available(); i++) {
    int c = Serial.read();
    if (c < 0) break;
    if (c == '\r' || c == '\n') {
      if (used < sizeof(line)) {
        line[used] = 0;
        command(line);
      } else {
        mute();
        Serial.println("ERROR invalid or oversized line");
      }
      used = 0;
    } else if (c < 1 || c > 126 || used >= sizeof(line) - 1) {
      used = sizeof(line);
    } else {
      line[used++] = toupper(c);
    }
  }
}

// Short DMA blocks and automatic clearing prevent stale samples from repeating.
bool startAudio() {
  i2s_chan_config_t channel = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  channel.dma_desc_num = 4;
  channel.dma_frame_num = BLOCK;
  channel.auto_clear = true;
  i2s_std_config_t cfg = {};
  cfg.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(RATE);
  cfg.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
  cfg.gpio_cfg.mclk = I2S_GPIO_UNUSED;
  cfg.gpio_cfg.bclk = gpio_num_t(PIN_BCLK);
  cfg.gpio_cfg.ws = gpio_num_t(PIN_LRC);
  cfg.gpio_cfg.dout = gpio_num_t(PIN_DIN);
  cfg.gpio_cfg.din = I2S_GPIO_UNUSED;
  return i2s_new_channel(&channel, &tx, nullptr) == ESP_OK &&
         i2s_channel_init_std_mode(tx, &cfg) == ESP_OK &&
         i2s_channel_enable(tx) == ESP_OK;
}

void setup() {
  Serial.setTxBufferSize(3072);
  Serial.begin(115200);
#if ARDUINO_USB_MODE && ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxTimeoutMs(0);
#endif
  pinMode(MARK_PIN, OUTPUT);
  digitalWrite(MARK_PIN, LOW);
#if CONFIG_IDF_TARGET_ESP32C3
  pinMode(BLUE_LED_PIN, OUTPUT);
  digitalWrite(BLUE_LED_PIN, HIGH);
#endif
  for (int i = 0; i < CYCLE; ++i)
    distanceSine[i] = sinf(TWO_PI * i / CYCLE) * sqrtf(2) / voltsPerCount;
  prepareCue();
  if (!startAudio()) {
    while (true) { Serial.println("I2S failed. Muted."); delay(1000); }
  }
  Serial.println("Ready. Send LIST. Floating GAIN 9 dB, peak limit 0.60 V, 1 dB margin.");
  status();
}

void loop() {
  readUsb();
  if (marked && uint32_t(micros() - markedAt) >= 2000) {
    digitalWrite(MARK_PIN, LOW);
    marked = false;
  }
#if CONFIG_IDF_TARGET_ESP32C3
  if (ledOn && uint32_t(micros() - markedAt) >= 100000) {
    digitalWrite(BLUE_LED_PIN, HIGH);
    ledOn = false;
  }
#endif
  if (uint32_t(millis() - distanceTime) >= 300) distanceTarget = 0;
  const float target = distanceTarget * fminf(requestV, DISTANCE_MAX);
  if (!target) distanceGain = 0;
  float step = (target - distanceGain) * (0.25f / CYCLE);

  int16_t out[2 * BLOCK];
  for (int i = 0; i < BLOCK; ++i) {
    int a = 0;
    if (pos >= 0) {
      int k = pos % slotFrames;
      if (k < onFrames) a = pulse[k];
      if (++pos >= totalFrames) pos = -1;
    } else if (target > 0) {
      a = int(distanceGain * distanceSine[distancePhase]);
      distanceGain += step;
      if (++distancePhase == CYCLE) distancePhase = 0;
    } else {
      distancePhase = 0;
    }
    out[2 * i] = out[2 * i + 1] = constrain(a, -peakCounts, peakCounts);
  }
  size_t written = 0;
  if (i2s_channel_write(tx, out, sizeof(out), &written, 30) != ESP_OK || written != sizeof(out)) {
    mute();
    i2s_channel_disable(tx);
    digitalWrite(MARK_PIN, LOW);
    while (true) { Serial.println("I2S error. Muted. Reset board."); delay(1000); }
  }
}
