/*
  Fire node - ESP32-S3 N16R16
  INMP441 mic -> 1 s window -> log-mel -> int8 CNN (TFLite Micro)
  + DHT22 (temperature, humidity) + SGP30 (TVOC, eCO2)
  Everything is sent to the PC as one JSON line over WiFi (UDP).
*/
#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <ESP_I2S.h>
#include <esp_heap_caps.h>
#include <DHT.h>
#include <Adafruit_SGP30.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "fire_model.h"

// ================== EDIT THESE ==================
const char* WIFI_SSID = "Arije's A16";
const char* WIFI_PASS = "arijekada123";
const char* PC_IP     = "172.24.84.71";     // IP of your PC
const uint16_t PC_PORT = 5001;
// ================================================

// ---- microphone ----
#define I2S_BCLK 5     
#define I2S_WS   6      
#define I2S_DIN  7      
const int GAIN_SHIFT = 10;                 // same value as in the recording code

// ---- sensors ----
#define DHT_PIN   4
#define DHT_TYPE  DHT22
#define SDA_PIN   8
#define SCL_PIN   9

// ---- feature settings: MUST match convert_to_tflite.py ----
#define SR         16000
#define N_FFT      512
#define HOP        256
#define N_MELS     40
#define N_FRAMES   61
#define MELS_FIRST false
#define FIRE_CLASS 1                        // only used when the model has 2 outputs
#define TOP_DB     80.0f

const float THRESH = 0.01f;                 // fire probability threshold
const int VOTE_N = 5, VOTE_K = 2;           // alarm when >= 2 of the last 5 windows say fire
const int STEP_SAMPLES = SR / 2;            // new result every 0.5 s
constexpr size_t ARENA_SIZE = 160 * 1024;   // raise if AllocateTensors() fails
// =========================================================

#define N_BINS (N_FFT / 2 + 1)
#define WIN_SAMPLES SR
static const uint32_t RING = 32768;         // power of 2, > WIN_SAMPLES

I2SClass i2s;
WiFiUDP udp;
DHT dht(DHT_PIN, DHT_TYPE);
Adafruit_SGP30 sgp;

static int16_t* ring;
volatile uint32_t wpos = 0;                 // total samples written by the audio task
static int16_t win[WIN_SAMPLES];

static float re[N_FFT], im[N_FFT], hann[N_FFT];
static float cosT[N_FFT / 2], sinT[N_FFT / 2];
static uint16_t rev[N_FFT];
static float melW[N_MELS][N_BINS];
static float feat[N_FRAMES * N_MELS];

const tflite::Model* tfModel;
tflite::MicroInterpreter* interp;
TfLiteTensor *inT, *outT;
uint8_t* arena;

// latest sensor values
bool sgpOk = false;
float temperature = NAN, humidity = NAN;
int tvoc = -1, eco2 = -1;

// ---------------- helpers ----------------
void* allocBuf(size_t n, bool internalFirst) {
  void* p = nullptr;
  if (internalFirst) p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!p) p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!p) p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  return p;
}

[[noreturn]] void halt(const char* msg) {
  while (true) { Serial.println(msg); delay(2000); }
}

float hz2mel(float f) { return 2595.0f * log10f(1.0f + f / 700.0f); }
float mel2hz(float m) { return 700.0f * (powf(10.0f, m / 2595.0f) - 1.0f); }

// SGP30 humidity compensation (absolute humidity in mg/m^3)
uint32_t absoluteHumidity(float t, float rh) {
  float ah = 216.7f * ((rh / 100.0f) * 6.112f *
             expf(17.62f * t / (243.12f + t)) / (273.15f + t));
  return (uint32_t)(1000.0f * ah);
}

void dspInit() {
  for (int i = 0; i < N_FFT; i++) hann[i] = 0.5f - 0.5f * cosf(2.0f * PI * i / N_FFT);
  for (int i = 0; i < N_FFT / 2; i++) {
    cosT[i] = cosf(2.0f * PI * i / N_FFT);
    sinT[i] = -sinf(2.0f * PI * i / N_FFT);
  }
  int bits = 0;
  while ((1 << bits) < N_FFT) bits++;
  for (int i = 0; i < N_FFT; i++) {
    int r = 0;
    for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
    rev[i] = r;
  }
  float pts[N_MELS + 2];
  float m0 = hz2mel(0.0f), m1 = hz2mel(SR / 2.0f);
  for (int i = 0; i < N_MELS + 2; i++) pts[i] = mel2hz(m0 + (m1 - m0) * i / (N_MELS + 1));
  for (int m = 0; m < N_MELS; m++) {
    for (int k = 0; k < N_BINS; k++) {
      float f = (float)k * SR / N_FFT;
      float up = (f - pts[m]) / (pts[m + 1] - pts[m]);
      float dn = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
      float w = fminf(up, dn);
      melW[m][k] = w > 0 ? w : 0;
    }
  }
}

void fft(float* x, float* y) {              // in-place radix-2, forward
  for (int i = 0; i < N_FFT; i++) {
    int j = rev[i];
    if (j > i) { float t = x[i]; x[i] = x[j]; x[j] = t; t = y[i]; y[i] = y[j]; y[j] = t; }
  }
  for (int len = 2; len <= N_FFT; len <<= 1) {
    int half = len >> 1, step = N_FFT / len;
    for (int i = 0; i < N_FFT; i += len) {
      for (int k = 0; k < half; k++) {
        float wr = cosT[k * step], wi = sinT[k * step];
        int a = i + k, b = a + half;
        float xr = x[b] * wr - y[b] * wi;
        float xi = x[b] * wi + y[b] * wr;
        x[b] = x[a] - xr; y[b] = y[a] - xi;
        x[a] += xr;       y[a] += xi;
      }
    }
  }
}

void computeFeatures() {                    // win[] -> feat[]
  static float db[N_FRAMES][N_MELS];
  static float pw[N_BINS];
  float mx = -1e30f;
  for (int t = 0; t < N_FRAMES; t++) {
    const int16_t* s = win + t * HOP;
    for (int i = 0; i < N_FFT; i++) { re[i] = (s[i] / 32768.0f) * hann[i]; im[i] = 0.0f; }
    fft(re, im);
    for (int k = 0; k < N_BINS; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
    for (int m = 0; m < N_MELS; m++) {
      float acc = 0.0f;
      for (int k = 0; k < N_BINS; k++) acc += melW[m][k] * pw[k];
      float d = 10.0f * log10f(acc + 1e-10f);
      db[t][m] = d;
      if (d > mx) mx = d;
    }
  }
  float fl = mx - TOP_DB;
  for (int t = 0; t < N_FRAMES; t++)
    for (int m = 0; m < N_MELS; m++) {
      float v = (fmaxf(db[t][m], fl) - fl) / TOP_DB;
      feat[MELS_FIRST ? (m * N_FRAMES + t) : (t * N_MELS + m)] = v;
    }
}

float runModel() {                          // returns fire probability, or -1 on error
  if (inT->type == kTfLiteInt8) {
    const float sc = inT->params.scale;
    const int zp = inT->params.zero_point;
    int8_t* d = inT->data.int8;
    for (int i = 0; i < N_FRAMES * N_MELS; i++) {
      int q = (int)lroundf(feat[i] / sc) + zp;
      d[i] = (int8_t)constrain(q, -128, 127);
    }
  } else {
    memcpy(inT->data.f, feat, sizeof(feat));
  }
  if (interp->Invoke() != kTfLiteOk) return -1.0f;
  int n = outT->dims->data[outT->dims->size - 1];
  int idx = (n == 1) ? 0 : FIRE_CLASS;
  if (outT->type == kTfLiteInt8)
    return (outT->data.int8[idx] - outT->params.zero_point) * outT->params.scale;
  return outT->data.f[idx];
}

// ---------------- sensors ----------------
void readSensors() {
  static uint32_t lastDht = 0, lastSgp = 0;
  uint32_t now = millis();

  if (now - lastDht >= 2000) {              // DHT22: max one read every 2 s
    lastDht = now;
    float h = dht.readHumidity();
    float t = dht.readTemperature();
    if (isnan(h) || isnan(t)) {
      humidity = NAN; temperature = NAN;
    } else {
      humidity = h; temperature = t;
      if (sgpOk) sgp.setHumidity(absoluteHumidity(t, h));
    }
  }

  if (sgpOk && now - lastSgp >= 1000) {     // SGP30: measure every 1 s
    lastSgp = now;
    if (sgp.IAQmeasure()) { tvoc = sgp.TVOC; eco2 = sgp.eCO2; }
    else { tvoc = -1; eco2 = -1; }
  }
}

// ---------------- audio capture task ----------------
void audioTask(void*) {
  static int32_t raw[512];
  for (;;) {
    size_t n = i2s.readBytes((char*)raw, sizeof(raw)) / 4;
    uint32_t w = wpos;
    for (size_t i = 0; i < n; i++) {
      int32_t s = raw[i] >> GAIN_SHIFT;
      if (s > 32767) s = 32767;
      if (s < -32768) s = -32768;
      ring[(w + i) & (RING - 1)] = (int16_t)s;
    }
    wpos = w + n;
  }
}

// ---------------- setup / loop ----------------
void setup() {
  Serial.begin(115200);
  delay(800);
  dspInit();

  // sensors
  dht.begin();
  Wire.begin(SDA_PIN, SCL_PIN);
  sgpOk = sgp.begin();
  Serial.println(sgpOk ? "SGP30 found" : "SGP30 NOT found - check SDA=GPIO8, SCL=GPIO9, 3.3V");

  ring = (int16_t*)allocBuf(RING * sizeof(int16_t), true);
  if (!ring) halt("ring alloc failed");
  memset(ring, 0, RING * sizeof(int16_t));

  // model
  tfModel = tflite::GetModel(fire_model);
  if (tfModel->version() != TFLITE_SCHEMA_VERSION) halt("model schema version mismatch");
  arena = (uint8_t*)allocBuf(ARENA_SIZE, true);
  if (!arena) halt("arena alloc failed (try a smaller ARENA_SIZE or enable PSRAM)");
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter staticInterp(tfModel, resolver, arena, ARENA_SIZE);
  interp = &staticInterp;
  if (interp->AllocateTensors() != kTfLiteOk) halt("AllocateTensors failed: increase ARENA_SIZE");
  inT = interp->input(0);
  outT = interp->output(0);

  size_t elems = 1;
  for (int i = 0; i < inT->dims->size; i++) elems *= inT->dims->data[i];
  Serial.printf("Model input elements: %u (expected %d), arena used: %u bytes\n",
                (unsigned)elems, N_FRAMES * N_MELS, (unsigned)interp->arena_used_bytes());
  if (elems != (size_t)N_FRAMES * N_MELS) halt("input size mismatch: fix N_FRAMES / N_MELS");

  // I2S mic
  i2s.setPins(I2S_BCLK, I2S_WS, -1, I2S_DIN);
  if (!i2s.begin(I2S_MODE_STD, SR, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT))
    halt("I2S init failed");

  // WiFi
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print("."); }
  WiFi.setSleep(false);
  Serial.println("\nWiFi OK: " + WiFi.localIP().toString());

  xTaskCreatePinnedToCore(audioTask, "audio", 4096, nullptr, 5, nullptr, 1);
  Serial.println("Listening...");
}

uint32_t lastInfer = 0;
bool votes[VOTE_N] = {false};
int vi = 0;

void loop() {
  readSensors();

  uint32_t w = wpos;
  if (w < WIN_SAMPLES || (w - lastInfer) < (uint32_t)STEP_SAMPLES) { delay(5); return; }
  lastInfer = w;

  uint32_t start = w - WIN_SAMPLES;
  double sumSq = 0;
  for (int i = 0; i < WIN_SAMPLES; i++) {
    int16_t s = ring[(start + i) & (RING - 1)];
    win[i] = s;
    sumSq += (double)s * s;
  }
  float rms = sqrt(sumSq / WIN_SAMPLES) / 32768.0f;

  uint32_t t0 = millis();
  computeFeatures();
  float p = runModel();
  uint32_t dt = millis() - t0;

  bool isFire = p >= THRESH;
  votes[vi] = isFire;
  vi = (vi + 1) % VOTE_N;
  int cnt = 0;
  for (int i = 0; i < VOTE_N; i++) cnt += votes[i];
  bool alarm = cnt >= VOTE_K;

  char tBuf[12], hBuf[12];
  if (isnan(temperature)) strcpy(tBuf, "null"); else snprintf(tBuf, sizeof(tBuf), "%.1f", temperature);
  if (isnan(humidity))    strcpy(hBuf, "null"); else snprintf(hBuf, sizeof(hBuf), "%.1f", humidity);

  char msg[256];
  snprintf(msg, sizeof(msg),
           "{\"t\":%lu,\"p\":%.3f,\"fire\":%d,\"alarm\":%d,\"rms\":%.4f,\"ms\":%lu,"
           "\"temp\":%s,\"hum\":%s,\"tvoc\":%d,\"eco2\":%d}",
           (unsigned long)millis(), p, isFire, alarm, rms, (unsigned long)dt,
           tBuf, hBuf, tvoc, eco2);

  if (WiFi.status() == WL_CONNECTED) {
    udp.beginPacket(PC_IP, PC_PORT);
    udp.write((const uint8_t*)msg, strlen(msg));
    udp.endPacket();
  } else {
    WiFi.reconnect();
  }
  Serial.println(msg);
}