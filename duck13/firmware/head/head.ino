// Duck13 head demo: OLED eyes + SG90 head turn + motion wake + VC-02 voice + MPU6050 tilt/shake/tap.
// Board: ESP32 Dev Module.  Wiring: see ../WIRING.md
//
// Serial monitor (115200) commands:
//   mood <normal|happy|sad|angry|surprised|sleepy|sleep>
//   look <-60..60>        turn head (degrees, + = left)
//   s<0|1|2> <0..180>     raw servo angle (0 head_yaw, 1 hip_yaw_l, 2 hip_yaw_r)
//   act <action>          run an action (hello, left, right, center, sleep, wake, dance, happy, sad, angry)
//   learn <action>        link the LAST voice frame from the VC-02 to <action> (saved in flash)
//   codes / forget        list / clear learned voice codes
//   i2c                   list I2C devices found (OLED 0x3C, MPU6050 0x68)
//   imu                   print tilt (roll/pitch, degrees) and acceleration
//   status

#include <Arduino.h>
#include <U8g2lib.h>
#include <ESP32Servo.h>
#include <Preferences.h>
#include <Wire.h>

// ---------- pins ----------
const int PIN_SDA = 21, PIN_SCL = 22;          // SH1106 OLED (0x3C) + MPU6050 (0x68), same I2C bus
const int PIN_SERVO[3] = {18, 19, 23};         // head_yaw, hip_yaw_l, hip_yaw_r (SG90)
const int PIN_PIR = 27;                        // motion sensor OUT
const int PIN_VC_RX = 16, PIN_VC_TX = 17;      // VC-02 TX -> 16, VC-02 RX <- 17
const uint32_t VC_BAUD = 115200;

// ---------- head servo ----------
const float YAW_CENTER = 90, YAW_RANGE = 60;    // degrees each side
const float TRIM[3] = {0, 0, 0};               // per-servo centre trim, set during calibration

U8G2_SH1106_128X64_NONAME_F_HW_I2C oled(U8G2_R0, U8X8_PIN_NONE, PIN_SCL, PIN_SDA);
Servo servo[3];
Preferences prefs;

enum Mood { NORMAL, HAPPY, SAD, ANGRY, SURPRISED, SLEEPY, ASLEEP };
const char *MOOD_NAME[] = {"normal", "happy", "sad", "angry", "surprised", "sleepy", "sleep"};

Mood mood = NORMAL;
uint32_t moodUntil = 0;           // temporary mood ends here (0 = permanent)
float gazeX = 0, gazeY = 0;       // current gaze, -1..1
float gazeTX = 0, gazeTY = 0;     // target gaze
float yaw = 0, yawT = 0;          // head angle (deg, + = left)
bool headFollow = true;           // head follows gaze when idle
uint32_t nextSaccade = 0, nextBlink = 0, blinkStart = 0;
uint32_t lastActivity = 0;
const uint32_t SLEEPY_AFTER = 90000, SLEEP_AFTER = 150000;

// ---------- actions (scripted moves) ----------
struct Step { uint16_t ms; float yaw; float gx; Mood m; };
const Step *script = nullptr; int scriptLen = 0, scriptIdx = 0; uint32_t stepEnd = 0;

const Step S_HELLO[] = {{350, 25, .6, HAPPY}, {350, -25, -.6, HAPPY}, {350, 25, .6, HAPPY}, {600, 0, 0, HAPPY}};
const Step S_DANCE[] = {{250, 35, 1, HAPPY}, {250, -35, -1, HAPPY}, {250, 35, 1, HAPPY}, {250, -35, -1, HAPPY},
                        {250, 20, .5, HAPPY}, {250, -20, -.5, HAPPY}, {500, 0, 0, HAPPY}};
const Step S_NO[]    = {{200, 20, 0, ANGRY}, {200, -20, 0, ANGRY}, {200, 20, 0, ANGRY}, {400, 0, 0, ANGRY}};
const Step S_WAKE[]  = {{700, 0, 0, SURPRISED}, {500, 30, .8, NORMAL}, {500, -30, -.8, NORMAL}, {600, 0, 0, HAPPY}};

void runScript(const Step *s, int n) { script = s; scriptLen = n; scriptIdx = -1; stepEnd = 0; }

void setMood(Mood m, uint32_t forMs = 0) { mood = m; moodUntil = forMs ? millis() + forMs : 0; }

void touch() {                     // any interaction keeps it awake
  lastActivity = millis();
  if (mood == ASLEEP || mood == SLEEPY) { setMood(NORMAL); runScript(S_WAKE, 4); }
}

bool doAction(const String &a) {
  touch();
  if (a == "hello") runScript(S_HELLO, 4);
  else if (a == "dance") runScript(S_DANCE, 7);
  else if (a == "no") runScript(S_NO, 4);
  else if (a == "left")   { headFollow = false; yawT = 45;  gazeTX = 1; }
  else if (a == "right")  { headFollow = false; yawT = -45; gazeTX = -1; }
  else if (a == "center") { headFollow = true;  yawT = 0;   gazeTX = 0; }
  else if (a == "sleep")  { script = nullptr; setMood(ASLEEP); yawT = 0; lastActivity = millis() - SLEEP_AFTER; }
  else if (a == "wake")   { setMood(NORMAL); runScript(S_WAKE, 4); }
  else if (a == "happy")  setMood(HAPPY, 4000);
  else if (a == "sad")    setMood(SAD, 4000);
  else if (a == "angry")  setMood(ANGRY, 4000);
  else if (a == "surprised") setMood(SURPRISED, 2500);
  else return false;
  return true;
}

// ---------- eyes ----------
void drawEyes() {
  oled.clearBuffer();
  uint32_t now = millis();
  // blink: 0 open .. 1 closed
  float b = 0;
  if (blinkStart) {
    float t = (now - blinkStart) / 160.0f;
    b = t < 1 ? t : (t < 2 ? 2 - t : 0);
    if (t >= 2) blinkStart = 0;
  }
  if (mood == ASLEEP) {
    for (int e = 0; e < 2; e++) oled.drawBox(e ? 74 : 26, 36, 28, 3);
    int z = (now / 600) % 3;
    oled.setFont(u8g2_font_6x10_tf);
    for (int i = 0; i <= z; i++) oled.drawStr(100 + i * 7, 22 - i * 7, "z");
    oled.sendBuffer();
    return;
  }
  int w = 28, h = 34;
  if (mood == SURPRISED) { w = 32; h = 40; }
  if (mood == SLEEPY) b = max(b, 0.55f);
  int hh = max(3, (int)(h * (1 - b)));
  int ox = (int)(gazeX * 12), oy = (int)(gazeY * 6);
  for (int e = 0; e < 2; e++) {
    int cx = (e ? 88 : 40) + ox, cy = 32 + oy;
    int x = cx - w / 2, y = cy - hh / 2;
    oled.setDrawColor(1);
    if (mood == SURPRISED && hh > 10) oled.drawDisc(cx, cy, min(w, hh) / 2);
    else oled.drawRBox(x, y, w, hh, min(8, hh / 2 - 1 > 0 ? hh / 2 - 1 : 1));
    oled.setDrawColor(0);
    if (mood == HAPPY && hh > 10) oled.drawRBox(x - 2, cy + 2, w + 4, h, 8);             // smiling eyes: cut bottom
    if (mood == SAD) {                                                                    // outer corners droop
      if (e) oled.drawTriangle(x + w + 1, y - 1, x + w + 1, y + 14, x + 6, y - 1);
      else   oled.drawTriangle(x - 1, y - 1, x - 1, y + 14, x + w - 6, y - 1);
    }
    if (mood == ANGRY) {                                                                  // inner corners down
      if (e) oled.drawTriangle(x - 1, y - 1, x - 1, y + 14, x + w + 1, y - 1);
      else   oled.drawTriangle(x + w + 1, y - 1, x + w + 1, y + 14, x - 1, y - 1);
    }
    oled.setDrawColor(1);
  }
  oled.sendBuffer();
}

// ---------- MPU6050 (GY-521): tilt, shake, tap ----------
const uint8_t MPU = 0x68;                      // AD0 low (GY-521 default); 0x69 if AD0 is tied high
bool imuOk = false;
float ax = 0, ay = 0, az = 1, roll = 0, pitch = 0, shakeE = 0;   // g, degrees
float roll0 = 0, pitch0 = 0;                   // mounting offset, taken at boot (stand it level)
uint32_t imuEventUntil = 0;

bool mpuWrite(uint8_t reg, uint8_t v) {
  Wire.beginTransmission(MPU); Wire.write(reg); Wire.write(v); return Wire.endTransmission() == 0;
}

bool mpuRead() {
  Wire.beginTransmission(MPU); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU, (uint8_t)6) != 6) return false;
  int16_t r[3];
  for (int i = 0; i < 3; i++) r[i] = (Wire.read() << 8) | Wire.read();
  const float k = 1.0f / 16384.0f;             // +-2 g range
  float nx = r[0] * k, ny = r[1] * k, nz = r[2] * k;
  float dyn = fabsf(sqrtf(nx * nx + ny * ny + nz * nz) - 1.0f);   // jerk away from plain gravity
  shakeE = shakeE * 0.9f + dyn;                // decaying "shake energy"
  if (dyn > 0.9f) { Serial.println("[imu] tap"); touch(); }
  ax += (nx - ax) * 0.2f; ay += (ny - ay) * 0.2f; az += (nz - az) * 0.2f;
  roll = atan2f(ay, az) * 57.3f - roll0;
  pitch = atan2f(-ax, sqrtf(ay * ay + az * az)) * 57.3f - pitch0;
  return true;
}

void imuBegin() {
  Wire.beginTransmission(MPU);
  imuOk = Wire.endTransmission() == 0 && mpuWrite(0x6B, 0x00) && mpuWrite(0x1C, 0x00) && mpuWrite(0x1A, 0x03);
  if (!imuOk) { Serial.println("[imu] MPU6050 not found (check SDA 21 / SCL 22 / 3V3): running without it"); return; }
  delay(50);
  float r = 0, p = 0;
  for (int i = 0; i < 40; i++) { mpuRead(); delay(5); }
  for (int i = 0; i < 20; i++) { mpuRead(); r += roll; p += pitch; delay(5); }
  roll0 = r / 20; pitch0 = p / 20; shakeE = 0;
  Serial.printf("[imu] MPU6050 ok, level offset roll %.1f pitch %.1f\n", roll0, pitch0);
}

void imuReact(uint32_t now) {
  if (!imuOk || !mpuRead()) return;
  if (now < imuEventUntil) return;
  if (shakeE > 6.0f) {                          // shaken: dizzy
    Serial.println("[imu] shake"); touch(); runScript(S_NO, 4); shakeE = 0; imuEventUntil = now + 2500;
  } else if (fabsf(roll) > 40 || fabsf(pitch) > 40) {   // tipped over / picked up sideways
    Serial.printf("[imu] tilted roll %.0f pitch %.0f\n", roll, pitch);
    touch(); script = nullptr; setMood(SURPRISED, 2000); imuEventUntil = now + 2000;
  } else if (!script && mood != ASLEEP && (fabsf(roll) > 12 || fabsf(pitch) > 12)) {
    gazeTX = constrain(-roll / 35.0f, -1.0f, 1.0f);    // eyes slide toward the low side
    gazeTY = constrain(pitch / 35.0f, -1.0f, 1.0f);
    nextSaccade = now + 600;
  }
}

void i2cScan() {
  String found;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      char t[24]; snprintf(t, sizeof t, " 0x%02X%s", a, a == 0x3C || a == 0x3D ? "(OLED)" : (a == 0x68 || a == 0x69) ? "(MPU6050)" : "");
      found += t;
    }
  }
  Serial.println(found.length() ? "[i2c] found:" + found : "[i2c] nothing on SDA 21 / SCL 22: check wiring and 3V3");
}

// ---------- VC-02 voice frames ----------
uint8_t vcBuf[16]; int vcLen = 0; uint32_t vcLast = 0;
String lastFrame;                                      // hex of last complete frame

String hexOf(const uint8_t *b, int n) {
  String s; char t[4];
  for (int i = 0; i < n; i++) { sprintf(t, "%02X", b[i]); s += t; }
  return s;
}

void onVoiceFrame(const uint8_t *b, int n) {
  bool junk = n < 2;                                   // line noise (VC-02 unplugged / booting): 1 byte, all FF or 00
  for (int i = 0; i < n && !junk; i++) if (b[i] != 0xFF && b[i] != 0x00) break; else if (i == n - 1) junk = true;
  if (junk) return;
  String hex = hexOf(b, n);
  lastFrame = hex;
  String act = prefs.getString(hex.c_str(), "");
  Serial.printf("[voice] frame %s -> %s\n", hex.c_str(), act.length() ? act.c_str() : "(unknown: type 'learn <action>')");
  if (act.length()) doAction(act);
  else touch();
}

void pollVoice() {
  while (Serial2.available()) {
    if (vcLen < (int)sizeof(vcBuf)) vcBuf[vcLen++] = Serial2.read(); else Serial2.read();
    vcLast = millis();
  }
  if (vcLen && millis() - vcLast > 30) { onVoiceFrame(vcBuf, vcLen); vcLen = 0; }   // 30 ms gap ends a frame
}

// ---------- serial console ----------
void listCodes() {
  String keys = prefs.getString("_keys", "");
  Serial.println(keys.length() ? "[codes] " + keys : "[codes] none learned yet");
}

void handleLine(String l) {
  l.trim();
  int sp = l.indexOf(' ');
  String cmd = sp < 0 ? l : l.substring(0, sp), arg = sp < 0 ? "" : l.substring(sp + 1);
  if (cmd == "mood") {
    for (int i = 0; i <= ASLEEP; i++) if (arg == MOOD_NAME[i]) { touch(); setMood((Mood)i); }
  } else if (cmd == "look") {
    touch(); headFollow = false; yawT = constrain(arg.toFloat(), -YAW_RANGE, YAW_RANGE); gazeTX = yawT / YAW_RANGE;
  } else if (cmd.length() == 2 && cmd[0] == 's' && isDigit(cmd[1])) {
    int i = cmd[1] - '0';
    if (i >= 0 && i < 3) { if (i == 0) { headFollow = false; yawT = YAW_CENTER - constrain(arg.toFloat(), 0, 180); }
                           else servo[i].write(constrain(arg.toInt(), 0, 180) + TRIM[i]); }
  } else if (cmd == "act") {
    if (!doAction(arg)) Serial.println("unknown action");
  } else if (cmd == "learn") {
    if (!lastFrame.length()) { Serial.println("say a command to the VC-02 first"); return; }
    prefs.putString(lastFrame.c_str(), arg);
    String keys = prefs.getString("_keys", "");
    if (keys.indexOf(lastFrame) < 0) prefs.putString("_keys", keys + lastFrame + "=" + arg + " ");
    Serial.printf("[learn] %s -> %s\n", lastFrame.c_str(), arg.c_str());
  } else if (cmd == "codes") listCodes();
  else if (cmd == "forget") { prefs.clear(); Serial.println("[codes] cleared"); }
  else if (cmd == "i2c") i2cScan();
  else if (cmd == "i2cswap") {                           // wiring diagnosis: try SDA/SCL swapped, then restore
    Wire.end(); Wire.begin(PIN_SCL, PIN_SDA); Serial.print("[swapped: SDA on 22, SCL on 21] "); i2cScan();
    Wire.end(); Wire.begin(PIN_SDA, PIN_SCL); Wire.setClock(400000);
  }
  else if (cmd == "imu") {
    if (imuOk) Serial.printf("[imu] roll %.1f pitch %.1f  a=(%.2f %.2f %.2f) g  shake %.1f\n", roll, pitch, ax, ay, az, shakeE);
    else Serial.println("[imu] not connected");
  }
  else if (cmd == "status") Serial.printf("mood=%s yaw=%.1f pir=%d imu=%s idle=%lus\n", MOOD_NAME[mood], yaw,
                                         digitalRead(PIN_PIR), imuOk ? "ok" : "none", (millis() - lastActivity) / 1000);
  else Serial.println("commands: mood look s0..s2 act learn codes forget i2c i2cswap imu status");
}

// ---------- main ----------
void setup() {
  Serial.begin(115200);
  Serial2.begin(VC_BAUD, SERIAL_8N1, PIN_VC_RX, PIN_VC_TX);
  pinMode(PIN_VC_RX, INPUT_PULLUP);                    // idle-high when the VC-02 is unplugged (no noise frames)
  pinMode(PIN_PIR, INPUT);
  prefs.begin("duck-voice", false);
  oled.begin();
  Wire.setClock(400000);
  i2cScan();
  imuBegin();
  ESP32PWM::allocateTimer(0);
  for (int i = 0; i < 3; i++) { servo[i].setPeriodHertz(50); servo[i].attach(PIN_SERVO[i], 500, 2400); }
  for (int i = 1; i < 3; i++) servo[i].write(90 + TRIM[i]);          // hip yaws hold centre
  servo[0].write(YAW_CENTER + TRIM[0]);
  lastActivity = millis();
  runScript(S_WAKE, 4);
  Serial.println("Duck13 head ready. Type 'status' or 'act hello'.");
}

void loop() {
  static uint32_t lastFrameMs = 0; static String line; static int lastPir = 0;
  uint32_t now = millis();

  while (Serial.available()) { char c = Serial.read(); if (c == '\n') { handleLine(line); line = ""; } else if (c != '\r') line += c; }
  pollVoice();

  int pir = digitalRead(PIN_PIR);
  if (pir && !lastPir) {
    Serial.println("[pir] motion");
    if (mood == ASLEEP || mood == SLEEPY) touch(); else { lastActivity = now; if (!script) setMood(HAPPY, 1500); }
  }
  lastPir = pir;

  if (moodUntil && now > moodUntil) { mood = NORMAL; moodUntil = 0; }

  if (script) {                                         // scripted move
    if (now >= stepEnd) {
      if (++scriptIdx >= scriptLen) { script = nullptr; setMood(NORMAL); headFollow = true; }
      else { const Step &s = script[scriptIdx]; stepEnd = now + s.ms; yawT = s.yaw; gazeTX = s.gx; gazeTY = 0; mood = s.m; moodUntil = 0; }
    }
  } else if (mood != ASLEEP) {
    uint32_t idle = now - lastActivity;
    if (idle > SLEEP_AFTER) { setMood(ASLEEP); yawT = 0; Serial.println("[idle] asleep"); }
    else if (idle > SLEEPY_AFTER && mood == NORMAL) setMood(SLEEPY);
    if (now > nextSaccade) {                            // idle glances
      gazeTX = random(-100, 101) / 100.0f; gazeTY = random(-60, 61) / 100.0f;
      if (headFollow && random(3) == 0) yawT = gazeTX * 30;
      nextSaccade = now + random(1200, 4000);
    }
  }
  if (mood != ASLEEP && !blinkStart && now > nextBlink) {
    blinkStart = now; nextBlink = now + random(2000, 6000);
    if (random(5) == 0) nextBlink = now + 450;          // double blink
  }

  if (now - lastFrameMs >= 20) {                        // 50 Hz: IMU, ease gaze + servo, redraw
    lastFrameMs = now;
    imuReact(now);
    float g = (mood == ASLEEP || mood == SLEEPY) ? 0.08f : 0.35f;
    gazeX += (gazeTX - gazeX) * g; gazeY += (gazeTY - gazeY) * g;
    yaw += (yawT - yaw) * 0.12f;
    servo[0].write(YAW_CENTER + TRIM[0] - constrain(yaw, -YAW_RANGE, YAW_RANGE));
    drawEyes();
  }
}
