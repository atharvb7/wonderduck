# WonderDuck / Duck13: complete project context

The single file to read before working on this project. It covers what the robot is, what was built and decided (and why), where everything lives, how to run it, and the full plan to the finished investor demo.

**Last updated:** 2026-12-25, after the kick, dance, get-up and real-world walk were learned in simulation (section 4.3b). Before that: 2026-12-22, after the printability redesign of the print package (section 4.6). Firmware and hardware status are as of 2026-12-21, after the first flash onto the real ESP32.

---

## 1. The goal

**Duck13** is a small, cute, bipedal walking duck robot for an **investor demo** of "Fridayy", the owner's physical-AI orchestrator.

**What it must do in the demo:**
- walk;
- look alive: animated eyes on a display face, a head that turns;
- notice people (motion sensor) and react to being picked up or shaken (IMU);
- respond to voice commands (VC-02);
- stream what it sees (ESP32-CAM) to the laptop running Fridayy.

**Constraints:**
- **Cheap:** hobby servos, an ESP32, and a single round of 3D printing.
- **Cute and fully covered:** a duck look, not exposed brackets.
- **Robot-style head with a display face:** no realistic beak or nose.

---

## 2. Rules and decisions (keep these)

| Topic | Decision | Why |
|---|---|---|
| Servos | 13 in total. **Legs:** hip roll, hip pitch, knee, ankle = MG996R (×8); hip yaw = SG90 (×2). **Neck:** neck pitch and head pitch = MG90S (×2), with spring counterbalance. **Head yaw:** SG90 (×1). | Owner's budget; 14 or 16 servos was too costly. The SG90s were already owned. |
| Leg layout | Open Duck Mini v2 joint layout (kinematics), copied 1:1 | Proven open design, Apache-2.0 |
| Licences | Never use Hiwonder / WonderDuck meshes (CC BY-NC-SA, non-commercial). Use nothing from Open_Duck_Playground (no licence). Keep `odm_source/LICENSE-Apache-2.0` and `NOTICE.md` with any copy. Don't copy Disney BDX features or Open Duck Mini's BDX head. | Investor demo = commercial use |
| Look | Cute, fully covered. Open Duck Mini body shells. Our own robot-style head with a recessed face panel. No realistic beak or nose. | Owner rejected realistic beaks and the earlier head designs |
| Head display | The owner's 1.3" mono OLED (SH1106, I2C, 4 pins) shows animated eyes | Owner already had it; the face was reshaped around the small screen |
| Printing | **One print run only.** The owner has no printer; the parts are bought from a printer owner. Printer: Bambu Lab A1 (256 mm bed, 0.4 mm nozzle). Structure in PETG, covers in PLA. | So every fit must tolerate real size spread without test prints |
| Fits | Servo sizes are the **largest** in any datasheet or clone, plus 0.3 mm a side. Tab holes are slotted. MG996R horn bolts go through radial slots. Printed horn shims absorb horn-height spread. All clearances are constants in `servokit.py` (section 4.6). | One-shot print |
| Design changes | Same design, feasibility first (2026-12-21): keep the servos, joint layout and look; change the structure wherever that makes it print and assemble without rework. | One-shot print |
| MG996R horns | 25T aluminium 20 mm disc horns, 4 × M3 | Plastic horns strip under walking loads |
| Small-servo horns | The stock double-arm horn stays on; the bracket nests over it with a 1.2 mm recess and 2 M2 screws | No extra parts |
| Power | 2 × 18650 in series (2S), a ≥ 10 A buck converter at 6.0 V for the servos, a 5 V buck for the logic | One cell (3.7 V) cannot drive the MG996Rs |
| Working style | Few or no subagents (cost); small Sonnet ones only if needed. Commit and push at milestones. | Owner's instruction |
| Repos | This folder → **github.com/atharvb7/wonderduck** (public). `duck13/` is also mirrored into the private Fridayy repo atharvb7/fridayy (local `~/physhical ai/duck13`). | Owner's instruction |

---

## 3. Hardware

| Owned now | To buy |
|---|---|
| ESP32 DevKit (CP210x USB, shows up as `/dev/ttyUSB0`), **flashed and working** | 8 × MG996R, 2 × MG90S |
| ESP32-CAM | 8 × 25T aluminium disc horns, 20 mm, 4 × M3 |
| 3 × SG90 | M2/M3 screw kit (exact list in `PRINT_GUIDE.md`) |
| 1.3" OLED, SH1106, I2C | 2nd 18650 (same type), 2S holder (≤ 79 × 42 × 22 mm), 2S BMS, 2S charger |
| VC-02 voice kit with a ~40 mm speaker | Buck ≥ 10 A set to 6.0 V (servos); 5 V mini buck (ESP32, VC-02, CAM) |
| 18650, 3.7 V 2600 mAh ("sun star") | KCD1-101 rocker switch; 470–1000 µF capacitor for the servo rail |
| HC-SR501 PIR motion sensor | For the head demo now: a 5 V boost module (MT3608 or "18650 to 5 V 2 A") |
| MPU6050 (GY-521) IMU | The 3D-printed parts (one order) |

---

## 4. What was done (history)

### 4.1 Early designs (superseded, kept for reference)
1. **`duck/`:** first prototype CAD and torque check.
2. **`duck16/`:** a WonderDuck look-alike at 1.6× scale on MG996R/MG90S/SG90.
   - The first sim model came from Hiwonder's model (CC BY-NC-SA). It was then rebuilt with our own geometry and Apache kinematics.
   - It got its own shells and a GPU walking task.
   - The owner judged the look "cringe" and wanted it cute and fully covered.
   - Servo count went 16 → 14 → 13 for cost.

### 4.2 Duck13 design (current)
1. **Switched to Open Duck Mini v2's joint layout** on the 13 servos, with our own brackets.
2. **Head iterations v1 → v8:** realistic beak/nose rejected → robot-style head → face reshaped for the small 1.3" OLED → "Open Duck Mini style" robot head, approved ("Looks good").
3. **Parts** (`parts13.py`, `servokit.py`):
   - U brackets and servo cages;
   - trunk frame with an M3 hip-yaw pivot plate;
   - electronics deck, feet, neck with spring counterbalance, head mount.
4. **Shells:** Open Duck Mini v2 body shells, carved to clear the moving parts (`carve13.py`) and screwed to frame tabs (`mounts13.py`, 26 screws in `mounts.json`). Plus our own head shells, face plate, ears and neck sleeve.
5. **Checks:**
   - `fit13.py`: no collisions anywhere in any joint range;
   - `qa13.py`: single solids, no servo intrusion, every servo can be slid in, no part overlaps another;
   - `check13.py`: stands; worst servo loads are knee 62 % and neck pitch 68 % of hold torque;
   - `audit13.py`: 108 tolerance and assembly checks on the finished meshes;
   - `assembly13.py`: the whole build in order, with the print files themselves.
6. **Mass:** 1622 g in the model, about 1.75 kg with screws, nuts and aluminium horns (not modelled).

### 4.3 Walking training
- **Setup:**
  - mjlab (MuJoCo, GPU) + rsl_rl PPO on the RTX 3050;
  - task `duck13/train/duck13_velocity.py`;
  - actor and critic MLPs 256-128-64, ELU;
  - actions are residuals around the HOME pose, 0.25 rad per unit.
- **Commands:**
  - forward −0.15…0.25 m/s, rising to 0.35;
  - sideways ±0.1 m/s;
  - turning ±0.6 rad/s, rising to 0.9.
- **Randomization:**
  - foot friction 0.4–1.2;
  - pushes;
  - trunk centre-of-mass offsets;
  - joint encoder bias ±0.03 rad (planned "pot-hack" servo feedback).
- **Result:** 4000 iterations, reward 79.6, velocity error 0.13 m/s, no falls.
  - Policy: `duck13/policy/duck13_walk_4000.pt`.
  - Videos: `renders/duck13_walk_final.mp4`; `duck13_walk_newparts.mp4` (still walks after the parts changed).
- **Weight:** trained at 1575 g; the robot is now 1622 g in the model (about 1.75 kg with fasteners), with slightly wider legs. Re-run on this model on 2026-12-25: 64 simulated ducks, 10 s on flat ground with no pushes, no falls, mean velocity error 0.04 m/s.

### 4.3b Skills learned in simulation (2026-12-25)
All in `duck13/train/`, all without sensors the real duck lacks (no body speed, no ball position). Policies in `duck13/policy/`.
Numbers are from `duck_sim.py`, a second simulator loop in plain MuJoCo that is separate from the training code, with random
weight, floor grip and sensor noise.

| Skill | Policy | Result in simulation |
|---|---|---|
| Walk for the real world | `duck13_walkreal.pt` | 84 stress tests (bumps to 8 mm, 3° slope, slippery floor, 60 ms servo lag, 30 % weaker servos, tilted sensor): 0 falls; 0.14–0.22 m/s when asked for 0.20. The first policy, `duck13_walk_4000.pt`, is kept for comparison |
| Kick a 7 cm ball, right foot | `duck13_kick.pt` | 32 of 32; about 2 m/s, aim off by 2° (median); 16 of 16 at 40 ms lag, still standing 13 of 16 at 60 ms |
| Small dance, 16 beats, 9.6 s | `duck13_dance.pt` (moves: `dance13.py`) | 48 of 48 double rounds without a fall, up to 60 ms lag |
| Get up after a fall | `duck13_pushup.pt` + `duck13_getup.pt` + `getup_moves.npz` | 100 of 100 falls, 25 on each side, 98 at the first try; 3.2 s from the front, 6.6 s from the back or a side |
| The whole show in one go | `demo.py`, `test_show.py` | 24 of 24 with up to 40 ms lag. Video: `renders/duck13_skills.mp4` |

- **The policies don't see the ball.** Walking up to it uses the simulator's ball position; on the robot that must come from the
  camera, to within about 2 cm sideways and forward.
- **Getting up** (`recover_step` in `duck_sim.py`) is a small routine, not one policy:
  1. legs home, read the tilt sensor;
  2. on its back or a side: play a fixed roll onto the front (`policy/getup_moves.npz`, 10 of 10 from each side);
  3. on its front: a guided push-up with the head as a prop. The guide movement was found by direct search
     (`tune_push.py`), the policy `duck13_pushup.pt` corrects it as it goes; a plain replay only worked about half the time;
  4. still down: try again.
- **Servos must reach about 0.8 Nm (8 kg·cm) for a second** to get up: 0.78 Nm worked 12 of 12 from the front and back, 0.72 Nm 1 of 12.
  A genuine MG996R stalls at 1.08 Nm at 6 V. Walking, kicking and dancing stay within the 0.65 Nm cap.
- **Joint travel:** getting up uses hip pitch to 0.9, ankle −1.6 to 1.3 and knee −0.7 (`TRUE_RANGE` in `duck13_skills.py`).
  That is more than `build13.RANGE`, but the printed parts allow it: checked with `fit13.check`, nothing touches. The knee stops
  at 1.5 on the hip cover. The firmware must allow this travel, and the servos must be mounted so that they can reach it.
- **Servo lag decides everything.** The first walking policy fell 5 of 6 times at 40 ms of lag and 6 of 6 at 60 ms. Bumps,
  slopes, slippery floors and noisy sensors were no problem. Everything new is trained with 5–60 ms of random lag. **Measure
  the real servos' lag** as soon as they arrive.
- **Run it:** `python train/live.py` (window), `python train/demo.py out.mp4` (video of everything in one take),
  `test_recover.py`, `test_kick_dance.py`, `stress_walk.py` (tests), `sh train/launch.sh Duck13-Kick kick1` (training).
  Run tests with at most 3–4 processes while training: more has crashed the desktop.

### 4.4 Print package (one-shot)
- **Location:** `duck13/print/` (copy at the top level). It holds:
  - 31 oriented part STLs plus the printed hardware set (bushings, thrust washers, shims, risers, wedges);
  - 10 ready-arranged plates for the A1 (`plates/`);
  - a 3MF bundle, `parts_list.csv` and `print_report.json`;
  - `PRINT_GUIDE.md` (settings, hardware list, assembly notes);
  - a fit-test kit (`plates/plate_0_fit_test_1.3mf`), **the first thing to print**;
  - `duck13_print_files.zip`, the thing to hand to the printer.
- **Servo sizes** come from the TowerPro and Components101 drawings; the largest value of any source is used.
- **Tolerant fits** (details in 4.6):
  - slotted tab holes;
  - MG996R tab nuts slide down channels from the pocket and are held by their flats;
  - four horn-bolt slots per cheek (hole circles 13–17 mm);
  - horn shims 0.5 / 1 / 2 mm;
  - idler and hip-yaw pivots turn on printed flanged bushings clamped by an M3 bolt.
- **Electronics mounts** (`elec13.py`). Each component's outline was checked against every printed part and every leg and neck movement:
  - HC-SR501 chest window + bosses;
  - 40 mm speaker cradle + belly grille;
  - KCD1 switch cutout;
  - 2 × 18650 bay with strap slots;
  - MPU6050 tray on the deck;
  - screwed roof hatch over the opening behind the neck (USB access).
- **Filament:** about 0.5 kg PETG, 1 kg cream PLA and 70 g graphite, supports included.

### 4.5 Firmware (`duck13/firmware/`)
- **`head/head.ino`** (ESP32), libraries U8g2 and ESP32Servo:
  - OLED eyes with moods (normal, happy, sad, angry, surprised, sleepy, asleep), blinking and idle glances;
  - sleeps after idle;
  - SG90 head yaw follows the gaze; the 2 hip-yaw SG90s are held at centre;
  - PIR wakes it or makes it smile;
  - **MPU6050:** tilt moves the eyes, more than 40° gives a surprised face, a shake gives a dizzy head shake, a tap wakes it;
  - **VC-02:** voice frames are learned per action with `learn <action>`, stored in flash;
  - start-up I2C scan; VC-02 line noise is ignored.
  - **Serial commands (115200 baud):** `mood`, `look`, `s0..s2`, `act`, `learn`, `codes`, `forget`, `i2c`, `imu`, `status`.
  - **Flashed and verified on the owner's ESP32** (2026-12-21). It boots and answers commands. Nothing is wired to it yet.
- **`cam/cam.ino`** (ESP32-CAM): MJPEG stream at `http://duckcam.local/`, snapshot at `/jpg`. Wi-Fi name and password go in `cam/secrets.h`, which holds placeholders right now: **don't push real credentials**, the repo is public. Not flashed yet.
- **`WIRING.md`:** pin map, power, sensor settings, voice teaching.

**Pin map (head demo):**

| Part | Pins |
|---|---|
| OLED (0x3C) and MPU6050 (0x68) | Shared I2C bus: SDA GPIO 21, SCL GPIO 22, 3V3 |
| Servos | GPIO 18 (head yaw), 19, 23 (hip yaws) |
| PIR | OUT on GPIO 27, VCC 5 V |
| VC-02 | TX → GPIO 16, RX ← GPIO 17, 115200 baud |

### 4.6 Printability redesign for the Bambu Lab A1 (2026-12-21 and 22)
Every fit, fastener and assembly path was audited on the finished meshes and the package rebuilt. **Parts from the first package don't mix with these.**
- **Fit classes** (constants in `servokit.py`, per side):
  - `CLR` 0.30 round a bought part;
  - `ROOF` +0.35 on the pocket face that prints as a ceiling;
  - `SLIDE` 0.25 printed in printed;
  - `FREE` 0.30 shell on its seat;
  - `RUN` 0.30 round a pivot.
- **Bought electronics** were checked against the meshes at their largest sizes, with plugs on:
  - camera mount: seat, rails, risers; port moved 8.7 mm up the face;
  - display channel 4.0 mm deep, with wedges;
  - deck lowered 6 mm for upright plugs; battery sill;
  - every board is an envelope in `elec13.board_envs()` that `fit13`, `qa13` and `audit13` check.
- **Print layers:** `print13.hanging` slices every part at its layer height, and nothing in the structure may start in mid-air. It found:
  - the MG996R horn cheeks' cross-shaped opening on all 8 big-servo joints; `servokit.horn_cut` now cuts each slot as its own hole;
  - the head's glue-ledge bar, now cut level;
  - a hanging tab on each hip cover, now trimmed;
  - `print13.ceilings` sets supports `everywhere` for `head_top`, `face_plate`, the hip covers and the bottom shell.
- **Servo tab bars:** in `thigh`, `shin` and `neck` the end of the tab bar had 0.00 mm of room. `servokit.tab_end_room` / `parts13.tab_ends_at` now clear it. Rule: anything joined to a cage above the tab ledge must be cut with clearance, not with the bare envelope.
- **Build order:** simulating the build showed no order worked before. The roof slot, neck sleeve, hip-yaw links and `head_base` changed for it, and **the neck now goes on before the top shell**. Run `assembly13.py` after any geometry change.
- **No slicer has been run** (none is installed on the design computer): look through each plate's preview once before printing.

---

## 5. Where everything is

| Path | What |
|---|---|
| `duck13/` | The current robot: all code, parts, sim, training, firmware, renders |
| `duck13/servokit.py` | Servo sizes (`_SV` table), fastener sizes, cages, U brackets, horn cuts |
| `duck13/parts13.py` | Brackets, frame, deck, feet, battery bay, IMU tray |
| `duck13/head13.py`, `neck13.py` | Head shells, face plate, ears, neck sleeve |
| `duck13/odm_covers.py`, `carve13.py`, `mounts13.py`, `elec13.py` | Body shells, carving, shell screws, electronics mounts |
| `duck13/build13.py` | MuJoCo model (`duck13.xml`, `scene13.xml`) |
| `duck13/fit13.py`, `qa13.py`, `check13.py` | Motion clearance, manufacturing checks, stand and load check |
| `duck13/audit13.py` | Tolerance and assembly audit of the finished meshes (108 checks); exits 1 on failure |
| `duck13/assembly13.py`, `assembly_looks.py` | The whole build in order: every part's way in, a driver on every screw. `export` writes `assembly/data.json` |
| `duck13/assembly/`, `duck13/film/` | 3D assembly page (`build_site.py` builds it) and the Blender films |
| `duck13/clean13.py` | Removes feather edges thinner than 0.5 mm from the carved covers |
| `duck13/print13.py`, `render_print.py` | Print package export (orientation, plates, props, layer and overhang checks; exits 1 on failure), print layout sheet |
| `duck13/render13.py`, `hero13.py` | Renders (`renders/a1_*` = current, `v8_*` = before the printability redesign) |
| `duck13/train/` | Training task, train / play / record scripts; checkpoints in `logs/rsl_rl/` |
| `duck13/firmware/` | ESP32 head firmware, ESP32-CAM firmware, wiring |
| `duck13_print_files*`, `PRINT_GUIDE.md` (top level) | Copy of the print package |
| `duck/`, `duck16/` | Superseded designs |
| `odm_source/` | Open Duck Mini v2 model + Apache licence |
| `wonderduck_rl/`, `wonderduck_hardware/` | Hiwonder repos as git submodules, reference only (non-commercial) |
| `requirements-lock.txt` | Exact Python packages (Python 3.12) |

## 6. How to run

```bash
# Python environment (the 9.8 GB .venv is not in git)
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements-lock.txt

cd duck13
sh run13.sh                                    # whole design pipeline + fit13 --dense + qa13 + audit13 (about 7 min)
../.venv/bin/python check13.py                 # stand + servo loads
../.venv/bin/python print13.py                 # print package (about 9 min)
# on Windows: run13.sh finds ../.venv/Scripts/python.exe by itself; use that path for the others
../.venv/bin/python render13.py v8 && ../.venv/bin/python hero13.py v8

# firmware (arduino-cli, esp32 core, U8g2 and ESP32Servo libraries)
cd firmware
arduino-cli compile -b esp32:esp32:esp32 head && arduino-cli upload -b esp32:esp32:esp32 -p /dev/ttyUSB0 head
arduino-cli monitor -p /dev/ttyUSB0 -c baudrate=115200
```

---

## 7. The plan, from here to the finished demo

Status markers: ✅ done · 🔄 in progress · ⏳ next · ⬜ later

### Phase A: head demo on the parts already owned 🔄
1. ✅ Flash the head firmware to the ESP32; it boots and answers commands.
2. ⏳ **Display:** VCC → 3V3, GND, SDA → 21, SCL → 22. Check: the eyes animate and `i2c` shows `0x3C`.
3. ⬜ **MPU6050** on the same 4 pins. Check: `i2c` shows `0x68`; `imu` reacts to tilting.
4. ⬜ **One SG90** (head yaw, GPIO 18), powered from USB 5 V for now. Check: `look 40`, `act hello`. Centre it (`s0 90`) before fitting any horn.
5. ⬜ **HC-SR501:** VCC 5 V, OUT → 27; time knob minimum, jumper H. Check: `[pir] motion` and a smile.
6. ⬜ **VC-02:** TX → 16, RX → 17, 5 V. Say each command and `learn <action>` it: hello, left, right, center, sleep, wake, dance, no, happy, sad, angry, surprised.
7. ⬜ **Battery power:** 18650 → 5 V boost → servo rail + ESP32 VIN; add a 470–1000 µF capacitor.
8. ⬜ **ESP32-CAM:** put the Wi-Fi in `secrets.h` (never commit it), flash it with the CAM-MB base, open `http://duckcam.local/`.
9. ⬜ **Fridayy link:** the laptop reads the camera stream and sends commands to the ESP32 over Wi-Fi. The serial console now becomes a small HTTP or WebSocket API on the head ESP32.

### Phase B: finish the print design and order the print
1. ✅ **Design audit** (owner-requested, finished 2026-12-22): every joint, fit and fastener made safe for an FDM printer. See 4.6.
2. ✅ Rebuilt; `fit13`, `qa13`, `check13`, `audit13`, `assembly13` and `print13` pass; re-rendered; `PRINT_GUIDE.md` rewritten; re-zipped.
3. ✅ The walking policy still walks on the final model (2026-12-25, see 4.3).
4. 🔄 The redesigned package was sent to the printer (owner, 2026-12-25); waiting for the parts. It goes with the short instructions from the guide. Get the quote: about 0.5 kg PETG, 1 kg cream PLA and 70 g graphite. Ask them to print `plates/plate_0_fit_test_1.3mf` first and to bag left and right parts separately.

### Phase C: buy the rest (in parallel with printing)
Order everything in the "To buy" column of section 3, plus the screw kit from `PRINT_GUIDE.md`.

### Phase D: assembly
Follow `PRINT_GUIDE.md` section 7 for the exact order; `Duck13_assembly.html` shows every step in 3D.
1. When the parts arrive, check them against `parts_list.csv`. Clean the supports; test-fit each servo in its pocket and sand if tight.
2. Centre every servo electrically before fitting any horn (`s<n> 90` / a calibration sketch). Note each leftover angle as a trim.
3. Build the legs, each from the foot inwards:
   - foot, shin, thigh, pelvis;
   - then the hip yaw on its M3 pivot;
   - aluminium horns, with horn shims as needed and printed bushings on the idler side.
4. Build the trunk:
   - the frame is two halves, a tenon and 4 × M3 × 8;
   - deck, battery bay, IMU tray, switch, speaker, PIR, wiring, hatch;
   - **neck and neck sleeve before the top shell** (their pivot bolt cannot be reached afterwards);
   - then the shells: top shell down over the neck, bottom shell from below.
5. Fit the head: head plate, OLED behind the face window, ESP32-CAM, ears.

### Phase E: full-robot firmware
1. **13-servo driver** on the ESP32: LEDC PWM has 16 channels (or a PCA9685 over I2C), plus a joint map, direction signs and trims taken from the sim model.
2. **Servo position feedback ("pot hack"):**
   - solder a wire to each MG996R's internal potentiometer wiper;
   - read the 8 leg wipers on the ESP32's ADC1 pins (GPIO 32–39, 8 channels; usable with Wi-Fi on);
   - calibrate angle ↔ ADC value. The training already assumes this noisy feedback (encoder bias ±0.03 rad).
3. **IMU:** gyro + projected gravity from the MPU6050 at 100+ Hz.
4. **Safety:**
   - power switch, low-battery cut-off, servo torque-off on a fall (big tilt);
   - start-up "sit to stand" motion.

### Phase F: walking on the real robot (sim to real)
1. Measure the real robot (mass, centre of mass, servo speed and **lag**, see 4.3b) and update the sim model.
2. ✅ Done once in simulation on 2026-12-25 (4.3b). Repeat with the measured values. Extra randomization:
   - servo lag;
   - mass ±15 %;
   - motor strength;
   - IMU noise;
   - feedback delay.
3. Run the policy **on the ESP32**: export the MLP to C (about 30 k weights) and run it at 50 Hz. The fallback is running it on the laptop over Wi-Fi.
4. First tests on a harness or string. Tune the trims, then free walking on a flat floor.

### Phase G: Fridayy integration and the demo
1. The laptop (Fridayy) gets the camera stream and robot state, and sends walk velocity, head moves and moods.
2. The VC-02 handles offline wake words; Fridayy can add richer voice through the laptop.
3. **Demo script:**
   - asleep → someone walks in (PIR) → wakes, eyes open;
   - voice "hello" → waves its head;
   - walks forward and turns on command;
   - picked up → surprised; shaken → dizzy;
   - the camera view is shown on screen.
4. Rehearse; record a demo video (renders + real footage); prepare spare servos, a charged battery and a backup video.

---

## 8. Known risks and open questions
- **Nothing has been printed yet.** The fits are designed for spread but not physically proven. Check the fit-test pieces first.
- **Not measured on the bought parts:** the ESP32-CAM's lens height on its board and the OLED module's thickness (makers differ). The mounts adjust with printed risers and wedges.
- **Untested on the real robot:** the walking policy has only run in simulation. Hobby servos are slow and have play, so expect to retrain with the real measurements (phase F).
- **The 1-cell 18650** is fine for the head demo only; walking needs 2S and a 10 A buck.
- **Neck load:** neck pitch is at 68 % of hold torque, which relies on the counterbalance springs.
- **The repo is public:** keep Wi-Fi credentials and any API keys out of it.
