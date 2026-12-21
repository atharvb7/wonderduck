# WonderDuck / Duck13: project context

Everything needed to pick this project up: what it is, what was decided and why, where everything lives,
how to run it, and what is still open. Updated 2026-12-21.

## What this is

**Duck13** is a cheap, cute, 13-servo walking duck robot for an investor demo, part of the "Fridayy"
physical-AI project.
- **Joint layout:** copied 1:1 from Open Duck Mini v2 (Apache-2.0).
- **Ours:** all the servo brackets, the trunk frame, the head and the electronics mounts.
- **Head:** a robot-style head with a 1.3" OLED face. It is not Disney's BDX head and has no realistic beak or nose.
- **Walking controller:** trained in simulation (MuJoCo + mjlab, PPO) for 4000 iterations:
  `duck13/policy/duck13_walk_4000.pt`.

## Hardware

| Have now | Still to buy / arriving |
|---|---|
| ESP32 DevKit, ESP32-CAM | 8 × MG996R, 2 × MG90S (the "cart") |
| 3 × SG90 | 8 × 25T aluminium disc horns (20 mm, 4 × M3) |
| 1.3" mono OLED, 4-pin I2C (SH1106) | M2/M3 screw kit (list in the print guide) |
| VC-02 voice kit, with a ~40 mm speaker | 2nd 18650 cell (same type), 2S holder, 2S BMS, charger |
| 1 × 18650, 3.7 V 2600 mAh ("sun star") | buck converter ≥ 10 A set to 6.0 V (servos), 5 V mini buck (ESP32/VC-02) |
| HC-SR501 PIR, MPU6050 (GY-521) | KCD1-101 rocker switch |
| | 3D-printed parts: printed by someone else, one print run only |

## Decisions and rules (keep these)

- **Servos (13):**
  - legs: hip roll, hip pitch, knee and ankle are MG996R; hip yaw is SG90;
  - neck: neck pitch and head pitch are MG90S; head yaw is SG90.
- **Licences:**
  - Never use the Hiwonder / WonderDuck meshes in our parts (CC BY-NC-SA).
  - Nothing from Open_Duck_Playground (it has no licence).
  - Open Duck Mini files are Apache-2.0: keep `odm_source/LICENSE-Apache-2.0` and `NOTICE.md` with any copy.
- **Look:** a cute duck, fully covered, robot-style head with a display face, no realistic beak.
- **One-shot print:** every fit must tolerate real-world size spread, because there is no chance to reprint and iterate.
- **Fits:**
  - servo sizes are the largest found in any datasheet or clone (TowerPro and Components101 drawings);
  - pockets add 0.3 mm a side;
  - slotted tab holes;
  - radial horn-bolt slots;
  - printed horn shims and M3 washers for horn-height spread.

## Folder map

| Folder | What |
|---|---|
| `duck13/` | **The current robot.** All design code, parts, simulation, training, firmware, print package |
| `duck13/print/` | Print package: oriented STLs, 3MF, `parts_list.csv`, `print_report.json`, `PRINT_GUIDE.md`, fit-test kit, `duck13_print_files.zip` |
| `duck13/firmware/` | `head/head.ino` (OLED eyes, servos, PIR, VC-02 voice) and `cam/cam.ino` (ESP32-CAM stream). Wiring in `WIRING.md`; Wi-Fi settings in `cam/secrets.h` |
| `duck13/policy/`, `duck13/logs/`, `duck13/train/` | Trained walking policy, training checkpoints and training code |
| `duck13/renders/` | Renders (`v8_*` = current design) and walking videos |
| `duck13_print_files/`, `duck13_print_files.zip`, `PRINT_GUIDE.md` | Copy of the print package at the top level |
| `duck16/` | Earlier 16-servo design (superseded) |
| `duck/` | First prototype CAD (superseded) |
| `odm_source/` | Open Duck Mini v2 model and licence (joint layout source) |
| `wonderduck_rl/`, `wonderduck_hardware/` | Hiwonder's WonderDuck repos (git submodules, unmodified). Reference only: their meshes are non-commercial |
| `requirements-lock.txt` | Exact Python packages of the `.venv` used here (Python 3.12) |

## Key code in `duck13/`

| File | Role |
|---|---|
| `servokit.py` | Servo envelopes (`_SV` table), fastener sizes, cages, U brackets, horn cuts |
| `parts13.py` | Brackets, trunk frame, deck, feet, battery bay, IMU tray |
| `head13.py`, `neck13.py` | Head shells, face plate, ears; neck sleeve |
| `odm_covers.py`, `carve13.py` | Open Duck Mini body shells, carved to clear our moving parts |
| `mounts13.py` | Screw tabs joining shells to the frame (`mounts.json` lists every screw) |
| `elec13.py` | PIR window, speaker cradle, switch cutout, roof hatch, component envelopes |
| `build13.py` | Builds the MuJoCo model `duck13.xml` / `scene13.xml` |
| `fit13.py` | Collision sweep of every moving part through its joint ranges |
| `qa13.py` | Checks: single solids, servo intrusion, servo insertion, part overlaps |
| `check13.py` | Standing test and servo load table |
| `print13.py` | Orients and exports the print package; splits the frame; makes the shim sheet and fit kit |
| `render13.py`, `hero13.py`, `render_print.py` | Renders |

## How to run

```bash
# environment (Python 3.12)
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements-lock.txt
cd duck13
sh run13.sh                               # whole design pipeline + fit13 + qa13
../.venv/bin/python check13.py            # stand test + servo loads
../.venv/bin/python print13.py            # print package
../.venv/bin/python render13.py v8 && ../.venv/bin/python hero13.py v8
```

Firmware: arduino-cli with the esp32 core and the U8g2 and ESP32Servo libraries. Boards: `esp32:esp32:esp32` and `esp32:esp32:esp32cam`.

## Status

**Done:**
- design;
- automatic checks: no collisions in any joint range, the QA checks pass, the robot stands;
- mass 1605 g;
- worst servo loads: knee 62 %, neck pitch 68 %;
- print package;
- firmware for the head demo, which compiles.

**Not done:**
- **Design audit for printability and joint tolerances (in progress, requested by the owner).** Each item below is a fit to review and make safe for an FDM print:
  - shell-to-frame tab fit, currently zero clearance;
  - frame tenon, currently 0.15 mm;
  - head lip and face-plate gaps;
  - nut-trap and M3 clearance sizes;
  - deck-post fit;
  - plus a per-part check for overhangs, bridges and tiny features.
- Nothing has been physically printed or assembled yet.
- The walking policy is only tested in simulation. It was trained at 1575 g; the robot is now 1605 g. It still walks in simulation (`renders/duck13_walk_newparts.mp4`).
