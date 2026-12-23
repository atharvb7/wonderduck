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
- **Printer:** Bambu Lab A1 (256 mm bed, 0.4 mm nozzle). Structure in PETG, covers in PLA.
- **Same design, feasibility first** (owner, 2026-12-21): keep the servos, joint layout and look; change the structure wherever that makes it print and assemble without rework.
- **Fits** (constants in `servokit.py`, per side):
  - servo sizes are the largest found in any datasheet or clone (TowerPro and Components101 drawings);
  - `CLR` 0.30 round a bought part, `ROOF` +0.35 on the pocket face that prints as a ceiling, `SLIDE` 0.25 printed in printed, `FREE` 0.30 shell on its seat, `RUN` 0.30 round a pivot;
  - M3 tab bolts into nuts that slide down channels from the pocket and are held by their flats;
  - idler pivots and hip-yaw pivots turn on printed flanged bushings clamped by an M3 bolt;
  - slotted tab holes, radial horn-bolt slots, printed horn shims for horn-height spread.

## Folder map

| Folder | What |
|---|---|
| `duck13/` | **The current robot.** All design code, parts, simulation, training, firmware, print package |
| `duck13/print/` | Print package for the A1: oriented STLs, 10 ready plates (`plates/`), 3MF, `parts_list.csv`, `print_report.json`, `PRINT_GUIDE.md`, fit-test kit, `duck13_print_files.zip` |
| `duck13/firmware/` | `head/head.ino` (OLED eyes, servos, PIR, VC-02 voice) and `cam/cam.ino` (ESP32-CAM stream). Wiring in `WIRING.md`; Wi-Fi settings in `cam/secrets.h` |
| `duck13/policy/`, `duck13/logs/`, `duck13/train/` | Trained walking policy, training checkpoints and training code |
| `duck13/renders/` | Renders (`a1_*` = current design, `v8_*` = before the printability redesign) and walking videos |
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
| `elec13.py` | PIR window, speaker cradle, switch cutout, roof hatch, component envelopes (`board_envs()`: ESP32, PCA9685, belly bay, display, ESP32-CAM, with plugs) |
| `build13.py` | Builds the MuJoCo model `duck13.xml` / `scene13.xml` |
| `fit13.py` | Collision sweep of every moving part through its joint ranges |
| `qa13.py` | Checks: single solids, servo intrusion, servo insertion, part overlaps |
| `clean13.py` | Removes feather edges thinner than 0.5 mm from the carved covers |
| `audit13.py` | Tolerance and assembly audit of the finished meshes (108 checks): bought boards in their mounts with plugs on, pocket clearances, nut insertion and anti-rotation, bolt and driver lines, bushings, printed fits, assembly paths, symmetry. Exits 1 on failure |
| `assembly13.py`, `assembly_looks.py` | The whole build in order, checked with the print files themselves: every part's way in, a driver on every screw. `export` writes `assembly/data.json` for the 3D assembly page (`assembly/`, built by `build_site.py`) and the films (`film/`, Blender) |
| `check13.py` | Standing test and servo load table |
| `print13.py` | Orients and exports the print package; splits the frame; adds the break-away pocket props; makes the plates, hardware set and fit kit; measures overhangs and bed contact; cuts every part into its print layers (`hanging`, `ceilings`): nothing may start in mid-air where no support from the plate reaches (structure: build fails; covers: trimmed), and a cover with a one-sided ledge or a bridge over 20 mm above its own walls is listed for supports everywhere. Exits 1 on failure |
| `render13.py`, `hero13.py`, `render_print.py` | Renders |

## How to run

```bash
# environment (Python 3.12)
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements-lock.txt
cd duck13
sh run13.sh                               # whole design pipeline + fit13 --dense + qa13 + audit13 (about 7 min)
../.venv/bin/python check13.py            # stand test + servo loads
../.venv/bin/python print13.py            # print package (about 9 min)
# on Windows: run13.sh finds ../.venv/Scripts/python.exe by itself; use that path for the other two
../.venv/bin/python render13.py v8 && ../.venv/bin/python hero13.py v8
```

Firmware: arduino-cli with the esp32 core and the U8g2 and ESP32Servo libraries. Boards: `esp32:esp32:esp32` and `esp32:esp32:esp32cam`.

## Status

**Done:**
- design;
- automatic checks: no collisions in any joint range, the QA checks pass, the robot stands;
- mass 1622 g in the model, about 1.75 kg with screws, nuts and aluminium horns (not modelled);
- worst servo loads: knee 62 %, neck pitch 68 %;
- printability redesign for the Bambu Lab A1 (2026-12-21): every fit, fastener and assembly path audited on the finished meshes (`audit13.py`), print package and `PRINT_GUIDE.md` rewritten;
- bought electronics checked against the meshes (2026-12-21): camera mount (seat, rails, risers; port moved 8.7 mm up the face), display channel (4.0 mm deep, wedges), deck lowered 6 mm for upright plugs, battery sill; every board is an envelope in `elec13.board_envs()` that fit13, qa13 and audit13 check; horn shims fixed (they printed as four loose quarters; now one-piece 24 mm discs);
- print layers checked (2026-12-22): `print13.hanging` slices every part at its layer height. It found the MG996R horn cheeks' cross-shaped opening (slots run in to the hub hole) leaving the wedge between the two upper slots to print in mid-air on all 8 big-servo joints; `servokit.horn_cut` now cuts each slot as its own hole (ring round the hub, 13-17 mm circles unchanged). Also: the head's glue-ledge bar is cut level (one bridge), a hanging tab on each hip cover is trimmed in print13, and `print13.ceilings` sets supports `everywhere` for covers with a one-sided ledge or a bridge over 20 mm above their own walls (`head_top`, `face_plate`, hip covers, bottom shell). No slicer is installed on this machine: none was run.
- servo tab bars (2026-12-22): `body_at` cuts a carrier with the servo's bare envelope, so in `thigh`, `shin` and `neck` (whose body starts straight behind the cage's end wall) the tab bar's end sat in a notch with 0.00 mm on both sides and at the end, and audit section 1 moved only the case so it passed. `servokit.tab_end_room` / `parts13.tab_ends_at` now clear the bar's ends across the part (CLR beyond the end); audit section 1 measures the tab bar too. Rule: anything joined to a cage above the tab ledge must be cut with clearance, not with the bare envelope.
- firmware for the head demo, which compiles.

**Not done:**
- **The neck goes on before the top shell** (2026-12-22): simulating the build showed no order worked before; the roof slot, neck sleeve, hip-yaw links and `head_base` changed for it. Run `assembly13.py` after any geometry change.
- Nothing from the redesigned package has been physically printed or assembled yet. The fit-test plate (`print/plates/plate_0_fit_test_1.3mf`) is the first thing to print.
- The ESP32-CAM's lens height on its board and the OLED module's thickness were not measured on the bought parts (makers differ): the mounts adjust with printed risers and wedges.
- The walking policy is only tested in simulation, and not on this model. It was trained at 1575 g; the robot is now 1622 g (about 1.75 kg with fasteners) with slightly wider legs. Re-run `train/play.py` before using it.
