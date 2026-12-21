# Duck13: Open Duck Mini v2 layout on 13 hobby servos, with our own head

| What | Source | Licence |
|---|---|---|
| Joint layout (kinematics) | Open Duck Mini v2 `robot.xml`, 1:1 (`../odm_source/`) | Apache-2.0 |
| Body shells + hip pods (`odm_*.stl`) | Open Duck Mini v2 print files, cut by `carve13.py` to clear our brackets | Apache-2.0 |
| Brackets, trunk frame, deck, feet (`parts13.py`) | own design, sized for MG996R / MG90S / SG90 | ours |
| Head, recessed face panel for the 1.3" display, ear pods (`head13.py`) | own design (replaces Open Duck Mini's BDX-style head) | ours |
| Neck sleeve (`neck13.py`) | own design | ours |

Keep `../odm_source/LICENSE-Apache-2.0` and `../odm_source/NOTICE.md` alongside any copy you share.

## Face
- **Shape:** a wide, soft rounded box (140 × 100 × 62 mm) in Open Duck Mini's flat-head proportions. It's our own shape, not its BDX head.
- **Display:** a recessed dark face panel sits inside a cream bezel. The 1.3" display sits behind a window in it, so only the eyes it draws glow.
  - `DISPLAY` in `head13.py` picks the window size: `oled13` is the SH1106 128×64 (default), `ips13` is the ST7789 240×240.
- **Camera:** the ESP32-CAM looks out through a round lens port to the side of the screen.
- **Ear pods:** dark round pods on each side. The right one holds the VC-02 mic.
- **Weight:** 95 g of head shells.

## Servos (13)
- **Legs:** hip roll, hip pitch, knee and ankle are MG996R (8 in total). Hip yaw is SG90 (2), carried on an M3 pivot underneath.
- **Neck:** neck pitch and head pitch are MG90S (2), with spring counterbalance. Head yaw is SG90 (1).

## Pipeline
```bash
cd ~/wonderduck/duck13
./run13.sh                # parts13, head13, odm_covers, build13, carve13, neck13, build13, fit13
../.venv/bin/python check13.py      # servo loads (stand + squat/sway/nod)
../.venv/bin/python render13.py v7  # renders/v7_grid.png
../.venv/bin/python hero13.py v7    # renders/v7_hero.png, v7_face.png
```

## Status (2026-12-21)
- **Print-ready:** `print/` has every part as an oriented STL (plus one 3MF), a fit-test kit, `parts_list.csv` and `PRINT_GUIDE.md` (settings and hardware). `python print13.py` regenerates it.
- **Manufacturing QA** (`qa13.py`, part of `run13.sh`) checks four things:
  - every part is one solid;
  - no servo intrudes into any part;
  - every servo can slide into its holder;
  - no two parts overlap.
- **Clearance:** `fit13.py` finds no collisions anywhere in the joint ranges.
- **Fasteners:**
  - M3 bolts with nut traps on the MG996R tabs;
  - 25T aluminium disc horns (4 × M3) on every MG996R joint;
  - nested stock horns with M2 slots on the SG90/MG90S;
  - all body shells screwed to the frame (`mounts13.py`, list in `mounts.json`).
- **Mass and loads:** total mass is 1.60 kg. Worst servo loads are knee 61 % and neck pitch 69 %.
- **Walking:** trained for 4000 rounds (`policy/`). It still walks on the updated model.
