# Duck13: 3D printing guide

## What to send to the printer / print service

**STL files**, one per part, in `stl/`. Every 3D-printing service and slicer (Cura, PrusaSlicer, Bambu Studio, OrcaSlicer) accepts them. The same parts are also packed in one **3MF** file, `duck13_all_parts.3mf`, which some services prefer.
- Units: millimetres.
- Every part is already laid flat in its best print orientation and has passed the checks at the bottom of this guide.
- Send `parts_list.csv` with the files: it gives the material, colour and settings for each part.

## Made to fit on the first print (no test prints needed)

This is a one-shot print, so every fit was designed to absorb the spread between real servos, horns and
printers instead of relying on a fit test:

- **Servo sizes are the largest of any datasheet or clone** (TowerPro drawings and Components101):
  - MG996R: 41.0 × 20.1 mm, tab underside 27 mm above the bottom;
  - MG90S: 23.0 × 12.5 mm, tab underside 21 mm above the bottom;
  - SG90: 23.1 × 12.3 mm, tab underside 17 mm above the bottom.

  Pockets add 0.3 mm a side on top of that. A smaller servo still fits; it just has a little side play, which the tab screws remove.
- **Tab screw holes are slots**, because brands space their holes differently: ±1 mm along the servo for the MG996R and ±0.6 mm for the SG90/MG90S.
- **MG996R nut traps** run out to the end of the ledge, so the nut slides in from the side. The servo case and the bolt keep it there.
- **Aluminium-horn bolt holes are radial slots** from r 6.5 to 9 mm. Any 4-hole 25T disc horn whose holes sit on a 13–18 mm circle lines up.
- **Horn height differs between horns** (15.9–19 mm above the tabs). Each MG996R bracket is made for the tallest. With a shorter horn, put 0.5 / 1 / 2 mm **horn shims** from `shim_set` between the horn and the bracket; the bolts pass through the shims' slots. The idler side keeps 1 mm of play, closed with the printed **M3 washers** (0.6 / 1.2 mm).
- **SG90/MG90S brackets** leave 2.5–2.7 mm on the idler side for the same reason. Close the gap with printed washers.
- **Hip-yaw pivots** have 2 mm of free height, so horn height doesn't matter there.
- **Hip-yaw SG90s:** the floor has an opening for the case top and gear tower, so servos of any tower height sit on their tabs.

`fit_test/` is still included (about 40 g). It's optional: print it with the rest and use it to check each servo before you build the leg.

## The robot (32 parts + 1 shim sheet)

| Group | Files | Material | Settings |
|---|---|---|---|
| Structure (hidden, carries load) | `trunk_frame_upper`, `trunk_frame_lower`, `deck`, `left/right_hip_yaw`, `left/right_pelvis`, `left/right_thigh`, `left/right_shin`, `left/right_foot`, `neck`, `head_mount`, `head_plate` | **PETG or PLA+**, any colour | 0.2 mm layers, **4 walls**, **40 % gyroid** infill, 5 top/bottom layers |
| Body shells (cream) | `odm_body_front/back/middle_top/middle_bottom`, `odm_left/right_cache`, `head_top`, `head_base`, `neck_sleeve_a/b` | PLA, **cream** | 0.2 mm layers (0.16 for the head), 3 walls, 15 % infill |
| Dark details | `face_plate`, `ear_l`, `ear_r`, `odm_battery_pack_lid`, `top_hatch` | PLA, **graphite / black** | 0.16 mm layers, 3 walls, 15–20 % infill |
| Shims | `shim_set` (30 horn shims + 48 M3 washers on one sheet, 214 × 117 mm) | PETG or PLA+ | **0.1 mm layers** (0.5 mm shims = 5 layers), 100 % infill |

- **Supports:** "touching build plate only" is enough for most parts; `parts_list.csv` says which ones need supports. For `trunk_frame_upper` and the leg brackets, use tree/organic supports and *block supports inside the servo pockets*: the pockets are open upwards and need none.
- **Filament:** about 1.3 kg in total with supports (solid volume 1.5 kg, but shells and infill are lighter). That's 1 kg cream PLA + 0.5 kg PETG/PLA+ + about 70 g graphite/black.
- **Bed:** every part fits a 220 × 220 mm bed. The largest is `trunk_frame_upper` at 165 × 104 × 53 mm.
- **Don't scale anything.** The holes are sized for real screws.

## Hardware to buy

| Item | Qty | Used for |
|---|---|---|
| **25T aluminium round servo horn, 20 mm disc, 4 × M3 tapped (14 mm hole spacing)**, for MG995/MG996R | 8 | Every MG996R joint (plastic horns strip under walking loads) |
| M3 × 6 button head | 32 | Brackets → aluminium horns |
| M3 × 10 socket/pan head + M3 hex nut | 32 + 32 | MG996R mounting tabs (nut sits in the hex trap) |
| M3 × 10 socket head | 10 | Idler pivot of each U bracket (printed washers close the gap) |
| M3 × 12 socket head | 2 | Hip-yaw pivots, from below into the pivot plate (threadlocker) |
| M3 × 16 button head | 2 | Upper frame ↔ keel |
| M2 × 8 self-tapping pan head | 10 | Body shells → frame tabs |
| M2 × 10 self-tapping | 8 | Bottom shell → pivot plate (4); head base → head plate (4) |
| M2 × 12 self-tapping | 2 | Battery hatch |
| M2 × 6 self-tapping | 24 | Hip covers → thighs (4); small-servo horns (10); deck → pillars (4); roof hatch (4); PIR board (2) |
| Stock SG90/MG90S screws | (in the servo bags) | Small-servo mounting tabs |
| Thin CA glue | 1 | Face plate, ear caps, neck sleeve halves (decorative parts only) |

A mixed M2/M3 screw kit (about ₹300–500) covers almost all of this.

## Electronics the body is made for

| Part | Where it goes | Size the print is made for |
|---|---|---|
| HC-SR501 PIR (you have it) | Chest, front plate: dome looks out through a 23.8 mm window; the board screws to 2 bosses | Board 32.2 × 24.3 mm, M2 holes 27.4–28.6 mm apart; up to 16 mm of parts behind it. **Solder wires to the 3 pins or use a right-angle header.** |
| 40 mm speaker (VC-02 kit) | Belly: sits face-down in a ring cradle with a grille under it; 3 dots of hot glue | Up to 41.5 mm across, 20 mm deep |
| MPU6050 (GY-521) | Keyed tray in the middle of the deck; the arrow points forward. 2 zip ties | Up to 21.6 × 16.6 mm |
| 2 × 18650 holder (2S) | Floor bay between rails, against a front stop; a hook-and-loop strap through the floor slots | Up to 79 × 42 × 22 mm. **You need a second 18650 of the same type**: one cell (3.7 V) can't drive the MG996Rs. |
| KCD1-101 rocker switch | Left side of the body; the wall is thinned to 2 mm so the clips grip | 19.4 × 13.2 mm cutout (fits 19.0–19.2 × 12.8–13.0 switches) |
| ESP32 DevKit, buck converter(s), VC-02 board, (optional PCA9685) | Deck, 3.2 mm hole grid every 10 mm: zip ties or M3 nylon standoffs | Free area about 92 × 92 mm, about 18 mm tall above the deck under the roof |
| ESP32 USB port | Lift the **roof hatch** (4 × M2) behind the neck | Opening 50 × 50 mm |

Also buy:

- a **buck converter rated 10 A or more, set to 6.0 V**, for the servos (8 MG996Rs can pull 10 A or more together);
- a small 5 V buck (e.g. Mini-360) for the ESP32 and the VC-02;
- a **2S 18650 protection board (BMS)**;
- a 2S charger, or a balance lead.

Each of these envelopes was checked in the full assembly. No printed part overlaps them, and the legs and neck miss them through their full range.

## Assembly notes that matter

1. **Servos at centre before anything goes on a horn.** Run `s<n> 90` from the firmware for each servo first. A 25-tooth spline can't hit exact centre, so note the leftover angle as a trim in software.
2. **Small servos (SG90/MG90S):**
   - fit the stock horn on the spline with its screw first;
   - slide the bracket sideways over it and let the 1.2 mm recess drop onto the horn;
   - drive 2 × M2 × 6 through the slots into the horn's arm holes.
3. **Hip-yaw SG90s** stand upside-down on the frame floor, with the spline through the floor hole. 2 screws go down through each servo's tabs into the floor pads.
4. **Idler side of every U bracket:** add M3 washers between the bracket and the servo-holder boss until there's no end-play, then bolt.
5. The **frame** is two prints. Seat the keel tenon in its socket, then fit the 2 × M3 × 16 from the top.
6. The **bottom shell** goes on last from below: 4 screws into the pivot plate, plus a hex key through the two access holes to reach the hip pivot bolts. Glue the speaker into its cradle first.
7. **Battery:** the deck lifts off its 4 pillars (4 × M2) to reach the holder.
8. **MG996R shims:** fit the aluminium horn, offer the bracket up, and add horn shims until the bracket's idler side touches its washer without forcing. 2–3 thin shims beat 1 thick one.

## What was checked (automatically, on these exact files)

- Every part is one closed, watertight solid; there are no loose fragments.
- No servo body, including its tabs and horn, intrudes into any part.
- **Every servo can slide into its holder** along its shaft direction.
- No two parts occupy the same space when assembled.
- No collisions anywhere in the joint ranges: every moving part was swept through its full motion.
- No collisions between the moving legs and neck and the electronics: PIR, speaker, switch, battery, IMU.
- Walls: structure is ≥ 2 mm almost everywhere, shells ≥ 1.3 mm. The only thinner spots are sharp knife edges where nut slots meet a pocket, the decorative tapered edges of the original Open Duck Mini shells, and the ear rims.
- The simulated robot still stands, with all servo loads under 70 % of hold torque.

**Not verified:** the sizes come from datasheets and common clones, and the fits were designed to tolerate the spread; no part has been physically printed yet. Board placement on the deck is left to you (zip-tie grid). The walking controller was trained on the robot at 1575 g; it's now 1605 g (+2 %). I re-ran the trained controller on the updated model: it still walks and stays upright for the whole 400-step test (`renders/duck13_walk_newparts.mp4`).
