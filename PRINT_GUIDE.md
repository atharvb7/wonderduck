# Duck13: print and assembly guide (Bambu Lab A1)

This package replaces the first one. The robot is the same (same 13 servos, same joint layout, same look), but every
joint, fit and fastener was redesigned so the parts go together as printed. **Throw away prints from the first package:
they don't mix with these.**

> **Revised 22 Dec 2026 (second revision). Print only from this copy and delete earlier ones: with the earlier files the
> neck and the top shell could not be put together.** The whole build was simulated step by step, and six parts changed:
> `odm_body_middle_top`, `neck_sleeve_a`, `neck_sleeve_b`, `left_hip_yaw`, `right_hip_yaw` and `head_base`. If any of
> these was printed from an earlier copy, print it again. The assembly order in section 7 changed too: the neck now goes
> on **before** the top shell. If you have a copy from before 22 December, print everything from this one.

## 1. What was wrong with the first package, and what changed

| First package | Now |
|---|---|
| 10 of the 16 tab nuts in each leg could not be put in; the ones that could spun freely when the bolt was turned; some bolts were blocked by webs | Every MG996R tab nut slides down a channel from the empty servo pocket, is held by its flats, and has solid plastic over it to clamp against. Every bolt and driver has a clear line (measured on the finished meshes) |
| Printed part against printed part had 0.00–0.15 mm of room (frame tenon, shells on the frame tabs, head lip) | Fit classes, per side: **0.30 mm** round a bought part, **0.25 mm** printed slide fit, **0.30 mm** shell on its seat, **0.30 mm** round a pivot. Pocket ceilings get 0.35 mm more for bridge sag |
| U brackets pivoted on a bare M3 bolt in a printed hole, with loose washers | A printed flanged bushing is clamped by the M3 bolt to the servo holder; the bracket turns on the bushing, not on the thread |
| Hip-yaw pivot pin had no bolt hole | M3 × 20 through a bushing into a solid boss, with thrust washers above and below the pivot plate |
| Head halves: a 0.1 mm lip that could not pass the rim, and nothing held them together | Straight 4 mm collar (0.25 mm slide fit) and 2 hidden M2 screws. Ear caps have a plug and a rim |
| Frame halves held by 2 bolts | Tenon in a socket and 4 × M3 into captive nuts |
| Laid out for a 220 mm bed; the back cover stood 125 mm tall on an edge; six leg servo pockets had a 42 mm flat ceiling with nothing under it | Laid out for the A1 (256 mm); 10 ready-arranged plates; every part has a flat face on the bed; those six ceilings stand on a break-away prop |
| Paper-thin slivers and films in several parts | Removed. Structure walls are 0.8 mm or more, except one 0.56 mm wall beside a neck-servo screw (the screw sits that close to the servo) |
| The ESP32-CAM was drawn with its lower edge 2.5 mm inside the head's floor, so the real board stood 4–5 mm too high and the lens missed its port; the rails caught 0.5 mm of each edge with 1.1 mm of side play | The board stands on a flat seat; the port sits where the lens is (8.7 mm higher on the face); rails with 0.25 mm of side play that hold the edges in front and behind; printed risers lift a camera that sits lower on its board |
| The display slot was exactly as deep as the thickest module (no spare), and the window was 0.4 mm larger than the lit area | Channel 4.0 mm deep with two printed wedges; window 1 mm larger than the lit area on each side; the module sits 2 mm low because its lit area is above the middle of its board |
| Each horn shim's four bolt slots ran out through its edge, so a shim came off the bed as four loose quarters | Shims are 24 mm discs with a cross of slots for the same four bolts and a closed 1.8 mm rim: one piece each. The build now fails if any piece of the hardware set is not one solid |
| 19.9 mm between the electronics deck and the roof: a servo plug standing on a PCA9685 needs 20 mm before its lead bends, jumper plugs on an ESP32 need 24 mm | Deck 6 mm lower: 25.9 mm of room. The battery holder goes in and out along the floor from the back |
| The four bolt slots of every MG996R horn cheek ran in to the hub hole, as one cross-shaped opening. A cheek is printed standing up, so the wedge of plastic between the two upper slots hung free: 3.6 mm of it would have been printed in mid-air | Each slot is a hole of its own, and a ring of plastic stays round the hub hole. The same horns fit (4 bolts on a 13–17 mm circle) |
| Carving the hip covers round the leg left a tab on each, hanging from a 1 mm strip; the top bar of the head's glue ledge began with a 32 mm strip that touched nothing | The tab is trimmed off. The bar's lower edge is level, so it prints as one bridge held at both ends. The build now cuts every part into its print layers and fails if anything would start in mid-air where no support from the plate can reach |
| On the knee, ankle and head-pitch servos the end of the servo's mounting-tab bar sat in a notch cut exactly to its size: 0.00 mm on both sides and at the end, where the pocket round the case has 0.30 mm. One side of the notch also printed as a ledge hanging over it. The check measured only the servo's case, so it passed | The two stubs that formed the notch are gone (they ended in mid-air and carried nothing): above the tab ledge the bar's end is free on both sides, with 0.30 mm beyond its end. `thigh`, `shin` (left and right) and `neck` changed. The check now measures the tab bar of all 13 servos as well as the case |
| The order of assembly was never tried as a whole. The top shell could not pass the neck, and with the shell on first the neck's pivot bolt could not go in: no order worked. The neck sleeve could not close round a fitted head mount. The hip-yaw link stood in the way of its own two horn screws. Two screw heads on the head plate had 0.3 mm of room where they need 1.5 mm | The roof opening has a wider slot on the right for the neck pivot; the sleeve goes on before the head mount and has openings for its bolt and screw; the hip-yaw link has a groove for each screw and driver; the head's floor has a pocket for the screw heads. `assembly13.py` now goes through the whole build in order, with the print files themselves, and fails if a part or a screwdriver cannot get where it has to |

The model comes to 1622 g. That leaves out screws, nuts, washers and the aluminium horns, about 140 g: expect the real
robot to weigh about **1.75 kg**. With that included the simulated robot still stands and squats (knee servos at 65 % of
their holding torque), and its centre of mass sits 40 mm in front of the heels and 71 mm behind the toes.

## 2. Print this first: `plates/plate_0_fit_test_1.3mf` (52 g)

Print it in the **same filament and settings as the structure**, then try the real parts in it. It is cut by the same
code as the robot's parts and lies the same way on the bed, so what fits here fits there.

| Piece | It passes when |
|---|---|
| `fit_MG996R_pocket` | The cross-shaped **prop** inside snaps out cleanly (see section 7) and the ceiling above it is flat. The servo drops in with finger pressure and doesn't rock. An M3 nut slides down each of the 4 channels from inside the pocket and doesn't turn when you tighten an M3 × 8 through the servo tab. A nut dropped into the hex in the pocket floor lies flat |
| `fit_MG90S_pocket`, `fit_SG90_pocket` | The servo drops in; its own screws bite in the slots without splitting them |
| `fit_joint_coupon` | The aluminium horn's 4 bolts (M3 × 6) pass through the four slots round the hub hole. A bushing turns freely in the hole at the other end, flange in the recess |
| `fit_small_horn_plate` | The SG90/MG90S double-arm horn drops into the 1.2 mm recess; M2 × 6 go through the slots into the horn's holes |
| `fit_screw_strip` | Notch 1: an M2 self-tapper drives in firmly. 2: an M2 drops through. 3: an M3 drops through and its head sits flush. 4: an M3 nut slides in from the side and doesn't turn. End face: an M3 × 20 cuts its own thread and holds |
| `fit_slide_pair` | The tenon drops into the socket by hand and doesn't rattle |
| `fit_bushings` | One of each bushing and two thrust washers, to try in the coupon |

If things are **tight**: in Bambu Studio set *X-Y hole compensation* to +0.05 … +0.10 mm and *X-Y contour compensation*
to −0.05 mm, and print the plate again. If they **rattle**: run the filament's flow calibration (the printer is
over- or under-extruding). **Never scale the parts**: the holes are sized for real screws.

## 3. Bambu Studio settings for the A1 (0.4 mm nozzle)

| Setting | Value |
|---|---|
| Profile | 0.20 mm Standard. Leave *Elephant foot compensation* at its default (0.15 mm) and the wall generator on Arachne |
| Structure (`plate_1_…`) | **PETG** (or PLA+/tough PLA), 4 walls, 40 % gyroid, 5 top and 5 bottom layers. Dry the PETG first |
| Covers (`plate_2_…`) | PLA, cream, 3 walls, 15 % infill |
| Dark trim (`plate_3_…`) | PLA, graphite or black, 3 walls, 15 % infill |
| `hardware_set` (`plate_1_structure_petg_1`) | PETG, **0.10 mm layers**, 100 % infill (the 0.5 mm washers and shims are 5 layers) |
| Supports | Tree (auto), threshold 30°, set per part from the `supports` column of `parts_list.csv`: `none`, `build plate only` or `everywhere`. **Structure parts never get supports inside** (they would fill the nut channels): pocket ceilings up to 21 mm are bridged and have 0.35 mm extra room, and the six 42 mm ones stand on a printed-in prop. `everywhere` is set for `odm_body_middle_bottom`, `odm_left_cache`, `odm_right_cache`, `head_top`, `face_plate`: each has a ceiling above its own walls that no support from the plate can reach (the top edge of the head's face opening and of the display window are 30–40 mm bridges; the body's bottom shell and the hip covers have a ledge where they are carved round the legs). The supports stand in open windows and pull out with pliers |
| Brim | 5 mm outer brim on the parts marked `brim = yes` in `parts_list.csv` (`head_mount`, both `hip_yaw`, `head_top`, `neck_sleeve_b`, `face_plate`, both ears) |
| Tall parts | `trunk_frame_lower` (80 mm), both `hip_yaw` (68 mm), `odm_body_middle_bottom` (86 mm): the A1's bed moves, so print these plates in Silent mode |
| Orientation | Already set in every file. **Don't auto-orient and don't rotate.** If Bambu Studio asks whether to load a plate as one object with several parts, answer **No** |

The plates are plain 3MF files with the parts arranged; the settings above are not stored in them. Single files are in
`stl/`; `duck13_all_parts.3mf` has all 31 parts in one file.

## 4. The 10 plates

| Plate | Parts | Filament |
|---|---|---|
| `plate_0_fit_test_1` | 8 fit-test pieces | as structure |
| `plate_1_structure_petg_1` | `hardware_set`: 16 bushings, 16 thrust washers, 26 horn shims, 5 camera risers, 4 display wedges | PETG |
| `plate_1_structure_petg_2` | `deck`, `left_pelvis`, `trunk_frame_lower`, `trunk_frame_upper` | PETG |
| `plate_1_structure_petg_3` | `left_foot`, `left_shin`, `left_thigh`, `right_pelvis`, `right_shin`, `right_thigh` | PETG |
| `plate_1_structure_petg_4` | `head_mount`, `head_plate`, `left_hip_yaw`, `neck`, `right_foot`, `right_hip_yaw` | PETG |
| `plate_2_covers_cream_1` | `odm_left_cache`, `odm_right_cache` | cream PLA |
| `plate_2_covers_cream_2` | `odm_body_middle_bottom`, `odm_body_middle_top` | cream PLA |
| `plate_2_covers_cream_3` | `head_top`, `odm_body_front` | cream PLA |
| `plate_2_covers_cream_4` | `head_base`, `neck_sleeve_a`, `neck_sleeve_b`, `odm_body_back` | cream PLA |
| `plate_3_trim_graphite_1` | `ear_l`, `ear_r`, `face_plate`, `odm_battery_pack_lid`, `top_hatch` | graphite PLA |

Filament: about 0.5 kg PETG, 1 kg cream PLA and 70 g graphite, supports included (solid volume of all parts: 1.53 kg).
The largest part is `trunk_frame_upper`, 165 × 103 × 53 mm.

How the structure lies on the bed, and why: every cheek and web has its layers running along it, never across; every
servo pocket has exactly one ceiling. Frame halves and feet stand as on the robot; `hip_yaw` and `pelvis` are upside
down; thighs, shins and the neck lie on their front edge. Covers stand on their open rim.

## 5. Hardware to buy

All M3 bolts are **button head** (ISO 7380, 2 mm hex key). Socket cap heads are taller and are not allowed for.
Nuts are **plain** M3 hex nuts (5.5 mm across flats, 2.4 mm thick), not nyloc.

| Item | Qty | Used for |
|---|---|---|
| **25T aluminium round servo horn, 20 mm disc, 4 × M3 tapped**, for MG995/MG996R | 8 | Every MG996R joint. Hole circles from 13 to 17 mm line up |
| M3 × 6 button head | 32 | Bracket → aluminium horn (use M3 × 8 where the horn needs 1 mm of shims or more) |
| M3 × 8 button head | 36 | MG996R mounting tabs (32); frame halves (4) |
| M3 × 10 button head | 8 | Idler pivot of the 8 leg joints |
| M3 × 14 button head | 2 | Idler pivot of the neck and head pitch joints (M3 × 12 is too short) |
| M3 × 20 button head | 2 | Hip-yaw pivots |
| M3 hex nut, plain | 46 | Tabs (32), idlers (10), frame (4) |
| M3 steel washer, 7 mm | 44 | Under every tab bolt (32), idler bolt (10) and pivot bolt (2) |
| M2 × 6 self-tapping, pan head | 22 | Small-servo horns (8), hip covers (4), deck (4), roof hatch (4), PIR board (2) |
| M2 × 8 self-tapping, pan head | 10 | Body shells → frame tabs |
| M2 × 10 self-tapping | 10 | Bottom shell → pivot plate (4), head base → head plate (4), head top → head base (2) |
| M2 × 12 self-tapping | 2 | Battery hatch (the inner lid behind the back plate) |
| Zip ties, 2.5 mm wide, 100–150 mm long | 10 | Battery holder (1), IMU (2), boards on the deck, cable runs |
| Double-sided foam tape | 1 | Buck converter and voice board in the belly |
| Servo extension lead, 15 cm | 4 | Ankle servos (they need about 35 cm of lead) and knee servos (26 cm) |
| Jumper wires, socket to socket, 40 cm | 10 | Display (4) and camera (2 to 4), from the head down through the neck |
| Hot glue | — | Speaker (3 dots), camera board (1 dot on each rail) |
| Stock SG90/MG90S screws | in the servo bags | Small-servo tabs and horn centre screws |
| Blue threadlocker | 1 | Horn bolts only (metal in metal) |
| Thin CA glue | 1 | Face plate, ear caps, neck sleeve halves |

Printed, on `hardware_set` (spares included): bushings 3.6 mm × 10 (leg idlers), 5.9 mm × 3 (neck and head idlers),
8.8 mm × 3 (hip-yaw pivots); thrust washers 0.5 mm × 8 and 1.0 mm × 8; horn shims 0.5 mm × 10, 1.0 mm × 10, 2.0 mm × 6
(notches on the rim count the thickness in 0.5 mm steps); camera risers (27 mm bars) 1.5 mm × 3 and 3.0 mm × 2; display
wedges × 4.

## 6. Electronics the body is made for

Every size below is the largest on sale that was found, with its plugs on. Each one is in the model as a solid block,
so the automatic checks cover it in every pose of the neck and the legs.

| Part | Where it goes | Size the print is made for |
|---|---|---|
| HC-SR501 PIR | Chest, front plate: the dome looks out through a 23.8 mm window; the board screws to 2 bosses | Board 32.2 × 24.3 mm, M2 holes 27.4–28.6 mm apart; up to 16 mm of parts behind it. **Solder wires to the 3 pins or use a right-angle header.** The small AM312 sensor does not fit this mount |
| 40 mm speaker (VC-02 kit) | Belly: face-down in a ring cradle with a grille under it; 3 dots of hot glue | Up to 41.5 mm across, 20 mm deep |
| 2 × 18650 holder (2S) | Floor bay under the deck, between rails, against a front stop. One zip tie up through the two floor slots beside it and over its top holds it down; a 1.2 mm sill behind it then stops it sliding back | Up to 79 × 42 × 22 mm. **Two cells of the same type**: one cell (3.7 V) can't drive the MG996Rs |
| KCD1-101 rocker switch | Left side of the body; the wall is thinned to 2 mm so the clips grip | 19.4 × 13.2 mm cutout |
| MPU6050 (GY-521) | Keyed tray in the middle of the deck; the arrow points forward. 2 zip ties | Up to 21.6 × 16.6 mm |
| ESP32 DevKit (30 or 38 pin) | **Back of the deck**, lying across the robot with its pins up; zip ties through the 3.2 mm holes | Up to 55.5 × 28.5 mm. Jumper plugs can stand upright on every pin (24.2 mm needed, 25.9 mm there) |
| PCA9685 servo driver, or a servo power strip | **Front of the deck**, under the roof hatch, lying across the robot, its three rows of servo pins towards the back | Up to 62.5 × 25.4 mm. Servo plugs can stand upright on it (24 mm needed) |
| Buck converter and VC-02 voice board | **Belly**, on foam tape under the trunk floor, above the speaker | Together up to 54 × 70 × 37 mm: for example the VC-02 board (42 × 36 mm) beside a buck of up to 54 × 33 mm. Tall 20 A modules with heat sinks do not fit; use a flat one |
| ESP32-CAM | Head: stands in two rails in `head_base`, lens up, pins to the back | Board 27 × 40.5 mm, 1.0–1.6 mm thick. Lens 29.5–36.5 mm above the board's lower edge (risers cover the difference) |
| 1.3" OLED module (SH1106, 4 pins) | Head: slides down two rails on the back of the face plate | Board up to 35.6 × 33.8 mm, 2.7–3.8 mm thick; lit area 29.4 × 14.7 mm |

Also buy: a **buck converter rated 10 A or more, set to 6.0 V**, for the servos; a small 5 V buck for the ESP32 and the
VC-02; a **2S protection board (BMS)**; a 2S charger.

The ESP32's USB port ends up under the roof, away from the hatch. Flash it before the top shell goes on, and either
leave a short USB cable plugged in with its free end under the hatch, or update it over Wi-Fi afterwards.

Leads from the belly and the legs come up to the deck **behind the frame or in front of it**: at every height from
the belly to the deck a bundle 18 mm thick passes there. Beside the frame there is only 3–6 mm, enough for single flat
leads. Behind the frame, keep the leads to one side, clear of the battery holder's way out.

To take the battery holder out later: back plate off (2 screws; the inner lid comes with it), snip the zip tie where it
comes up beside the holder, lift the holder's back end over the sill and pull it out along the floor.

## 7. Assembly

**Before anything goes on a horn, centre every servo** (`s<n> 90` from the firmware). A 25-tooth spline can't hit
exact centre, so note the leftover angle as a trim in software.

The 3D assembly page (`Duck13_assembly.html`) shows every step below with its screws. Try the build there first.

Build each leg from the foot inwards (ankle, knee, hip pitch, hip roll): that is the order in which every bolt can be
reached.

**Before assembly: take out the 6 props.** Both pelvises, thighs and shins have a thin cross standing in one servo
pocket (it held the pocket's ceiling up during the print). Grip it with long-nose pliers, rock it sideways until its
six feet snap, and pull it out. Scrape any stub of a foot flush with a knife: the servo sits 0.3 mm from that wall.

**Each MG996R joint**

1. Slide an M3 nut down each of the 4 channels from inside the empty pocket, flats against the channel walls, to the end under the tab holes.
2. Drop 1 M3 nut into the hex in the pocket floor.
3. Put the servo in, cable through the exit. 4 × M3 × 8 with washers through the tabs into the nuts. Snug, not hard: the tabs are plastic.
4. Press the aluminium horn on the spline and fit its centre screw.
5. Slide the next part's U bracket on. Add horn shims until the bracket's cheek meets the horn without bending either cheek (two thin shims beat one thick one). 4 × M3 × 6 with threadlocker through the four slots into the horn.
6. Idler side: push a 3.6 mm bushing through the cheek, flange outside. M3 × 10 with a washer through it into the nut from step 2. Tighten fully: the bolt clamps the bushing, not the bracket, which must still turn freely.

**Neck and head pitch (MG90S)**: put an M3 nut in the hex under the servo before the servo goes in; servo screws through
the tabs. **Cut one arm of the stock double-arm horn off, 5 mm from its centre**: inside the neck sleeve there is no room
for it. The arm that is left points straight up; the recess round it carries the load. Hold the bracket 1.4 mm out on the
horn side, so its recess clears the horn, slide it over, then let it drop onto the horn. 1 × M2 × 6 through the upper slot
into the horn. Then the 5.9 mm bushing and M3 × 14 as in step 6.

**Hip yaw (SG90)**

1. The SG90 stands upside-down on the frame floor, spline through the floor hole; 2 servo screws down through its tabs into the floor pads. Stock horn on the spline with its screw, arms left to right.
2. Slide the hip-yaw link in sideways under the floor, 1.5 mm low, then lift it so its recess takes the horn. 2 × M2 × 6 into the horn's **outermost** holes (14 mm from its centre), from below along the two grooves. Use a short screwdriver: on the inner side there is 64 mm of room under the screw.
3. The link's boss now stands 1.8–3.5 mm above the pivot plate. Slip thrust washers into that gap until about 0.2 mm is left.
4. Put thrust washers on an 8.8 mm bushing so that, once it is up, about 0.2 mm is left under the plate (both stacks together come to about 3.5 mm). Push the bushing up through the plate and the washers. M3 × 20 with a washer from below: it cuts its own thread in the boss (9.5 mm of it). Tighten until the bushing is clamped; the link must still turn by hand.

**Trunk, in this order**

1. Frame: seat the keel's tenon in the socket under the floor; slide 4 M3 nuts into the flange from its sides; 4 × M3 × 8 down through the floor.
2. Both hip-yaw servos and the neck servo, with their horns. Then both legs.
3. Neck link onto its servo, with its bushing and bolt. **This bolt cannot be reached once the top shell is on.**
4. Head-pitch servo into the neck. Then the two **neck sleeve** halves, from left and right, glued along the seam. Then the head-pitch horn (it must go on after the sleeve). Then the head mount, its screw through the slot in the left half and its bushing and bolt through the round hole in the right half. Then the head-yaw servo and its horn (arms left to right).
5. Battery holder in from the back, against the front stop; zip tie up through one floor slot, over the holder and down through the other (the tie's head goes beside the holder, not on top: there is 1.5 mm between the holder and the deck). Deck (4 × M2 × 6 into the pillars). Electronics as in section 6, wiring. Test every joint now.
6. Top shell straight down over the neck (6 × M2 × 8). **Then** the switch, pushed in from outside with its wires already on: fitted before the shell it catches on the deck.
7. Glue the speaker into the bottom shell, then raise that shell from below, between the legs: 4 × M2 × 10 into the pivot plate.
8. Motion detector into the front plate (2 × M2 × 6), then the plate onto the body (2 × M2 × 8). Battery hatch into the back plate (2 × M2 × 12), then the plate onto the body (2 × M2 × 8).
9. Hip covers: 2 × M2 × 6 each. Roof hatch: 4 × M2 × 6.

**Head**

1. `head_plate` on the head-yaw horn (2 × M2 × 6); `head_base` onto the plate, 4 × M2 × 10 from below.
2. Camera: stand the ESP32-CAM in the two rails of `head_base`, lens end up, lens to the front, pins to the back, pushed down onto the seat. Fold the camera on its ribbon so it lies flat on the card slot and looks straight ahead (its own sticky pad holds it).
3. Display: slide the module down the two rails on the back of the face plate, glass to the front, pins at the top, until it rests on the stop. From the front the lit area should sit in the middle of the window; if it sits low, lift the module out and lay a 1.5 mm riser on the stop. Push a wedge down behind each side of the board until it no longer rattles. A wedge that will not go in means the module is already snug: leave it out. Plug the 4 wires on now.
4. Glue the ear caps into `head_top`. Push the face plate, display in it, into `head_top` from the front and fix it **to the top half only** with 3 or 4 small dots of glue, not a full bead: the display can only come out again with the plate.
5. Lower the top onto the base without screws and look into the round port. The lens should be in its middle. If it sits low, lift the top off, pull the camera board up, and drop risers into the two slots under it: each 1.5 mm riser lifts it 1.5 mm, a 3 mm one 3 mm, up to 6 mm in all. When it is right, put a dot of hot glue where the board meets the top of each rail.
6. Lead the display and camera wires down through the slot in the head's floor. Top onto the base's collar; 2 × M2 × 10 from below through the two columns in the base. To open the head, take those two screws out.

## 8. What was checked, automatically, on these exact files

`sh run13.sh` rebuilds everything and runs the checks; `audit13.py` (108 checks) fails the build if any of these stops
being true.

- Every part, and each of the 67 pieces of the printed hardware set, is one closed solid; no two parts share space; nothing collides anywhere in the joint ranges (dense sweep of every joint combination, screw heads and bushings included).
- Every servo has 0.30 mm of room on each side of its case, and 0.65 mm on the face that prints as a ceiling.
- All 32 tab nuts go in, jam after 8° of turn, and sit under 100 % solid plastic; all 32 bolts and their driver have a clear line.
- All 10 idler pivots: the nut drops in and cannot turn, the bolt line is clear, the bushing has its running clearance, and the bolt head can be reached with the rest of the leg attached.
- Horn bolts line up for 13–17 mm hole circles, with a 1.15 mm rim outside the bolt heads.
- Every U bracket can actually be slid onto its servo and horn; both hip-yaw links can be slid in and lifted on.
- 14 printed-on-printed fits measured in six directions against their fit class.
- 14 assembly moves (shells, plates, hatches, head halves, face plate, ears, hip covers) have a free path.
- **The whole build, in order** (`assembly13.py`): 94 steps, 81 parts, 142 screws. Every part passes everything already fitted on its way in, and every screw can be reached with a straight driver at the moment it goes in. All 31 printed parts in that check are the STL files of this package.
- Right-hand leg parts are exact mirror images of the left-hand ones.
- Every part fits the A1 bed, has a flat face on it, and each pocket's relieved face is its ceiling as printed.
- Every flat ceiling was measured as it lies on the bed: inside the structure parts none is wider than 21 mm without a prop, and each prop stands on solid wall, touches nothing else, and stops 0.25 mm under its ceiling.
- Every part was cut into its print layers (0.2 mm; 0.1 mm for the hardware set) the way a slicer does: no patch of any layer starts in mid-air over the part itself. The one patch that starts above the bed (the rim of `odm_body_back`) is listed for supports from the build plate. In the covers, every ceiling that is a ledge held on one side or a bridge longer than 20 mm is listed for supports.
- Bought electronics, at their largest sizes and with plugs on: the camera board in its rails (side play, how much of each edge is held, the seat, the port against the lens, a clear view), the display in its channel, both boards and their plugs on the deck, the buck converter's room in the belly through every leg pose, the battery holder's way out, and closing the head with both boards in.
- The simulated robot stands, with every servo under 70 % of its holding torque (knee 62 %, neck 68 %).

**Not verified**

- **Nothing has been printed.** Servo and horn sizes come from datasheets and common clones. That is what the fit-test plate is for.
- The ESP32-CAM and the display module were **not measured**: makers differ in where the lens sits on the board and in how thick the display is, and no drawing gives those figures. That is why both mounts adjust (risers, wedges) instead of fitting one exact size.
- Cable lengths are straight runs plus 15 %, not laid in a real robot.
- The carved covers (`odm_*_cache`, `odm_body_middle_*`, `neck_sleeve_*`) and the original Open Duck Mini battery lid still have decorative edges that taper to 0.4–0.5 mm. They print as a single line; they carry no load.
- **No slicer was run on these files** (none is installed on the design computer). The layer check above is the design code's own; Bambu Studio's preview is the first real slice. Look through the preview of each plate once before printing, the fit-test plate first.
- `head_top`, `face_plate`, `odm_body_middle_bottom` and both hip covers are printed with supports everywhere, `head_base` and `odm_body_back` with supports from the plate. The marks are on hidden faces or inside window openings.
- The break-away props are a printed-in support that has not been tried on a printer. The fit-test pocket has the same prop: if it will not snap out cleanly there, stop and report it before printing the legs.
- The walking controller was trained at 1575 g and has **not** been re-run on this model (1622 g in the model, about 1.75 kg with screws; slightly wider legs). Re-run `train/play.py` before trusting it on the real robot.
