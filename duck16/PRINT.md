# Duck16 – what to print

Material PLA (PETG better for the leg brackets). 0.4 mm nozzle.
- Brackets: 4 walls, 40 % gyroid infill, 0.2 mm layers.
- Shells and covers: 3 walls, 0 % infill (they are all wall).

## Print FIRST (₹40 total) – fit test
Check that the real servos drop in snugly and that the tab screws bite before you order the rest.

| file | what it checks |
|---|---|
| fit_test_cage_MG996R.stl | MG996R cage (0.4 mm clearance) |
| fit_test_cage_MG90S.stl | MG90S cage |
| fit_test_cage_SG90.stl | SG90 cage |

If a servo is tight or loose, change `CLR` in parts16.py, rerun `python parts16.py`, and print again.

## Structure (holds the servos) – 15 parts, ~430 g

| part | grams | carries |
|---|---|---|
| trunk_frame | 68 | 2× SG90 hip yaw, MG90S neck U, battery rails, ESP32/buck/mux standoffs |
| left/right_hip_yaw | 14 each | SG90 horn plate + hip-roll MG996R cage |
| left/right_hip_roll | 22 each | roll U + hip-pitch U |
| left/right_thigh | 24 each | hip-pitch + knee MG996R cages |
| left/right_shin | 23 each | knee U + ankle MG996R cage |
| left/right_foot | 33 each | ankle U + sole with a 1.2 mm recess for a rubber pad |
| neck | 13 | neck-pitch + head-pitch MG90S cages |
| head_mount | 11 | head-pitch U + head-yaw SG90 cage |
| head_plate | 15 | on the head-yaw horn; 4 posts for the head shell |

## Shells and covers (our own design: shells16.py, covers16.py)

The shells are an original duck design (blended ellipsoids), not derived from any WonderDuck/Hiwonder file, so they are free to use commercially.
Every opening in the body, sleeves and leg pads comes from `covers16.py`. It sweeps the neighbouring parts through the walking joint ranges (`WALK_CAP`) with 1.5 mm clearance, so nothing rubs while the duck walks (`fit16.py`: 0 collisions).
- Walls are 1.0 mm on the body, 1.2 mm on the covers and 1.4 mm on the head.
- Print them with 3 walls and 0 % infill.

| part | grams | colour | how to print |
|---|---|---|---|
| body_shell | 97 | cream | open side down, no supports |
| head_top | 35 | cream | split face down |
| head_bottom | 27 | cream | floor down |
| visor | 8 | graphite / black | face down on tree supports |
| eye_lens_left / _right | 1 each | white (100 % infill) | flat side down |
| beak | 13 | orange | 2 walls, 10 % infill |
| neck_cover (2 halves) | 8 | cream | `parts/print/neck_cover_a/_b`, split face down |
| head_mount_cover (2 halves) | 14 | cream | `parts/print/head_mount_cover_a/_b` |
| left/right_thigh_cover | 5 each | cream | domed leg pad, dome up, tree supports |
| left/right_shin_cover | 7 each | cream | domed leg pad, dome up, tree supports |

Fitting:
- **Body shell:** 6 bosses sit on the frame posts. Screw M2×16 self-tappers up through the floor into them. The flanks are open below the wings, so the legs swing underneath.
- **Head:** the bottom is screwed down with 4 × M3×6 self-tappers into the head-plate posts. The top pushes onto the locating lip.
- **Visor:** glue it into the face from inside. Its flange rests on the inner skin.
- **Eye lenses:** press them into the visor's pill windows from behind. They are LED diffusers for later.
- **ESP32-CAM:** stands upright in the cradle, with the lens behind the visor's centre hole. The dark visor hides it.
- **Mic:** the VC-02's electret mic clips into the pocket behind the hole on the right cheek.
- **Beak:** the tongue pushes into the socket under the visor.
- **Sleeves:** glue the two halves around the neck links (CA glue).
- **Leg pads:** a web on the pad's inside lands on the servo cage. Fix it with a dab of hot glue or a 2 mm zip-tie.

## Electronics deck (structure)

| part | grams | notes |
|---|---|---|
| deck | 15 | sits on 4 frame pillars above the battery. It has an M2 hole grid at 8 mm pitch for the ESP32, VC-02 kit, mux and MPU6050. The speaker drops into the fenced pocket under the body's grille. |

The 12 A buck converter is zip-tied to the floor in front of the battery (4 slots).

## Hardware
- M3×8 / M3×12 screws with nyloc nuts: idler bolts (1 per U) and shell posts.
- M2×8 self-tappers: servo tabs (4 per MG996R, 2 per micro servo).
- The servo horn screws come with the servos. Use the round horn and screw it to the 7/10 mm hole ring on each U.
