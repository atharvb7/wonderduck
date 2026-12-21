# Open Duck Mini v2 source files

`robot.xml` and `assets/*.stl` come from https://github.com/apirrone/Open_Duck_Mini
(branch `v2`, `mini_bdx/robots/open_duck_mini_v2/`), Copyright Antoine Pirrone and contributors,
licensed under the Apache License 2.0 (`LICENSE-Apache-2.0`).

Changes made by us: `robot.xml` gets `meshdir="assets"` added to its compiler tag. Duck13 uses
its joint axes, and places its body shells and hip pods. `duck13/carve13.py` cuts those shells
where Duck13's own brackets move. Duck13's brackets, head, neck sleeve and feet are our own
design and are not derived from these files.
