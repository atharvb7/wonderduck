#!/bin/sh
# prog.sh <log>: one line of stand-up progress
grep -E "Learning iter|StoodUp|Mean reward" ../logs/$1.log | tail -28 | grep -oE "iteration [0-9]+|Mean reward: .*|lying: .*|leaning: .*|assist: .*|from.[0-9]+: 0?1?...|move[0-9]: ...." | sed 's/from//;s/Mean reward/rew/' | tr '\n' ' '; echo
