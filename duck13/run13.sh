#!/bin/sh
# full Duck13 pipeline
set -e
cd "$(dirname "$0")"
PY=../.venv/bin/python
$PY parts13.py > /dev/null
$PY head13.py > /dev/null
$PY odm_covers.py > /dev/null
[ -f parts/odm_body_front.stl ] || cp parts/odm_raw/*.stl parts/
$PY build13.py > /dev/null
$PY carve13.py
$PY mounts13.py
$PY elec13.py
$PY build13.py > /dev/null
$PY neck13.py
$PY build13.py | tail -1
$PY fit13.py
$PY qa13.py
