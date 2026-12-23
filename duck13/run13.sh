#!/bin/sh
# full Duck13 pipeline: parts -> covers -> model -> clearance sweep -> QA -> tolerance audit
set -e
cd "$(dirname "$0")"
PY=../.venv/bin/python
[ -x "$PY" ] || PY=../.venv/Scripts/python.exe      # Windows venv layout
export PYTHONIOENCODING=utf-8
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
$PY clean13.py
$PY build13.py | tail -1
$PY fit13.py --dense
$PY qa13.py
$PY audit13.py | tail -3
