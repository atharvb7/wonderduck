#!/bin/sh
# launch.sh <task> <log name> [extra train args]: detached training that keeps the laptop awake
cd "$(dirname "$0")/.."
T=$1; L=$2; shift 2
MUJOCO_GL=egl setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="Duck13 training" \
  ../.venv/bin/python train/train_skills.py "$T" --env.scene.num-envs 4096 "$@" > "logs/$L.log" 2>&1 < /dev/null &
echo "started $T -> logs/$L.log"
