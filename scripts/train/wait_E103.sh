#!/usr/bin/env bash
# Starts E103's queue (scripts/train/queue_E103.sh) once its two trainings, which run as guests (queue_E103_train.sh), are there and the addendum to docs/experiments/E103_restored_values.md is committed
# (then the file outputs/E103/pictures_allowed is made by hand): two processes must not train the same network, and no picture of the official test may be made before the addendum.
#   scripts/train/tmux_run.sh e103wait scripts/train/wait_E103.sh
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
until [[ -f outputs/E103/train/seed0/results.json && -f outputs/E103/train/seed1/results.json && -f outputs/E103/pictures_allowed ]]; do sleep 60; done
echo "[$(date -u +%FT%T)] E103: both trainings are there, the queue starts"
exec scripts/train/tmux_run.sh e103 scripts/train/queue_E103.sh
