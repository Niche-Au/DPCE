#!/bin/bash
# Where the time goes, stage by stage.
#
#   bash scripts/profile.sh <tag> [iters]
#
# The chain is nlist -> descriptor forward -> [ fitting net, forward + backward ] ->
# descriptor backward, all back to back on one stream, so a wall clock around the whole
# thing says nothing about which stage to attack next.  This brackets each one.
#
# Run it on an IDLE card.  Every number is a difference between two timestamps, and
# under load the stages overlap with whatever else is running.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"

TAG=${1:?usage: profile.sh <tag> [iters]}
ITERS=${2:-150}

cd "$DPCE_ROOT/src"
python tools/perf_split.py "$TAG" "$ITERS"
