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

# `perf_split` resolves the plan, the descriptor block and the fitting net through the
# standard-named products directory, and it has to read the *same* structure they were
# built for -- so the structure is named here, once, exactly as run_production.sh does
# it.  Until this was set, this script only worked against trees exported by the older
# `export_model.sh`; a tree exported with `export_products.py` died in
# `cannot open results/plan/<tag>/se_a.bin`.
export DPCE_PDB=$(dpce_abspath "${DPCE_PDB:-$DPCE_ROOT/input/mix.pdb}")
[ -f "$DPCE_PDB" ] || { echo "no such structure: $DPCE_PDB" >&2; exit 2; }

cd "$DPCE_ROOT/src"
python tools/perf_split.py "$TAG" "$ITERS"
