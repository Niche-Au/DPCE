#!/bin/bash
# This engine against the stock one, on identical configurations.
#
#   bash scripts/accuracy.sh <tag> [traj.npz]
#
# A is the stock DeePMD (`DeepPot`, the .pb as frozen); B is this package's chain with
# the AOTInductor fitting net.  Both evaluate the same coordinates and the same box, so
# every number is an engine difference, not a model difference -- the .pb is identical
# on both sides.
#
# Reports the five metrics a user reads off, on one equilibrated conformation and over
# a whole trajectory, plus the distributions behind them.  The scale that matters is
# the model's own: a force field fitted to a reference sits tens of meV/A away from it,
# so an engine error three orders below that is not a physics result.
#
# Needs a trajectory.  Make one with scripts/gen_traj.sh, or pass your own npz with
# `coords` (nframes, natoms, 3) and `boxes` (nframes, 3, 3), both in Angstrom.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"

TAG=${1:?usage: accuracy.sh <tag> [traj.npz]}
TRAJ=${2:-$DPCE_ROOT/results/traj.npz}

# Which structure the products are looked up by.  The trajectory supplies the
# coordinates; this supplies the atom count and the elements, and it is what the plan
# and the fitting net were built for -- the same explicit default the runners use.
export DPCE_PDB=$(dpce_abspath "${DPCE_PDB:-$DPCE_ROOT/input/mix.pdb}")
[ -f "$DPCE_PDB" ] || { echo "no such structure: $DPCE_PDB" >&2; exit 2; }
[ -f "$TRAJ" ] || { echo "no trajectory: $TRAJ  (make one: scripts/gen_traj.sh <tag>)" >&2; exit 2; }

# `import deepmd` dlopen()s the pip nvidia wheels; torch breaks under that path.  The
# two halves of this comparison cannot share one interpreter, which is why the stock
# side is the only thing here that needs this.
dpce_add_nvidia_libs

cd "$DPCE_ROOT/src"
python tools/accuracy_vs_stock.py "$TAG" "$TRAJ"
