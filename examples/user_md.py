#!/usr/bin/env python
"""The `dpce.DPCE` way: structure, System, MD -- one script, nothing else to set.

    python examples/user_md.py [model.pb] [structure.pdb] [steps]

Both paths default to the package's own model and structure, so it runs as-is from the
package root:

    cd <package> && . scripts/env.sh && python examples/user_md.py

It sets no environment variable.  The products directory, the plan and the fitting net
are all derived from the model path the caller already has, and if the products for this
atom count do not exist yet they are exported on the spot.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy                                                         # noqa: E402

import dpce                                                          # noqa: E402
from openmm import LangevinMiddleIntegrator, Platform                # noqa: E402
from openmm.app import Simulation                                    # noqa: E402
from openmm.unit import (kelvin, kilojoule_per_mole, nanometer,      # noqa: E402
                         picosecond, picoseconds)

model = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models", "graph-compress.pb")
struct = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "input", "mix.pdb")
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000

# `structure()`, not OpenMM's PDBFile.  PDBFile drops the second of any two atoms that
# share a name inside a residue, with only a warning: the 1296-atom ice_II.pdb reads as
# 864 through it, and the simulation then runs a different system than the file
# describes.  This normalises the file first (leaving the original untouched) and
# reports the count it actually read.
pdb = dpce.DPCE.structure(struct)

# One argument.  The atom count and the elements come from the topology, so the
# products are named and built for the system that will actually run.
dp = dpce.DPCE(model)
system = dp.createSystem(pdb.topology)

# Both box lines, always.  The first is the one that matters: without it the Context
# gets OpenMM's 1x1x1 default, every neighbour is wrong, and the energy comes out
# plausible-looking and wrong (-39115 -> +371138 kJ/mol on this system, no error).
box = pdb.topology.getPeriodicBoxVectors()
system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2])

# 0.001 ps = 1 fs.  This said `1.0 * picoseconds` -- a 1000x timestep -- until the file
# was actually run, where it reaches +4.8e5 kJ/mol inside 200 steps.  Same value as
# DT in md_config.py, and the same one scripts/run_production.sh uses.
integrator = LangevinMiddleIntegrator(262.5 * kelvin, 1.0 / picosecond,
                                      0.001 * picoseconds)
sim = Simulation(pdb.topology, system, integrator,
                 Platform.getPlatformByName("CUDA"),
                 {"CudaDeviceIndex": "0", "Precision": "mixed"})
sim.context.setPeriodicBoxVectors(box[0], box[1], box[2])
sim.context.setPositions(pdb.getPositions())

# Velocities BEFORE minimising, which is the order scripts/run_production.sh uses and
# not an arbitrary one.  Minimising first and stepping straight after starts the run
# from a deep minimum with zero velocities; measured on this system, that configuration
# reaches +4.9e5 kJ/mol within 200 steps on both the current and the previous version of
# the engine -- i.e. it is a property of the starting point, not a bug in the run.
sim.context.setVelocitiesToTemperature(262.5 * kelvin)
sim.minimizeEnergy()
sim.step(steps)

state = sim.context.getState(getEnergy=True, getForces=True)
print("model       : %s" % model)
print("structure   : %s" % struct)
print("natoms      : %d" % pdb.topology.getNumAtoms())
print("products    : %s" % dp.dir)
print("PE          : %s" % state.getPotentialEnergy().in_units_of(kilojoule_per_mole))
fmax = numpy.fabs(state.getForces(asNumpy=True).value_in_unit(
    kilojoule_per_mole / nanometer)).max()
print("max|F|      : %.3f kJ/mol/nm" % fmax)
