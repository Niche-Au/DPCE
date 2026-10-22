#!/usr/bin/env python
"""A script written for the stock plugin, with ONE line changed.

    python examples/legacy_script.py [model.pb] [structure.pdb] [steps]

The change is the import:

    - from OpenMMDeepmdPlugin import DeepPotentialModel
    + from dpce import DeepPotentialModel

Everything after it -- constructing the model from the .pb, setting the unit
coefficients, creating the System from a topology, setting the box -- is the sequence
such a script already contains, and it runs unchanged.  Note what is NOT here: no
products directory, no DPCE_* variable, no export step.  The engine finds all of that
from the model path, and exports what is missing.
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

pdb = dpce.DPCE.structure(struct)

# -- from here down it is the stock script -------------------------------------------
# `DeepPotentialModel(model_file)` with no structure: the atom count and the elements
# come from the topology at createSystem time, which is the only place the stock class
# ever learns them either.
dp = dpce.DeepPotentialModel(model)
dp.setUnitTransformCoefficients(10.0, 964.8792534459, 96.48792534459)
system = dp.createSystem(pdb.topology)

box = pdb.topology.getPeriodicBoxVectors()
system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2])
# -- stock script ends ----------------------------------------------------------------

# 0.001 ps = 1 fs -- see the note in user_md.py.
integrator = LangevinMiddleIntegrator(262.5 * kelvin, 1.0 / picosecond,
                                      0.001 * picoseconds)
sim = Simulation(pdb.topology, system, integrator,
                 Platform.getPlatformByName("CUDA"),
                 {"CudaDeviceIndex": "0", "Precision": "mixed"})
sim.context.setPeriodicBoxVectors(box[0], box[1], box[2])
sim.context.setPositions(pdb.getPositions())
# Velocities first, then minimise -- the order scripts/run_production.sh uses.
sim.context.setVelocitiesToTemperature(262.5 * kelvin)
sim.minimizeEnergy()
sim.step(steps)

state = sim.context.getState(getEnergy=True, getForces=True)
print("model       : %s" % model)
print("natoms      : %d" % pdb.topology.getNumAtoms())
print("PE          : %s" % state.getPotentialEnergy().in_units_of(kilojoule_per_mole))
fmax = numpy.fabs(state.getForces(asNumpy=True).value_in_unit(
    kilojoule_per_mole / nanometer)).max()
print("max|F|      : %.3f kJ/mol/nm" % fmax)
