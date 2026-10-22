#!/usr/bin/env python
"""Real MD step timing -- stock plugin vs a DPCE adapter, production configuration.

A copy of the v1.4 harness (tests/openmm/test_md.py) with one change: the adapter
library is taken from DPCE_ADAPTER instead of a fixed path, so the same script can run
either engine and the two stay comparable.  Nothing else is touched -- same PDB, same
graph, same integrator, same barostat, same unit coefficients, same block structure.

    MODE=stock|dpce  DPCE_ADAPTER=<lib.so>  ... python test_md.py

Reports ms/step over a block, plus the split between force evaluation and everything else.
"""
import os
import sys
import time

import numpy as np
from openmm import *
from openmm.app import *
from openmm.unit import *

HERE = os.path.dirname(os.path.abspath(__file__))      # <pkg>/src/tests/openmm
SRC = os.path.dirname(os.path.dirname(HERE))           # <pkg>/src
PKG = os.path.dirname(SRC)                             # <pkg>
MODEL = os.environ.get("DPCE_GRAPH",
                       os.path.join(PKG, "models", "graph-compress.pb"))
PDB = os.environ.get("DPCE_PDB", os.path.join(PKG, "input", "mix.pdb"))
ADAPTER = os.environ.get("DPCE_ADAPTER",
                         os.path.join(SRC, "adapters", "openmm_ir",
                                      "libOpenMMDpceIrCUDA.so"))
MODE = os.environ.get("MODE", "stock")
EQ = int(os.environ.get("EQ", "500"))
BLOCK = int(os.environ.get("BLOCK", "2000"))
TEMPERATURE = 262.5

if MODE == "dpce":
    Platform.loadPluginLibrary(ADAPTER)

from OpenMMDeepmdPlugin import DeepPotentialModel

pdb = PDBFile(PDB)
topology = pdb.topology
box = topology.getPeriodicBoxVectors()

dp_model = DeepPotentialModel(MODEL)
dp_model.setUnitTransformCoefficients(10.0, 964.8792534459, 96.48792534459)
system = dp_model.createSystem(topology)
system.addForce(MonteCarloAnisotropicBarostat((0, 0, 1) * bar, TEMPERATURE * kelvin))

integrator = LangevinMiddleIntegrator(TEMPERATURE * kelvin, 1.0 / picosecond,
                                      0.001 * picoseconds)
platform = Platform.getPlatformByName("CUDA")
# OpenMM's System defaults to a RECTANGULAR box, so a triclinic cell has to be
# installed as the System default before the Context is built.  Unconditional:
# a no-op for a rectangular cell, and a conditional version just moves the trap.
system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2])
context = Context(system, integrator, platform, {"CudaDeviceIndex": "0", "Precision": "mixed"})
context.setPeriodicBoxVectors(box[0], box[1], box[2])
context.setPositions(pdb.getPositions())

print("MODE=%s" % MODE)
t0 = time.perf_counter()
context.setVelocitiesToTemperature(TEMPERATURE * kelvin)
integrator.step(EQ)                       # equilibrate + let the GPU clocks ramp
print("  equilibration %d steps: %.2f s" % (EQ, time.perf_counter() - t0))

# isolated force evaluation, for the split
st = context.getState(getEnergy=True, getForces=True)
t0 = time.perf_counter()
for _ in range(20):
    context.getState(getEnergy=True, getForces=True)
force_ms = (time.perf_counter() - t0) / 20 * 1e3

times = []
for r in range(3):
    t0 = time.perf_counter()
    integrator.step(BLOCK)
    times.append((time.perf_counter() - t0) / BLOCK * 1e3)

ms = float(np.mean(times))
print("  force-only query   : %8.4f ms" % force_ms)
print("  MD step (3 blocks of %d): %s ms" % (BLOCK, " / ".join("%.4f" % t for t in times)))
print("  mean               : %8.4f ms/step  -> %6.3f ns/day at dt=1fs" % (ms, 86.4 / ms))
print("  spread             : %.2f %%" % ((max(times) - min(times)) / ms * 100))
st = context.getState(getEnergy=True, getPositions=True)
print("  T = %.3f K   PE = %.4f kJ/mol"
      % ((2.0 / 3.0) * st.getKineticEnergy().value_in_unit(kilojoule_per_mole)
         / (8.314462618e-3 * 2592),
         st.getPotentialEnergy().value_in_unit(kilojoule_per_mole)))
