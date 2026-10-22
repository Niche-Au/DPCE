#!/usr/bin/env python
"""Does the adapter produce the same energy and forces as the stock plugin?

  MODE=stock|dpce  DPCE_ADAPTER=<lib.so>  python check_adapter.py

One configuration, no dynamics: build the production system, set the positions, ask for
the energy and the forces, print them.  Run it both ways and compare -- if the two
disagree the MD will heat up, and the earlier MD runs told us that only after 6500
steps and a temperature of 3000 K.  This says it in three seconds.

`DPCE_TRACE_STREAM=1` also reports which CUDA stream the adapter adopted, which matters
because the IR modules create their own and OpenMM hands over its own.
"""
import os
import sys

import numpy as np
from openmm import *
from openmm.app import *
from openmm.unit import *

HERE = os.path.dirname(os.path.abspath(__file__))      # <pkg>/src/adapters/openmm_ir
PKG = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
MODEL = os.environ.get("DPCE_GRAPH",
                       os.path.join(PKG, "models", "graph-compress.pb"))
PDB = os.environ.get("DPCE_PDB", os.path.join(PKG, "input", "mix.pdb"))
ADAPTER = os.environ.get("DPCE_ADAPTER",
                         os.path.join(HERE, "libOpenMMDpceIrCUDA.so"))
MODE = os.environ.get("MODE", "stock")

if MODE == "dpce" and ADAPTER:
    Platform.loadPluginLibrary(ADAPTER)

from OpenMMDeepmdPlugin import DeepPotentialModel

pdb = PDBFile(PDB)
topology = pdb.topology
box = topology.getPeriodicBoxVectors()
dp_model = DeepPotentialModel(MODEL)
dp_model.setUnitTransformCoefficients(10.0, 964.8792534459, 96.48792534459)
system = dp_model.createSystem(topology)
integrator = LangevinMiddleIntegrator(262.5 * kelvin, 1.0 / picosecond,
                                      0.001 * picoseconds)
platform = Platform.getPlatformByName("CUDA")
# OpenMM's System defaults to a RECTANGULAR box, so a triclinic cell has to be
# installed as the System default before the Context is built.  Unconditional:
# a no-op for a rectangular cell, and a conditional version just moves the trap.
system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2])
context = Context(system, integrator, platform,
                  {"CudaDeviceIndex": "0", "Precision": "mixed"})
context.setPeriodicBoxVectors(box[0], box[1], box[2])
context.setPositions(pdb.getPositions())

st = context.getState(getEnergy=True, getForces=True)
e = st.getPotentialEnergy().value_in_unit(kilojoule_per_mole)
f = np.asarray(st.getForces().value_in_unit(kilojoule_per_mole / nanometer))
print("MODE=%-6s  PE=%18.8f kJ/mol   |F|max=%14.8f   F[0]=%s"
      % (MODE, e, np.abs(f).max(), " ".join("%.6f" % v for v in f[0])))
