#!/usr/bin/env python
"""A fixed water trajectory for the offline engine comparisons.

    DPCE_GRAPH=<model.pb> OUT=<traj.npz> python -u gen_traj.py

The engine comparisons need configurations, not a physical result: every number they
report is a difference between two evaluations of the *same* coordinates.  Producing
them here, once, with the stock engine, means the frames are fixed, reproducible, and
neutral -- neither engine gets to influence what it is judged on.

Saves coords (nframes, natoms, 3) and boxes (nframes, 3, 3), both in Angstrom, in the
PDB's own atom order.  The comparisons reorder to engine order themselves, so this file
stays usable by anything that reads a PDB.
"""
import os
import sys
import time

import numpy as np
from openmm import *
from openmm.app import *
from openmm.unit import *

HERE = os.path.dirname(os.path.abspath(__file__))      # <pkg>/src/tests/openmm
PKG = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
MODEL = os.environ.get("DPCE_GRAPH",
                       os.path.join(PKG, "models", "graph-compress.pb"))
PDB = os.environ.get("DPCE_PDB", os.path.join(PKG, "input", "mix.pdb"))
OUT = os.environ.get("OUT", "traj.npz")
EQ = int(os.environ.get("EQ", "2000"))
STEPS = int(os.environ.get("STEPS", "50000"))
EVERY = int(os.environ.get("EVERY", "100"))
# Overridable so the engine comparison can be run away from the fitted
# conditions -- high pressure is where `sel` has the least margin.
TEMPERATURE = float(os.environ.get("TEMPERATURE", "262.5"))
PRESSURE = float(os.environ.get("PRESSURE", "1.0"))   # bar

from OpenMMDeepmdPlugin import DeepPotentialModel

pdb = PDBFile(PDB)
topology = pdb.topology
box = topology.getPeriodicBoxVectors()
natoms = topology.getNumAtoms()

dp_model = DeepPotentialModel(MODEL)
dp_model.setUnitTransformCoefficients(10.0, 964.8792534459, 96.48792534459)
system = dp_model.createSystem(topology)
system.addForce(MonteCarloAnisotropicBarostat((PRESSURE, PRESSURE, PRESSURE) * bar,
                                              TEMPERATURE * kelvin))

integrator = LangevinMiddleIntegrator(TEMPERATURE * kelvin, 1.0 / picosecond,
                                      0.001 * picoseconds)
platform = Platform.getPlatformByName("CUDA")
# OpenMM's System defaults to a RECTANGULAR box, so a triclinic cell has to be installed
# as the System's default before the Context exists -- otherwise this raises
# "The box shape has changed from rectangular to triclinic".  Unconditional: it is a
# no-op for a rectangular cell, and making it conditional puts the same trap in front of
# the next non-orthogonal structure.  Third place this was missing (production_md.py and
# the user-facing example were the others); it now lives wherever a System is built.
system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2])
context = Context(system, integrator, platform,
                  {"CudaDeviceIndex": "0", "Precision": "mixed"})
context.setPeriodicBoxVectors(box[0], box[1], box[2])
context.setPositions(pdb.getPositions())
context.setVelocitiesToTemperature(TEMPERATURE * kelvin)

print("MODEL=%s  natoms=%d  eq=%d  steps=%d  every=%d  T=%.1f K  P=%.0f bar"
      % (MODEL, natoms, EQ, STEPS, EVERY, TEMPERATURE, PRESSURE))
t0 = time.perf_counter()
integrator.step(EQ)
print("  equilibration: %.1f s" % (time.perf_counter() - t0))

coords, boxes = [], []
t0 = time.perf_counter()
for i in range(STEPS // EVERY):
    integrator.step(EVERY)
    st = context.getState(getPositions=True)
    coords.append(np.asarray(st.getPositions().value_in_unit(angstrom)).reshape(natoms, 3))
    boxes.append(np.asarray(st.getPeriodicBoxVectors().value_in_unit(angstrom)))
    if (i + 1) % 50 == 0:
        el = time.perf_counter() - t0
        print("  PROG %4d/%d  %6.1f s  (%.2f ms/step)"
              % (i + 1, STEPS // EVERY, el, el / ((i + 1) * EVERY) * 1e3))
        sys.stdout.flush()

coords = np.asarray(coords, np.float64)
boxes = np.asarray(boxes, np.float64)
np.savez_compressed(OUT, coords=coords, boxes=boxes)
print("WROTE %s  frames=%d  natoms=%d  %.1f s"
      % (OUT, len(coords), natoms, time.perf_counter() - t0))
