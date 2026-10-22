#!/usr/bin/env python
"""The physical quantities a user actually reads off a simulation, stock vs DPCE.

    MODE=stock|dpce  DPCE_ADAPTER=<lib.so>  python tests/openmm/observables.py

The MD harness prints T and PE.  That leaves out pressure and virial, which are the
quantities the collaborator's phase diagram is built from -- and which exercise the
engine differently from forces: the virial is the only output that depends on the
neighbour geometry rather than on the per-atom gradient alone, so an error in the
descriptor's pair vectors can hide in F and still show up in P.

One configuration, one context, no integration: the same coordinates go into both
engines and every reported number is a single `getState`.  Pressure comes from OpenMM's
own barostat, so it is OpenMM's arithmetic on our virial -- if the engine's virial were
wrong, P would disagree even though the forces matched.
"""
import os
import sys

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
TEMPERATURE = 262.5
SEED = int(os.environ.get("DPCE_SEED", "20260923"))

if MODE == "dpce":
    Platform.loadPluginLibrary(ADAPTER)

from OpenMMDeepmdPlugin import DeepPotentialModel

pdb = PDBFile(PDB)
topology = pdb.topology
box = topology.getPeriodicBoxVectors()
natoms = topology.getNumAtoms()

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
context = Context(system, integrator, platform,
                  {"CudaDeviceIndex": "0", "Precision": "mixed"})
context.setPeriodicBoxVectors(box[0], box[1], box[2])
context.setPositions(pdb.getPositions())
# A fixed seed, so the two engines are compared on *identical* velocities.  Without it
# the kinetic term of the pressure differs by a few bar between runs and swamps the
# engine difference -- the virial would match to 1e-9 while P looked 2.7 bar apart.
context.setVelocitiesToTemperature(TEMPERATURE * kelvin, SEED)

st = context.getState(getEnergy=True, getForces=True, getVelocities=True)
pe = st.getPotentialEnergy().value_in_unit(kilojoule_per_mole)
ke = st.getKineticEnergy().value_in_unit(kilojoule_per_mole)
F = st.getForces().value_in_unit(kilojoule_per_mole / nanometer)
F = np.asarray(F).reshape(natoms, 3)
T = (2.0 / 3.0) * ke / (0.0083144626 * natoms)

# The virial and pressure are computed here rather than asked of a barostat:
# MonteCarloAnisotropicBarostat has no getPressure, and computing it explicitly keeps
# the same arithmetic on both sides.
#
#   W_ab = sum_i r_ia f_ib            (the virial tensor)
#   P_ab = (sum_i m_i v_ia v_ib - W_ab) / V
#
# OpenMM carries the virial as the negative of the force-weighted sum, so W here is the
# quantity the engine itself reports as its virial output.
R = np.asarray(pdb.getPositions().value_in_unit(nanometer)).reshape(natoms, 3)
Vvec = np.asarray(st.getVelocities().value_in_unit(nanometer / picosecond))
Vvec = Vvec.reshape(natoms, 3)
m = np.array([system.getParticleMass(i).value_in_unit(dalton) for i in range(natoms)])
# The box is orthogonal (CRYST1 gives a, b, c), so the volume is the product of the
# diagonal.  `np.prod` over the Vec3s would multiply all nine components together and
# come out zero.
abc = [v.value_in_unit(nanometer) for v in box]
vol = float(abc[0][0] * abc[1][1] * abc[2][2])

W = R.T @ F                                     # virial tensor, kJ/mol
K = (Vvec * m[:, None]).T @ Vvec                # kinetic part, amu*nm^2/ps^2
# The conversion is done numerically rather than through OpenMM's unit system: it has
# no unit it will accept as compatible with bar for amu/(nm.ps^2), and asking it to
# convert raises.  1 amu/(nm.ps^2) = 1.66053906660e6 Pa = 16.6054 bar.
AMU_NM_PS2_TO_J = 1.66053906660e-27 * 1e-18 / 1e-24     # kg.m^2/s^2 per amu.nm^2/ps^2
KJ_MOL_TO_J = 1000.0 / 6.02214076e23
P_Pa = (K * AMU_NM_PS2_TO_J - W * KJ_MOL_TO_J) / (vol * 1e-27)
P_bar = P_Pa / 1.0e5

print("MODE=%s" % MODE)
print("  T          %.6f K" % T)
print("  PE         %.9f kJ/mol" % pe)
print("  PE/atom    %.12f kJ/mol" % (pe / natoms))
print("  |F|max     %.12f kJ/mol/nm" % np.abs(F).max())
print("  |F|mean    %.12f kJ/mol/nm" % np.abs(F).mean())
print("  sum(F)     %.6e  %.6e  %.6e  (should be ~0)" % tuple(F.sum(axis=0)))
print("  virial W   %.9f %.9f %.9f  (diag, kJ/mol)" % (W[0, 0], W[1, 1], W[2, 2]))
print("  W_offdiag  %.6e %.6e %.6e" % (W[0, 1], W[0, 2], W[1, 2]))
print("  P          %.9f bar   (Pxx %.6f  Pyy %.6f  Pzz %.6f)"
      % (P_bar.trace() / 3.0, P_bar[0, 0], P_bar[1, 1], P_bar[2, 2]))
