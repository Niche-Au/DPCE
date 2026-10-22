#!/usr/bin/env python
"""NVE total-energy conservation, the same initial state for both engines.

    python tools/check_nve.py save <state.npz>          # equilibrate, write the state
    MODE=stock|dpce python tools/check_nve.py run <state.npz>

The long harness reports potential-energy drift under NPT, which is the production
ensemble and the right thing for "does the trajectory stay put".  It cannot answer
"does the integrator conserve energy", for two reasons: NPT has a barostat doing work on
the system, and its "nve" mode still runs a Langevin thermostat.  NVE conservation needs
a thermostat-free integrator and the *total* energy.

It also needs both engines to start from the same state.  Two runs that each draw their
own velocities differ in total energy by ~1e-4 relative before anything is integrated,
which is larger than the drift being measured -- so one engine equilibrates and writes
positions, velocities and box, and both then read that file.

Reported as a least-squares slope of (PE + KE) in meV/atom/ns with its 1-sigma standard
error, so a real trend is distinguishable from the segment-to-segment noise.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, ROOT                      # noqa: E402

from openmm import *                                    # noqa: E402,F403
from openmm.app import *                                # noqa: E402,F403
from openmm.unit import *                               # noqa: E402,F403

MODE = os.environ.get("MODE", "stock")
MODEL = os.environ.get("DPCE_GRAPH", os.path.join(ROOT, "models", "graph-compress.pb"))
ADAPTER = os.environ.get("DPCE_ADAPTER",
                         os.path.join(ROOT, "src", "adapters", "openmm_ir",
                                      "libOpenMMDpceIrCUDA.so"))
EQ = int(os.environ.get("EQ", "2000"))
STEPS = int(os.environ.get("STEPS", "50000"))
SEGMENTS = int(os.environ.get("SEGMENTS", "10"))
TEMPERATURE = 262.5
DT_FS = float(os.environ.get("DT_FS", "1.0"))

if MODE == "dpce":
    Platform.loadPluginLibrary(ADAPTER)

from OpenMMDeepmdPlugin import DeepPotentialModel        # noqa: E402


def build(ensemble):
    pdb = PDBFile(MIX_PDB)
    dp = DeepPotentialModel(MODEL)
    dp.setUnitTransformCoefficients(10.0, 964.8792534459, 96.48792534459)
    system = dp.createSystem(pdb.topology)
    if ensemble == "npt":
        system.addForce(MonteCarloAnisotropicBarostat((1, 1, 1) * bar, TEMPERATURE * kelvin))
        integ = LangevinMiddleIntegrator(TEMPERATURE * kelvin, 1.0 / picosecond,
                                         DT_FS * femtoseconds)
    else:
        # No thermostat and no barostat: total energy is conserved by construction, so
        # any drift is the integrator's or the force's.
        integ = VerletIntegrator(DT_FS * femtoseconds)
# OpenMM's System defaults to a RECTANGULAR box, so a triclinic cell has to be
    # installed as the System default before the Context is built.  Unconditional:
    # a no-op for a rectangular cell, and a conditional version just moves the trap.
    system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2])
    ctx = Context(system, integ, Platform.getPlatformByName("CUDA"),
                  {"CudaDeviceIndex": "0", "Precision": "mixed"})
    return pdb, ctx, integ


def cmd_save(path):
    pdb, ctx, integ = build("npt")
    box = pdb.topology.getPeriodicBoxVectors()
    ctx.setPeriodicBoxVectors(box[0], box[1], box[2])
    ctx.setPositions(pdb.getPositions())
    ctx.setVelocitiesToTemperature(TEMPERATURE * kelvin, 20260923)
    integ.step(EQ)
    st = ctx.getState(getPositions=True, getVelocities=True)
    pos = np.asarray(st.getPositions().value_in_unit(nanometer))
    vel = np.asarray(st.getVelocities().value_in_unit(nanometer / picosecond))
    bx = np.asarray(st.getPeriodicBoxVectors().value_in_unit(nanometer))
    np.savez(path, pos=pos, vel=vel, box=bx)
    print("wrote %s  (NPT %d steps at %.1f K)" % (path, EQ, TEMPERATURE))
    return 0


def cmd_run(path):
    d = np.load(path)
    pos, vel, box = d["pos"], d["vel"], d["box"]
    pdb, ctx, integ = build("nve")
    ctx.setPeriodicBoxVectors(Vec3(*box[0]) * nanometer, Vec3(*box[1]) * nanometer,
                              Vec3(*box[2]) * nanometer)
    ctx.setPositions(pos * nanometer)
    ctx.setVelocities(vel * nanometer / picosecond)
    natoms = pos.shape[0]

    st0 = ctx.getState(getEnergy=True)
    print("MODE=%s ENSEMBLE=nve natoms=%d steps=%d dt=%.2f fs" % (MODE, natoms, STEPS, DT_FS))
    print("  E0 = %.6f kJ/mol  (PE %.6f + KE %.6f)"
          % (st0.getPotentialEnergy().value_in_unit(kilojoule_per_mole)
             + st0.getKineticEnergy().value_in_unit(kilojoule_per_mole),
             st0.getPotentialEnergy().value_in_unit(kilojoule_per_mole),
             st0.getKineticEnergy().value_in_unit(kilojoule_per_mole)))

    per = STEPS // SEGMENTS
    steps, etot = [], []
    t0 = time.perf_counter()
    for s in range(SEGMENTS):
        integ.step(per)
        st = ctx.getState(getEnergy=True)
        pe = st.getPotentialEnergy().value_in_unit(kilojoule_per_mole)
        ke = st.getKineticEnergy().value_in_unit(kilojoule_per_mole)
        steps.append((s + 1) * per)
        etot.append(pe + ke)
        print("    %8d steps   PE %14.6f   KE %12.6f   E %14.6f   (%.0f s)"
              % ((s + 1) * per, pe, ke, pe + ke, time.perf_counter() - t0))

    steps = np.asarray(steps, np.float64)
    etot = np.asarray(etot, np.float64)
    to_mev_atom = 1000.0 / natoms                      # kJ/mol -> meV/atom
    t_ns = steps * DT_FS * 1e-6
    slope, intercept = np.polyfit(t_ns, etot, 1)
    resid = etot - (slope * t_ns + intercept)
    denom = np.sum((t_ns - t_ns.mean()) ** 2)
    se = float(np.sqrt(np.sum(resid ** 2) / (len(t_ns) - 2)) / np.sqrt(denom)) \
        if len(t_ns) > 2 and denom > 0 else float("nan")
    print()
    print("  E_total drift      : %+.5f +/- %.5f meV/atom/ns  (1 sigma, %d samples)"
          % (slope * to_mev_atom, se * to_mev_atom, len(steps)))
    print("  E_total spread     : %.5f meV/atom  (max - min over the run)"
          % ((etot.max() - etot.min()) * to_mev_atom))
    return 0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    return cmd_save(sys.argv[2]) if sys.argv[1] == "save" else cmd_run(sys.argv[2])


if __name__ == "__main__":
    sys.exit(main())
