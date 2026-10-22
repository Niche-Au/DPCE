#!/usr/bin/env python
"""Long run: does the trajectory stay put, and how much memory does it take?

    MODE=stock|dpce  DPCE_ADAPTER=<lib.so>  ENSEMBLE=npt|nve  STEPS=100000 \
        python tests/openmm/test_md_long.py

`test_md.py` runs 2500 steps and reports a rate.  That is enough to rank two engines on
speed and nothing else: a drift of a few meV/atom/ns is invisible over 2.5 ps, and an
engine that quietly accumulates energy looks exactly like one that does not.  This
harness exists to answer the two questions the short one cannot:

  * **stability** -- is the potential energy walking?  Reported as meV/atom/ns, from a
    least-squares slope over the sampled segments, next to the per-segment spread so a
    real trend is distinguishable from noise.
  * **memory** -- peak device memory *attributed to this process*, read from
    `nvidia-smi --query-compute-apps` by PID.  The node is shared, so a whole-card
    number would include whoever else is on it; the project's benchmarking rule is to
    attribute by PID and this follows it.

NPT is the production ensemble and is what "does it stay stable" means in practice.  NVE
is offered separately because it is the only ensemble where total energy is supposed to
be conserved, so it is the sharper instrument for an integration bug -- but it is not
the configuration being delivered, and the two answer different questions.
"""
import os
import subprocess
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
ENSEMBLE = os.environ.get("ENSEMBLE", "npt").lower()
EQ = int(os.environ.get("EQ", "2000"))
STEPS = int(os.environ.get("STEPS", "100000"))
SEGMENTS = int(os.environ.get("SEGMENTS", "10"))
TEMPERATURE = 262.5

if MODE == "dpce":
    Platform.loadPluginLibrary(ADAPTER)

from OpenMMDeepmdPlugin import DeepPotentialModel


def peak_memory_mb():
    """Peak device memory for *this* process, in MB.

    `nvidia-smi --query-compute-apps` lists (pid, used_memory) pairs; summing the whole
    card would count other people's work on a shared node.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"], text=True, timeout=20)
    except Exception:                                        # noqa: BLE001
        return float("nan")
    me = os.getpid()
    tot = 0.0
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == me:
            tot += float(parts[1])
    return tot


def main():
    pdb = PDBFile(PDB)
    topology = pdb.topology
    box = topology.getPeriodicBoxVectors()
    natoms = topology.getNumAtoms()

    dp_model = DeepPotentialModel(MODEL)
    dp_model.setUnitTransformCoefficients(10.0, 964.8792534459, 96.48792534459)
    system = dp_model.createSystem(topology)
    if ENSEMBLE == "npt":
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

    print("MODE=%s ENSEMBLE=%s natoms=%d steps=%d" % (MODE, ENSEMBLE, natoms, STEPS))
    context.setVelocitiesToTemperature(TEMPERATURE * kelvin)
    t0 = time.perf_counter()
    integrator.step(EQ)
    print("  equilibration %d steps: %.1f s" % (EQ, time.perf_counter() - t0))

    per = STEPS // SEGMENTS
    rows = []
    t0 = time.perf_counter()
    for s in range(SEGMENTS):
        integrator.step(per)
        st = context.getState(getEnergy=True)
        pe = st.getPotentialEnergy().value_in_unit(kilojoule_per_mole)
        ke = st.getKineticEnergy().value_in_unit(kilojoule_per_mole)
        rows.append(((s + 1) * per, pe, ke))
        print("    %8d steps  PE = %12.4f kJ/mol   KE = %10.4f kJ/mol   (%.0f s)"
              % ((s + 1) * per, pe, ke, time.perf_counter() - t0))
    wall = time.perf_counter() - t0
    ms = wall / STEPS * 1e3

    steps = np.array([r[0] for r in rows], float)
    pe = np.array([r[1] for r in rows], float)
    ke = np.array([r[2] for r in rows], float)
    # kJ/mol -> meV/atom:  1 kJ/mol = 10.3643 meV, and this is per atom
    to_mev_atom = 10.3643 / natoms
    slope = np.polyfit(steps, pe, 1)[0] if len(steps) > 1 else 0.0
    # ns = steps * 1 fs
    drift_mev_atom_ns = slope * to_mev_atom * 1e6
    # The slope is only meaningful next to its own uncertainty.  A 100 ps run with ten
    # samples has a least-squares slope whose standard error is
    # sigma_resid / sqrt(sum (t - tbar)^2); on these trajectories that works out to tens
    # of meV/atom/ns, which is larger than the drift being reported.  Printing the number
    # without the error bar invites reading noise as a trend, so both go out together.
    slope_se = float("nan")
    if len(steps) > 2:
        t_ns = steps * 1e-6                      # steps * 1 fs, in ns
        resid = pe - np.polyval(np.polyfit(t_ns, pe, 1), t_ns)
        denom = float(np.sum((t_ns - t_ns.mean()) ** 2))
        if denom > 0:
            # The fit here is against t in ns, so this slope is already per-ns.  The
            # 1e6 that converts the per-*step* slope above must NOT be applied again --
            # doing so inflated the error bar by six orders of magnitude and printed
            # +/- 960452 for a run whose drift was -0.35.
            slope_se = (float(np.sqrt(np.sum(resid ** 2) / (len(t_ns) - 2)) / np.sqrt(denom))
                        * to_mev_atom)

    print("  mean               : %8.4f ms/step  -> %6.3f ns/day at dt=1fs" % (ms, 86.4 / ms))
    print("  PE  spread         : %.4f kJ/mol  (%.5f meV/atom)"
          % (pe.max() - pe.min(), (pe.max() - pe.min()) * to_mev_atom))
    print("  PE  drift          : %+.5f +/- %.5f meV/atom/ns  (1 sigma, %d samples)"
          % (drift_mev_atom_ns, slope_se, len(steps)))
    print("  KE  spread         : %.4f kJ/mol  (T %.1f - %.1f K)"
          % (ke.max() - ke.min(), 2.0 / 3.0 * ke.min() / (0.0083144626 * natoms),
             2.0 / 3.0 * ke.max() / (0.0083144626 * natoms)))
    print("  peak VRAM (own PID): %.1f MiB" % peak_memory_mb())
    print("  STEPS_TOTAL=%d  wall=%.1f s" % (STEPS + EQ, wall))


if __name__ == "__main__":
    main()
