#!/usr/bin/env python
"""A real OpenMM production run on this engine -- the way a user actually runs MD.

    bash scripts/run_production.sh <tag> <ps>        # 恒温，跑 <ps> 皮秒
    bash scripts/run_production.sh <tag>             # 降温（md_config.py 里设了 COOL_FROM）

**Every physical parameter lives in <package>/md_config.py**, which is a plain Python file
to be edited in place.  Nothing physical is hard-coded here, and nothing is only
reachable through the environment.  Environment variables still override the config file
so that batch scans can be scripted, but the file is the documented way in.

The protocol is the collaborator's: minimize -> velocities at TEMP -> EQUIL steps ->
reset the step counter -> production.  The counter is reset on purpose: equilibration
starts near 180 K out of the minimizer and is still climbing when it ends, so leaving it
in the log would drag the mean down by a kelvin and the same trajectory would support two
different conclusions.

What it writes, all sharing the OUT prefix:

    <OUT>.log    the StateDataReporter column file
    <OUT>.dcd    the trajectory, when DCD is non-zero
    <OUT>.json   the summary the report quotes
    <OUT>_T<pdb> PDB snapshots, cooling mode only, every COOL_SAVE kelvin
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
from openmm import *
from openmm.app import *
from openmm.unit import *

# ---------------------------------------------------------------------------------
# Configuration: <package>/md_config.py, then environment overrides.
# ---------------------------------------------------------------------------------
PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CFG_FILE = os.path.join(PKG, "md_config.py")
if not os.path.exists(_CFG_FILE):
    raise SystemExit("missing %s -- it holds every physical parameter" % _CFG_FILE)

_spec = importlib.util.spec_from_file_location("md_config", _CFG_FILE)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)


def _bool(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _opt_float(v):
    v = str(v).strip()
    return None if v.lower() in ("", "none", "null") else float(v)


def _opt_str(v):
    v = str(v).strip()
    return None if v.lower() in ("", "none", "null") else v


# name, caster.  A variable that is set and non-empty wins over the config file.
_OVERRIDABLE = [
    ("TEMP", float), ("BAROSTAT", str), ("PRESSURE", float),
    ("SCALE_X", _bool), ("SCALE_Y", _bool), ("SCALE_Z", _bool),
    ("DT", float), ("FRICTION", float),
    ("EQUIL", int), ("REPORT", int), ("TOL_K", float),
    ("OUT", _opt_str), ("DCD", int), ("SEED", _opt_str),
    ("COOL_FROM", _opt_float), ("COOL_TO", float), ("COOL_RATE", float),
    ("COOL_STEPS", int), ("COOL_SAVE", float), ("COOL_UPDATE", float),
]
_overridden = []
for _name, _cast in _OVERRIDABLE:
    if os.environ.get(_name, "") != "":
        setattr(cfg, _name, _cast(os.environ[_name]))
        _overridden.append(_name)

MODE = os.environ.get("MODE", "dpce")
MODEL = os.environ["DPCE_GRAPH"]
TAG = os.environ["DPCE_TAG"]
PDB = os.environ.get("DPCE_PDB", "system.pdb")
ADAPTER = os.environ.get("DPCE_ADAPTER", "")
# PS still comes from the command line because it belongs to the invocation, not to the
# physics.  In cooling mode it is ignored -- the length follows from the cooling curve.
PS = float(os.environ.get("PS", "200"))

if MODE == "dpce":
    if not ADAPTER:
        raise SystemExit("MODE=dpce needs DPCE_ADAPTER (see scripts/run_production.sh)")
    Platform.loadPluginLibrary(ADAPTER)

from OpenMMDeepmdPlugin import DeepPotentialModel

# ---------------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------------
# load_pdb, not PDBFile: OpenMM drops the second of any two atoms that share a name
# inside a residue, so a PDB whose hydrogens are both called `H` arrives with a third of
# its atoms missing and no error.  load_pdb normalises the structure generically first
# (H,H -> H1,H2; C,C,C -> C1,C2,C3) and then checks the loaded count against the file's
# own ATOM count.  See tools/pdb_io.py.  The file on disk is never modified.
from pdb_io import load_pdb
pdb, natoms_in_file = load_pdb(PDB)
top = pdb.topology
natoms = top.getNumAtoms()
assert natoms == natoms_in_file

dp = DeepPotentialModel(MODEL)
dp.setUnitTransformCoefficients(10.0, 964.8792534459, 96.48792534459)
system = dp.createSystem(top)

BAROSTAT = str(cfg.BAROSTAT).lower()
baro_force = None
baro_desc = ""

# The barostat is a property of the SYSTEM, not of the engine: it never touches the
# energy or the forces, so every option below is independent of which DeePMD engine is
# loaded.  What differs is the degrees of freedom it is allowed to move.
#
#   none              no pressure control (NVT); the cell is fixed
#   iso               MonteCarloBarostat, one pressure, all three axes move together
#                     (the cell stays the same SHAPE, only its size changes)
#   aniso             MonteCarloAnisotropicBarostat, per-axis pressure components and
#                     per-axis scale flags -- this is what mix.py does with (0,0,1) bar
#                     and all three flags True: x and y are driven toward 0 bar and z
#                     toward 1 bar, which is anisotropic, NOT isotropic
#   flex              MonteCarloFlexibleBarostat, the only one whose scaling factors are
#                     a full 3x3 matrix, so it can change the cell ANGLES as well.  A
#                     triclinic cell needs this; "iso" and "aniso" cannot tilt a cell.
#
# "z" and "xyz" are kept as aliases so existing runs keep working.
if BAROSTAT in ("none", "nvt"):
    baro_desc = "none (NVT, cell fixed)"

elif BAROSTAT in ("iso", "xyz", "isotropic"):
    baro_force = MonteCarloBarostat(cfg.PRESSURE * bar, cfg.TEMP * kelvin)
    system.addForce(baro_force)
    baro_desc = "MonteCarloBarostat %.4g bar (isotropic, shape fixed)" % cfg.PRESSURE

elif BAROSTAT in ("aniso", "z", "anisotropic"):
    # Each axis is driven toward its own pressure component, and each scale flag says
    # whether that axis may move at all.  Spelled out rather than left to OpenMM's
    # defaults so that md_config.py is the single record of what the run does.
    comps = tuple(cfg.PRESSURE_VECTOR) if getattr(cfg, "PRESSURE_VECTOR", None) \
        else (0.0, 0.0, cfg.PRESSURE)
    baro_force = MonteCarloAnisotropicBarostat(
        tuple(comps) * bar, cfg.TEMP * kelvin,
        cfg.SCALE_X, cfg.SCALE_Y, cfg.SCALE_Z)
    system.addForce(baro_force)
    baro_desc = ("MonteCarloAnisotropicBarostat P=(%.4g,%.4g,%.4g) bar "
                 "scale=(%s,%s,%s)" % (comps[0], comps[1], comps[2],
                                       cfg.SCALE_X, cfg.SCALE_Y, cfg.SCALE_Z))

elif BAROSTAT in ("flex", "flexible"):
    # Fully flexible cell: all three lengths AND all three angles move independently.
    # This one takes no per-axis flags -- it is not "anisotropic plus angles", it is a
    # general 3x3 strain, so there is nothing to restrict.  If the cell must stay
    # orthogonal, use "iso" or "aniso" instead.
    #
    # scaleMoleculesAsRigid stays at OpenMM's default (True): it scales each molecule's
    # centroid and keeps the molecule rigid, which is what one wants for water.  For a
    # system where everything is covalently bonded -- one giant molecule -- that default
    # is wrong and setScaleMoleculesAsRigid(False) is needed; there is no way to know
    # which case this is from the engine, so it is left to OpenMM's default and named
    # here so it can be changed deliberately.
    baro_force = MonteCarloFlexibleBarostat(cfg.PRESSURE * bar, cfg.TEMP * kelvin)
    system.addForce(baro_force)
    baro_desc = ("MonteCarloFlexibleBarostat %.4g bar (3x3 strain: lengths AND angles "
                 "free)" % cfg.PRESSURE)

else:
    raise SystemExit('BAROSTAT must be one of none | iso | aniso | flex '
                     '(got %r)' % cfg.BAROSTAT)

# OpenMM's System defaults to a RECTANGULAR box.  Handing a triclinic cell to the Context
# afterwards raises "The box shape has changed from rectangular to triclinic", so the
# default has to be installed on the System first.  Unconditional on purpose: for a
# rectangular cell it is a no-op, and making it conditional would put the same trap back
# in front of the next non-orthogonal structure.
system.setDefaultPeriodicBoxVectors(*top.getPeriodicBoxVectors())

integ = LangevinMiddleIntegrator(cfg.TEMP * kelvin, cfg.FRICTION / picosecond,
                                 cfg.DT * 0.001 * picoseconds)

sim = Simulation(top, system, integ, Platform.getPlatformByName("CUDA"),
                 # Always the FIRST VISIBLE device.  CUDA_VISIBLE_DEVICES, which
                 # scripts/env.sh sets from DPCE_GPU, has already done the selection --
                 # passing the physical index here as well selects nothing and, with
                 # DPCE_GPU=1, raises "Illegal value for DeviceIndex: 1".
                 {"CudaDeviceIndex": "0", "Precision": "mixed"})
sim.context.setPeriodicBoxVectors(*top.getPeriodicBoxVectors())
sim.context.setPositions(pdb.getPositions())
if cfg.SEED:
    sim.context.setVelocitiesToTemperature(cfg.TEMP * kelvin, int(cfg.SEED))
else:
    sim.context.setVelocitiesToTemperature(cfg.TEMP * kelvin)
sim.minimizeEnergy()

# ---------------------------------------------------------------------------------
# Say what is actually in force, then warn about anything that would be silently inert.
# ---------------------------------------------------------------------------------
ns_per_day = lambda ms: 86.4 / ms        # noqa: E731

print("=" * 78, flush=True)
print("MODE %s   MODEL %s   %d atoms" % (MODE, os.path.basename(MODEL), natoms), flush=True)
print("  integrator : LangevinMiddle %.3f K   gamma=%.3f/ps   dt=%.4f fs"
      % (cfg.TEMP, cfg.FRICTION, cfg.DT), flush=True)
# `baro_desc` was already built, per branch, when the barostat was created.  This used
# to re-derive the same thing from a shorter list of accepted spellings, so every value
# outside that list -- iso, aniso, flex -- printed "none (constant volume)" while the
# barostat was in fact installed.  A run that reports no barostat when it has one is
# worse than no report at all: it reads as "the setting was ignored".
print("  barostat   : %s" % baro_desc, flush=True)
if _overridden:
    print("  env overrides applied to: %s" % ", ".join(_overridden), flush=True)
print("  config     : %s" % _CFG_FILE, flush=True)

warnings = []
if BAROSTAT == "none" and cfg.PRESSURE != 1.0:
    warnings.append("PRESSURE=%.4g is set but BAROSTAT is \"none\", so there is no "
                    "barostat and the pressure is not used at all." % cfg.PRESSURE)
if BAROSTAT in ("z", "aniso", "anisotropic") and not (cfg.SCALE_X or cfg.SCALE_Y or cfg.SCALE_Z):
    warnings.append("SCALE_X/Y/Z are all False with an anisotropic barostat: the box "
                    "can never change size, so the barostat has no effect.")
if BAROSTAT in ("z", "aniso", "anisotropic") and cfg.SCALE_X and cfg.SCALE_Y and cfg.PRESSURE != 0.0:
    warnings.append("SCALE_X and SCALE_Y are True with P_x = P_y = 0 bar, so those two "
                    "axes are driven toward 0 bar, not toward PRESSURE.  This is "
                    "mix.py's behaviour; for a Z-only barostat set "
                    "SCALE_X = SCALE_Y = False.")
for w in warnings:
    print("  WARNING    : %s" % w, flush=True)

if cfg.DT <= 0:
    raise SystemExit("DT must be positive")

# ---------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------
out = cfg.OUT or os.path.join(PKG, "results", "prod", "%s_prod" % TAG)
os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)

t0 = time.time()
sim.step(cfg.EQUIL)                      # equilibration, written to no file
t_eq = time.time() - t0

sim.reporters.append(StateDataReporter(out + ".log", cfg.REPORT, step=True,
                                       temperature=True, potentialEnergy=True,
                                       density=True, volume=True, separator="\t"))
if cfg.DCD:
    sim.reporters.append(DCDReporter(out + ".dcd", cfg.DCD))
sim.currentStep = 0

cooling = cfg.COOL_FROM is not None
if cooling:
    if cfg.COOL_FROM <= cfg.COOL_TO:
        raise SystemExit("COOL_FROM must be above COOL_TO")
    if cfg.COOL_RATE <= 0 or cfg.COOL_STEPS <= 0:
        raise SystemExit("COOL_RATE and COOL_STEPS must be positive")
    n_points = int(round((cfg.COOL_FROM - cfg.COOL_TO) / cfg.COOL_RATE)) + 1
    n_steps = n_points * cfg.COOL_STEPS
    print("  cooling    : %.3f -> %.3f K, %d points x %d steps = %d steps"
          % (cfg.COOL_FROM, cfg.COOL_TO, n_points, cfg.COOL_STEPS, n_steps), flush=True)
    print("               curve %.4g K per point; pushed to OpenMM every %.4g K (%d "
          "context rebuilds); snapshots every %.4g K"
          % (cfg.COOL_RATE, cfg.COOL_UPDATE,
             int(round((cfg.COOL_FROM - cfg.COOL_TO) / cfg.COOL_UPDATE)) + 1,
             cfg.COOL_SAVE), flush=True)
else:
    n_steps = int(PS * 1000.0 / cfg.DT)
    print("  production : %.1f ps = %d steps" % (PS, n_steps), flush=True)
print("=" * 78, flush=True)

step0 = time.time()
saved = []
if cooling:
    # The collaborator's cooling.py does exactly this: lower the thermostat and the
    # barostat together, one small decrement at a time, so the system tracks the
    # coexistence line instead of being quenched.  Nothing about the force evaluation
    # changes, so the engine's speed is unaffected.
    temp = cfg.COOL_FROM
    next_save = cfg.COOL_FROM
    next_report = cfg.COOL_FROM
    next_update = cfg.COOL_FROM
    n_updates = 0
    while temp > cfg.COOL_TO - 1e-9:
        if temp <= next_update + 1e-9:
            integ.setTemperature(temp * kelvin)
            if baro_force is not None:
                baro_force.setDefaultTemperature(temp * kelvin)
            # Measured on this machine's OpenMM (8.5.2): neither temperature is
            # reachable by parameter name.  The anisotropic barostat has no
            # "MonteCarloTemperature" parameter at all, and the integrator has no
            # "temperature" one.  Both objects do carry setDefaultTemperature /
            # setTemperature, but a Context holds its own copy of them, so the new value
            # only takes effect once the context is rebuilt.  That is why the update
            # cadence (COOL_UPDATE) is coarser than the temperature curve (COOL_RATE) --
            # rebuilding is what costs, not stepping.
            sim.context.reinitialize(preserveState=True)
            n_updates += 1
            next_update -= cfg.COOL_UPDATE
        sim.step(cfg.COOL_STEPS)
        if temp <= next_report + 1e-9:
            el = time.time() - step0
            done = (cfg.COOL_FROM - temp)
            total = cfg.COOL_FROM - cfg.COOL_TO
            pct = 100.0 * done / total if total > 0 else 100.0
            ms = el / max(1, int(done / cfg.COOL_RATE + 1) * cfg.COOL_STEPS) * 1e3
            print("  T = %8.3f K   %5.1f%%   %.0f s elapsed   ~%.1f ns/day"
                  % (temp, pct, el, ns_per_day(ms)), flush=True)
            next_report -= 1.0
        if cfg.COOL_SAVE and temp <= next_save + 1e-9:
            # Wrap in FRACTIONAL coordinates, not with enforcePeriodicBox=True.
            #
            # OpenMM's own wrapping reduces each Cartesian axis using the box's diagonal
            # entries.  For a triclinic cell that puts the atoms into an
            # a x b*sin(gamma) x c_z prism: every position is still a lattice image, so
            # the physics is unchanged, but the structure no longer fills the
            # parallelepiped that the CRYST1 line describes, and every viewer draws it as
            # an orthogonal cell.  Reducing the fractional coordinates keeps the atoms
            # inside the cell the file actually declares.
            st = sim.context.getState(getPositions=True)
            boxv = st.getPeriodicBoxVectors().value_in_unit(nanometer)
            box = np.array([[float(v[i]) for i in range(3)] for v in boxv])
            fr = np.asarray(st.getPositions().value_in_unit(nanometer)) @ np.linalg.inv(box)
            fr -= np.floor(fr)
            # A Quantity, not a bare list of Vec3: PDBFile.writeFile only converts
            # nanometres to the angstroms the file stores when the argument carries a
            # unit.  A bare Vec3 is written as-is, which would shrink every snapshot by
            # a factor of ten -- measured, not assumed.
            p = (fr @ box) * nanometer
            top.setPeriodicBoxVectors(st.getPeriodicBoxVectors())
            f = "%s_T%03d.pdb" % (out, int(round(temp)))
            PDBFile.writeFile(top, p, open(f, "w"))
            saved.append(f)
            print("  saved %s" % f, flush=True)
            next_save -= cfg.COOL_SAVE
        temp -= cfg.COOL_RATE
else:
    sim.step(n_steps)
el = time.time() - step0
sim.reporters.clear()

ms = el / n_steps * 1e3
natoms_df = 3 * natoms

# The temperature column is located BY HEADER NAME.  StateDataReporter fixes its column
# order internally and it is not the order of the kwargs; reading parts[1] once produced
# the potential-energy column and nonsense numbers.
with open(out + ".log") as fh:
    header = fh.readline().lstrip("#").strip()
    cols = [c.strip().strip('"').strip() for c in header.split("\t")]
    ti = ri = None
    for i, c in enumerate(cols):
        lc = c.lower()
        if lc.startswith("temperature"):
            ti = i
        elif lc.startswith("density"):
            ri = i
    if ti is None:
        raise SystemExit("no Temperature column in %s (header=%r)" % (out + ".log", header))
    T, R = [], []
    for line in fh:
        if not line.strip():
            continue
        parts = line.split()
        try:
            T.append(float(parts[ti]))
            if ri is not None:
                R.append(float(parts[ri]))
        except (IndexError, ValueError):
            pass

T = np.array(T)
R = np.array(R) if R else None
n = len(T)
summary = {"mode": MODE, "model": MODEL, "tag": TAG, "natoms": natoms,
           "barostat": BAROSTAT, "pressure": cfg.PRESSURE,
           "scale": [cfg.SCALE_X, cfg.SCALE_Y, cfg.SCALE_Z],
           "dt_fs": cfg.DT, "equil_steps": cfg.EQUIL, "production_steps": n_steps,
           "samples": n, "wall_s": el, "equil_wall_s": t_eq,
           "ms_per_step": ms, "ns_per_day": ns_per_day(ms),
           "config_overridden_by_env": _overridden}

print("=" * 78, flush=True)
print("%s   %.1f fs/step x %d steps in %.1f s   (%.4f ms/step, %.3f ns/day)"
      % ("COOLING" if cooling else "PRODUCTION", cfg.DT, n_steps, el, ms, ns_per_day(ms)),
      flush=True)

if cooling:
    summary.update({"cool_from": cfg.COOL_FROM, "cool_to": cfg.COOL_TO,
                    "cool_rate": cfg.COOL_RATE, "cool_steps": cfg.COOL_STEPS,
                    "cool_update": cfg.COOL_UPDATE, "cool_context_rebuilds": n_updates,
                    "saved": saved,
                    "temperature_first": float(T[0]) if n else None,
                    "temperature_last": float(T[-1]) if n else None})
    print("  temperature            : %.3f K -> %.3f K  (log first / last sample)"
          % (T[0], T[-1]), flush=True)
    print("  saved configurations   : %d" % len(saved), flush=True)
else:
    se = T.std(ddof=1) / np.sqrt(n)      # naive: a LOWER BOUND, ignores correlation
    sigma_theory = cfg.TEMP * np.sqrt(2.0 / natoms_df)
    verdict = abs(T.mean() - cfg.TEMP) < cfg.TOL_K
    summary.update({"temp_setpoint": cfg.TEMP, "mean_temperature": float(T.mean()),
                    "diff_from_setpoint": float(T.mean() - cfg.TEMP),
                    "sigma_per_frame": float(T.std(ddof=1)),
                    "sigma_theory": float(sigma_theory), "naive_sem": float(se),
                    "tol_k": cfg.TOL_K, "pass": bool(verdict), "log_samples": int(n)})
    print("  log MEAN temperature   : %.3f K" % T.mean(), flush=True)
    print("  difference from setpoint: %+.3f K" % (T.mean() - cfg.TEMP), flush=True)
    print("  per-frame std          : %.3f K   (theory T*sqrt(2/3N) = %.3f K)"
          % (T.std(ddof=1), sigma_theory), flush=True)
    print("  naive SEM (LOWER BOUND): %.3f K" % se, flush=True)

    # The quarters check is a drift check: four blocks, and the reader compares them.  It
    # needs at least two samples in each, and a short run does not have them -- PS=1 with
    # REPORT=500 gives two samples in total, so three of the four slices came out empty
    # and the summary printed `nan` for them, along with a numpy warning about an empty
    # slice.  A run that is too short to say anything should say that, not print `nan`:
    # the line exists to be read, and `nan` reads as "something went wrong".
    per_quarter = 2
    if n >= 4 * per_quarter:
        quarters = [T[i * n // 4:(i + 1) * n // 4] for i in range(4)]
        summary.update({"quarters_mean": [float(q.mean()) for q in quarters],
                        "quarters_std": [float(q.std(ddof=1)) for q in quarters]})
        print("  quarters mean/std      : %s"
              % "  ".join("%.3f/%.3f" % (q.mean(), q.std(ddof=1)) for q in quarters),
              flush=True)
    else:
        summary.update({"quarters_mean": None, "quarters_std": None})
        print("  quarters mean/std      : not computed -- %d log samples, and the check "
              "needs 4 blocks of %d.  The drift lines above are meaningless at this "
              "length too." % (n, per_quarter), flush=True)

    print("  |mean - setpoint| < %.1f K : %s%s"
          % (cfg.TOL_K, "PASS" if verdict else "FAIL",
             "" if n >= 4 * per_quarter else
             "   <- not meaningful at %d log samples; this criterion is for a production "
             "run, not a smoke test" % n), flush=True)

if R is not None:
    summary.update({"density_mean": float(R.mean()), "density_std": float(R.std(ddof=1))})
    print("  density                : %.5f +/- %.5f g/mL  (%.4f - %.4f)"
          % (R.mean(), R.std(ddof=1), R.min(), R.max()), flush=True)

with open(out + ".json", "w") as fh:
    json.dump(summary, fh, indent=1)
print("WROTE %s.log / %s.json" % (out, out), flush=True)
