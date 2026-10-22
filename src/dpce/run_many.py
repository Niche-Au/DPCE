#!/usr/bin/env python
"""Run several simulations at once.

    python -m dpce.run_many jobs.txt [--jobs N] [--out DIR]

`jobs.txt` is one job per line, `#` starts a comment:

    model                      structure              ps    gpu
    models/graph-compress.pb   input/mix.pdb          200   0
    models/graph-compress.pb   input/ice_II.pdb       200   1
    models/my_water_model.pb   input/mix.pdb          200   2

The last two columns are optional (defaults: 100 ps, GPU 0).

Why processes and not threads: the engine holds one CUDA context per process, so one
process per job is not a limitation to work around -- it is the only correct shape, and
it is also what makes jobs independent.  Products are read-only once built, so every
process shares them and nothing has to be copied or locked.

The first job that needs a set of products builds them, once, while the others wait on
the export lock; after that the same products are reused.  That is why the first run is
slower than the rest and why a second run of the same list starts immediately.

From Python:

    import dpce
    dpce.run_many([("models/m.pb", "input/a.pdb", 200, 0),
                   ("models/m.pb", "input/b.pdb", 200, 1)])
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


class Job(object):
    def __init__(self, model, structure, ps=100.0, gpu=0):
        self.model = model
        self.structure = structure
        self.ps = float(ps)
        self.gpu = int(gpu)
        self.tag = os.path.splitext(os.path.basename(structure))[0] + \
            "|" + os.path.splitext(os.path.basename(model))[0]

    def __repr__(self):
        return "<Job %s %s %.0fps gpu%d>" % (self.model, self.structure, self.ps, self.gpu)


def read_jobs(path):
    """Parse a job list.  Relative paths resolve against the list's own directory.

    Against the list, not the working directory: a file sitting next to someone's
    structures is the natural way to write one, and resolving it against wherever the
    launcher happens to have been started from means the same file works or fails
    depending on the shell's history.
    """
    base = os.path.dirname(os.path.abspath(path))
    jobs = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.split("#")[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError("%s:%d: expected at least a model and a structure, got %r"
                                 % (path, n, line))
            jobs.append(Job(_under(base, parts[0]), _under(base, parts[1]),
                            parts[2] if len(parts) > 2 else 100.0,
                            parts[3] if len(parts) > 3 else 0))
    return jobs


def _under(base, p):
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))


def _worker(model, structure, ps, gpu, outdir):
    """One job, in its own process.  Writes <outdir>/<tag>.json and prints progress."""
    import numpy as np
    import dpce

    dp = dpce.DPCE(model, pdb=structure)
    from openmm import Platform, LangevinMiddleIntegrator, MonteCarloBarostat
    from openmm.app import Simulation
    from openmm.unit import kelvin, bar, picosecond, picoseconds
    from openmm.unit import kilojoule_per_mole, nanometer

    pdb = dpce.DPCE.structure(structure)
    box = pdb.topology.getPeriodicBoxVectors()
    system = dp.createSystem(pdb.topology)
    system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2])
    system.addForce(MonteCarloBarostat(1.0 * bar, 262.5 * kelvin))

    integ = LangevinMiddleIntegrator(262.5 * kelvin, 1.0 / picosecond,
                                     0.001 * picoseconds)
    sim = Simulation(pdb.topology, system, integ, Platform.getPlatformByName("CUDA"),
                     {"CudaDeviceIndex": str(gpu), "Precision": "mixed"})
    sim.context.setPeriodicBoxVectors(box[0], box[1], box[2])
    sim.context.setPositions(pdb.getPositions())
    sim.minimizeEnergy()
    sim.step(2000)
    sim.context.setVelocitiesToTemperature(262.5 * kelvin)

    n = int(ps * 1000)
    t0 = time.perf_counter()
    sim.step(n)
    wall = time.perf_counter() - t0
    ms = wall / n * 1000.0

    st = sim.context.getState(getEnergy=True)
    e = st.getPotentialEnergy().value_in_unit(kilojoule_per_mole)
    rec = {"model": os.path.basename(model), "structure": os.path.basename(structure),
           "natoms": dp.natoms, "gpu": gpu, "ps": ps,
           "ms_per_step": ms, "ns_per_day": 86.4 / ms,
           "energy_kj_mol": e, "products": dp.dir}
    os.makedirs(outdir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(structure))[0]
    with open(os.path.join(outdir, tag + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("  [%s] %d atoms  %s  %.2f ns/day  E=%.4f kJ/mol"
          % (tag, dp.natoms, "gpu%d" % gpu, rec["ns_per_day"], e), flush=True)
    return rec


def run_many(jobs, concurrency=None, outdir=None, quiet=False):
    """-> list of result dicts.  One process per job, `concurrency` at a time."""
    jobs = [j if isinstance(j, Job) else Job(*j) for j in jobs]
    if concurrency is None:
        # As many at once as there are distinct GPUs named in the list.  Not
        # `torch.cuda.device_count()`: the engine's env.sh pins CUDA_VISIBLE_DEVICES to
        # one card (it is built around one context per process), so torch would report 1
        # and every run would be serial no matter what the job list asked for.  The job
        # list is the user's own statement of where things should go, so it is what gets
        # believed.
        gpus = sorted({j.gpu for j in jobs})
        concurrency = max(1, len(gpus))
    outdir = outdir or os.path.join(os.getcwd(), "runs")
    os.makedirs(outdir, exist_ok=True)

    log = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    log("%d 个任务，同时跑 %d 个" % (len(jobs), concurrency))

    results, lock, pending = [], threading.Lock(), list(jobs)
    running = []

    def launch(job):
        env = dict(os.environ)
        env["DPCE_GPU"] = str(job.gpu)
        # The engine's env.sh narrows CUDA_VISIBLE_DEVICES to a single card, because the
        # engine is built around one context per process.  That is right for a run and
        # wrong for a launcher: with it in place device 1 does not exist, whatever the
        # job list says.  Removed here -- not set to "" , which means *no* devices -- so
        # each job can pick its own with CudaDeviceIndex.
        env.pop("CUDA_VISIBLE_DEVICES", None)
        cmd = [sys.executable, "-m", "dpce.run_many", "--worker",
               job.model, job.structure, str(job.ps), str(job.gpu), outdir]
        log("  开始 %s  (%s, %.0f ps, gpu%d)" % (job.tag, os.path.basename(job.model),
                                                job.ps, job.gpu))
        return subprocess.Popen(cmd, env=env, cwd=os.getcwd())

    while pending or running:
        while pending and len(running) < concurrency:
            job = pending.pop(0)
            running.append((job, launch(job), time.time()))
        for item in list(running):
            job, proc, t0 = item
            if proc.poll() is None:
                continue
            running.remove(item)
            dt = time.time() - t0
            if proc.returncode == 0:
                path = os.path.join(outdir,
                                    os.path.splitext(os.path.basename(job.structure))[0] + ".json")
                try:
                    with open(path) as f:
                        rec = json.load(f)
                except Exception:
                    rec = {"structure": job.structure}
                rec["wall_s"] = dt
                results.append(rec)
                log("  完成 %s  (%.0f s)" % (job.tag, dt))
            else:
                log("  失败 %s  (rc=%d)" % (job.tag, proc.returncode))
                results.append({"structure": job.structure, "error": proc.returncode})
        time.sleep(0.3)

    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jobfile", nargs="?", help="job list file")
    ap.add_argument("--jobs", type=int, default=None,
                    help="how many to run at once (default: one per GPU)")
    ap.add_argument("--out", default=None, help="where the per-job JSON goes")
    ap.add_argument("--worker", nargs=5, metavar=("MODEL", "PDB", "PS", "GPU", "OUT"),
                    help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:
        model, pdb, ps, gpu, out = a.worker
        _worker(model, pdb, float(ps), int(gpu), out)
        return 0

    if not a.jobfile:
        ap.error("give a job list (or --worker ...)")
    jobs = read_jobs(a.jobfile)
    res = run_many(jobs, concurrency=a.jobs, outdir=a.out)
    ok = [r for r in res if "error" not in r]
    print()
    print("成功 %d / %d" % (len(ok), len(res)))
    for r in ok:
        print("  %-24s %5s atoms  %7.2f ns/day" % (r.get("structure"), r.get("natoms"),
                                                   r.get("ns_per_day", 0)))
    return 0 if len(ok) == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
