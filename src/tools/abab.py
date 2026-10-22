#!/usr/bin/env python
"""ABAB comparison driver.

  python tools/abab.py <tag> [n_abab] [--modes tf,dpce]

Runs the TensorFlow baseline and the DPCE chain in alternating, separate processes.

Why interleaved and not back to back: this is a shared node.  Its utilisation drifts
with whoever else is on it, and the drift is large enough to double the absolute
milliseconds -- the same TF baseline measured 9.42 ms/call on an idle node and 18.87
on a busy one.  Alternating the two sides makes them absorb the same contention, so
the *ratio* survives even when the absolute numbers do not.  Anything published as an
absolute figure has to be re-measured on an idle node.

Reports, per side: mean ms/call, run-to-run spread, ns/day at 1 fs, peak VRAM
attributed to our own PID (the card is shared, so a whole-card number would be
somebody else's memory too), and the build/plan cost -- measured every round, not
once, because it is the thing most likely to regress unnoticed.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run_one(mode, tag, py):
    out = subprocess.run([py, os.path.join(HERE, "perf_round.py"), mode, tag],
                         cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write(out.stdout[-4000:])
        sys.stderr.write(out.stderr[-4000:])
        raise SystemExit("%s/%s failed with rc=%d" % (mode, tag, out.returncode))
    for line in reversed(out.stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise SystemExit("%s/%s produced no record:\n%s" % (mode, tag, out.stdout[-2000:]))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress-residual"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    modes = ["tf", "dpce"]
    for a in sys.argv[3:]:
        if a.startswith("--modes="):
            modes = a.split("=", 1)[1].split(",")
    py = sys.executable

    acc = {m: [] for m in modes}
    for r in range(n):
        for m in modes:
            rec = run_one(m, tag, py)
            acc[m].append(rec)
            print("  round %d  %-10s %8.3f ms  spread %5.2f%%  %6.3f ns/day  peak %s MiB"
                  % (r + 1, m, rec["mean_ms"], rec["spread_pct"],
                     rec["ns_per_day_1fs"],
                     rec["own_peak_MiB"] if rec["own_peak_MiB"] is not None else "-"),
                  flush=True)

    print("\n=== %s (%d ABAB rounds, %d warm-up + %d x %d per process) ==="
          % (tag, n, acc[modes[0]][0]["warmup"],
             acc[modes[0]][0]["rounds"], 0))
    print("  %-10s %10s %10s %10s %12s %10s" % ("mode", "ms/call", "spread", "ns/day",
                                                "peak MiB", "build ms"))
    for m in modes:
        ms = [r["mean_ms"] for r in acc[m]]
        pk = [r["own_peak_MiB"] for r in acc[m] if r["own_peak_MiB"] is not None]
        bd = [r["build_ms"] for r in acc[m] if r.get("build_ms")]
        print("  %-10s %10.3f %9.2f%% %10.3f %12s %10s"
              % (m, sum(ms) / len(ms),
                 (max(ms) - min(ms)) / (sum(ms) / len(ms)) * 100,
                 86.4 / (sum(ms) / len(ms)),
                 ("%.0f" % (sum(pk) / len(pk))) if pk else "-",
                 ("%.0f" % (sum(bd) / len(bd))) if bd else "-"))
    if "tf" in acc and "dpce" in acc:
        tf = sum(r["mean_ms"] for r in acc["tf"]) / len(acc["tf"])
        dp = sum(r["mean_ms"] for r in acc["dpce"]) / len(acc["dpce"])
        etf = acc["tf"][-1]["energy_eV"]
        edp = acc["dpce"][-1]["energy_eV"]
        print("  ratio (TF / DPCE) = %.3fx     energy TF=%.9f DPCE=%.9f  dE=%.2e"
              % (tf / dp, etf, edp, abs(etf - edp)))
        print("  force |max|        TF=%.9f DPCE=%.9f  dF=%.2e"
              % (acc["tf"][-1]["force_absmax"], acc["dpce"][-1]["force_absmax"],
                 abs(acc["tf"][-1]["force_absmax"] - acc["dpce"][-1]["force_absmax"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
