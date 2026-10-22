#!/usr/bin/env python
"""Is the fp32 fitting-net GEMM compute-bound or bandwidth-bound?

The DAG is 83% GEMM and those GEMMs run at ~32% of this card's fp32 peak, against 87-92%
for the same shapes at fp64.  "32% of peak" has two very different explanations and they
call for opposite responses:

  compute-bound -> a better algorithm or a better kernel exists, go find it
  bandwidth-bound -> already at the floor for these shapes, stop looking

TF32 is the discriminator.  It runs the same shapes through the tensor cores, which have
roughly 4x the fp32 rate here, and it does nothing for the memory traffic.  A large drop
means compute-bound; a small one means the wall is elsewhere.

TF32 also changes the arithmetic (10-bit mantissa), so this is a diagnostic, not a
proposal -- the numbers it prints are not candidates for the engine.

    python tools/gemm_probe.py
"""
import time

import torch

SHAPES = [(2592, 240, 1600), (2592, 1600, 240), (2592, 240, 240), (240, 240, 2592),
          (2592, 1, 240), (240, 1, 2592)]


def bench(a, b, secs=2.0):
    for _ in range(5):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < secs:
        a @ b
        n += 1
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    return el / n * 1e6, 2 * a.shape[0] * a.shape[1] * b.shape[1] / (el / n) / 1e12


def main():
    print("device: %s" % torch.cuda.get_device_name(0))
    print("%-22s %10s %10s %10s %10s" % ("shape (M,N,K)", "fp32 us", "fp32 TF",
                                         "tf32 us", "tf32 TF"))
    tot32 = tot32t = 0.0
    flops = 0.0
    for m, n, k in SHAPES:
        a = torch.randn(m, k, device="cuda")
        b = torch.randn(k, n, device="cuda")
        torch.backends.cuda.matmul.allow_tf32 = False
        us32, tf32_ = bench(a, b)
        torch.backends.cuda.matmul.allow_tf32 = True
        ust, tft = bench(a, b)
        torch.backends.cuda.matmul.allow_tf32 = False
        print("%-22s %10.2f %10.2f %10.2f %10.2f"
              % ("%dx%dx%d" % (m, n, k), us32, tf32_, ust, tft))
        tot32 += us32
        tot32t += ust
        flops += 2 * m * n * k
    print("%-22s %10.2f %10.3f %10.2f %10.3f"
          % ("TOTAL", tot32, flops / (tot32 * 1e-6) / 1e12,
             tot32t, flops / (tot32t * 1e-6) / 1e12))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
