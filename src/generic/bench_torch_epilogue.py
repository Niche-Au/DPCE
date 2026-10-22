#!/usr/bin/env python
"""Would a PyTorch/cuBLASLt backend actually beat the current CUDA chain?

  python bench_torch_epilogue.py

The reason to consider it is specific: legacy cuBLAS has no epilogue, so every fitting
layer in the current chain is "GEMM -> a second kernel for bias+activation+residual".
cuBLASLt does have fused epilogues.  But PyTorch also has a dispatcher that costs several
microseconds per op, and this chain is 56 ops -- so it could easily come out behind.

Nothing here is decided by argument.  Same shapes, same precision, same protocol as the
CUDA side, measured both ways.
"""
import time

import torch

torch.backends.cuda.matmul.allow_tf32 = False          # fp64 throughout, no reduced precision
torch.set_default_dtype(torch.float64)

WARM, REPS = 200, 200


def timeit(fn, reps=REPS):
    for _ in range(WARM):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def main():
    dev = "cuda"
    print("torch %s  cuda %s  device %s"
          % (torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)))

    # (label, out_features, rows, in_features) -- the fitting-net layers, per type block
    cases = [
        ("L1 fwd  N=240  M=1728 K=1600", 240, 1728, 1600),
        ("L1 fwd  N=240  M=864  K=1600", 240, 864, 1600),
        ("L2 fwd  N=240  M=2592 K=240", 240, 2592, 240),
    ]
    print("\n=== forward: GEMM alone, vs GEMM+bias (cuBLASLt epilogue) ===")
    for label, n, m, k in cases:
        x = torch.randn(m, k, device=dev)
        W = torch.randn(n, k, device=dev)
        b = torch.randn(n, device=dev)
        gemm = lambda: x @ W.t()
        lin = lambda: torch.nn.functional.linear(x, W, b)
        t_gemm = timeit(gemm)
        t_lin = timeit(lin)
        fl = 2.0 * n * m * k
        print("  %-32s gemm %7.3f ms (%5.2f TF)   linear %7.3f ms (%5.2f TF)   delta %+7.3f"
              % (label, t_gemm, fl / t_gemm / 1e9, t_lin, fl / t_lin / 1e9, t_lin - t_gemm))

    print("\n=== forward: the whole layer as the chain does it vs one fused call ===")
    for label, n, m, k in cases:
        x = torch.randn(m, k, device=dev)
        W = torch.randn(n, k, device=dev)
        b = torch.randn(n, device=dev)
        prev = torch.randn(m, n, device=dev)
        scale = torch.randn(n, device=dev)

        def chain_way():
            z = x @ W.t()                     # GEMM
            z = z + b                         # the separate epilogue pass the chain needs
            t = torch.tanh(z)
            return prev + t * scale

        def fused_way():
            return torch.nn.functional.linear(x, W, b).tanh().mul_(scale).add_(prev)

        a = timeit(chain_way)
        c = timeit(fused_way)
        print("  %-32s separate %7.3f ms   torch ops %7.3f ms   (%+.3f)"
              % (label, a, c, c - a))

    print("\n=== the whole fitting net, both ways (4 layers x 2 type blocks) ===")
    # everything preallocated: the point is the arithmetic and the launch pattern, not
    # the allocator
    blocks = []
    for rows, k in ((864, 1600), (1728, 1600)):
        x = torch.randn(rows, k, device=dev)
        Ws = [torch.randn(240, k, device=dev)] + [torch.randn(240, 240, device=dev)
                                                  for _ in range(3)]
        bs = [torch.randn(240, device=dev) for _ in range(4)]
        blocks.append((x, Ws, bs))

    def chain_net():
        for x, Ws, bs in blocks:
            z = x @ Ws[0].t()
            z = z + bs[0]
            h = torch.tanh(z)
            for i in range(1, 4):
                z = h @ Ws[i].t()
                z = z + bs[i]
                h = torch.tanh(z)
            h.sum()

    def torch_net():
        for x, Ws, bs in blocks:
            h = torch.nn.functional.linear(x, Ws[0], bs[0]).tanh()
            for i in range(1, 4):
                h = torch.nn.functional.linear(h, Ws[i], bs[i]).tanh()
            h.sum()

    t_chain = timeit(chain_net, 50)
    t_torch = timeit(torch_net, 50)
    print("  %-32s separate %7.3f ms   torch ops %7.3f ms   (%+.3f)"
          % ("fitting net (8 blocks x 4 layers)", t_chain, t_torch, t_torch - t_chain))

    print("\n=== dispatcher cost: how much is the op overhead alone? ===")
    tiny = torch.randn(8, 8, device=dev)
    print("  %-32s %7.4f ms/op" % ("8x8 matmul (pure overhead)", timeit(lambda: tiny @ tiny)))

    print("\n=== torch.compile on the fused layer ===")
    try:
        label, n, m, k = cases[0]
        x = torch.randn(m, k, device=dev)
        W = torch.randn(n, k, device=dev)
        b = torch.randn(n, device=dev)
        prev = torch.randn(m, n, device=dev)
        scale = torch.randn(n, device=dev)

        def layer(x, W, b, prev, scale):
            return torch.nn.functional.linear(x, W, b).tanh().mul(scale).add(prev)

        cl = torch.compile(layer, mode="max-autotune")
        t_eager = timeit(lambda: layer(x, W, b, prev, scale))
        t_comp = timeit(lambda: cl(x, W, b, prev, scale))
        print("  %-32s eager %7.3f ms   compiled %7.3f ms" % (label, t_eager, t_comp))
    except Exception as e:
        print("  torch.compile failed: %s" % str(e)[:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
