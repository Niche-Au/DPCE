#!/usr/bin/env python
"""Count fp64 instructions per kernel in a cuobjdump -sass stream.

Fed by:  cuobjdump -sass lib.so | python3 sass_check.py

Kept as its own file so the shell side is a plain pipe.  The first version put this in a
heredoc inside the pipeline, which redirects stdin and silently feeds the script itself
instead of the SASS -- it then matched no kernel and cheerfully reported "clean".
"""
import re
import sys

# fp64 opcodes.  DMMA is the fp64 tensor-core path; absent on consumer parts, but if it
# ever shows up in an fp32 build something is very wrong.
FP64 = re.compile(r'(?:^|[^A-Za-z0-9_.])(DFMA|DADD|DMUL|DSETP|DF2F|F2D|DF2I|I2D|DMMA'
                  r'|DADD32I|DMUL32I|MUFU\.D)(?:[^A-Za-z0-9_]|$)')

HOT = ("k_q_t", "k_APKf", "k_TPKf", "k_DPKf", "k_AKf", "k_RPKi")


def main():
    cur = name = None
    cnt = 0
    tot = {}
    for line in sys.stdin:
        m = re.match(r'\s*Function : (\S+)', line)
        if m:
            if name:
                tot[name] = (cur, cnt)
            name, cur, cnt = m.group(1), 0, 0
            continue
        if name and re.match(r'\s+/\*[0-9a-f]{4,}\*/', line):
            cur += 1
            if FP64.search(line):
                cnt += 1
    if name:
        tot[name] = (cur, cnt)

    hot = [(k, n, d) for k, (n, d) in sorted(tot.items())
           if n and any(h in k for h in HOT)]
    bad = 0
    for k, n, d in hot:
        if d:
            bad = 1
        print("  %-56s %6d instrs, %3d fp64  %s"
              % (k[:56], n, d, "OK" if not d else "FAIL"))

    # A check that matches nothing and then says "clean" is worse than no check.
    if not hot:
        print("  FAIL  no hot kernel found (%d functions seen) -- proved nothing"
              % len(tot))
        for k in sorted(tot)[:8]:
            print("        saw: %s" % k)
        return 1
    print("=== %s (checked %d kernels) ==="
          % ("SASS clean: no fp64 in the fp32 hot kernels" if not bad else
             "SASS HAS fp64 IN AN FP32 BUILD", len(hot)))
    return bad


if __name__ == "__main__":
    sys.exit(main())
