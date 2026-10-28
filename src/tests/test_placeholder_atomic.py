#!/usr/bin/env python
"""Can a reader ever see a half-written placeholder structure?

    python src/tests/test_placeholder_atomic.py

The failure this exists for.  Two jobs on one node, same model tag, same atom count:
`_products_for` generates `.inputs/<tag>.n<natoms>.pdb` from the topology when the caller
never supplied a structure.  The writer opened the final name with "w" -- which truncates
on the spot -- and then wrote 1296 lines into it.  A second job reading the same file at
the wrong moment got whatever had been flushed, reported as:

    the structure loaded as 102 atoms but the file has 1296 ATOM lines

102 of 1296 is 7.9%; one 8 KiB buffer out of that file is 8.0%.  The reader saw exactly
one buffer's worth.  Both jobs were doing the right thing; the file was the problem.  It
showed up as "submit it again and it works", which is what a race looks like when nobody
knows there is one.

The check runs the same read loop against two writers:

  * the one this package now uses -- write the whole text to a private name, fsync,
    rename into place, with the final name derived from a hash of the content;
  * the previous shape, kept here as a control: open the final name and write line by
    line.

The assertion is on the first: zero torn reads.  The control's count is printed as
evidence and deliberately not asserted -- whether it tears depends on timing, and a test
that fails when the machine is fast is worse than no test.
"""
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
PKG = os.path.dirname(SRC)
sys.path.insert(0, SRC)

from dpce import write_complete                       # noqa: E402

# A structure-sized body: 1296 lines of the real format is about 100 KB, and the size is
# the point -- one buffer out of it is the 8% a reader was seeing.
BODY = "".join(
    "ATOM  %5d %-4s%1s%3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n"
    % (i, "O" if i % 3 == 1 else "H", " ", "HOH", "A", (i + 2) // 3,
       0.0, 0.0, 0.0, 1.00, 0.00, "O" if i % 3 == 1 else "H")
    for i in range(1, 1297))
TEXT = ("REMARK   generated from an OpenMM Topology; coordinates are placeholders\n"
        "CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1\n"
        + BODY + "END\n")


def _naive(path):
    """The previous writer, kept as a control: truncate, then write line by line."""
    while not _STOP.value:
        with open(path, "w") as f:
            for i, line in enumerate(TEXT.splitlines(True)):
                f.write(line)
                if i % 128 == 0:
                    f.flush()
                    time.sleep(0.0002)


def _atomic(path):
    while not _STOP.value:
        write_complete(path, TEXT)


def _reader(path, out):
    torn = 0
    seen = 0
    deadline = time.time() + READ_SECONDS
    while time.time() < deadline:
        try:
            with open(path) as f:
                got = f.read()
        except FileNotFoundError:
            continue
        seen += 1
        if got != TEXT:
            torn += 1
    out.put((seen, torn))


READ_SECONDS = 3.0
_STOP = None


def run(writer, label):
    scratch = os.path.join(PKG, "results", ".tmp")
    os.makedirs(scratch, exist_ok=True)
    path = os.path.join(scratch, "test_placeholder_%s.pdb" % label)

    global _STOP
    _STOP = mp.Value("i", 0)
    out = mp.Queue()
    procs = [mp.Process(target=writer, args=(path,)) for _ in range(3)]
    for p in procs:
        p.start()
    readers = [mp.Process(target=_reader, args=(path, out)) for _ in range(3)]
    for p in readers:
        p.start()
    for p in readers:
        p.join()
    _STOP.value = 1
    for p in procs:
        p.join()

    seen = torn = 0
    while not out.empty():
        s, t = out.get()
        seen += s
        torn += t
    try:
        os.unlink(path)
    except OSError:
        pass
    print("  %-22s reads %6d   torn %6d   (%.1f%%)"
          % (label, seen, torn, 100.0 * torn / max(seen, 1)))
    return torn


def bare_relative_name():
    """write_complete with no directory component.

    `os.makedirs(os.path.dirname(path))` raises FileNotFoundError on `''`, and a caller
    working in their own job directory writes exactly that: `structure("reference.pdb")`.
    Every test in this file used an absolute path, which is why the bug reached a user --
    the collaborator's relax script was the first caller to pass a bare name.
    """
    import shutil
    import tempfile
    cwd = os.getcwd()
    d = tempfile.mkdtemp()
    try:
        os.chdir(d)
        write_complete("reference_III_432.norm.pdb", TEXT)
        assert open("reference_III_432.norm.pdb").read() == TEXT
    finally:
        os.chdir(cwd)
        shutil.rmtree(d, ignore_errors=True)


def main():
    print("placeholder write: whole-file-and-rename vs open-write-in-place")
    print("  body: %d ATOM lines, %d bytes" % (1296, len(TEXT)))
    control = run(_naive, "in-place (control)")
    fixed = run(_atomic, "atomic (shipped)")
    print()
    if fixed:
        print("  FAIL  the shipped writer let %d torn reads through.  A partial file" % fixed)
        print("        at the final name is exactly what produced '102 of 1296'.")
        return 1
    bare_relative_name()
    print("  PASS  bare relative filename (no directory component)")
    print("  PASS  the shipped writer: 0 torn reads")
    print("  (control: %d -- not asserted; it depends on timing.)" % control)
    return 0


if __name__ == "__main__":
    sys.exit(main())
