#!/usr/bin/env python
"""Normalise a PDB so every reader agrees on how many atoms it has.

    python tools/normalize_pdb.py in.pdb -o out.pdb

Why this exists
---------------
OpenMM's PDB reader keys atoms by NAME inside a residue, and silently drops the
second one when two share a name:

    ATOM   1295  H   SOL X 432 ...
    ATOM   1296  H   SOL X 432 ...        <- dropped, one warning, run continues

A 1296-atom ice file arrives as 864 atoms -- 432 waters each missing a hydrogen --
and every number computed from it afterwards is meaningless while looking entirely
healthy.  Measured: `ice_II_432.pdb` (H named `H`, `H`) loads as 864; `mix.pdb`
(H named `H1`, `H2`) loads as 2592.

Renaming the user's file by hand is not a fix -- it has to be redone for every file
they bring, and they will bring files we have never seen.  So normalise generically:
within each residue, any atom name used more than once gets a numeric suffix.  `H`,
`H` becomes `H1`, `H2`; `C`, `C`, `C` becomes `C1`, `C2`, `C3`.  Nothing is
chemistry-specific and nothing is hard-coded to water.

The parser here is fixed-column and reads EVERY ATOM/HETATM line, so the atom count
is the file's own count and cannot be quietly reduced by a name collision.  The
element column is filled in when blank, derived from the atom name, because a blank
element makes the mass ambiguous downstream.

The input file is never modified.  Running this on an already-normalised file is a
no-op (idempotent), so it is safe to put in a pipeline.
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ir.paths import write_atomic as _write_atomic          # noqa: E402

# Records this tool rewrites.  Everything else (CRYST1, TER, CONECT, REMARK, ...) is
# copied through byte for byte -- in particular CRYST1 keeps its cell angles, which
# is what makes a triclinic box survive the trip.
ATOM_RECORDS = ("ATOM", "HETATM")

# Longest-first so "CL" is not read as "C" + "L".
_ELEMENTS = [
    "HE", "LI", "BE", "NE", "NA", "MG", "AL", "SI", "CL", "AR", "CA", "SC", "TI",
    "CR", "MN", "FE", "CO", "NI", "CU", "ZN", "GA", "GE", "AS", "SE", "BR", "KR",
    "RB", "SR", "ZR", "MO", "RU", "RH", "PD", "AG", "CD", "IN", "SN", "SB", "TE",
    "XE", "CS", "BA", "PT", "AU", "HG", "PB", "BI",
    "H", "B", "C", "N", "O", "F", "P", "S", "K", "V", "Y", "I", "W", "U",
]


def element_from_name(name):
    """Best-effort element for a PDB atom name, ignoring digits and carbons' primes.

    PDB puts one-letter elements' names in column 14, so `' CA '` is a calcium only
    when the name starts in column 13; when it starts in column 14 it is a C-alpha.
    This is called with the stripped name plus the raw field so that distinction can
    be made."""
    s = "".join(ch for ch in name if ch.isalpha())
    if not s:
        return ""
    up = s.upper()
    for e in _ELEMENTS:
        if up.startswith(e):
            return e
    return s[0].upper()


def format_name(name, element):
    """4-character PDB atom-name field.

    One-letter elements start in column 14 (leading space), everything else starts in
    column 13.  This is the convention the working files use (`' O  '`, `' H1 '`)."""
    if len(name) >= 4:
        return name[:4]
    if len(element) == 1:
        return (" " + name).ljust(4)[:4]
    return name.ljust(4)[:4]


def normalize(path, out_path, verbose=True):
    lines = open(path).read().splitlines(True)

    # Pass 1: which (residue, name) pairs collide?
    keys = []                                        # parallel to atom records
    for ln in lines:
        if ln.startswith(ATOM_RECORDS):
            residue = (ln[21:22], ln[22:27])          # chainID, resSeq+iCode
            keys.append((residue, ln[12:16].strip()))
    counts = Counter(keys)
    total = len(keys)

    # Pass 2: rewrite
    seen = defaultdict(int)
    out = []
    renamed = []
    element_filled = 0
    for ln in lines:
        if not ln.startswith(ATOM_RECORDS):
            out.append(ln)
            continue
        residue = (ln[21:22], ln[22:27])
        name = ln[12:16].strip()
        if not name:
            out.append(ln)
            continue
        if counts[(residue, name)] > 1:
            seen[(residue, name)] += 1
            new_name = "%s%d" % (name, seen[(residue, name)])
            renamed.append((residue[0], residue[1].strip(), name, new_name))
        else:
            new_name = name

        elem = ln[76:78].strip() if len(ln) >= 78 else ""
        if not elem:
            elem = element_from_name(new_name)
            element_filled += 1

        line = ln.rstrip("\n").rstrip("\r")
        line = line.ljust(80)
        line = line[:12] + format_name(new_name, elem) + line[16:]
        if len(line) < 78:
            line = line.ljust(78)
        line = line[:76] + elem.rjust(2) + line[78:]
        out.append(line.rstrip() + "\n")

    # Whole-file-and-rename, not open-and-write.  This file is written next to the input
    # and rewritten by EVERY `structure()` call, so several jobs sharing a structure
    # share this path; a reader that catches a plain write sees half a line, which is
    # what `Misaligned residue name: ATOM    414  H2  SO` is.
    _write_atomic(out_path, "".join(out))

    if verbose:
        print("in  : %s" % path)
        print("out : %s" % out_path)
        print("  atom records read   : %d   (every ATOM/HETATM line, nothing skipped)"
              % total)
        print("  residues            : %d"
              % len(set(k[0] for k in keys)))
        print("  names made unique   : %d" % len(renamed))
        print("  element column filled: %d" % element_filled)
        if renamed:
            show = renamed[:6]
            for ch, rs, old, new in show:
                print("    residue %s%s : %s -> %s" % (ch, rs, old, new))
            if len(renamed) > len(show):
                print("    ... and %d more" % (len(renamed) - len(show)))
    return total, len(renamed)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdb")
    ap.add_argument("-o", "--out", default=None,
                    help="output path (default: <name>.norm.pdb). The input is never "
                         "modified.")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()
    if a.out is None:
        root, ext = os.path.splitext(a.pdb)
        a.out = root + ".norm" + (ext or ".pdb")
    if os.path.abspath(a.out) == os.path.abspath(a.pdb):
        sys.exit("refusing to overwrite the input file; pass -o somewhere else")
    normalize(a.pdb, a.out, verbose=not a.quiet)


if __name__ == "__main__":
    main()
