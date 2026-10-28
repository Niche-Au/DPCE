"""Load a structure without silently losing atoms.

`PDBFile` keys atoms by name inside a residue and drops the second of any pair that
shares one.  A 1296-atom ice file whose hydrogens are both called `H` therefore arrives
as 864 atoms -- 432 waters each missing a hydrogen -- with one warning line and no
error, and every quantity computed afterwards is wrong while looking healthy.

Refusing such a file would be safe but useless: the file is a perfectly ordinary PDB and
the person who ran it has no way to know why we said no.  So the structure is normalised
first (`normalize_pdb.py`), which renames colliding atoms generically -- `H`,`H` becomes
`H1`,`H2`, `C`,`C`,`C` becomes `C1`,`C2`,`C3`, nothing chemistry-specific -- and then the
atom count is checked against the file's own ATOM count.  A mismatch at that point is a
bug in this code, not in the input, so it raises.

The caller's file is never modified: normalisation writes next to it (or into `workdir`).
"""
import os
import sys

from openmm.app import PDBFile

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from normalize_pdb import normalize as _normalize        # noqa: E402

ATOM_RECORDS = ("ATOM", "HETATM")


def count_atoms_in_file(path):
    """Every ATOM/HETATM line, counted from the file itself."""
    n = 0
    with open(path) as f:
        for line in f:
            if line.startswith(ATOM_RECORDS):
                n += 1
    return n


def count_blank_elements(path):
    """ATOM/HETATM lines whose element field (columns 77-78) is empty.

    MDAnalysis' PDBWriter and many embedding tools leave that column blank while writing
    unique atom names.  OpenMM guesses the element from the atom name, so the file loads
    fine -- but the export reads the element from the column itself and refuses
    ("the structure has elements the model does not: ['']").  Counting it here makes the
    normaliser trigger on files that do not lose atoms.
    """
    n = 0
    with open(path) as f:
        for line in f:
            if line.startswith(ATOM_RECORDS) and not line[76:78].strip():
                n += 1
    return n


def normalize_to(path, workdir=None, quiet=True):
    """Normalise `path` into a sibling file and return that path.

    Returns the original path unchanged when the file already loads correctly, so the
    common case has no side effects at all.  Idempotent."""
    from openmm.app import PDBFile as _PDB
    import warnings
    want = count_atoms_in_file(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = _PDB(path).topology.getNumAtoms()
    if got == want and count_blank_elements(path) == 0:
        return path
    if workdir:
        os.makedirs(workdir, exist_ok=True)
        root = os.path.join(workdir, os.path.basename(path))
    else:
        root = path
    stem, ext = os.path.splitext(root)
    out = stem + ".norm" + (ext or ".pdb")
    _normalize(path, out, verbose=not quiet)
    return out


def load_pdb(path, workdir=None, quiet=True):
    """-> (PDBFile, natoms_in_file).  Never returns fewer atoms than the file has."""
    want = count_atoms_in_file(path)
    use = normalize_to(path, workdir=workdir, quiet=quiet)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pdb = PDBFile(use)
    got = pdb.topology.getNumAtoms()
    if got != want:
        raise RuntimeError(
            "the structure loaded as %d atoms but the file has %d ATOM lines. "
            "Normalisation ran and did not close the gap, so this is a bug in the "
            "reader path, not in the input -- refusing rather than simulating a "
            "different system than the one on disk. (file: %s)" % (got, want, path))
    if use != path and not quiet:
        print("  [pdb] %s -> normalised copy %s (%d atoms)"
              % (os.path.basename(path), os.path.basename(use), got))
    return pdb, want
