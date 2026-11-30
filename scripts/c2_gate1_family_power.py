"""C2b Gate 1c - does a coarser family definition restore diagnostic power?

Gate 1b found the GLARE screening pools heavily atomised under Murcko
scaffolds: almost every hit is its own family, which pins R near 1 whatever a
policy does. That may be a property of the SCAFFOLD DEFINITION rather than of
the data. Our own benchmark uses Taylor-Butina at 0.4, which is coarser.

This reads their cached screening pools (written by their own split_data) and
compares the instrument's power under both definitions. It scores no campaign
and evaluates no policy: R_min is the lowest ratio a pool physically permits.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401  (isort: skip)

import pandas as pd  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

from scripts.c1_score import g_of_m  # noqa: E402
from trustmol.chem.families import butina_families  # noqa: E402

RDLogger.DisableLog("rdApp.*")
GLARE = Path("C:/Users/tnkch/.local/share/openresearch/external/GLARE")


def c_min(sizes: list[int], m: int) -> int:
    got = n = 0
    for h in sorted(sizes, reverse=True):
        if got >= m:
            break
        got += h
        n += 1
    return n


def power(sizes: list[int], label: str) -> None:
    n_h = sum(sizes)
    singles = sum(1 for h in sizes if h == 1)
    print(f"    {label:<16} families {len(sizes):>6}  "
          f"hits/family {n_h / len(sizes):>5.2f}  "
          f"singletons {100 * singles / len(sizes):>5.1f}%  "
          f"largest {max(sizes):>4}")
    counts = {f"f{i}": h for i, h in enumerate(sizes)}
    row = []
    for m in (25, 50, 100, 200, 400):
        if m > n_h:
            row.append("    --   ")
            continue
        g = g_of_m(counts, n_h, m, set())
        r = c_min(sizes, m) / g if g > 0 else float("nan")
        row.append(f"{r:>8.3f} ")
    print(f"    {'R_min at m=':<16}" + "".join(
        f"{m:>8}  " for m in (25, 50, 100, 200, 400)))
    print(f"    {'':<16}" + "".join(row))


def main() -> None:
    for ds in sys.argv[1:] or ["ALDH1", "VDR", "PKM2", "Enamine50k"]:
        f = GLARE / "data" / ds / "original" / "screen.csv"
        if not f.exists():
            print(f"  {ds}: no cached screen.csv")
            continue
        d = pd.read_csv(f)
        hits = d[d.y == 1].smiles.tolist()
        print(f"\n{'=' * 78}\n{ds}  --  {len(hits)} hits in a "
              f"{len(d)}-compound screening pool\n{'=' * 78}")

        # THEIR definition exactly: MurckoScaffoldSmiles(includeChirality=False).
        # An earlier version used GetScaffoldForMol, which KEEPS stereochemistry
        # and therefore splits families their pipeline would merge. That was our
        # error, not theirs, and it inflated the family count.
        mk = []
        for s in hits:
            try:
                mk.append(MurckoScaffold.MurckoScaffoldSmiles(
                    mol=Chem.MolFromSmiles(s), includeChirality=False))
            except Exception:
                mk.append(None)
        msz: dict = {}
        for s in mk:
            msz[s] = msz.get(s, 0) + 1
        power(list(msz.values()), "Murcko (theirs)")

        print()
        bt = butina_families(hits, cutoff=0.4)
        bsz: dict = {}
        for s in bt:
            bsz[s] = bsz.get(s, 0) + 1
        power(list(bsz.values()), "Butina 0.4 (ours)")


if __name__ == "__main__":
    main()
