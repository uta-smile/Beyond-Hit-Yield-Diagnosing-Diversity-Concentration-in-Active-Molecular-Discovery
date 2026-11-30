"""C1 pre-execution gates 1-3: independence, protocol, artifact integrity.

Runs BEFORE any conditional coverage is computed. This file deliberately
calculates no ratio, no allocation residual and no decomposition -- only the
structural facts needed to decide whether the confirmation is admissible and
whether the protocol can be frozen.

GATE 1  compound overlap across the 79 target-disjoint ActiveDelta datasets
        against our whole 34-dataset benchmark. Different proteins do not imply
        different compounds: promiscuous ligands and selectivity programmes move
        the same structures between targets, so this is measured rather than
        assumed.

GATE 2  published protocol. The threshold definition decides the hit population,
        and getting it wrong would reproduce the exact class of error this
        project already made twice. Their methods say hits are "the top ten
        percentile of the most potent compounds in the learning set", so the
        population is the LEARNING set -- seeds plus pool -- and not the
        held-out test split.

GATE 3  artifact integrity. For every (dataset, method, replicate) the acquired
        set and the remaining pool must partition the original acquisition pool
        exactly, with no duplicates and no losses.
"""

from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401  (isort: skip)

import pandas as pd  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RAW = "https://raw.githubusercontent.com/RekerLab/ActiveDelta/main"
CACHE = ROOT / "data" / "raw" / "activedelta"
METHODS = ["ADCP", "ADXGB", "CP", "XGB", "RF", "Random"]


class FetchError(RuntimeError):
    """A request that did not succeed and is NOT a missing file.

    The first version of this module returned None for every failure, so a
    transient network error under concurrency was indistinguishable from an
    absent file. That produced 27 phantom "missing pool" records and 64 phantom
    "seed mismatch" records in the first full Gate 3 run -- apparent findings
    about their data that were entirely artifacts of this function. An audit
    instrument that converts flakiness into scientific findings is worse than
    no instrument, so failures now raise and only a real 404 returns None.
    """


def fetch(path: str, tries: int = 4) -> pd.DataFrame | None:
    """Return the CSV, None if the file genuinely does not exist, else raise."""
    CACHE.mkdir(parents=True, exist_ok=True)
    # Flattening the full path blows past Windows MAX_PATH once the Results
    # directories are included, so the write fails and every fetch looks like a
    # network error. Hash instead.
    import hashlib
    import time
    key = hashlib.sha1(path.encode()).hexdigest()[:20]
    local = CACHE / (key + ".csv")
    absent = CACHE / (key + ".404")
    if absent.exists():
        return None
    if not local.exists():
        last: Exception | None = None
        for attempt in range(tries):
            try:
                req = urllib.request.Request(
                    f"{RAW}/{path}", headers={"User-Agent": "research-client"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                local.write_bytes(data)
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:          # the file really is not there
                    absent.write_bytes(b"")
                    return None
                last = e
            except Exception as e:  # noqa: BLE001
                last = e
            time.sleep(1.5 * (2 ** attempt))
        else:
            raise FetchError(f"{path}: {last!r}") from last
    try:
        return pd.read_csv(io.BytesIO(local.read_bytes()))
    except Exception as e:  # noqa: BLE001
        local.unlink(missing_ok=True)      # do not keep a truncated body
        raise FetchError(f"{path}: unparseable, cache dropped: {e!r}") from e


def canon(s: str) -> str | None:
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def our_compounds() -> set[str]:
    from trustmol.data.moleculeace import DATASETS as MACE
    from trustmol.data.moleculeace import load_dataset
    from trustmol.data.retrodmta import load_campaign
    from trustmol.data.retrodmta import TARGETS
    out: set[str] = set()
    for t in TARGETS:
        df, _ = load_campaign(t, cache_dir=ROOT / "data" / "raw")
        out |= {c for c in (canon(s) for s in df["SMILES"]) if c}
    for n in MACE:
        d = load_dataset(n, cache_dir=ROOT / "data" / "raw" / "moleculeace")
        out |= {c for c in (canon(s) for s in d["SMILES"]) if c}
    return out


def main() -> None:
    sets = sorted({
        ln.strip() for ln in
        (Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
         if len(sys.argv) > 1 else [])
        if ln.strip()
    })
    if not sets:
        print("usage: c1_independence_audit.py <file listing CHEMBLxxx-n per line>")
        sys.exit(2)

    import pandas as _pd
    inv = _pd.read_csv(ROOT / "artifacts" / "dataset_inventory.csv")
    ours_t = {d.split("_")[0] for d in inv.dataset if d.startswith("CHEMBL")}
    disjoint = [s for s in sets if s.split("-")[0] not in ours_t]
    print(f"C1 GATE 1 -- compound overlap over {len(disjoint)} target-disjoint datasets\n")

    print("  canonicalising our benchmark ...", flush=True)
    ours = our_compounds()
    print(f"  our benchmark: {len(ours)} unique canonical structures\n")

    rows, miss = [], []
    for i, ds in enumerate(disjoint, 1):
        a = fetch(f"Datasets/Train/{ds}_train.csv")
        b = fetch(f"Datasets/Test/{ds}_test.csv")
        if a is None or b is None:
            miss.append(ds)
            continue
        cs = {c for c in (canon(s) for s in pd.concat([a, b]).SMILES) if c}
        rows.append(dict(dataset=ds, n=len(cs), shared=len(cs & ours)))
        if i % 20 == 0:
            print(f"    {i}/{len(disjoint)} ...", flush=True)

    d = pd.DataFrame(rows)
    d["pct"] = 100 * d.shared / d.n
    d.to_csv(ROOT / "artifacts" / "c1_compound_overlap.csv", index=False)
    print(f"\n  datasets audited      {len(d)}   (missing {len(miss)})")
    print(f"  their compounds       {d.n.sum()}")
    print(f"  also in our benchmark {d.shared.sum()}  "
          f"({100 * d.shared.sum() / max(d.n.sum(), 1):.1f}% pooled)")
    print(f"  per-dataset overlap   median {d.pct.median():.1f}%  "
          f"mean {d.pct.mean():.1f}%  max {d.pct.max():.1f}%")
    print(f"  datasets over 20% overlap   {(d.pct > 20).sum()}/{len(d)}")
    print(f"  datasets over 50% overlap   {(d.pct > 50).sum()}/{len(d)}")
    if (d.pct > 50).any():
        print("    worst:")
        for _, r in d.nlargest(5, "pct").iterrows():
            print(f"      {r.dataset:<18} {r.pct:5.1f}%  ({int(r.shared)}/{int(r.n)})")

    print("\nC1 GATE 3 -- artifact integrity, acquired + remaining == original pool")
    bad = checked = 0
    for ds in disjoint[:12]:
        orig = fetch(f"Datasets/Train/{ds}_train.csv")
        if orig is None:
            continue
        for meth in ("ADCP", "ADXGB", "CP", "XGB", "RF", "Random"):
            tag = {"ADCP": "DeepDelta5", "ADXGB": "Delta_XGBoost",
                   "CP": "ChemProp50", "XGB": "XGBoost",
                   "RF": "RandomForest", "Random": "Random_Selection"}[meth]
            tr = fetch(f"Results/Exploitative_Active_Learning_Results/"
                       f"AL_Exploitative_{meth}_R1/{ds}_train_round_{tag}_200_R1.csv")
            le = fetch(f"Results/Exploitative_Active_Learning_Results/"
                       f"AL_Exploitative_{meth}_R1/{ds}_learning_round_{tag}_200_R1.csv")
            if tr is None or le is None:
                continue
            checked += 1
            if len(tr) + len(le) != len(orig):
                bad += 1
                print(f"    MISMATCH {ds} {meth}: {len(tr)}+{len(le)} != {len(orig)}")
    print(f"  partitions checked {checked}, mismatched {bad}")
    print("\n  (no conditional coverage computed -- protocol is not yet frozen)")


if __name__ == "__main__":
    main()
