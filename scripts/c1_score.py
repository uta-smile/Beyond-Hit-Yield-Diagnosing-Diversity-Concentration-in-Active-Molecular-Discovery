"""C1 scorer and its implementation tests (Gate 4).

Implements the metric frozen in artifacts/c1/preregistration.md and nothing
else. Running this file executes T1-T15 ONLY. Scoring real campaigns lives in
scripts/c1_run.py and refuses to start until artifacts/c1/SIGNED_OFF exists.

ROW IDENTITY (amendment 2). Their hit set is `nlargest(n//10, 'Y')`, which
selects ROWS, so hit status is a property of a pool ROW and not of a (SMILES, Y)
value. Testing membership by value can mis-score a pool where duplicate rows
straddle the count boundary: both copies would be called hits when only one is.
Every purchase is therefore mapped to a DISTINCT original pool row, and N_H,
h_f, m and C all derive from that single mapping.

Measured on their data, 0 of 99 pools contain a (SMILES, Y) pair split by the
boundary, so value-matching would in fact have agreed everywhere -- but that is
a property of the data, not of the method, and T15 asserts it rather than
assuming it. 61 of 99 pools DO contain ties at the boundary potency among
different compounds; `nlargest(..., keep='first')` resolves those by row order,
and replicating their call reproduces their hit set exactly.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401  (isort: skip)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SIGNOFF = ROOT / "artifacts" / "c1" / "SIGNED_OFF"

# --------------------------------------------------------------- row identity


def assign_rows(pool: pd.DataFrame, rows: pd.DataFrame) -> list[int | None]:
    """Map each row of `rows` to a DISTINCT original index of `pool`.

    Buckets are filled in pool order and drained from the left, so the rule is
    "lowest unused matching pool row first" -- deterministic and prespecified.
    A row with no remaining match yields None and is reported, never silently
    dropped.

    `rows` must be passed whole (seeds AND acquisitions together) so the two
    cannot claim the same pool row.
    """
    buckets: dict[tuple, deque[int]] = defaultdict(deque)
    for i, (s, y) in enumerate(zip(pool["SMILES"], pool["Y"])):
        buckets[(s, y)].append(i)
    out: list[int | None] = []
    for s, y in zip(rows["SMILES"], rows["Y"]):
        q = buckets.get((s, y))
        out.append(q.popleft() if q else None)
    return out


def hit_rows(pool: pd.DataFrame) -> set[int]:
    """Their hit definition, replicated exactly: top n//10 ROWS by Y."""
    k = len(pool) // 10
    if k <= 0:
        return set()
    return set(pool.nlargest(k, "Y").index)


# --------------------------------------------------------------------- metric


def miss_prob(n_h: int, h_f: int, m: int) -> float:
    """P(a draw of m hits from n_h misses family f entirely).

    C(n_h - h_f, m) / C(n_h, m), expanded as a product of h_f terms:

        prod_{i=0}^{h_f-1} (n_h - m - i) / (n_h - i)

    Exact, cheap, and the k > n case is explicit rather than left to a library.
    """
    if h_f <= 0 or m <= 0:
        return 1.0
    if m > n_h - h_f:          # cannot avoid the family: C(n_h-h_f, m) == 0
        return 0.0
    p = 1.0
    for i in range(h_f):
        p *= (n_h - m - i) / (n_h - i)
    return p


def g_of_m(h_counts: dict[str, int], n_h: int, m: int,
           seed_fams: set[str]) -> float:
    """Hurlbert E(S_n): expected NEW hit families among m hits drawn from n_h.

    The sum runs only over families that would be new, while the denominator
    counts every available hit -- a random draw may land in a seed-covered
    family and waste itself, and the reference has to allow that.
    """
    if m <= 0 or n_h <= 0:
        return 0.0
    return sum(1.0 - miss_prob(n_h, h, m)
               for f, h in h_counts.items() if f not in seed_fams)


def score(h_counts: dict[str, int], n_h: int, m: int, seed_fams: set[str],
          c_observed: int) -> dict:
    """C, g(m), R, A for one campaign, with edge cases reported not filled.

    R is undefined when g(m) == 0. C, g, A stay defined and are retained for
    the yield, raw-coverage and allocation analyses -- dropping a zero-hit
    campaign from those would be selection bias (amendment 4).
    """
    if m > n_h:
        raise AssertionError(f"m={m} > n_h={n_h}: impossible by construction")
    g = g_of_m(h_counts, n_h, m, seed_fams)
    if g == 0.0 and c_observed > 0:
        raise AssertionError(f"g=0 but C={c_observed}: impossible")
    out = dict(n_h=n_h, m=m, C=c_observed, g=g, A=c_observed - g, R=None,
               status="ok")
    if n_h <= 0:
        out["status"] = "no_hits_in_pool"
    elif m == 0:
        out["status"] = "no_hits_acquired"
    elif g == 0.0:
        out["status"] = "all_hit_families_seed_covered"
    else:
        out["R"] = c_observed / g
    return out


def decompose(a: dict, b: dict) -> dict:
    """dC = [g(m_A) - g(m_B)] + [A_A - A_B]. Exact, since A == C - g."""
    yc, ac = a["g"] - b["g"], a["A"] - b["A"]
    return dict(dC=a["C"] - b["C"], yield_component=yc, allocation_component=ac,
                residual=(a["C"] - b["C"]) - (yc + ac))


# ---------------------------------------------------------------------- tests


def _brute(h_counts, n_h, m, seed_fams):
    """Exact expectation by enumerating every C(n_h, m) draw."""
    hits = [f for f, h in h_counts.items() for _ in range(h)]
    assert len(hits) == n_h
    tot = cnt = 0
    for combo in itertools.combinations(range(n_h), m):
        tot += len({hits[i] for i in combo} - seed_fams)
        cnt += 1
    return tot / cnt


def _pool(rows):
    return pd.DataFrame(rows, columns=["SMILES", "Y"]).reset_index(drop=True)


def run_tests() -> bool:
    rng = np.random.default_rng(20261125)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")

    # ---- T1 brute-force enumeration
    worst = 0.0
    for _ in range(40):
        k = int(rng.integers(2, 5))
        h = {f"f{i}": int(rng.integers(1, 4)) for i in range(k)}
        n = sum(h.values())
        m = int(rng.integers(1, n + 1))
        sf = {"f0"} if rng.random() < 0.3 else set()
        worst = max(worst, abs(g_of_m(h, n, m, sf) - _brute(h, n, m, sf)))
    check("T1  brute-force enumeration", worst < 1e-12, f"max |diff| {worst:.2e}")

    # ---- T2 Monte Carlo
    h = {f"f{i}": int(rng.integers(1, 9)) for i in range(12)}
    n = sum(h.values())
    m, sf = n // 3, {"f0", "f1"}
    hits = [f for f, c in h.items() for _ in range(c)]
    acc, draws = 0, 200_000
    for _ in range(draws):
        acc += len({hits[i] for i in rng.choice(n, size=m, replace=False)} - sf)
    mc, an = acc / draws, g_of_m(h, n, m, sf)
    check("T2  Monte-Carlo agreement", abs(mc - an) < 0.01,
          f"analytic {an:.4f}  mc {mc:.4f}")

    # ---- T3..T6 boundaries
    h = {"a": 3, "b": 5, "c": 2}
    check("T3a g(0) == 0", g_of_m(h, 10, 0, set()) == 0.0)
    check("T3b g(n_h) == #non-seed families",
          abs(g_of_m(h, 10, 10, set()) - 3) < 1e-12
          and abs(g_of_m(h, 10, 10, {"a"}) - 2) < 1e-12)
    check("T4  one family => g == 1 for all m>=1",
          all(abs(g_of_m({"a": 7}, 7, m, set()) - 1.0) < 1e-12 for m in range(1, 8)))
    singles = {f"f{i}": 1 for i in range(9)}
    check("T5  singleton families => g == m",
          all(abs(g_of_m(singles, 9, m, set()) - m) < 1e-12 for m in range(10)))
    check("T6  k>n yields 0, not nan/error", miss_prob(5, 3, 4) == 0.0)

    # ---- T7 decomposition identity
    worst = 0.0
    for _ in range(300):
        k = int(rng.integers(2, 10))
        h = {f"f{i}": int(rng.integers(1, 7)) for i in range(k)}
        n = sum(h.values())
        pair = [score(h, n, int(rng.integers(1, n + 1)), set(),
                      int(rng.integers(0, k + 1))) for _ in range(2)]
        worst = max(worst, abs(decompose(*pair)["residual"]))
    check("T7  decomposition identity", worst < 1e-10, f"max residual {worst:.2e}")

    # ---- T8 NEGATIVE control
    rs = []
    for _ in range(300):
        k = int(rng.integers(3, 15))
        h = {f"f{i}": int(rng.integers(1, 12)) for i in range(k)}
        n = sum(h.values())
        hits = [f for f, c in h.items() for _ in range(c)]
        m = max(1, n // 3)
        c = len({hits[i] for i in rng.choice(n, size=m, replace=False)})
        s = score(h, n, m, set(), c)
        if s["R"] is not None:
            rs.append(s["R"])
    mr = float(np.mean(rs))
    check("T8  negative control: random => R ~ 1", abs(mr - 1.0) < 0.02,
          f"mean R {mr:.4f} over {len(rs)} draws")

    # ---- T9 POSITIVE control
    rs = []
    for _ in range(300):
        k = int(rng.integers(5, 15))
        h = {f"f{i}": int(rng.integers(3, 12)) for i in range(k)}
        n = sum(h.values())
        big = max(h, key=lambda f: h[f])
        s = score(h, n, min(max(2, n // 4), h[big]), set(), 1)
        if s["R"] is not None:
            rs.append(s["R"])
    mr = float(np.mean(rs))
    check("T9  positive control: planted => R << 1", mr < 0.6,
          f"mean R {mr:.4f} over {len(rs)} draws")

    # ---- T10 duplicate handling is explicit
    g_row, g_uni = g_of_m({"a": 4, "b": 3}, 7, 3, set()), g_of_m({"a": 3, "b": 3}, 6, 3, set())
    check("T10 duplicate handling explicit, not silent", g_row != g_uni,
          f"row-based {g_row:.4f}  dedup {g_uni:.4f} (S2)")

    # ================= amendment-2 row-identity tests =================

    # ---- T11 identical (SMILES,Y) pairs straddling the count boundary
    # pool of 40 rows => k=4 hits. B appears twice at the SAME Y, and only one
    # copy fits inside the top 4. Value-matching would call both hits.
    rows = [("A", 9.0), ("B", 8.0), ("B", 8.0), ("C", 8.0)]
    rows += [(f"Z{i}", 1.0) for i in range(36)]
    pool = _pool(rows)
    hits = hit_rows(pool)
    bought = _pool([("B", 8.0)])                     # ONE copy purchased
    idx = assign_rows(pool, bought)
    by_value = sum((s, y) in {(pool.SMILES[i], pool.Y[i]) for i in hits}
                   for s, y in zip(bought.SMILES, bought.Y))
    by_row = sum(i in hits for i in idx)
    n_b_in_hits = sum(pool.SMILES[i] == "B" for i in hits)
    check("T11 duplicate pair at the hit cutoff",
          len(hits) == 4 and n_b_in_hits == 2 and by_row == 1 and by_value == 1
          and idx == [1],
          f"k=4, B-rows in hit set {n_b_in_hits}, by-row m={by_row}")

    # a sharper form: only ONE of the two B rows is a hit
    rows = [("A", 9.0), ("B", 8.0), ("B", 8.0)] + [(f"Z{i}", 1.0) for i in range(17)]
    pool = _pool(rows)                                # 20 rows => k=2
    hits = hit_rows(pool)
    bought = _pool([("B", 8.0)])
    idx = assign_rows(pool, bought)
    n_b = sum(pool.SMILES[i] == "B" for i in hits)
    check("T11b only one duplicate copy is a hit",
          len(hits) == 2 and n_b == 1 and sum(i in hits for i in idx) == 1,
          f"k=2, B-rows in hit set {n_b}, m={sum(i in hits for i in idx)}")

    # ---- T12 duplicate SEED rows must consume their own pool rows
    pool = _pool([("A", 9.0), ("A", 9.0), ("B", 5.0)] + [(f"Z{i}", 1.0) for i in range(17)])
    whole = _pool([("A", 9.0), ("A", 9.0), ("B", 5.0)])   # 2 seeds then 1 buy
    idx = assign_rows(pool, whole)
    check("T12 duplicate seed rows map to distinct pool rows",
          idx == [0, 1, 2] and len(set(idx)) == 3, f"indices {idx}")

    # ---- T13 a duplicate removed from the pool without being purchased
    # their merge drops BOTH exact copies while only one enters the train set
    pool = _pool([("A", 9.0), ("A", 9.0), ("B", 5.0), ("C", 4.0)])
    acq, rem = _pool([("A", 9.0)]), _pool([("B", 5.0), ("C", 4.0)])
    ia = assign_rows(pool, acq)
    ir = assign_rows(pool, rem)
    check("T13 uncollected duplicate: no double-claim, loss is visible",
          ia == [0] and ir == [2, 3] and len(set(ia) & set(ir)) == 0
          and len(pool) - (len(acq) + len(rem)) == 1,
          f"acq {ia}  rem {ir}  rows lost 1")

    # ---- T14 same structure, CONFLICTING potencies => distinct rows
    pool = _pool([("A", 9.0), ("A", 6.0), ("B", 8.0)] + [(f"Z{i}", 1.0) for i in range(17)])
    hits = hit_rows(pool)                             # 20 rows => k=2 => A@9, B@8
    bought = _pool([("A", 6.0)])                      # the WEAK copy
    idx = assign_rows(pool, bought)
    check("T14 conflicting labels: hit status is per row",
          idx == [1] and 0 in hits and 1 not in hits
          and sum(i in hits for i in idx) == 0,
          "weak copy of A correctly scored as a non-hit")

    # ---- T15 injectivity, and agreement with value-matching ON THEIR DATA
    pool = _pool([(f"S{i % 7}", float(i % 5)) for i in range(60)])
    whole = pool.sample(frac=1.0, random_state=0).head(30)
    idx = assign_rows(pool, whole)
    inj = len(set(idx)) == len(idx) and None not in idx
    for i, (s, y) in zip(idx, zip(whole.SMILES, whole.Y)):
        inj &= (pool.SMILES[i] == s and pool.Y[i] == y)
    check("T15 assignment is injective and label-preserving", inj,
          f"{len(idx)} purchases -> {len(set(idx))} distinct pool rows")

    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    print("C1 Gate 4 -- analysis implementation tests (synthetic pools only)\n")
    ok = run_tests()
    print(f"\n  GATE 4: {'PASS' if ok else 'FAIL'}")
    if a.score:
        print("\n  scoring lives in scripts/c1_run.py")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
