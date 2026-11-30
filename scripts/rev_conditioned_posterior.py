"""Does the synthetic negative control survive a conditioned GP posterior?

Section 4.1 builds its synthetic surrogate from a calibrated FORWARD residual
law, mu_i = y_i + phi*s_y*(...) with sigma_i = phi*s_y held constant, and says
so explicitly: "rather than a conditioned posterior". That invites the obvious
objection, since a real GP returns a conditioned posterior whose sigma varies
per candidate. This script answers it from artifacts/e7_conditioned.csv, which
reran the same 7x5 grid against a conditioned posterior.

The two arms are only comparable if they share a reference, so the script
GATES on that: the real-GP rows of the conditioned run must reproduce the
published reference in artifacts/rev/e7_three_policy_grid.csv exactly. Mean
greedy and Prob. greedy do. ecov does NOT (its conditioned run reaches 44.03
hits over 4.43 families against the published 33.67 over 8.42), so ecov is
reported as excluded rather than quietly averaged in.

Run: uv run --locked python scripts/rev_conditioned_posterior.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

GATED = ("greedy_mu", "pgreedy")
EXCLUDED = ("ecov_l4",)
NICE = {"greedy_mu": "Mean greedy", "pgreedy": "Prob. greedy", "ecov_l4": "ecov (lambda=4)"}
TOL = 1e-3


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    pub = pd.read_csv(ROOT / "artifacts" / "rev" / "e7_three_policy_grid.csv")
    con = pd.read_csv(ROOT / "artifacts" / "e7_conditioned.csv")
    con = con[con["exp"] > 0].copy()
    return pub, con


def gate(pub: pd.DataFrame, con: pd.DataFrame) -> None:
    """Refuse to report anything unless the shared reference reproduces."""
    print("GATE: real-GP reference, published grid vs conditioned run")
    ok = True
    for pol in GATED + EXCLUDED:
        p = pub[(pub.real_gp) & (pub.policy == pol)].iloc[0]
        c = con[(con.real_gp) & (con.policy == pol)]
        got = (c["hits"].mean(), c["families"].mean(), c["exp"].mean())
        want = (p.hits, p.C, p.g)
        match = all(abs(a - b) < TOL for a, b in zip(got, want))
        verdict = "match" if match else "DIFFERS -> excluded"
        print("  %-16s published %7.3f/%6.3f/%6.3f   run %7.3f/%6.3f/%6.3f   %s"
              % (NICE[pol], want[0], want[1], want[2], got[0], got[1], got[2], verdict))
        if pol in GATED and not match:
            ok = False
    if not ok:
        raise SystemExit("GATE FAILED: a gated policy's reference moved; not reporting.")
    print("  gate passed for %s\n" % ", ".join(NICE[p] for p in GATED))


def report(pub: pd.DataFrame, con: pd.DataFrame) -> None:
    syn = con[~con.real_gp]
    cells = syn.groupby(["policy", "phi", "rho"]).agg(C=("families", "mean"), g=("exp", "mean"))
    cells["R"] = cells["C"] / cells["g"]

    print("Conditioned-posterior synthetic arm, ratio of means per grid cell")
    print("%-14s %8s %8s %7s   %-18s %s"
          % ("policy", "min R", "max R", "cells", "forward law (pub.)", "real GP"))
    print("-" * 82)
    out = {}
    for pol in GATED:
        r = cells.loc[pol, "R"]
        f = pub[(~pub.real_gp) & (pub.policy == pol)]["R"]
        ref = pub[(pub.real_gp) & (pub.policy == pol)].iloc[0].R
        out[pol] = (r.min(), r.max(), len(r))
        print("%-14s %8.3f %8.3f %7d   [%.3f, %.3f]     %.3f"
              % (NICE[pol], r.min(), r.max(), len(r), f.min(), f.max(), ref))

    a, b = cells.loc[GATED[0], "R"], cells.loc[GATED[1], "R"]
    print()
    print("Under the forward law sigma_i is constant, so Prob. greedy is a monotone")
    print("transform of Mean greedy and the two are identical in every cell. Once the")
    print("posterior is conditioned, sigma varies and they separate:")
    print("  max |Mean greedy - Prob. greedy| over %d cells = %.4f" % (len(a), (a - b).abs().max()))
    print()
    lo = min(v[0] for v in out.values())
    print("LOWEST R anywhere in the conditioned grid (%d cells, both rules): %.3f"
          % (sum(v[2] for v in out.values()), lo))
    print("Real GP, matched tau_seed: %.3f (Mean greedy), %.3f (Prob. greedy)"
          % (pub[(pub.real_gp) & (pub.policy == "greedy_mu")].iloc[0].R,
             pub[(pub.real_gp) & (pub.policy == "pgreedy")].iloc[0].R))
    print()
    print("Excluded: %s (reference differs; see gate above)"
          % ", ".join(NICE[p] for p in EXCLUDED))


def main() -> None:
    pub, con = load()
    gate(pub, con)
    report(pub, con)


if __name__ == "__main__":
    main()
