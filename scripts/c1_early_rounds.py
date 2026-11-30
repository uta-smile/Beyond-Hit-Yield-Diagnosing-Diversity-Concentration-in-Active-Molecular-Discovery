"""Slice all 1,422 target-disjoint ActiveDelta campaigns at early budgets B in {20, 40, 60, 100, 200}."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.c1_analyze import boot, clusters, holm, p_vs, paired, ratios  # noqa: E402
from scripts.c1_run import POOLS, REPS, TAG, _campaign_files, datasets_and_clusters  # noqa: E402
from scripts.c1_score import assign_rows, score  # noqa: E402

BUDGETS = (20, 40, 60, 100, 200)
REV_DIR = ROOT / "artifacts" / "rev"


def main() -> None:
    _, disjoint, clus, _ = datasets_and_clusters()
    # Map target identity strictly matching c1_analyze.clusters()
    clus_map = clusters()

    rows = []
    for ds in disjoint:
        d = POOLS.get(ds)
        pool, murcko, hits = d["pool"], d["murcko"], d["hits"]
        for meth in TAG:
            for rep in REPS:
                tr = _campaign_files(ds, meth, rep)
                if tr is None:
                    continue
                idx = assign_rows(pool, tr)
                seed_i = [i for i in idx[:2] if i is not None]
                acq_all = [i for i in idx[2:] if i is not None]
                seed_hit_fams = {murcko[i] for i in seed_i if i in hits}
                avail = hits - set(seed_i)
                n_h = len(avail)
                h_all = Counter(murcko[i] for i in avail)
                for B in BUDGETS:
                    acq_i = acq_all[:B]
                    m = sum(1 for i in acq_i if i in hits)
                    acq_hit_fams = {murcko[i] for i in acq_i if i in hits}
                    s = score(h_all, n_h, m, seed_hit_fams, len(acq_hit_fams - seed_hit_fams))
                    rows.append(
                        {
                            "dataset": ds,
                            "method": meth,
                            "rep": rep,
                            "B": B,
                            "n_pool": len(pool),
                            "pool_frac": B / len(pool),
                            "n_h": n_h,
                            "m": m,
                            "sat": m / n_h if n_h > 0 else np.nan,
                            "C": s["C"],
                            "g": s["g"],
                            "A": s["A"],
                            "R": s["R"],
                            "status": s["status"],
                        }
                    )
        POOLS._c.pop(ds, None)

    df = pd.DataFrame(rows)
    REV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REV_DIR / "c1_early_rounds.csv", index=False)

    srows = []
    for B in BUDGETS:
        sub = df[df["B"] == B]
        ps_conv = {}
        conv_res = {}
        for m_name in ["Random", "CP", "XGB", "RF", "ADCP", "ADXGB"]:
            rr = boot(ratios(sub, m_name, "C", "g"), clus_map)
            conv_res[m_name] = rr
            if m_name in ("CP", "XGB", "RF"):
                ps_conv[m_name] = p_vs(rr["draws"], 1.0)
        hp = holm(ps_conv)
        for m_name in ["Random", "CP", "XGB", "RF", "ADCP", "ADXGB"]:
            rr = conv_res[m_name]
            sub_m = sub[sub["method"] == m_name]
            srows.append(
                {
                    "B": B,
                    "method": m_name,
                    "n_ds": rr["n_ds"],
                    "mean_hits": float(sub_m["m"].mean()),
                    "mean_C": float(sub_m["C"].mean()),
                    "mean_g": float(sub_m["g"].mean()),
                    "mean_sat": float(sub_m["sat"].mean()),
                    "mean_pool_frac": float(sub_m["pool_frac"].mean()),
                    "R": rr["point"],
                    "R_lo": rr["lo"],
                    "R_hi": rr["hi"],
                    "holm_p": hp.get(m_name, np.nan),
                }
            )
    pd.DataFrame(srows).to_csv(REV_DIR / "c1_early_summary.csv", index=False)
    print(pd.DataFrame(srows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
