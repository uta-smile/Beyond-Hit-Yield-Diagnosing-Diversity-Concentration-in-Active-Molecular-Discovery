"""Audit GLARE confirmatory (n=4 seeds 1-4) vs pooled (n=5 seeds 0-4) and early-round ALDH1 trajectories, plus PKM2/VDR/Enamine50k power summary."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from scripts.c1_score import g_of_m  # noqa: E402

GLARE_OUT = Path(r"C:\Users\tnkch\.local\share\openresearch\external\GLARE\c2_out")
REV_DIR = ROOT / "artifacts" / "rev"


def paired_t_ci(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    n = len(x)
    m = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return m, m - crit * se, m + crit * se


def summarize_subset(df: pd.DataFrame, seeds: list[int], tag: str) -> tuple[list[dict], list[dict]]:
    sub = df[df["seed"].isin(seeds)].copy()
    arm_rows = []
    for fam in ("murcko", "butina"):
        sf = sub[sub["famdef"] == fam]
        for arm in ("random", "greedy", "grpo"):
            sa = sf[sf["arm"] == arm].sort_values("seed")
            r_mor = paired_t_ci(sa["R"].to_numpy())
            a_ci = paired_t_ci(sa["A"].to_numpy())
            m_ci = paired_t_ci(sa["m"].to_numpy())
            c_ci = paired_t_ci(sa["C"].to_numpy())
            r_rom = float(sa["C"].mean() / sa["g"].mean())
            arm_rows.append(
                {
                    "subset": tag,
                    "n_seeds": len(seeds),
                    "famdef": fam,
                    "arm": arm,
                    "hits_mean": m_ci[0],
                    "C_mean": c_ci[0],
                    "g_mean": float(sa["g"].mean()),
                    "R_mor": r_mor[0],
                    "R_mor_lo": r_mor[1],
                    "R_mor_hi": r_mor[2],
                    "R_rom": r_rom,
                    "A_mean": a_ci[0],
                    "A_lo": a_ci[1],
                    "A_hi": a_ci[2],
                    "R_min_mean": float(sa["R_min"].mean()),
                }
            )
    con_rows = []
    for fam in ("murcko", "butina"):
        sf = sub[sub["famdef"] == fam]
        piv = sf.pivot(index="seed", columns="arm", values=["C", "g", "A", "R", "m"])
        for a, b, label in (("grpo", "greedy", "GLARE - Greedy"),
                            ("grpo", "random", "GLARE - Random"),
                            ("greedy", "random", "Greedy - Random")):
            dc = paired_t_ci((piv[("C", a)] - piv[("C", b)]).to_numpy())
            dg = paired_t_ci((piv[("g", a)] - piv[("g", b)]).to_numpy())
            da = paired_t_ci((piv[("A", a)] - piv[("A", b)]).to_numpy())
            dr = paired_t_ci((piv[("R", a)] - piv[("R", b)]).to_numpy())
            dm = paired_t_ci((piv[("m", a)] - piv[("m", b)]).to_numpy())
            con_rows.append(
                {
                    "subset": tag,
                    "n_seeds": len(seeds),
                    "famdef": fam,
                    "contrast": label,
                    "dHits": dm[0],
                    "dC": dc[0], "dC_lo": dc[1], "dC_hi": dc[2],
                    "dg": dg[0], "dg_lo": dg[1], "dg_hi": dg[2],
                    "dA": da[0], "dA_lo": da[1], "dA_hi": da[2],
                    "dR": dr[0], "dR_lo": dr[1], "dR_hi": dr[2],
                }
            )
    return arm_rows, con_rows


def inspect_json_trajectories() -> pd.DataFrame:
    rows = []
    for seed in range(5):
        for arm in ("random", "greedy", "grpo"):
            p = GLARE_OUT / f"ALDH1_{arm}_s{seed}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            rounds = d.get("rounds", [])
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "n_rounds": len(rounds),
                    "seed_hits_json": d.get("seed_hits", None),
                    "total_acq_hits": d.get("acq_hits", None),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "artifacts" / "c2" / "c2_aldh1_summary.csv")
    a4, c4 = summarize_subset(df, [1, 2, 3, 4], "confirmatory_n4")
    a5, c5 = summarize_subset(df, [0, 1, 2, 3, 4], "pooled_n5")
    pd.DataFrame(a4 + a5).to_csv(REV_DIR / "glare_arms_summary.csv", index=False)
    pd.DataFrame(c4 + c5).to_csv(REV_DIR / "glare_contrasts_summary.csv", index=False)
    print("=== GLARE ARMS ===")
    print(pd.DataFrame(a4 + a5).round(3).to_string(index=False))
    print("\n=== GLARE CONTRASTS ===")
    print(pd.DataFrame(c4 + c5).round(3).to_string(index=False))

    jdf = inspect_json_trajectories()
    jdf.to_csv(REV_DIR / "glare_json_check.csv", index=False)
    print("\n=== GLARE JSON CHECK ===")
    print(jdf.to_string(index=False))


if __name__ == "__main__":
    main()
