"""Compute Pareto frontier summary, true-potency oracle, matched-m trajectories, benchmark stratifications, and full 3-policy E7 summary."""

from __future__ import annotations

import os
import sys
from pathlib import Path
import concurrent.futures as cf
import multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.excess_coverage_full import (  # noqa: E402
    clustered_mean_ci,
    clustered_ratio_ci,
    g_of_m,
)
from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.retrodmta import TARGETS  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, _seed_split, run_campaign  # noqa: E402
from trustmol.evaluation.stats import target_map  # noqa: E402
from trustmol.models.surrogate import tanimoto  # noqa: E402
from trustmol.planning.lookahead import LookaheadConfig  # noqa: E402

N_SEEDS = 5
REV_DIR = ROOT / "artifacts" / "rev"


def clustered_mor_ci(df_sub: pd.DataFrame, cl: dict[str, str], n: int = 10000, seed: int = 0):
    """Mean of dataset ratios R_mor = mean_d(mean_s C / mean_s g), protein-clustered CI."""
    per = df_sub.groupby("dataset").agg(fam=("fam", "mean"), exp=("exp", "mean"))
    per = per[per["exp"] > 0]
    vals = (per["fam"] / per["exp"]).to_dict()
    return clustered_mean_ci(pd.Series(vals), cl, n=n, seed=seed)


def compute_pareto_and_strat(cl: dict[str, str]) -> None:
    df = pd.read_csv(ROOT / "artifacts" / "excess_coverage_full.csv")
    names_all = list(TARGETS) + list(MACE)
    bm_map = {t: "RetroDMTA" for t in TARGETS}
    bm_map.update({m: "MoleculeACE" for m in MACE})
    df["benchmark"] = df["dataset"].map(bm_map)

    rnd = df[df["cell"] == "random"].groupby("dataset").agg(
        rf=("fam", "mean"), re=("exp", "mean"), rh=("hits", "mean")
    )

    rows = []
    for cell, g in df.groupby("cell"):
        per = g.groupby("dataset").agg(fam=("fam", "mean"), exp=("exp", "mean"), hits=("hits", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per[["fam", "exp"]], cl, n=10000, seed=0)
        mor_pt, mor_lo, mor_hi = clustered_mor_ci(g, cl, n=10000, seed=1)
        res_ds = g.groupby("dataset")["resid"].mean()
        a_pt, a_lo, a_hi = clustered_mean_ci(res_ds, cl, n=10000, seed=2)

        j = per.join(rnd, how="inner")
        dc = clustered_mean_ci(j["fam"] - j["rf"], cl, n=10000, seed=3)
        dg = clustered_mean_ci(j["exp"] - j["re"], cl, n=10000, seed=4)
        da = clustered_mean_ci((j["fam"] - j["exp"]) - (j["rf"] - j["re"]), cl, n=10000, seed=5)

        rows.append(
            {
                "cell": cell,
                "n_ds": int(per.shape[0]),
                "hits": float(g["hits"].mean()),
                "C": float(per["fam"].mean()),
                "g": float(per["exp"].mean()),
                "R_rom": r_pt,
                "R_rom_lo": r_lo,
                "R_rom_hi": r_hi,
                "R_mor": mor_pt,
                "R_mor_lo": mor_lo,
                "R_mor_hi": mor_hi,
                "A": a_pt,
                "A_lo": a_lo,
                "A_hi": a_hi,
                "dC_vs_rnd": dc[0],
                "dC_lo": dc[1],
                "dC_hi": dc[2],
                "dg_vs_rnd": dg[0],
                "dg_lo": dg[1],
                "dg_hi": dg[2],
                "dA_vs_rnd": da[0],
                "dA_lo": da[1],
                "dA_hi": da[2],
            }
        )
    out = pd.DataFrame(rows).sort_values(["R_rom"], ascending=False)
    out.to_csv(REV_DIR / "pareto_summary.csv", index=False)

    # Stratified MoleculeACE vs RetroDMTA on key cells
    key_cells = [
        "random", "greedy_mu", "tied_e0", "tied_e0.15", "tied_e0.4",
        "ucb_b1", "ucb_b4", "ucb_b8", "thompson", "qpo", "dpp_a0.5",
        "kcover_k1", "plan_sqrt", "plan_indicator",
        "ecov_l0.0", "ecov_l4.0", "ecov_l20.0", "ecov_l100.0",
        "ecovi_l4.0", "ecovj_l4.0",
    ]
    srows = []
    for bm in ("MoleculeACE", "RetroDMTA"):
        sub_bm = df[df["benchmark"] == bm]
        for cell in key_cells:
            g = sub_bm[sub_bm["cell"] == cell]
            if g.empty:
                continue
            per = g.groupby("dataset").agg(fam=("fam", "mean"), exp=("exp", "mean"))
            if bm == "MoleculeACE":
                r_pt, r_lo, r_hi = clustered_ratio_ci(per, cl, n=10000, seed=0)
                mor_pt, mor_lo, mor_hi = clustered_mor_ci(g, cl, n=10000, seed=1)
            else:
                # Only 4 datasets across 4 distinct proteins -> point ratio across 4 datasets
                r_pt = float(per["fam"].mean() / per["exp"].mean())
                mor_pt = float((per["fam"] / per["exp"]).mean())
                r_lo = r_hi = mor_lo = mor_hi = np.nan
            srows.append(
                {
                    "benchmark": bm,
                    "cell": cell,
                    "n_ds": int(per.shape[0]),
                    "hits": float(g["hits"].mean()),
                    "C": float(per["fam"].mean()),
                    "g": float(per["exp"].mean()),
                    "R_rom": r_pt,
                    "R_rom_lo": r_lo,
                    "R_rom_hi": r_hi,
                    "R_mor": mor_pt,
                }
            )
    pd.DataFrame(srows).to_csv(REV_DIR / "benchmark_stratified.csv", index=False)


def _worker_oracle_and_traj(name: str) -> tuple[list[dict], list[dict]]:
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    spec_base = {**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"}
    spec0 = CampaignSpec(**spec_base)
    tau = float(np.quantile(ds.y, spec0.hit_quantile))
    is_hit = ds.y >= tau

    orc_rows = []
    traj_rows = []

    traj_policies = [
        ("random", "random", {}),
        ("greedy_mu", "greedy", {}),
        ("tied_e0", "greedy_tied", {"tied_eps": 0.0}),
        ("tied_e0.15", "greedy_tied", {"tied_eps": 0.15}),
        ("tied_e0.4", "greedy_tied", {"tied_eps": 0.40}),
        ("ucb_b1", "ucb", {"ucb_beta": 1.0}),
        ("ucb_b4", "ucb", {"ucb_beta": 4.0}),
        ("ucb_b8", "ucb", {"ucb_beta": 8.0}),
        ("thompson", "thompson", {}),
        ("plan_sqrt", "lookahead", {"lookahead": LookaheadConfig(objective="set", set_utility="sqrt")}),
        ("plan_indicator", "lookahead", {"lookahead": LookaheadConfig(objective="set", set_utility="indicator")}),
        ("ecov_l4.0", "ecov", {"ecov_lambda": 4.0}),
        ("ecov_cap1000_l4.0", "ecov", {"ecov_lambda": 4.0, "round_candidate_cap": 1000}),
        ("ecov_l20.0", "ecov", {"ecov_lambda": 20.0}),
    ]

    for s in range(N_SEEDS):
        rng = np.random.default_rng(s)
        seed_idx, pool_idx = _seed_split(ds, spec0, rng)
        seed_idx, pool_idx = np.asarray(seed_idx, int), np.asarray(pool_idx, int)
        seed_f = set(ds.families[seed_idx][is_hit[seed_idx]])
        ph = pool_idx[is_hit[pool_idx]]
        c: dict = {}
        for f in ds.families[ph]:
            c[f] = c.get(f, 0) + 1
        hf_new = [v for f, v in c.items() if f not in seed_f]
        n_h = len(ph)

        # True-potency oracle ranked by true potency y among available pool compounds
        order_true = pool_idx[np.argsort(-ds.y[pool_idx])]
        hits_true = order_true[is_hit[order_true]]
        # Map cumulative hits m = 1..min(65, n_h)
        max_m = min(65, len(hits_true))
        seen_orc = set(seed_f)
        for m in range(1, max_m + 1):
            seen_orc.add(ds.families[hits_true[m - 1]])
            c_pot = len(seen_orc - seed_f)
            g_m = g_of_m(hf_new, n_h, m)
            if m in (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60):
                orc_rows.append(
                    {
                        "dataset": name,
                        "benchmark": ds.benchmark,
                        "seed": s,
                        "m": m,
                        "C_pot": c_pot,
                        "g": g_m,
                        "R_pot": (c_pot / g_m) if g_m > 0 else np.nan,
                    }
                )

        # Matched-m potency oracle lookup map for each policy's final hit count
        cum_c_by_m = {}
        seen_orc2 = set(seed_f)
        for m in range(1, len(hits_true) + 1):
            seen_orc2.add(ds.families[hits_true[m - 1]])
            cum_c_by_m[m] = len(seen_orc2 - seed_f)
        cum_c_by_m[0] = 0

        for tag, pol, over in traj_policies:
            sp = CampaignSpec(**{**spec_base, **over})
            recs = run_campaign(ds, pol, sp, s)
            for rr in recs:
                m_r = int(rr["hits_found"])
                c_r = int(rr["families_found"])
                g_r = g_of_m(hf_new, n_h, m_r)
                traj_rows.append(
                    {
                        "dataset": name,
                        "benchmark": ds.benchmark,
                        "cell": tag,
                        "seed": s,
                        "round": int(rr["budget_spent"] // spec0.batch_size),
                        "budget_spent": int(rr["budget_spent"]),
                        "hits": m_r,
                        "C": c_r,
                        "g": g_r,
                        "R": (c_r / g_r) if g_r > 0 else np.nan,
                        "C_pot_matched": cum_c_by_m.get(min(m_r, len(hits_true)), np.nan),
                    }
                )
    return orc_rows, traj_rows


def compute_oracle_and_traj(cl: dict[str, str]) -> None:
    names = list(TARGETS) + list(MACE)
    w = int(os.environ.get("TRUSTMOL_WORKERS", 12))
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"
    all_orc, all_traj = [], []
    with cf.ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
        for o_rows, t_rows in ex.map(_worker_oracle_and_traj, names):
            all_orc.extend(o_rows)
            all_traj.extend(t_rows)

    orc_df = pd.DataFrame(all_orc)
    orc_df.to_csv(REV_DIR / "potency_oracle_raw.csv", index=False)

    # Summarize oracle curve at m in 5..60
    osumm = []
    for m, g in orc_df.groupby("m"):
        per = g.groupby("dataset").agg(fam=("C_pot", "mean"), exp=("g", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per, cl, n=10000, seed=10)
        osumm.append(
            {
                "m": int(m),
                "n_ds": int(per.shape[0]),
                "C_pot": float(per["fam"].mean()),
                "g": float(per["exp"].mean()),
                "R_pot": r_pt,
                "R_pot_lo": r_lo,
                "R_pot_hi": r_hi,
            }
        )
    pd.DataFrame(osumm).to_csv(REV_DIR / "potency_oracle.csv", index=False)

    traj_df = pd.DataFrame(all_traj)
    traj_df.to_csv(REV_DIR / "matched_m_trajectories_raw.csv", index=False)

    # Final round matched-m potency oracle comparison for each policy
    fin = traj_df[traj_df["round"] == traj_df["round"].max()]
    frows = []
    for cell, g in fin.groupby("cell"):
        per = g.groupby("dataset").agg(fam=("C", "mean"), exp=("g", "mean"), pot=("C_pot_matched", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per[["fam", "exp"]], cl, n=10000, seed=11)
        rp_pt, rp_lo, rp_hi = clustered_ratio_ci(per[["pot", "exp"]].rename(columns={"pot": "fam"}), cl, n=10000, seed=12)
        gap_pt, gap_lo, gap_hi = clustered_ratio_ci(per[["fam", "pot"]].rename(columns={"pot": "exp"}), cl, n=10000, seed=13)
        frows.append(
            {
                "cell": cell,
                "hits": float(g["hits"].mean()),
                "C": float(per["fam"].mean()),
                "C_pot_matched": float(per["pot"].mean()),
                "g": float(per["exp"].mean()),
                "R": r_pt,
                "R_lo": r_lo,
                "R_hi": r_hi,
                "R_pot_matched": rp_pt,
                "R_pot_lo": rp_lo,
                "R_pot_hi": rp_hi,
                "C_over_Cpot": gap_pt,
                "C_over_Cpot_lo": gap_lo,
                "C_over_Cpot_hi": gap_hi,
            }
        )
    pd.DataFrame(frows).to_csv(REV_DIR / "endpoint_vs_potency_oracle.csv", index=False)

    # Interpolated C(m*) and R(m*) at common hit counts m* in {10, 20, 30}
    mrows = []
    for cell, g_cell in traj_df.groupby("cell"):
        for m_star in (10, 20, 30):
            ds_vals = []
            for (ds_name, seed), sub in g_cell.groupby(["dataset", "seed"]):
                sub = sub.sort_values("round")
                hm = sub["hits"].to_numpy()
                cm = sub["C"].to_numpy()
                gm = sub["g"].to_numpy()
                if hm.max() < m_star:
                    continue
                idx_hi = int(np.argmax(hm >= m_star))
                if hm[idx_hi] == m_star or idx_hi == 0:
                    c_i, g_i = float(cm[idx_hi]), float(gm[idx_hi])
                else:
                    h0, h1 = hm[idx_hi - 1], hm[idx_hi]
                    w = (m_star - h0) / max(h1 - h0, 1e-9)
                    c_i = float((1 - w) * cm[idx_hi - 1] + w * cm[idx_hi])
                    g_i = float((1 - w) * gm[idx_hi - 1] + w * gm[idx_hi])
                ds_vals.append({"dataset": ds_name, "seed": seed, "C": c_i, "g": g_i})
            if not ds_vals:
                continue
            dsv = pd.DataFrame(ds_vals)
            per = dsv.groupby("dataset").agg(fam=("C", "mean"), exp=("g", "mean"))
            if len(per) >= 5:
                r_pt, r_lo, r_hi = clustered_ratio_ci(per, cl, n=10000, seed=14)
                mrows.append(
                    {
                        "cell": cell,
                        "m_star": m_star,
                        "n_campaigns_reached": len(dsv),
                        "n_ds": len(per),
                        "C_at_mstar": float(per["fam"].mean()),
                        "g_at_mstar": float(per["exp"].mean()),
                        "R_at_mstar": r_pt,
                        "R_lo": r_lo,
                        "R_hi": r_hi,
                    }
                )
    pd.DataFrame(mrows).to_csv(REV_DIR / "matched_m_common.csv", index=False)


def compute_e7_three_policy(cl: dict[str, str]) -> None:
    df = pd.read_csv(ROOT / "artifacts" / "e7_fidelity.csv")
    df = df[df["policy"] != "_threshold"].copy()
    land = {}
    for name in list(TARGETS) + list(MACE):
        ds = build_one(name)
        spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
        tau = float(np.quantile(ds.y, spec.hit_quantile))
        is_hit = ds.y >= tau
        for s in range(N_SEEDS):
            seed_idx, pool_idx = _seed_split(ds, spec, np.random.default_rng(s))
            seed_idx, pool_idx = np.asarray(seed_idx, int), np.asarray(pool_idx, int)
            seed_f = set(ds.families[seed_idx][is_hit[seed_idx]])
            ph = pool_idx[is_hit[pool_idx]]
            c: dict = {}
            for f in ds.families[ph]:
                c[f] = c.get(f, 0) + 1
            land[(name, s)] = ([v for f, v in c.items() if f not in seed_f], len(ph))

    df["exp"] = [g_of_m(*land[(r.dataset, r.seed)][:1], land[(r.dataset, r.seed)][1], int(r.hits))
                 for r in df.itertuples()]

    rows = []
    for (pol, real_gp, phi, rho), g in df.groupby(["policy", "real_gp", "phi", "rho"], dropna=False):
        per = g.groupby("dataset").agg(fam=("families", "mean"), exp=("exp", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per, cl, n=10000, seed=20)
        rows.append(
            {
                "policy": pol,
                "real_gp": bool(real_gp),
                "phi": phi,
                "rho": rho,
                "hits": float(g["hits"].mean()),
                "C": float(per["fam"].mean()),
                "g": float(per["exp"].mean()),
                "R": r_pt,
                "R_lo": r_lo,
                "R_hi": r_hi,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(REV_DIR / "e7_three_policy_grid.csv", index=False)

    # Also compute exact paired rho=1 vs rho=0 contrast at each phi and policy
    prows = []
    for pol in ("ecov_l4", "pgreedy", "greedy_mu"):
        subp = df[(df["policy"] == pol) & (~df["real_gp"])]
        for phi in sorted(subp["phi"].unique()):
            g0 = subp[(subp["phi"] == phi) & (subp["rho"] == 0.0)].groupby("dataset").agg(f=("families", "mean"), e=("exp", "mean"), h=("hits", "mean"))
            g1 = subp[(subp["phi"] == phi) & (subp["rho"] == 1.0)].groupby("dataset").agg(f=("families", "mean"), e=("exp", "mean"), h=("hits", "mean"))
            dr = (g1["f"] / g1["e"]) - (g0["f"] / g0["e"])
            pt, lo, hi = clustered_mean_ci(dr, cl, n=10000, seed=21)
            dh = g1["h"] - g0["h"]
            hpt, hlo, hhi = clustered_mean_ci(dh, cl, n=10000, seed=22)
            r0_rom = float(g0["f"].mean() / g0["e"].mean())
            r1_rom = float(g1["f"].mean() / g1["e"].mean())
            prows.append(
                {
                    "policy": pol,
                    "phi": phi,
                    "R_rho0": r0_rom,
                    "R_rho1": r1_rom,
                    "dR_rom": r1_rom - r0_rom,
                    "dR_mor_mean": pt,
                    "dR_mor_lo": lo,
                    "dR_mor_hi": hi,
                    "dhits": hpt,
                }
            )
    pd.DataFrame(prows).to_csv(REV_DIR / "e7_rho_contrasts.csv", index=False)


def main() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    cl = target_map()
    print("1/3 Computing Pareto & benchmark stratifications...")
    compute_pareto_and_strat(cl)
    print("2/3 Computing true-potency oracle & matched-m trajectories...")
    compute_oracle_and_traj(cl)
    print("3/3 Computing E7 3-policy summary...")
    compute_e7_three_policy(cl)
    print("DONE -> artifacts/rev/")


if __name__ == "__main__":
    main()
