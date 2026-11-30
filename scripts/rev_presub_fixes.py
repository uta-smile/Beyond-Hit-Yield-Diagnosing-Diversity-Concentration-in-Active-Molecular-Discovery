"""Targeted pre-submission audit & verification script:

1. Verify fixed Prob. greedy (tied_eps=0.0) matches Mean greedy bit-for-bit across all 35 E7 cells,
   check real-GP Prob. greedy invariance, and update e7_three_policy_grid.csv & e7_rho_contrasts.csv.
2. Compute true fixed-trajectory Bemis-Murcko rescoring (asserting exact hit invariance) alongside
   Murcko-policy reruns -> artifacts/rev/murcko_fixed_rescore.csv.
3. Audit precision@5 under comparable opportunities (attainable ceilings min(5,H)/5, H>=5 restriction,
   equal-sized candidate pool subsampling, and Thompson trajectory replication)
   -> artifacts/rev/precision_opportunity_audit.csv.
4. Compute pool-wide vs acquisition-tail calibration under a single consistent familiarity definition
   -> artifacts/rev/calibration_poolwide.csv, and count first-hit family openings across the 3-state
   family taxonomy (prior hit, assayed miss-only, never assayed) -> artifacts/rev/family_state_firsthits.csv.
5. Verify Proposition 4.1's two-Gaussian operating-point tail-share predictions against observed shares
   (per-round GP 5% & batch cutoffs, plus all 4 competent surrogates) -> artifacts/rev/gaussian_tail_check.csv.
"""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.stats import norm  # noqa: E402

from scripts.excess_coverage_full import clustered_mean_ci, clustered_ratio_ci, g_of_m  # noqa: E402
from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.chem.families import murcko_families  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.moleculeace import load_dataset  # noqa: E402
from trustmol.data.retrodmta import POTENCY_COLUMN, TARGETS, load_campaign  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, _seed_split, run_campaign  # noqa: E402
from trustmol.evaluation.stats import target_map  # noqa: E402
from trustmol.models.surrogate import TanimotoGP, tanimoto  # noqa: E402

N_SEEDS = 5
REV_DIR = ROOT / "artifacts" / "rev"
PHIS: tuple[float, ...] = (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
RHOS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
NORM_90 = float(norm.ppf(0.95))

MURCKO_POLICIES = [
    ("random", "random", {}),
    ("greedy_mu", "greedy", {}),
    ("tied_e0", "greedy_tied", {"tied_eps": 0.0}),
    ("tied_e0.15", "greedy_tied", {"tied_eps": 0.15}),
    ("tied_e0.4", "greedy_tied", {"tied_eps": 0.40}),
    ("ucb_b1", "ucb", {"ucb_beta": 1.0}),
    ("ucb_b4", "ucb", {"ucb_beta": 4.0}),
    ("ucb_b8", "ucb", {"ucb_beta": 8.0}),
    ("thompson", "thompson", {}),
    ("ecov_l4.0", "ecov", {"ecov_lambda": 4.0}),
    ("ecov_l20.0", "ecov", {"ecov_lambda": 20.0}),
]


def _murcko_fams(ds) -> np.ndarray:
    if ds.benchmark == "MoleculeACE":
        df = load_dataset(ds.name, cache_dir=ROOT / "data" / "raw" / "moleculeace")
        return np.asarray(murcko_families(df["SMILES"].tolist(), generic=False))
    df, _ = load_campaign(ds.name, cache_dir=ROOT / "data" / "raw")
    col = POTENCY_COLUMN[ds.name]
    lab = df.loc[df[col].notna()].reset_index(drop=True)
    return np.asarray(murcko_families(lab["SMILES"].tolist(), generic=False))


def _landscapes(names: list[str]) -> tuple[dict, dict]:
    land_prim, land_mk = {}, {}
    for name in names:
        ds = build_one(name)
        mk = _murcko_fams(ds)
        spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
        tau = float(np.quantile(ds.y, spec.hit_quantile))
        is_hit = ds.y >= tau
        for s in range(N_SEEDS):
            si, pi = _seed_split(ds, spec, np.random.default_rng(s))
            si, pi = np.asarray(si, int), np.asarray(pi, int)
            ph = pi[is_hit[pi]]
            for fams, store in ((ds.families, land_prim), (mk, land_mk)):
                seed_f = set(fams[si][is_hit[si]])
                counts: dict = {}
                for f in fams[ph]:
                    counts[f] = counts.get(f, 0) + 1
                store[(name, s)] = ([v for f, v in counts.items() if f not in seed_f], len(ph))
    return land_prim, land_mk


# ------------------------------------------------------------------ Worker 1: Fixed E7 & Real GP Check
def _worker_e7_and_realgp(name: str) -> tuple[list[dict], list[dict], int]:
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    base = {**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"}
    syn_rows = []
    n_checks = 0
    for phi in PHIS:
        for rho in RHOS:
            sp_mu = CampaignSpec(**{**base, "fidelity_phi": phi, "fidelity_rho": rho, "tau_hat_mode": "seed"})
            sp_pg = CampaignSpec(**{**base, "fidelity_phi": phi, "fidelity_rho": rho, "tau_hat_mode": "seed", "tied_eps": 0.0})
            for s in range(N_SEEDS):
                r_mu = run_campaign(ds, "greedy", sp_mu, s)
                r_pg = run_campaign(ds, "greedy_tied", sp_pg, s)
                assert len(r_mu) == len(r_pg)
                for a, b in zip(r_mu, r_pg):
                    n_checks += 1
                    if a["selected"] != b["selected"]:
                        raise AssertionError(f"Mismatch on {name} phi={phi} rho={rho} seed={s} round={b}")
                syn_rows.append({
                    "dataset": name, "policy": "pgreedy", "real_gp": False, "phi": phi, "rho": rho,
                    "seed": s, "hits": r_pg[-1]["hits_found"], "families": r_pg[-1]["families_found"],
                })
                syn_rows.append({
                    "dataset": name, "policy": "greedy_mu", "real_gp": False, "phi": phi, "rho": rho,
                    "seed": s, "hits": r_mu[-1]["hits_found"], "families": r_mu[-1]["families_found"],
                })

    gp_rows = []
    for mode, tag in (("seed", "pgreedy_seed"), ("revealed", "pgreedy_revealed")):
        sp = CampaignSpec(**{**base, "tau_hat_mode": mode, "tied_eps": 0.0})
        for s in range(N_SEEDS):
            r = run_campaign(ds, "greedy_tied", sp, s)[-1]
            gp_rows.append({"dataset": name, "tag": tag, "seed": s, "hits": r["hits_found"], "families": r["families_found"]})
    return syn_rows, gp_rows, n_checks


# ------------------------------------------------------------------ Worker 2: Fixed-Trajectory Murcko Rescore
def _worker_murcko_fixed(name: str) -> list[dict]:
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    mk = _murcko_fams(ds)
    base = {**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"}
    tau = float(np.quantile(ds.y, SPEC.hit_quantile))
    is_hit = ds.y >= tau
    rows = []
    for tag, pol, kw in MURCKO_POLICIES:
        sp = CampaignSpec(**{**base, **kw})
        for s in range(N_SEEDS):
            si, _ = _seed_split(ds, sp, np.random.default_rng(s))
            si = np.asarray(si, int)
            recs = run_campaign(ds, pol, sp, s)
            picked = np.array([int(i) for rec in recs for i in rec["selected"].split(";") if i], dtype=int)
            hits_rec = int(recs[-1]["hits_found"])
            hits_chk = int(is_hit[picked].sum())
            assert hits_rec == hits_chk, f"Hit mismatch on {name} {tag} s={s}: {hits_rec} != {hits_chk}"
            seed_mk = set(mk[si][is_hit[si]])
            c_mk = len(set(mk[picked][is_hit[picked]]) - seed_mk)
            rows.append({
                "dataset": name, "cell": tag, "seed": s,
                "hits": hits_chk, "C_primary": int(recs[-1]["families_found"]), "C_murcko": c_mk,
            })
    return rows


# ------------------------------------------------------------------ Workers 3-5: Precision, Calibration, 3-State & Gaussian Tail
def _gauss_tail_ratio(mu_f: float, sd_f: float, mu_u: float, sd_u: float, q_u: float, alpha: float) -> float:
    """Solve Gaussian mixture upper-tail cutoff for share alpha and return pred_tail_unf / q_u."""
    if not (0.0 < q_u < 1.0 and 0.0 < alpha < 1.0 and sd_f > 0.0 and sd_u > 0.0):
        return float("nan")
    lo = min(mu_f - 12.0 * sd_f, mu_u - 12.0 * sd_u)
    hi = max(mu_f + 12.0 * sd_f, mu_u + 12.0 * sd_u)

    def f(t: float) -> float:
        return q_u * float(norm.sf((t - mu_u) / sd_u)) + (1.0 - q_u) * float(norm.sf((t - mu_f) / sd_f)) - alpha

    if f(lo) <= 0.0 or f(hi) >= 0.0:
        return float("nan")
    t_star = brentq(f, lo, hi, xtol=1e-9, maxiter=100)
    pu = float(norm.sf((t_star - mu_u) / sd_u))
    return pu / alpha


def _worker_gp_deep_audit(name: str) -> tuple[list[dict], list[dict], list[dict]]:
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    base = {**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"}
    sp = CampaignSpec(**base)
    tau = float(np.quantile(ds.y, sp.hit_quantile))
    is_hit = ds.y >= tau
    b = sp.batch_size
    n_sub_draws = 20

    prec_rows = []
    calib_rows = []
    fam_rows = []

    for pol_name in ("greedy", "thompson"):
        for s in range(N_SEEDS):
            rng_th = np.random.default_rng(s)
            si, pi = _seed_split(ds, sp, rng_th)
            si, pi = np.asarray(si, int), np.asarray(pi, int)
            # Run exact Thompson trajectory cleanly via run_campaign when pol_name == "thompson"
            thompson_batches = None
            if pol_name == "thompson":
                recs_th = run_campaign(ds, "thompson", sp, s)
                thompson_batches = [
                    np.array([int(i) for i in rec["selected"].split(";") if i], dtype=int)
                    for rec in recs_th
                ]

            labelled = list(si)
            remaining = pi.copy()
            sampled = set(ds.families[si])
            covered_true = set(ds.families[si][is_hit[si]])
            open_never_assayed = 0
            open_assayed_miss = 0

            model = TanimotoGP()
            for r in range(sp.budget // b):
                if len(remaining) == 0:
                    break
                tr = np.asarray(labelled, int)
                if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
                    tr = tr[~ds.censored[tr]]
                model.fit_k(ds.K[np.ix_(tr, tr)], ds.y[tr], optimize=(r % sp.refit_every == 0))
                mu, var = model.predict_k(ds.K[np.ix_(remaining, tr)])
                sd = np.sqrt(np.maximum(var, 1e-12))

                fams_rem = ds.families[remaining]
                unf = np.array([f not in sampled for f in fams_rem])
                cov_mask = np.array([f in covered_true for f in fams_rem])
                miss_only = (~unf) & (~cov_mask)
                hit = is_hit[remaining]
                order = np.argsort(-mu)

                # Precision & Gaussian tail check (states with >= 5 candidates in each stratum)
                n_u, n_f = int(unf.sum()), int((~unf).sum())
                if n_u >= b and n_f >= b:
                    u_idx = order[unf[order]]
                    f_idx = order[~unf[order]]
                    h_u, h_f = int(hit[unf].sum()), int(hit[~unf].sum())
                    prec_u = float(hit[u_idx[:b]].mean())
                    prec_f = float(hit[f_idx[:b]].mean())

                    # Equal-sized candidate pool subsampling (size n_eq = min(n_u, n_f), K=20 draws)
                    n_eq = min(n_u, n_f)
                    rng_eq = np.random.default_rng((hash((name, pol_name, s, r)) & 0xFFFFFFFF))
                    u_locs = np.flatnonzero(unf)
                    f_locs = np.flatnonzero(~unf)
                    pu_eq_list, pf_eq_list = [], []
                    for _ in range(n_sub_draws):
                        su = u_locs if n_u == n_eq else rng_eq.choice(u_locs, size=n_eq, replace=False)
                        sf = f_locs if n_f == n_eq else rng_eq.choice(f_locs, size=n_eq, replace=False)
                        pu_eq_list.append(float(hit[su[np.argsort(-mu[su])[:b]]].mean()))
                        pf_eq_list.append(float(hit[sf[np.argsort(-mu[sf])[:b]]].mean()))

                    row_p = {
                        "dataset": name, "policy": pol_name, "seed": s, "round": r,
                        "n_u": n_u, "n_f": n_f, "H_u": h_u, "H_f": h_f,
                        "ceil_u": min(b, h_u) / b, "ceil_f": min(b, h_f) / b,
                        "prev_u": h_u / n_u, "prev_f": h_f / n_f,
                        "prec_u": prec_u, "prec_f": prec_f,
                        "prec_u_eq": float(np.mean(pu_eq_list)),
                        "prec_f_eq": float(np.mean(pf_eq_list)),
                    }
                    if pol_name == "greedy":
                        k5 = max(b, int(0.05 * len(mu)))
                        q_u = n_u / len(mu)
                        pred_5 = _gauss_tail_ratio(float(mu[~unf].mean()), float(mu[~unf].std()),
                                                   float(mu[unf].mean()), float(mu[unf].std()), q_u, k5 / len(mu))
                        pred_b = _gauss_tail_ratio(float(mu[~unf].mean()), float(mu[~unf].std()),
                                                   float(mu[unf].mean()), float(mu[unf].std()), q_u, b / len(mu))
                        row_p["obs_5_ratio"] = float(unf[order[:k5]].mean()) / q_u
                        row_p["pred_5_ratio"] = pred_5
                        row_p["obs_b_ratio"] = float(unf[order[:b]].mean()) / q_u
                        row_p["pred_b_ratio"] = pred_b
                    prec_rows.append(row_p)

                # Acquisition step
                if pol_name == "greedy":
                    top_b = order[:b]
                    chosen = remaining[top_b]
                    # Record pool-wide vs batch calibration across all 3,400 states
                    y_rem = ds.y[remaining]
                    z_rem = (y_rem - mu) / sd
                    k5_all = max(b, int(0.05 * len(mu)))
                    for scope, mask_s in (("pool", np.ones(len(remaining), dtype=bool)),
                                          ("batch", np.isin(np.arange(len(remaining)), top_b))):
                        for strat, sm in (("all", mask_s), ("familiar", mask_s & (~unf)), ("unfamiliar", mask_s & unf)):
                            if int(sm.sum()) == 0:
                                continue
                            zs = z_rem[sm]
                            sds = sd[sm]
                            calib_rows.append({
                                "dataset": name, "seed": s, "round": r, "scope": scope, "stratum": strat,
                                "n": int(sm.sum()),
                                "sum_bias": float((mu[sm] - y_rem[sm]).sum()),
                                "sum_z": float(zs.sum()),
                                "sum_z2": float((zs ** 2).sum()),
                                "sum_cov90": int((np.abs(zs) < NORM_90).sum()),
                                "sum_gt3": int((np.abs(zs) > 3.0).sum()),
                                "sum_nll": float((0.5 * zs ** 2 + np.log(sds) + 0.5 * np.log(2.0 * np.pi)).sum()),
                            })
                    # Track 3-state taxonomy shares and first-hit events
                    openable_hit_fams = set(ds.families[chosen][is_hit[chosen]]) - covered_true
                    for f_new in openable_hit_fams:
                        if f_new not in sampled:
                            open_never_assayed += 1
                        else:
                            open_assayed_miss += 1
                    fam_rows.append({
                        "dataset": name, "seed": s, "round": r,
                        "n_pool": len(remaining),
                        "pool_prior_hit": float(cov_mask.mean()),
                        "pool_assayed_miss": float(miss_only.mean()),
                        "pool_never_assayed": float(unf.mean()),
                        "tail_prior_hit": float(cov_mask[order[:k5_all]].mean()),
                        "tail_assayed_miss": float(miss_only[order[:k5_all]].mean()),
                        "tail_never_assayed": float(unf[order[:k5_all]].mean()),
                        "open_never": 0, "open_miss": 0, "C_final": 0, "final": False,
                    })
                else:
                    chosen = thompson_batches[r]

                covered_true |= set(ds.families[chosen][is_hit[chosen]])
                for g in chosen:
                    sampled.add(ds.families[g])
                labelled.extend(int(x) for x in chosen)
                remaining = np.setdiff1d(remaining, chosen)

            if pol_name == "greedy":
                fam_rows.append({
                    "dataset": name, "seed": s, "round": -1,
                    "n_pool": 0,
                    "pool_prior_hit": np.nan, "pool_assayed_miss": np.nan, "pool_never_assayed": np.nan,
                    "tail_prior_hit": np.nan, "tail_assayed_miss": np.nan, "tail_never_assayed": np.nan,
                    "open_never": open_never_assayed, "open_miss": open_assayed_miss,
                    "C_final": open_never_assayed + open_assayed_miss, "final": True,
                })
    return prec_rows, calib_rows, fam_rows


def _agg_precision(df_sub: pd.DataFrame, col_u: str, col_f: str, cl: dict[str, str], label: str) -> dict:
    per = df_sub.groupby("dataset").agg(u=(col_u, "mean"), f=(col_f, "mean"))
    per_r = per.rename(columns={"u": "fam", "f": "exp"})
    r_pt, r_lo, r_hi = clustered_ratio_ci(per_r, cl, n=10000, seed=81)
    d_pt, d_lo, d_hi = clustered_mean_ci(per["u"] - per["f"], cl, n=10000, seed=82)
    return {
        "analysis": label,
        "n_states": int(len(df_sub)),
        "n_ds": int(len(per)),
        "prec_u": float(per["u"].mean()),
        "prec_f": float(per["f"].mean()),
        "ratio": r_pt, "ratio_lo": r_lo, "ratio_hi": r_hi,
        "diff": d_pt, "diff_lo": d_lo, "diff_hi": d_hi,
    }


def main() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    cl = target_map()
    names = list(TARGETS) + list(MACE)
    w = min(12, os.cpu_count() or 4)
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"
    land_prim, land_mk = _landscapes(names)

    # ---------------- PART 1 ----------------
    print("Part 1: Verifying fixed E7 pgreedy vs greedy_mu & real GP...")
    syn_all, gp_all, total_checks = [], [], 0
    with cf.ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
        for sr, gr, nc in ex.map(_worker_e7_and_realgp, names):
            syn_all.extend(sr)
            gp_all.extend(gr)
            total_checks += nc
    print(f"  ASSERTED exact batch-ID match across {total_checks} rounds (0 divergences).")

    gdf = pd.DataFrame(gp_all)
    for tag, land_use, expected_h, expected_r in (
        ("pgreedy_seed", land_prim, 47.71, 0.283),
        ("pgreedy_revealed", land_prim, 47.15, 0.352),
    ):
        sub = gdf[gdf["tag"] == tag].copy()
        sub["g"] = [g_of_m(*land_use[(r.dataset, r.seed)][:1], land_use[(r.dataset, r.seed)][1], int(r.hits))
                    for r in sub.itertuples()]
        per = sub.groupby("dataset").agg(fam=("families", "mean"), exp=("g", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per, cl, n=10000, seed=20)
        print(f"  Real GP {tag}: hits={sub['hits'].mean():.2f} (was {expected_h:.2f}), "
              f"C={per['fam'].mean():.2f}, R={r_pt:.4f} [{r_lo:.4f}, {r_hi:.4f}] (was {expected_r:.3f})")

    # Update artifacts/rev/e7_three_policy_grid.csv & e7_rho_contrasts.csv for pgreedy
    sdf = pd.DataFrame(syn_all)
    sdf["exp"] = [g_of_m(*land_prim[(r.dataset, r.seed)][:1], land_prim[(r.dataset, r.seed)][1], int(r.hits))
                  for r in sdf.itertuples()]
    old_e7 = pd.read_csv(REV_DIR / "e7_three_policy_grid.csv")
    # Verify greedy_mu matches old_e7 bit-for-bit
    old_gmu = old_e7[(old_e7["policy"] == "greedy_mu") & (~old_e7["real_gp"])].set_index(["phi", "rho"])
    new_pg_rows = []
    for (phi, rho), g in sdf[sdf["policy"] == "pgreedy"].groupby(["phi", "rho"]):
        per = g.groupby("dataset").agg(fam=("families", "mean"), exp=("exp", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per, cl, n=10000, seed=20)
        assert abs(r_pt - float(old_gmu.loc[(phi, rho), "R"])) < 1e-12
        new_pg_rows.append({
            "policy": "pgreedy", "real_gp": False, "phi": phi, "rho": rho,
            "hits": float(g["hits"].mean()), "C": float(per["fam"].mean()), "g": float(per["exp"].mean()),
            "R": r_pt, "R_lo": r_lo, "R_hi": r_hi,
        })
    keep_old = old_e7[~((old_e7["policy"] == "pgreedy") & (~old_e7["real_gp"]))]
    updated_e7 = pd.concat([keep_old, pd.DataFrame(new_pg_rows)], ignore_index=True)
    updated_e7 = updated_e7.sort_values(["policy", "real_gp", "phi", "rho"], na_position="last")
    updated_e7.to_csv(REV_DIR / "e7_three_policy_grid.csv", index=False)

    old_con = pd.read_csv(REV_DIR / "e7_rho_contrasts.csv")
    keep_con = old_con[old_con["policy"] != "pgreedy"]
    pg_sub = sdf[sdf["policy"] == "pgreedy"]
    new_con_rows = []
    for phi in sorted(pg_sub["phi"].unique()):
        g0 = pg_sub[(pg_sub["phi"] == phi) & (pg_sub["rho"] == 0.0)].groupby("dataset").agg(
            f=("families", "mean"), e=("exp", "mean"), h=("hits", "mean"))
        g1 = pg_sub[(pg_sub["phi"] == phi) & (pg_sub["rho"] == 1.0)].groupby("dataset").agg(
            f=("families", "mean"), e=("exp", "mean"), h=("hits", "mean"))
        pt, lo, hi = clustered_mean_ci((g1["f"] / g1["e"]) - (g0["f"] / g0["e"]), cl, n=10000, seed=21)
        hpt, _, _ = clustered_mean_ci(g1["h"] - g0["h"], cl, n=10000, seed=22)
        r0_rom = float(g0["f"].mean() / g0["e"].mean())
        r1_rom = float(g1["f"].mean() / g1["e"].mean())
        new_con_rows.append({
            "policy": "pgreedy", "phi": phi, "R_rho0": r0_rom, "R_rho1": r1_rom,
            "dR_rom": r1_rom - r0_rom, "dR_mor_mean": pt, "dR_mor_lo": lo, "dR_mor_hi": hi, "dhits": hpt,
        })
    updated_con = pd.concat([keep_con, pd.DataFrame(new_con_rows)], ignore_index=True)
    updated_con.to_csv(REV_DIR / "e7_rho_contrasts.csv", index=False)
    print("  Updated e7_three_policy_grid.csv & e7_rho_contrasts.csv cleanly.")

    # ---------------- PART 2 ----------------
    print("Part 2: Computing true fixed-trajectory Bemis-Murcko rescoring...")
    with cf.ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
        mk_rows = [r for sub in ex.map(_worker_murcko_fixed, names) for r in sub]
    mk_df = pd.DataFrame(mk_rows)
    mk_df["g_murcko"] = [g_of_m(*land_mk[(r.dataset, r.seed)][:1], land_mk[(r.dataset, r.seed)][1], int(r.hits))
                         for r in mk_df.itertuples()]
    pareto_ref = pd.read_csv(REV_DIR / "pareto_summary.csv").set_index("cell")
    mk_rerun = pd.read_csv(REV_DIR / "murcko_primary.csv").set_index("cell")
    fsumm = []
    for cell, g in mk_df.groupby("cell"):
        hits_m = float(g["hits"].mean())
        ref_hits = float(pareto_ref.loc[cell, "hits"])
        if cell == "tied_e0":
            print(f"  [check] tied_e0 fixed-traj hits={hits_m:.4f} vs pareto_summary={ref_hits:.4f}")
        else:
            assert abs(hits_m - ref_hits) < 1e-9, f"{cell}: {hits_m} vs {ref_hits}"
        per = g.groupby("dataset").agg(fam=("C_murcko", "mean"), exp=("g_murcko", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per, cl, n=10000, seed=40)
        fsumm.append({
            "cell": cell, "hits": hits_m, "C_murcko": float(per["fam"].mean()),
            "g_murcko": float(per["exp"].mean()), "R_murcko": r_pt, "R_lo": r_lo, "R_hi": r_hi,
            "rerun_hits": float(mk_rerun.loc[cell, "hits"]),
            "rerun_C": float(mk_rerun.loc[cell, "C"]),
            "rerun_R": float(mk_rerun.loc[cell, "R"]),
            "rerun_R_lo": float(mk_rerun.loc[cell, "R_lo"]),
            "rerun_R_hi": float(mk_rerun.loc[cell, "R_hi"]),
        })
    fdf = pd.DataFrame(fsumm).sort_values("R_murcko")
    fdf.to_csv(REV_DIR / "murcko_fixed_rescore.csv", index=False)
    print(fdf[["cell", "hits", "C_murcko", "R_murcko", "rerun_hits", "rerun_R"]].round(3).to_string(index=False))

    # ---------------- PARTS 3, 4, 5 ----------------
    print("Parts 3-5: Auditing precision@5 ceilings, pool-wide calibration, 3-state taxonomy, & Gaussian tail...")
    p_all, c_all, f_all = [], [], []
    with cf.ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
        for pr, cr, fr in ex.map(_worker_gp_deep_audit, names):
            p_all.extend(pr)
            c_all.extend(cr)
            f_all.extend(fr)
    pdf = pd.DataFrame(p_all)
    cdf = pd.DataFrame(c_all)
    fdf3 = pd.DataFrame(f_all)

    # Part 3 summary
    opp_rows = []
    for pol in ("greedy", "thompson"):
        sub = pdf[pdf["policy"] == pol]
        h5 = sub[(sub["H_u"] >= 5) & (sub["H_f"] >= 5)]
        opp_rows.append(_agg_precision(sub, "prec_u", "prec_f", cl, f"{pol}_all_states"))
        opp_rows.append(_agg_precision(h5, "prec_u", "prec_f", cl, f"{pol}_Hge5_states"))
        opp_rows.append(_agg_precision(sub, "prec_u_eq", "prec_f_eq", cl, f"{pol}_equal_size_all"))
        opp_rows.append(_agg_precision(h5, "prec_u_eq", "prec_f_eq", cl, f"{pol}_equal_size_Hge5"))
        ceil_u = float(sub.groupby("dataset")["ceil_u"].mean().mean())
        ceil_f = float(sub.groupby("dataset")["ceil_f"].mean().mean())
        print(f"  [{pol}] states={len(sub)}, H_u<5={(sub['H_u'] < 5).sum()}, H_f<5={(sub['H_f'] < 5).sum()}, "
              f"med(n_u,n_f)=({int(sub['n_u'].median())},{int(sub['n_f'].median())}), "
              f"med(H_u,H_f)=({int(sub['H_u'].median())},{int(sub['H_f'].median())}), "
              f"ceil=({ceil_u:.3f},{ceil_f:.3f})")
    odf = pd.DataFrame(opp_rows)
    odf.to_csv(REV_DIR / "precision_opportunity_audit.csv", index=False)
    print(odf[["analysis", "n_states", "n_ds", "prec_u", "prec_f", "ratio", "ratio_lo", "ratio_hi", "diff", "diff_lo", "diff_hi"]].round(3).to_string(index=False))

    # Part 4a: Pool-wide vs batch calibration under unified sampled definition
    cal_rows = []
    for (scope, strat), g in cdf.groupby(["scope", "stratum"]):
        n_tot = int(g["n"].sum())
        mean_bias = float(g["sum_bias"].sum() / n_tot)
        mean_z = float(g["sum_z"].sum() / n_tot)
        ex2 = float(g["sum_z2"].sum() / n_tot)
        sd_z = float(np.sqrt(max(ex2 - mean_z ** 2, 0.0)))
        cov90 = float(g["sum_cov90"].sum() / n_tot)
        gt3_pct = float(100.0 * g["sum_gt3"].sum() / n_tot)
        nll = float(g["sum_nll"].sum() / n_tot)
        cal_rows.append({
            "scope": scope, "stratum": strat, "n_obs": n_tot,
            "bias": mean_bias, "sd_z": sd_z, "cov90": cov90, "tail3s_pct": gt3_pct, "nll": nll,
        })
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(REV_DIR / "calibration_poolwide.csv", index=False)
    print("\n  === Pool vs Batch Calibration (Unified sampled definition) ===")
    print(cal_df.round(3).to_string(index=False))

    # Part 4b: 3-state family taxonomy shares & first-hit counts
    st_states = fdf3[~fdf3["final"]]
    st_fin = fdf3[fdf3["final"]]
    n_c_tot = int(st_fin["C_final"].sum())
    n_never = int(st_fin["open_never"].sum())
    n_miss = int(st_fin["open_miss"].sum())
    share_never = n_never / max(n_c_tot, 1)
    share_miss = n_miss / max(n_c_tot, 1)
    fam_summary = pd.DataFrame([{
        "n_states": len(st_states),
        "n_campaigns": len(st_fin),
        "pool_prior_hit_mean": float(st_states.groupby("dataset")["pool_prior_hit"].mean().mean()),
        "pool_assayed_miss_mean": float(st_states.groupby("dataset")["pool_assayed_miss"].mean().mean()),
        "pool_never_assayed_mean": float(st_states.groupby("dataset")["pool_never_assayed"].mean().mean()),
        "tail_prior_hit_mean": float(st_states.groupby("dataset")["tail_prior_hit"].mean().mean()),
        "tail_assayed_miss_mean": float(st_states.groupby("dataset")["tail_assayed_miss"].mean().mean()),
        "tail_never_assayed_mean": float(st_states.groupby("dataset")["tail_never_assayed"].mean().mean()),
        "C_total": n_c_tot,
        "C_from_never_assayed": n_never,
        "C_from_assayed_miss_only": n_miss,
        "frac_C_never_assayed": share_never,
        "frac_C_assayed_miss_only": share_miss,
    }])
    fam_summary.to_csv(REV_DIR / "family_state_firsthits.csv", index=False)
    print("\n  === 3-State Family Taxonomy & First-Hit Breakdown ===")
    print(fam_summary.round(4).to_string(index=False))

    # Part 5: Prop 4.1 Gaussian operating-point tail-share check
    gt_rows = []
    gp_st = pdf[pdf["policy"] == "greedy"].dropna(subset=["pred_5_ratio", "obs_5_ratio", "pred_b_ratio", "obs_b_ratio"])
    for label, col_p, col_o in (
        ("GP_per_round_top5pct", "pred_5_ratio", "obs_5_ratio"),
        ("GP_per_round_batch5", "pred_b_ratio", "obs_b_ratio"),
    ):
        per = gp_st.groupby("dataset").agg(pred=(col_p, "mean"), obs=(col_o, "mean"))
        p_pt, p_lo, p_hi = clustered_mean_ci(per["pred"], cl, n=10000, seed=90)
        o_pt, o_lo, o_hi = clustered_mean_ci(per["obs"], cl, n=10000, seed=91)
        gt_rows.append({
            "check": label, "pred_tail_ratio": p_pt, "pred_lo": p_lo, "pred_hi": p_hi,
            "obs_tail_ratio": o_pt, "obs_lo": o_lo, "obs_hi": o_hi,
        })

    sc_raw = pd.read_csv(REV_DIR / "surrogates_competent_raw.csv")
    sc_summ = pd.read_csv(REV_DIR / "surrogates_competent.csv").set_index("surrogate")
    sc_raw["pred_5_ratio"] = [
        _gauss_tail_ratio(r.mu_f, r.sd_f, r.mu_u, r.sd_u, r.pool_unf, 0.05)
        for r in sc_raw.itertuples()
    ]
    for s_name in ("gp", "rf", "gbdt", "mlp_torch"):
        sub = sc_raw[sc_raw["surrogate"] == s_name].dropna(subset=["pred_5_ratio"])
        per_p = sub.groupby("dataset")["pred_5_ratio"].mean()
        p_pt, p_lo, p_hi = clustered_mean_ci(per_p, cl, n=10000, seed=92)
        gt_rows.append({
            "check": f"surrogate_{s_name}_5pct",
            "pred_tail_ratio": p_pt, "pred_lo": p_lo, "pred_hi": p_hi,
            "obs_tail_ratio": float(sc_summ.loc[s_name, "tail_ratio"]),
            "obs_lo": float(sc_summ.loc[s_name, "tail_lo"]),
            "obs_hi": float(sc_summ.loc[s_name, "tail_hi"]),
        })
    gt_df = pd.DataFrame(gt_rows)
    gt_df.to_csv(REV_DIR / "gaussian_tail_check.csv", index=False)
    print("\n  === Gaussian Operating-Point Tail-Share Check ===")
    print(gt_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
