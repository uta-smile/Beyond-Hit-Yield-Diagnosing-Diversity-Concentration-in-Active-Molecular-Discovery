"""Mechanistic, calibration, uncertainty-aware interventions, competent surrogates,
unconfounded 2x2 representation x kernel grid, multi-round VoI, Bemis-Murcko
non-circularity, and MMP8 censoring ablation.
"""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm as _norm  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)

from scripts.e13_representations import auroc, descriptors  # noqa: E402
from scripts.excess_coverage_full import clustered_mean_ci, clustered_ratio_ci, g_of_m  # noqa: E402
from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.chem.families import murcko_families, butina_families  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.retrodmta import TARGETS, POTENCY_COLUMN, load_campaign  # noqa: E402
from trustmol.data.moleculeace import load_dataset  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, _seed_split, run_campaign  # noqa: E402
from trustmol.evaluation.stats import target_map  # noqa: E402
from trustmol.models.surrogate import TanimotoGP, cosine, rbf, tanimoto  # noqa: E402

N_SEEDS = 5
REV_DIR = ROOT / "artifacts" / "rev"
TOPK_FRAC = 0.05


def _land_map(names: list[str], use_murcko: bool = False) -> dict:
    land = {}
    for name in names:
        ds = build_one(name)
        if use_murcko and ds.benchmark == "MoleculeACE":
            df = load_dataset(name, cache_dir=ROOT / "data" / "raw" / "moleculeace")
            fams = np.asarray(murcko_families(df["SMILES"].tolist(), generic=False))
        elif use_murcko and ds.benchmark == "RetroDMTA":
            df, _ = load_campaign(name, cache_dir=ROOT / "data" / "raw")
            col = POTENCY_COLUMN[name]
            lab = df.loc[df[col].notna()].reset_index(drop=True)
            fams = np.asarray(murcko_families(lab["SMILES"].tolist(), generic=False))
        else:
            fams = ds.families
        spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
        tau = float(np.quantile(ds.y, spec.hit_quantile))
        is_hit = ds.y >= tau
        for s in range(N_SEEDS):
            seed_idx, pool_idx = _seed_split(ds, spec, np.random.default_rng(s))
            seed_idx, pool_idx = np.asarray(seed_idx, int), np.asarray(pool_idx, int)
            seed_f = set(fams[seed_idx][is_hit[seed_idx]])
            ph = pool_idx[is_hit[pool_idx]]
            c: dict = {}
            for f in fams[ph]:
                c[f] = c.get(f, 0) + 1
            land[(name, s)] = ([v for f, v in c.items() if f not in seed_f], len(ph))
    return land


def part_a_calibration_summary() -> None:
    cal = pd.read_csv(ROOT / "artifacts" / "calibration.csv")
    from scipy.stats import norm
    out = []
    for label, g in [
        ("All purchases", cal),
        ("Familiar (seen in train)", cal[cal["family_seen"]]),
        ("Unfamiliar (unseen in train)", cal[~cal["family_seen"]]),
    ]:
        z = g["z"].to_numpy()
        sd = g["sd"].to_numpy()
        out.append({
            "stratum": label,
            "n": len(g),
            "std_z": float(z.std()),
            "mean_z": float(z.mean()),
            "cov50": float(np.mean(np.abs(z) < norm.ppf(0.75))),
            "cov90": float(np.mean(np.abs(z) < norm.ppf(0.95))),
            "tail3s_pct": float(100.0 * np.mean(np.abs(z) > 3.0)),
            "nll": float(np.mean(0.5 * z**2 + np.log(sd) + 0.5 * np.log(2 * np.pi))),
        })
    pd.DataFrame(out).to_csv(REV_DIR / "calibration_stratified.csv", index=False)


def _worker_interventions(name: str) -> list[dict]:
    """E9 shrinkage across Mean greedy, Prob greedy, and fixed ecov + GP alpha/tau_sigma interventions."""
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    base = {**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"}
    tau = float(np.quantile(ds.y, SPEC.hit_quantile))
    is_hit = ds.y >= tau
    rows = []

    # 1. Synthetic spread shrinkage across 3 policies (gamma in 1.0, 0.75, 0.5, 0.25)
    for sh in (1.0, 0.75, 0.5, 0.25):
        for pol, tag, kw in (
            ("greedy", "greedy_mu", {}),
            ("greedy_tied", "pgreedy", {"tied_eps": 0.0}),
            ("ecov", "ecov_l4", {"ecov_lambda": 4.0}),
        ):
            spec = CampaignSpec(**{**base, **kw, "fidelity_phi": 0.5, "fidelity_rho": 0.0,
                                   "fidelity_shrink": sh, "tau_hat_mode": "seed"})
            for s in range(N_SEEDS):
                r = run_campaign(ds, pol, spec, s)[-1]
                rows.append({"dataset": name, "kind": "synth_shrink", "policy": tag,
                             "level": sh, "seed": s, "hits": r["hits_found"], "C": r["families_found"]})

    # Also add Thompson var scaling inside gp_var_scale loop cleanly
    def _thompson_with_scale(model, K_pool_tr, K_pool_pool, batch_k, rng_obj, unf_sub, tsig, mu_override=None):
        mu_s, cov_s = model.posterior_covariance_k(K_pool_tr, K_pool_pool)
        mu_use = mu_override if mu_override is not None else mu_s
        if tsig != 1.0:
            scale_v = np.where(unf_sub, tsig, 1.0)
            cov_s = cov_s * np.outer(scale_v, scale_v)
        try:
            L = np.linalg.cholesky(cov_s)
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(cov_s)
            L = V @ np.diag(np.sqrt(np.maximum(w, 1e-12)))
        z = rng_obj.standard_normal((len(mu_use), batch_k))
        return (mu_use[:, None] + L @ z).T

    # 3. Pre-fit check helper removed — exact closed loop inside run_gp_intervened:
    pass

    def run_gp_intervened(pol_tag: str, alpha: float, tau_sigma: float, seed: int) -> tuple[int, int]:
        rng = np.random.default_rng(seed)
        sp = CampaignSpec(**base)
        si, pi = _seed_split(ds, sp, rng)
        labelled = list(si)
        remaining = np.asarray(pi, int)
        seed_f = set(ds.families[si][is_hit[si]])
        model = TanimotoGP()
        hits = 0
        fams = set()
        for r in range(sp.budget // sp.batch_size):
            if not len(remaining):
                break
            tr = np.asarray(labelled, int)
            if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
                tr = tr[~ds.censored[tr]]
            model.fit_k(ds.K[np.ix_(tr, tr)], ds.y[tr], optimize=(r % sp.refit_every == 0))
            mu, var = model.predict_k(ds.K[np.ix_(remaining, tr)])
            sd = np.sqrt(np.maximum(var, 1e-12))

            lab_arr = np.asarray(labelled, int)
            tau_hat = float(np.quantile(ds.y[lab_arr], sp.hit_quantile))
            covered_hat = set(ds.families[lab_arr][ds.y[lab_arr] >= tau_hat])
            sampled_fams = set(ds.families[lab_arr])
            unf = np.array([f not in sampled_fams for f in ds.families[remaining]])

            if alpha > 0.0 and unf.sum() >= 20 and (~unf).sum() >= 20:
                mf, mu_u = float(mu[~unf].mean()), float(mu[unf].mean())
                sf, su = max(float(mu[~unf].std()), 0.05), max(float(mu[unf].std()), 0.05)
                sref = 0.5 * (sf + su)
                mu_adj = mu.copy()
                mu_adj[~unf] = mf + (mu[~unf] - mf) * ((sref / sf) ** alpha)
                mu_adj[unf] = mu_u + (mu[unf] - mu_u) * ((sref / su) ** alpha)
                mu = mu_adj

            if tau_sigma != 1.0:
                sd = np.where(unf, sd * tau_sigma, sd)

            batch = min(sp.batch_size, len(remaining))
            if pol_tag == "greedy_mu":
                chosen = remaining[np.argsort(-mu)[:batch]]
            elif pol_tag == "ucb_b1":
                chosen = remaining[np.argsort(-(mu + 1.0 * sd))[:batch]]
            elif pol_tag == "pgreedy":
                p_hit = _norm.sf((tau_hat - mu) / sd)
                chosen = remaining[np.argsort(-p_hit)[:batch]]
            elif pol_tag == "thompson":
                m_ = len(remaining)
                sub = rng.choice(m_, size=sp.ts_candidate_cap, replace=False) if m_ > sp.ts_candidate_cap else np.arange(m_)
                pool_r = remaining[sub]
                draws = _thompson_with_scale(
                    model,
                    ds.K[np.ix_(pool_r, tr)],
                    ds.K[np.ix_(pool_r, pool_r)],
                    batch,
                    rng,
                    unf[sub],
                    tau_sigma,
                    mu_override=mu[sub],
                )
                picks = []
                used = np.zeros(len(pool_r), dtype=bool)
                for b_i in range(batch):
                    sc = np.where(used, -np.inf, draws[b_i])
                    j = int(np.argmax(sc))
                    used[j] = True
                    picks.append(j)
                chosen = pool_r[np.asarray(picks, dtype=int)]
            elif pol_tag == "ecov_l4":
                p_hit = _norm.sf((tau_hat - mu) / sd)
                fam_c = ds.families[remaining]
                is_cov = np.array([f in covered_hat for f in fam_c])
                taken = np.zeros(len(remaining), dtype=bool)
                picks = []
                surv = {}
                for _ in range(batch):
                    disc = p_hit * np.array([surv.get(f, 1.0) for f in fam_c])
                    disc[is_cov] = 0.0
                    sc = p_hit + 4.0 * disc
                    sc[taken] = -np.inf
                    j = int(np.argmax(sc))
                    taken[j] = True
                    picks.append(j)
                    f = fam_c[j]
                    surv[f] = surv.get(f, 1.0) * (1.0 - float(p_hit[j]))
                chosen = remaining[np.asarray(picks, dtype=int)]
            else:
                raise ValueError(pol_tag)

            hits += int(is_hit[chosen].sum())
            fams |= set(ds.families[chosen][is_hit[chosen]]) - seed_f
            labelled.extend(int(x) for x in chosen)
            remaining = np.setdiff1d(remaining, chosen)
        return hits, len(fams)

    for alpha in (0.0, 0.5, 1.0):
        for tag in ("greedy_mu", "pgreedy", "ucb_b1", "thompson", "ecov_l4"):
            for s in range(N_SEEDS):
                h, c = run_gp_intervened(tag, alpha, 1.0, s)
                rows.append({"dataset": name, "kind": "gp_alpha", "policy": tag,
                             "level": alpha, "seed": s, "hits": h, "C": c})
    for tsig in (1.0, 1.33, 2.0, 3.0):
        for tag in ("pgreedy", "ucb_b1", "thompson", "ecov_l4"):
            for s in range(N_SEEDS):
                h, c = run_gp_intervened(tag, 0.0, tsig, s)
                rows.append({"dataset": name, "kind": "gp_var_scale", "policy": tag,
                             "level": tsig, "seed": s, "hits": h, "C": c})
    return rows


def _make_torch_mlp(hidden=(128, 64), wd=1e-2, epochs=45, lr=3.5e-3, n_ens=3, drop=0.15):
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)

    def fp(Xtr, ytr, Xte):
        ym, ys = float(ytr.mean()), float(ytr.std()) or 1.0
        yz = (ytr - ym) / ys
        xtr_t = torch.from_numpy(Xtr).float()
        ytr_t = torch.from_numpy(yz).float()
        xte_t = torch.from_numpy(Xte).float()
        preds = []
        d_in = Xtr.shape[1]
        for s in range(n_ens):
            torch.manual_seed(s)
            net = nn.Sequential(
                nn.Linear(d_in, hidden[0]),
                nn.LayerNorm(hidden[0]),
                nn.ReLU(),
                nn.Dropout(drop),
                nn.Linear(hidden[0], hidden[1]),
                nn.LayerNorm(hidden[1]),
                nn.ReLU(),
                nn.Dropout(drop),
                nn.Linear(hidden[1], 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            net.train()
            for _ in range(epochs):
                opt.zero_grad()
                out = net(xtr_t).squeeze(-1)
                loss = ((out - ytr_t) ** 2).mean()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                p = net(xte_t).squeeze(-1).numpy() * ys + ym
            preds.append(p)
        P = np.stack(preds)
        return P.mean(axis=0), P.var(axis=0)
    return fp


def _make_surrogate(which: str):
    if which == "rf":
        m = RandomForestRegressor(n_estimators=60, min_samples_leaf=2, n_jobs=1, random_state=0)
        def fp(Xtr, ytr, Xte):
            m.fit(Xtr, ytr)
            P = np.stack([t.predict(Xte) for t in m.estimators_])
            return P.mean(axis=0), P.var(axis=0)
        return fp
    elif which == "gbdt":
        def fp(Xtr, ytr, Xte):
            preds = []
            for s in range(3):
                m = GradientBoostingRegressor(
                    n_estimators=120, max_depth=4, learning_rate=0.06,
                    subsample=0.8, max_features=0.25, random_state=s,
                )
                m.fit(Xtr, ytr)
                preds.append(m.predict(Xte))
            P = np.stack(preds)
            return P.mean(axis=0), P.var(axis=0)
        return fp
    elif which == "mlp_torch":
        return _make_torch_mlp(hidden=(128, 64), wd=1e-2, epochs=45, lr=3.5e-3, n_ens=3, drop=0.15)
    raise ValueError(which)


def _worker_surr_and_reps(name: str) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Run competent surrogates (closed + fixed GP states), 2x2 rep x kernel (closed + fixed), VoI, Murcko, MMP8."""
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
    tau = float(np.quantile(ds.y, spec.hit_quantile))
    is_hit = ds.y >= tau
    b = spec.batch_size

    # Build 6 representation kernels
    Ks = {"fp": ds.K, "fp_rbf": rbf(ds.X.astype(np.float64), ds.X.astype(np.float64))}
    D = descriptors(name, len(ds.y))
    if D is not None:
        sd = D.std(axis=0)
        keep = sd > 1e-8
        Z = np.clip((D[:, keep] - D[:, keep].mean(axis=0)) / sd[keep], -5, 5)
        Ks["desc"] = rbf(Z, Z)
    emb_p = ROOT / "data" / "processed" / "embeddings" / "moljepa" / f"{name}.npy"
    if emb_p.exists():
        E = np.load(emb_p)
        if len(E) == len(ds.y):
            if np.isnan(E).any():
                row_m = np.nanmean(E, axis=1, keepdims=True)
                E = np.where(np.isnan(E), np.nan_to_num(row_m, 0.0), E)
            Ks["jepa"] = cosine(E, E)
            Ks["jepa_rbf"] = rbf(E.astype(np.float64), E.astype(np.float64))
            Ks["fp_jepa"] = 0.5 * (Ks["fp"] + Ks["jepa"])

    # 1. Competent surrogates closed-loop (with unified n_unf >= 5 filter)
    # Match refit_every=4 (every 4 rounds) on revealed labels and cache full-pool mu across the 4-round interval
    surr_closed = []
    for which in ("gp", "rf", "gbdt", "mlp_torch"):
        fp = None if which == "gp" else _make_surrogate(which)
        for seed in range(N_SEEDS):
            si, pi = _seed_split(ds, spec, np.random.default_rng(seed))
            si, pi = np.asarray(si, int), np.asarray(pi, int)
            labelled, remaining = list(si), pi.copy()
            sampled = set(ds.families[si])
            seed_cov = set(ds.families[si][is_hit[si]])
            hits, fams = 0, set()
            gp = TanimotoGP() if which == "gp" else None
            mu_all = None
            acc = {k: [] for k in ("sd_f", "sd_u", "mu_f", "mu_u", "tail_unf", "pool_unf", "prec_f", "prec_u")}
            for r in range(spec.budget // b):
                if not len(remaining):
                    break
                tr = np.asarray(labelled, int)
                if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
                    tr = tr[~ds.censored[tr]]
                if gp is not None:
                    gp.fit_k(ds.K[np.ix_(tr, tr)], ds.y[tr], optimize=(r % spec.refit_every == 0))
                    mu, _ = gp.predict_k(ds.K[np.ix_(remaining, tr)])
                else:
                    if mu_all is None or (r % spec.refit_every == 0):
                        mu_all, _ = fp(ds.X[tr], ds.y[tr], ds.X)
                    mu = mu_all[remaining]
                unf = np.array([f not in sampled for f in ds.families[remaining]])
                hit = is_hit[remaining]
                order = np.argsort(-mu)
                if unf.sum() >= 5 and (~unf).sum() >= 5:
                    acc["sd_f"].append(float(mu[~unf].std()))
                    acc["sd_u"].append(float(mu[unf].std()))
                    acc["mu_f"].append(float(mu[~unf].mean()))
                    acc["mu_u"].append(float(mu[unf].mean()))
                    k = max(5, int(TOPK_FRAC * len(mu)))
                    acc["tail_unf"].append(float(unf[order[:k]].mean()))
                    acc["pool_unf"].append(float(unf.mean()))
                    acc["prec_f"].append(float(hit[order[~unf[order]][:b]].mean()))
                    acc["prec_u"].append(float(hit[order[unf[order]][:b]].mean()))
                chosen = remaining[order[:b]]
                for g in chosen:
                    sampled.add(ds.families[g])
                hits += int(is_hit[chosen].sum())
                fams |= set(ds.families[chosen][is_hit[chosen]]) - seed_cov
                labelled.extend(int(x) for x in chosen)
                remaining = np.setdiff1d(remaining, chosen)
            row = {"dataset": name, "surrogate": which, "seed": seed, "hits": hits, "C": len(fams)}
            for k, v in acc.items():
                row[k] = float(np.mean(v)) if v else np.nan
            surr_closed.append(row)

    # 2. 2x2 Representations closed-loop (with unified n_unf >= 5)
    rep_closed = []
    for rname, K in Ks.items():
        for seed in range(N_SEEDS):
            si, pi = _seed_split(ds, spec, np.random.default_rng(seed))
            si, pi = np.asarray(si, int), np.asarray(pi, int)
            labelled, remaining = list(si), pi.copy()
            sampled, covered = set(ds.families[si]), set(ds.families[si][is_hit[si]])
            gp = TanimotoGP()
            hits, fams = 0, set()
            acc = {k: [] for k in ("auroc", "prec_f", "prec_u", "tail", "pool")}
            for r in range(spec.budget // b):
                if not len(remaining):
                    break
                tr = np.asarray(labelled, int)
                if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
                    tr = tr[~ds.censored[tr]]
                gp.fit_k(K[np.ix_(tr, tr)], ds.y[tr], optimize=(r % spec.refit_every == 0))
                mu, _ = gp.predict_k(K[np.ix_(remaining, tr)])
                unf = np.array([f not in sampled for f in ds.families[remaining]])
                hit = is_hit[remaining]
                order = np.argsort(-mu)
                if unf.sum() >= 5 and (~unf).sum() >= 5:
                    acc["auroc"].append(auroc(mu, hit))
                    acc["prec_f"].append(float(hit[order[~unf[order]][:b]].mean()))
                    acc["prec_u"].append(float(hit[order[unf[order]][:b]].mean()))
                    k = max(5, int(0.05 * len(mu)))
                    acc["tail"].append(float(unf[order[:k]].mean()))
                    acc["pool"].append(float(unf.mean()))
                chosen = remaining[order[:b]]
                for g in chosen:
                    sampled.add(ds.families[g])
                hits += int(is_hit[chosen].sum())
                fams |= set(ds.families[chosen][is_hit[chosen]]) - covered
                labelled.extend(int(x) for x in chosen)
                remaining = np.setdiff1d(remaining, chosen)
            row = {"dataset": name, "rep": rname, "seed": seed, "hits": hits, "C": len(fams)}
            for k, v in acc.items():
                row[k] = float(np.mean(v)) if v else np.nan
            rep_closed.append(row)

    # 3. Fixed GP trajectory states: evaluate ALL 4 competent surrogates AND ALL 6 representations on IDENTICAL states (n_unf >= 5)
    fixed_rows = []
    surr_fns = {w: _make_surrogate(w) for w in ("rf", "gbdt", "mlp_torch")}
    rep_gps = {rname: TanimotoGP() for rname in Ks}
    for seed in range(N_SEEDS):
        si, pi = _seed_split(ds, spec, np.random.default_rng(seed))
        si, pi = np.asarray(si, int), np.asarray(pi, int)
        labelled, remaining = list(si), pi.copy()
        sampled = set(ds.families[si])
        gp_ref = TanimotoGP()
        rep_opt_done = {rname: False for rname in Ks}
        surr_mu_cached = {}
        for r in range(spec.budget // b):
            if not len(remaining):
                break
            tr = np.asarray(labelled, int)
            if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
                tr = tr[~ds.censored[tr]]
            opt_flag = (r % spec.refit_every == 0)
            gp_ref.fit_k(ds.K[np.ix_(tr, tr)], ds.y[tr], optimize=opt_flag)
            mu_gp, _ = gp_ref.predict_k(ds.K[np.ix_(remaining, tr)])
            unf = np.array([f not in sampled for f in ds.families[remaining]])
            hit = is_hit[remaining]
            if opt_flag:
                for s_name in ("rf", "gbdt", "mlp_torch"):
                    surr_mu_cached[s_name], _ = surr_fns[s_name](ds.X[tr], ds.y[tr], ds.X)
            if unf.sum() >= 5 and (~unf).sum() >= 5:
                k_top = max(5, int(TOPK_FRAC * len(mu_gp)))
                prev_f = float(hit[~unf].mean())
                prev_u = float(hit[unf].mean())
                # Score all 4 surrogates on this exact state
                for s_name in ("gp", "rf", "gbdt", "mlp_torch"):
                    mu_s = mu_gp if s_name == "gp" else surr_mu_cached[s_name][remaining]
                    ord_s = np.argsort(-mu_s)
                    fixed_rows.append({
                        "dataset": name, "seed": seed, "round": r, "kind": "surrogate", "model": s_name,
                        "prev_f": prev_f, "prev_u": prev_u,
                        "prec_f": float(hit[ord_s[~unf[ord_s]][:b]].mean()),
                        "prec_u": float(hit[ord_s[unf[ord_s]][:b]].mean()),
                        "tail_unf": float(unf[ord_s[:k_top]].mean()),
                        "pool_unf": float(unf.mean()),
                    })
                # Score all 6 representations on EVERY fixed decision state (exact match with surrogate audit!)
                for r_name, K in Ks.items():
                    if r_name == "fp":
                        mu_r = mu_gp
                    else:
                        rep_gps[r_name].fit_k(K[np.ix_(tr, tr)], ds.y[tr], optimize=(opt_flag or not rep_opt_done[r_name]))
                        rep_opt_done[r_name] = True
                        mu_r, _ = rep_gps[r_name].predict_k(K[np.ix_(remaining, tr)])
                    ord_r = np.argsort(-mu_r)
                    fixed_rows.append({
                        "dataset": name, "seed": seed, "round": r, "kind": "rep", "model": r_name,
                        "prev_f": prev_f, "prev_u": prev_u,
                        "prec_f": float(hit[ord_r[~unf[ord_r]][:b]].mean()),
                        "prec_u": float(hit[ord_r[unf[ord_r]][:b]].mean()),
                        "tail_unf": float(unf[ord_r[:k_top]].mean()),
                        "pool_unf": float(unf.mean()),
                    })
            chosen = remaining[np.argsort(-mu_gp)[:b]]
            for g in chosen:
                sampled.add(ds.families[g])
            labelled.extend(int(x) for x in chosen)
            remaining = np.setdiff1d(remaining, chosen)

    # 4. Multi-round Value of Information (branching at r in {0, 5, 10} along Mean greedy and fixed ecov l=4)
    voi_rows = []
    for pol_tag in ("greedy_mu", "ecov_l4"):
        for branch_r in (0, 5, 10):
            for seed in range(N_SEEDS):
                for force_flag in (False, True):
                    rng = np.random.default_rng(seed)
                    si, pi = _seed_split(ds, spec, rng)
                    labelled = list(si)
                    remaining = np.asarray(pi, int)
                    seed_cov = set(ds.families[si][is_hit[si]])
                    model = TanimotoGP()
                    hits, fams = 0, set()
                    imm_dh = imm_dc = 0
                    skipped = False
                    for r in range(spec.budget // b):
                        if not len(remaining):
                            break
                        tr = np.asarray(labelled, int)
                        if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
                            tr = tr[~ds.censored[tr]]
                        model.fit_k(ds.K[np.ix_(tr, tr)], ds.y[tr], optimize=(r % spec.refit_every == 0))
                        mu, var = model.predict_k(ds.K[np.ix_(remaining, tr)])
                        sd = np.sqrt(np.maximum(var, 1e-12))
                        lab_arr = np.asarray(labelled, int)
                        tau_hat = float(np.quantile(ds.y[lab_arr], spec.hit_quantile))
                        covered_hat = set(ds.families[lab_arr][ds.y[lab_arr] >= tau_hat])
                        sampled_fams = set(ds.families[lab_arr])
                        unf = np.array([f not in sampled_fams for f in ds.families[remaining]])

                        ord_mu = np.argsort(-mu)
                        if force_flag and r == branch_r:
                            uord = ord_mu[unf[ord_mu]]
                            if len(uord) < b:
                                skipped = True
                                chosen = remaining[ord_mu[:b]]
                            else:
                                chosen = remaining[uord[:b]]
                        elif pol_tag == "greedy_mu":
                            chosen = remaining[ord_mu[:b]]
                        else:
                            p_hit = _norm.sf((tau_hat - mu) / sd)
                            fam_c = ds.families[remaining]
                            is_cov = np.array([f in covered_hat for f in fam_c])
                            taken = np.zeros(len(remaining), dtype=bool)
                            picks, surv = [], {}
                            for _ in range(b):
                                disc = p_hit * np.array([surv.get(f, 1.0) for f in fam_c])
                                disc[is_cov] = 0.0
                                sc = p_hit + 4.0 * disc
                                sc[taken] = -np.inf
                                jj = int(np.argmax(sc))
                                taken[jj] = True
                                picks.append(jj)
                                f = fam_c[jj]
                                surv[f] = surv.get(f, 1.0) * (1.0 - float(p_hit[jj]))
                            chosen = remaining[np.asarray(picks, dtype=int)]

                        bh = int(is_hit[chosen].sum())
                        bf_new = len(set(ds.families[chosen][is_hit[chosen]]) - seed_cov - fams)
                        if r == branch_r:
                            imm_dh = bh
                            imm_dc = bf_new
                        hits += bh
                        fams |= set(ds.families[chosen][is_hit[chosen]]) - seed_cov
                        labelled.extend(int(x) for x in chosen)
                        remaining = np.setdiff1d(remaining, chosen)
                    voi_rows.append({
                        "dataset": name, "policy": pol_tag, "branch_r": branch_r, "seed": seed,
                        "forced": force_flag, "skipped": skipped,
                        "imm_hits": imm_dh, "imm_newfam": imm_dc,
                        "final_hits": hits, "final_C": len(fams),
                    })
    return surr_closed, rep_closed, fixed_rows, voi_rows


def _worker_murcko_primary(name: str) -> list[dict]:
    """Run primary policies under Bemis-Murcko scaffolds to break ECFP4-Butina circularity."""
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    if ds.benchmark == "MoleculeACE":
        df = load_dataset(name, cache_dir=ROOT / "data" / "raw" / "moleculeace")
        ds.families = np.asarray(murcko_families(df["SMILES"].tolist(), generic=False))
    else:
        df, _ = load_campaign(name, cache_dir=ROOT / "data" / "raw")
        col = POTENCY_COLUMN[name]
        lab = df.loc[df[col].notna()].reset_index(drop=True)
        ds.families = np.asarray(murcko_families(lab["SMILES"].tolist(), generic=False))
    base = {**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"}
    policies = [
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
    rows = []
    for tag, pol, kw in policies:
        spec = CampaignSpec(**{**base, **kw})
        for s in range(N_SEEDS):
            r = run_campaign(ds, pol, spec, s)[-1]
            rows.append({"dataset": name, "cell": tag, "seed": s,
                         "hits": r["hits_found"], "C": r["families_found"]})
    return rows


def run_mmp8_censoring_ablation(cl: dict[str, str]) -> None:
    ds_cens = build_one("MMP8")
    ds_cens.K = tanimoto(ds_cens.X, ds_cens.X)
    ds_unc = build_one("MMP8")
    ds_unc.K = ds_cens.K
    ds_unc.censored = None
    land = _land_map(["MMP8"], use_murcko=False)
    base = {**SPEC.__dict__, "temporal_seed": True}
    rows = []
    for arm_name, ds_arm in (("censored_masked", ds_cens), ("censored_retained", ds_unc)):
        for tag, pol, kw in (("greedy_mu", "greedy", {}),
                             ("thompson", "thompson", {}),
                             ("ecov_l4.0", "ecov", {"ecov_lambda": 4.0})):
            sp = CampaignSpec(**{**base, **kw})
            for s in range(N_SEEDS):
                r = run_campaign(ds_arm, pol, sp, s)[-1]
                g_val = g_of_m(*land[("MMP8", s)][:1], land[("MMP8", s)][1], int(r["hits_found"]))
                rows.append({
                    "dataset": "MMP8", "arm": arm_name, "cell": tag, "seed": s,
                    "hits": r["hits_found"], "C": r["families_found"],
                    "g": g_val, "R": r["families_found"] / g_val if g_val > 0 else np.nan,
                })
    pd.DataFrame(rows).to_csv(REV_DIR / "mmp8_censoring.csv", index=False)


def main() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    cl = target_map()
    names = list(TARGETS) + list(MACE)
    w = int(os.environ.get("TRUSTMOL_WORKERS", 12))
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"

    print("Part A: Stratified GP calibration...")
    part_a_calibration_summary()

    print("Part A2: Multi-policy shrinkage & variance interventions...")
    with cf.ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
        int_rows = [r for sub in ex.map(_worker_interventions, names) for r in sub]
    idf = pd.DataFrame(int_rows)
    land_but = _land_map(names, use_murcko=False)
    idf["g"] = [g_of_m(*land_but[(r.dataset, r.seed)][:1], land_but[(r.dataset, r.seed)][1], int(r.hits))
                for r in idf.itertuples()]
    idf.to_csv(REV_DIR / "uncertainty_interventions_raw.csv", index=False)

    isumm = []
    for (kind, pol, lvl), g in idf.groupby(["kind", "policy", "level"]):
        per = g.groupby("dataset").agg(fam=("C", "mean"), exp=("g", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per, cl, n=10000, seed=30)
        isumm.append({
            "kind": kind, "policy": pol, "level": lvl,
            "hits": float(g["hits"].mean()), "C": float(per["fam"].mean()), "g": float(per["exp"].mean()),
            "R": r_pt, "R_lo": r_lo, "R_hi": r_hi,
        })
    pd.DataFrame(isumm).to_csv(REV_DIR / "uncertainty_interventions.csv", index=False)

    print("Part B/C/D1: Competent surrogates, 2x2 reps, fixed states, VoI...")
    t0 = time.time()
    sc_all, rc_all, fx_all, voi_all = [], [], [], []
    with cf.ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
        for sc, rc, fx, voi in ex.map(_worker_surr_and_reps, names):
            sc_all.extend(sc)
            rc_all.extend(rc)
            fx_all.extend(fx)
            voi_all.extend(voi)
    print(f"  completed 34 datasets in {time.time() - t0:.1f}s")

    sc_df = pd.DataFrame(sc_all)
    sc_df["g"] = [g_of_m(*land_but[(r.dataset, r.seed)][:1], land_but[(r.dataset, r.seed)][1], int(r.hits))
                  for r in sc_df.itertuples()]
    sc_df.to_csv(REV_DIR / "surrogates_competent_raw.csv", index=False)

    rc_df = pd.DataFrame(rc_all)
    rc_df["g"] = [g_of_m(*land_but[(r.dataset, r.seed)][:1], land_but[(r.dataset, r.seed)][1], int(r.hits))
                  for r in rc_df.itertuples()]
    rc_df.to_csv(REV_DIR / "reps_2x2_closed_raw.csv", index=False)

    fx_df = pd.DataFrame(fx_all)
    fx_df.to_csv(REV_DIR / "fixed_state_surr_rep_raw.csv", index=False)

    voi_df = pd.DataFrame(voi_all)
    voi_df["g_final"] = [g_of_m(*land_but[(r.dataset, r.seed)][:1], land_but[(r.dataset, r.seed)][1], int(r.final_hits))
                         for r in voi_df.itertuples()]
    voi_df.to_csv(REV_DIR / "voi_multiround_raw.csv", index=False)

    print("Part D2: Bemis-Murcko non-circularity check...")
    with cf.ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
        mk_rows = [r for sub in ex.map(_worker_murcko_primary, names) for r in sub]
    mk_df = pd.DataFrame(mk_rows)
    land_mk = _land_map(names, use_murcko=True)
    mk_df["g"] = [g_of_m(*land_mk[(r.dataset, r.seed)][:1], land_mk[(r.dataset, r.seed)][1], int(r.hits))
                  for r in mk_df.itertuples()]
    mk_df.to_csv(REV_DIR / "murcko_primary_raw.csv", index=False)
    msumm = []
    for cell, g in mk_df.groupby("cell"):
        per = g.groupby("dataset").agg(fam=("C", "mean"), exp=("g", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per, cl, n=10000, seed=40)
        msumm.append({"cell": cell, "hits": float(g["hits"].mean()), "C": float(per["fam"].mean()),
                      "g": float(per["exp"].mean()), "R": r_pt, "R_lo": r_lo, "R_hi": r_hi})
    pd.DataFrame(msumm).to_csv(REV_DIR / "murcko_primary.csv", index=False)

    print("Part D3: MMP8 censoring ablation...")
    run_mmp8_censoring_ablation(cl)

    print("Summarizing Part B/C/D into summary CSVs...")
    def _ratio_agg(df_in: pd.DataFrame, grp_col: str, grp_val: str, num: str, den: str, seed: int = 50):
        sub = df_in[df_in[grp_col] == grp_val]
        per = sub.dropna(subset=[num, den]).groupby("dataset").agg(fam=(num, "mean"), exp=(den, "mean"))
        per = per[per["exp"] > 0]
        pt, lo, hi = clustered_ratio_ci(per, cl, n=10000, seed=seed)
        return len(per), float(per["fam"].mean()), float(per["exp"].mean()), pt, lo, hi, per

    # 1. Competent surrogates summary
    sc_summ = []
    for s_name in ("gp", "rf", "gbdt", "mlp_torch"):
        sub = sc_df[sc_df["surrogate"] == s_name]
        per_r = sub.groupby("dataset").agg(fam=("C", "mean"), exp=("g", "mean"))
        r_pt, r_lo, r_hi = clustered_ratio_ci(per_r, cl, n=10000, seed=51)
        n_tail, tf, pf, t_pt, t_lo, t_hi, _ = _ratio_agg(sc_df, "surrogate", s_name, "tail_unf", "pool_unf", 52)
        per_sd = sub.dropna(subset=["sd_u", "sd_f"]).groupby("dataset").agg(fam=("sd_u", "mean"), exp=("sd_f", "mean"))
        sd_pt, sd_lo, sd_hi = clustered_ratio_ci(per_sd, cl, n=10000, seed=53)
        mg_pt, mg_lo, mg_hi = clustered_mean_ci(sub.dropna(subset=["mu_u", "mu_f"]).groupby("dataset").apply(lambda x: (x["mu_u"] - x["mu_f"]).mean(), include_groups=False), cl, n=10000, seed=54)
        _, pu, pf2, pr_pt, pr_lo, pr_hi, _ = _ratio_agg(sc_df, "surrogate", s_name, "prec_u", "prec_f", 55)
        sc_summ.append({
            "surrogate": s_name, "n_ds": n_tail,
            "hits": float(sub["hits"].mean()), "C": float(sub["C"].mean()),
            "R": r_pt, "R_lo": r_lo, "R_hi": r_hi,
            "tail_ratio": t_pt, "tail_lo": t_lo, "tail_hi": t_hi,
            "sd_ratio": sd_pt, "sd_lo": sd_lo, "sd_hi": sd_hi,
            "mean_gap": mg_pt, "mean_gap_lo": mg_lo, "mean_gap_hi": mg_hi,
            "prec_u": pu, "prec_f": pf2,
            "prec_ratio": pr_pt, "prec_lo": pr_lo, "prec_hi": pr_hi,
        })
    pd.DataFrame(sc_summ).to_csv(REV_DIR / "surrogates_competent.csv", index=False)

    # 2. Fixed-state surrogates summary (exact identical 34 datasets)
    fs_sub = fx_df[fx_df["kind"] == "surrogate"]
    fs_summ = []
    # True prevalence ratio on the exact fixed states
    n_prev, prev_u_m, prev_f_m, pv_pt, pv_lo, pv_hi, _ = _ratio_agg(fs_sub, "model", "gp", "prev_u", "prev_f", 56)
    fs_summ.append({"model": "true_prevalence", "n_ds": n_prev, "u_mean": prev_u_m, "f_mean": prev_f_m,
                    "ratio": pv_pt, "lo": pv_lo, "hi": pv_hi, "tail_ratio": np.nan, "tail_lo": np.nan, "tail_hi": np.nan})
    for m_name in ("gp", "rf", "gbdt", "mlp_torch"):
        n_d, pu, pf2, pt, lo, hi, _ = _ratio_agg(fs_sub, "model", m_name, "prec_u", "prec_f", 57)
        _, _, _, tr_pt, tr_lo, tr_hi, _ = _ratio_agg(fs_sub, "model", m_name, "tail_unf", "pool_unf", 58)
        fs_summ.append({"model": m_name, "n_ds": n_d, "u_mean": pu, "f_mean": pf2,
                        "ratio": pt, "lo": lo, "hi": hi, "tail_ratio": tr_pt, "tail_lo": tr_lo, "tail_hi": tr_hi})
    pd.DataFrame(fs_summ).to_csv(REV_DIR / "surrogates_fixed_state.csv", index=False)

    # 3. 2x2 Representations closed-loop & fixed-state on EXACT matched dataset intersection
    def _summarize_reps(df_r: pd.DataFrame, col_name: str, is_closed: bool, out_path: Path):
        reps = [r for r in ("fp", "fp_rbf", "desc", "jepa", "jepa_rbf", "fp_jepa") if r in set(df_r[col_name])]
        valid_sets = []
        per_map = {}
        for rp in reps:
            sub = df_r[df_r[col_name] == rp]
            per = sub.dropna(subset=["prec_u", "prec_f"]).groupby("dataset").agg(fam=("prec_u", "mean"), exp=("prec_f", "mean"))
            per = per[per["exp"] > 0]
            per_map[rp] = per
            valid_sets.append(set(per.index))
        common_ds = sorted(set.intersection(*valid_sets)) if valid_sets else []
        ref_per = per_map["fp"].loc[common_ds]
        ref_r, _, _ = clustered_ratio_ci(ref_per, cl, n=10000, seed=60)
        # Also paired mor ratio delta on exact same common_ds
        ref_mor = ref_per["fam"] / ref_per["exp"]
        rows_r = []
        for rp in reps:
            sub = df_r[(df_r[col_name] == rp) & (df_r["dataset"].isin(common_ds))]
            per = per_map[rp].loc[common_ds]
            pt, lo, hi = clustered_ratio_ci(per, cl, n=10000, seed=61)
            mor_v = per["fam"] / per["exp"]
            d_mor, d_lo, d_hi = clustered_mean_ci(mor_v - ref_mor, cl, n=10000, seed=62)
            # Ratio-of-means paired bootstrap difference so pt_rp - pt_fp matches exact delta!
            groups_rp: dict = {}
            groups_ref: dict = {}
            for ds_ in common_ds:
                k_cl = cl.get(ds_, ds_)
                groups_rp.setdefault(k_cl, []).append((per.loc[ds_, "fam"], per.loc[ds_, "exp"]))
                groups_ref.setdefault(k_cl, []).append((ref_per.loc[ds_, "fam"], ref_per.loc[ds_, "exp"]))
            keys_c = list(groups_rp)
            rng_c = np.random.default_rng(63)
            bs_diff = np.empty(10000)
            for bi in range(10000):
                picks = rng_c.integers(0, len(keys_c), len(keys_c))
                vp = np.array([x for jj in picks for x in groups_rp[keys_c[jj]]])
                vr = np.array([x for jj in picks for x in groups_ref[keys_c[jj]]])
                bs_diff[bi] = (vp[:, 0].mean() / vp[:, 1].mean()) - (vr[:, 0].mean() / vr[:, 1].mean())
            dr_rom = pt - ref_r
            dr_lo, dr_hi = np.percentile(bs_diff, [2.5, 97.5])
            row_d = {
                "rep": rp, "n_ds_matched": len(common_ds),
                "prec_u": float(per["fam"].mean()), "prec_f": float(per["exp"].mean()),
                "prec_ratio_rom": pt, "rom_lo": lo, "rom_hi": hi,
                "delta_rom_vs_fp": dr_rom, "delta_rom_lo": float(dr_lo), "delta_rom_hi": float(dr_hi),
                "prec_ratio_mor": float(mor_v.mean()), "delta_mor_vs_fp": d_mor, "delta_mor_lo": d_lo, "delta_mor_hi": d_hi,
            }
            if is_closed:
                sub_all = df_r[df_r[col_name] == rp]
                per_cov = sub_all.groupby("dataset").agg(fam=("C", "mean"), exp=("g", "mean"))
                rc_pt, rc_lo, rc_hi = clustered_ratio_ci(per_cov, cl, n=10000, seed=64)
                row_d.update({
                    "hits": float(sub_all["hits"].mean()),
                    "C": float(sub_all["C"].mean()),
                    "R": rc_pt, "R_lo": rc_lo, "R_hi": rc_hi,
                    "auroc": float(sub_all["auroc"].mean()),
                })
            rows_r.append(row_d)
        pd.DataFrame(rows_r).to_csv(out_path, index=False)

    _summarize_reps(rc_df, "rep", True, REV_DIR / "reps_2x2_closed.csv")
    _summarize_reps(fx_df[fx_df["kind"] == "rep"], "model", False, REV_DIR / "reps_2x2_fixed.csv")

    # 4. Multi-round VoI summary
    vrows = []
    for (pol, br), g in voi_df.groupby(["policy", "branch_r"]):
        gf = g[g["forced"] & (~g["skipped"])]
        g0 = g[(~g["forced"])].set_index(["dataset", "seed"])
        gf_idx = gf.set_index(["dataset", "seed"])
        common = gf_idx.index.intersection(g0.index)
        a, b_ref = gf_idx.loc[common], g0.loc[common]
        dh_imm = (a["imm_hits"] - b_ref["imm_hits"]).groupby(level=0).mean()
        dc_imm = (a["imm_newfam"] - b_ref["imm_newfam"]).groupby(level=0).mean()
        dh_fin = (a["final_hits"] - b_ref["final_hits"]).groupby(level=0).mean()
        dc_fin = (a["final_C"] - b_ref["final_C"]).groupby(level=0).mean()
        dr_fin = ((a["final_C"] / a["g_final"]) - (b_ref["final_C"] / b_ref["g_final"])).groupby(level=0).mean()
        vrows.append({
            "policy": pol, "branch_r": br, "n_ds": int(dh_fin.shape[0]),
            "imm_dHits": clustered_mean_ci(dh_imm, cl, 10000, 70)[0],
            "imm_dHits_lo": clustered_mean_ci(dh_imm, cl, 10000, 70)[1],
            "imm_dHits_hi": clustered_mean_ci(dh_imm, cl, 10000, 70)[2],
            "imm_dC": clustered_mean_ci(dc_imm, cl, 10000, 71)[0],
            "imm_dC_lo": clustered_mean_ci(dc_imm, cl, 10000, 71)[1],
            "imm_dC_hi": clustered_mean_ci(dc_imm, cl, 10000, 71)[2],
            "fin_dHits": clustered_mean_ci(dh_fin, cl, 10000, 72)[0],
            "fin_dHits_lo": clustered_mean_ci(dh_fin, cl, 10000, 72)[1],
            "fin_dHits_hi": clustered_mean_ci(dh_fin, cl, 10000, 72)[2],
            "fin_dC": clustered_mean_ci(dc_fin, cl, 10000, 73)[0],
            "fin_dC_lo": clustered_mean_ci(dc_fin, cl, 10000, 73)[1],
            "fin_dC_hi": clustered_mean_ci(dc_fin, cl, 10000, 73)[2],
            "fin_dR_mor": clustered_mean_ci(dr_fin, cl, 10000, 74)[0],
            "fin_dR_lo": clustered_mean_ci(dr_fin, cl, 10000, 74)[1],
            "fin_dR_hi": clustered_mean_ci(dr_fin, cl, 10000, 74)[2],
        })
    pd.DataFrame(vrows).to_csv(REV_DIR / "voi_multiround.csv", index=False)
    print("ALL MECHANISTIC AUDITS COMPLETE!")


if __name__ == "__main__":
    main()
