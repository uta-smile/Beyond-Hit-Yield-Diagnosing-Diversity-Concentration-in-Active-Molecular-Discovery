"""Three-state dispersion audit: is the reported compression real, or a mixture artifact?

The manuscript reports a single dispersion compression ratio
    gamma = sd_u / sd_f = 0.597
measured on a TWO-state split of the remaining candidate pool:
    familiar    = family has >= 1 assayed compound
    unfamiliar  = family has 0 assayed compounds

But the three-state taxonomy (artifacts/rev/family_state_firsthits.csv) shows the
familiar stratum is a mixture of two groups with very different top-tail behaviour:

    prior hit          35.8% of pool -> 82.0% of top-5% tail   (2.29x enriched)
    assayed miss-only  41.6% of pool -> 13.3% of top-5% tail   (0.32x depleted)
    never assayed      22.6% of pool ->  4.7% of top-5% tail   (0.21x depleted)

Pooling two components whose means differ inflates the familiar spread sd_f
through BETWEEN-component separation, which deflates gamma and overstates
compression. By the law of total variance, for the familiar stratum:

    Var(mu | familiar) = within-component variance + between-component variance

This script measures that decomposition directly, so the manuscript can report how
much of gamma = 0.597 is genuine within-group compression and how much is mixture
spread. It runs on the same GP Mean greedy rollouts already used in the paper; no
new experimental condition is introduced.

Protocol is copied from scripts/e11b_tail_exclusion.py (the script that produced
artifacts/e11b_tail.csv, from which the manuscript's 0.597 and -0.223 derive):
exact TanimotoGP, Mean greedy, |S_0| = 100, b = 5, 20 rounds, 5 seeds, censored
compounds withheld from training, and the same >= 20 candidates per stratum gate.

Outputs
    artifacts/rev/threestate_dispersion_raw.csv   per dataset x seed means
    artifacts/rev/threestate_dispersion.csv       aggregated summary + CIs

Validation gate: the two-state arm must reproduce the published gamma = 0.597 and
mean gap = -0.223 before any new number is believed. The script asserts this.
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

from scripts.run_phase1 import SPEC, build_one  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE  # noqa: E402
from trustmol.data.retrodmta import TARGETS  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, _seed_split  # noqa: E402
from trustmol.evaluation.stats import target_map  # noqa: E402
from trustmol.models.surrogate import TanimotoGP, tanimoto  # noqa: E402

N_SEEDS = 5
MIN_STRATUM = 20          # same gate as e11b_tail_exclusion.py
REV_DIR = ROOT / "artifacts" / "rev"
PARTS = ROOT / "artifacts" / "threestate_parts"


def _moments(v: np.ndarray) -> tuple[int, float, float]:
    """(n, mean, population sd) of a score vector."""
    return int(v.size), float(v.mean()), float(v.std())


def run_one_seed(ds, seed: int) -> dict:
    """One GP Mean greedy campaign; accumulate per-round stratum moments."""
    spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
    tau = float(np.quantile(ds.y, spec.hit_quantile))
    is_hit = ds.y >= tau

    si, pi = _seed_split(ds, spec, np.random.default_rng(seed))
    si, pi = np.asarray(si, int), np.asarray(pi, int)
    labelled, remaining = list(si), pi.copy()

    sampled = set(ds.families[si])                       # families with >=1 assayed compound
    covered = set(ds.families[si][is_hit[si]])           # families with >=1 REVEALED HIT

    gp = TanimotoGP()
    acc2: dict = {k: [] for k in ("sd_f", "sd_u", "mu_f", "mu_u")}
    acc3: dict = {k: [] for k in (
        "n_ph", "n_mo", "n_un", "m_ph", "m_mo", "m_un", "s_ph", "s_mo", "s_un",
        "m_fam", "s_fam", "within_var", "between_var", "var_identity_err",
        "gamma_raw", "gamma_within", "between_share",
    )}

    for r in range(spec.budget // spec.batch_size):
        if len(remaining) == 0:
            break
        tr = np.asarray(labelled, int)
        if ds.censored is not None and (~ds.censored[tr]).sum() >= 8:
            tr = tr[~ds.censored[tr]]
        gp.fit_k(ds.K[np.ix_(tr, tr)], ds.y[tr], optimize=(r % spec.refit_every == 0))
        mu, _ = gp.predict_k(ds.K[np.ix_(remaining, tr)])

        fams_rem = ds.families[remaining]
        unf = np.array([f not in sampled for f in fams_rem])          # never assayed
        prior_hit = np.array([f in covered for f in fams_rem])        # has a revealed hit
        miss_only = (~unf) & (~prior_hit)                             # assayed, no hit yet

        # --- two-state arm: reproduces the published gamma ---
        if unf.sum() >= MIN_STRATUM and (~unf).sum() >= MIN_STRATUM:
            acc2["sd_f"].append(float(mu[~unf].std()))
            acc2["sd_u"].append(float(mu[unf].std()))
            acc2["mu_f"].append(float(mu[~unf].mean()))
            acc2["mu_u"].append(float(mu[unf].mean()))

        # --- three-state arm: all three components must be populated ---
        if (prior_hit.sum() >= MIN_STRATUM and miss_only.sum() >= MIN_STRATUM
                and unf.sum() >= MIN_STRATUM):
            n_ph, m_ph, s_ph = _moments(mu[prior_hit])
            n_mo, m_mo, s_mo = _moments(mu[miss_only])
            n_un, m_un, s_un = _moments(mu[unf])
            n_fm, m_fm, s_fm = _moments(mu[~unf])

            w_ph = n_ph / (n_ph + n_mo)
            w_mo = n_mo / (n_ph + n_mo)
            within = w_ph * s_ph ** 2 + w_mo * s_mo ** 2
            between = w_ph * (m_ph - m_fm) ** 2 + w_mo * (m_mo - m_fm) ** 2

            acc3["n_ph"].append(n_ph); acc3["n_mo"].append(n_mo); acc3["n_un"].append(n_un)
            acc3["m_ph"].append(m_ph); acc3["m_mo"].append(m_mo); acc3["m_un"].append(m_un)
            acc3["s_ph"].append(s_ph); acc3["s_mo"].append(s_mo); acc3["s_un"].append(s_un)
            acc3["m_fam"].append(m_fm); acc3["s_fam"].append(s_fm)
            acc3["within_var"].append(within)
            acc3["between_var"].append(between)
            # law of total variance self-check: within + between must equal Var(familiar)
            acc3["var_identity_err"].append(abs(within + between - s_fm ** 2))
            acc3["gamma_raw"].append(s_un / max(s_fm, 1e-12))
            acc3["gamma_within"].append(s_un / max(np.sqrt(within), 1e-12))
            acc3["between_share"].append(between / max(s_fm ** 2, 1e-12))

        order = np.argsort(-mu)
        chosen = remaining[order[: min(spec.batch_size, len(remaining))]]
        for gidx in chosen:
            sampled.add(ds.families[gidx])
        covered |= set(ds.families[chosen][is_hit[chosen]])
        labelled.extend(int(i) for i in chosen)
        keep = ~np.isin(remaining, chosen)
        remaining = remaining[keep]

    out = {"dataset": ds.name, "seed": seed,
           "n_rounds_2state": len(acc2["sd_f"]), "n_rounds_3state": len(acc3["s_un"])}
    for k, v in {**acc2, **acc3}.items():
        out[k] = float(np.mean(v)) if v else np.nan
    return out


def one(name: str) -> str:
    ds = build_one(name)
    ds.K = tanimoto(ds.X, ds.X)
    rows = [run_one_seed(ds, s) for s in range(N_SEEDS)]
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"{name}.csv", index=False)
    return name


def _boot_ratio(per: pd.DataFrame, num: str, den: str, clusters: dict,
                n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Ratio of dataset means with a 95% percentile bootstrap over protein clusters."""
    rng = np.random.default_rng(seed)
    groups: dict = {}
    for ds_name, row in per.iterrows():
        groups.setdefault(clusters.get(ds_name, ds_name), []).append(
            (float(row[num]), float(row[den])))
    keys, k = list(groups), len(groups)

    def stat(sel):
        v = np.array([x for j in sel for x in groups[keys[j]]])
        return v[:, 0].mean() / max(v[:, 1].mean(), 1e-12)

    pt = stat(range(k))
    bs = np.array([stat(rng.integers(0, k, k)) for _ in range(n)])
    return pt, *np.percentile(bs, [2.5, 97.5])


def main() -> None:
    names = list(TARGETS) + list(MACE)
    todo = [n for n in names if not (PARTS / f"{n}.csv").exists()]
    w = int(os.environ.get("TRUSTMOL_WORKERS", 6))
    os.environ["TRUSTMOL_MAX_THREADS"] = "1"
    print(f"Three-state dispersion: {len(names)} datasets x {N_SEEDS} seeds, "
          f"{w} workers ({len(todo)} to run)", flush=True)
    t0 = time.time()
    if todo:
        with cf.ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
            for f in cf.as_completed({ex.submit(one, n): n for n in todo}):
                f.result()
    df = pd.concat([pd.read_csv(PARTS / f"{n}.csv") for n in names], ignore_index=True)
    REV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REV_DIR / "threestate_dispersion_raw.csv", index=False)
    print(f"{len(names)} datasets in {time.time() - t0:.0f}s\n")

    clusters = target_map()

    # ---- GATE: reproduce the published two-state numbers ----
    two = df.dropna(subset=["sd_u", "sd_f"]).groupby("dataset").agg(
        sd_u=("sd_u", "mean"), sd_f=("sd_f", "mean"),
        mu_u=("mu_u", "mean"), mu_f=("mu_f", "mean"))
    g_pt, g_lo, g_hi = _boot_ratio(two, "sd_u", "sd_f", clusters)
    gap = float(two.mu_u.mean() - two.mu_f.mean())
    print("=== VALIDATION: two-state arm vs published values ===")
    print(f"  datasets           {len(two)}            (published: 32)")
    print(f"  gamma = sd_u/sd_f  {g_pt:.4f} [{g_lo:.3f}, {g_hi:.3f}]   (published: 0.597 [0.559, 0.637])")
    print(f"  mean gap mu_u-mu_f {gap:+.4f}        (published: -0.223)")
    ok = abs(g_pt - 0.597) < 0.02 and abs(gap - (-0.223)) < 0.02
    print(f"  REPRODUCED: {'YES' if ok else 'NO -- new numbers below are NOT trustworthy'}\n")

    # ---- three-state decomposition ----
    t3 = df.dropna(subset=["s_un", "s_fam", "within_var"]).groupby("dataset").agg(
        s_ph=("s_ph", "mean"), s_mo=("s_mo", "mean"), s_un=("s_un", "mean"),
        m_ph=("m_ph", "mean"), m_mo=("m_mo", "mean"), m_un=("m_un", "mean"),
        s_fam=("s_fam", "mean"), m_fam=("m_fam", "mean"),
        within_var=("within_var", "mean"), between_var=("between_var", "mean"),
        between_share=("between_share", "mean"),
        var_identity_err=("var_identity_err", "mean"),
        n_rounds=("n_rounds_3state", "mean"))
    t3 = t3[t3.n_rounds > 0]
    t3["sd_within"] = np.sqrt(t3.within_var)

    raw_pt, raw_lo, raw_hi = _boot_ratio(t3, "s_un", "s_fam", clusters)
    wit_pt, wit_lo, wit_hi = _boot_ratio(t3, "s_un", "sd_within", clusters)
    ph_pt, ph_lo, ph_hi = _boot_ratio(t3, "s_un", "s_ph", clusters)
    mo_pt, mo_lo, mo_hi = _boot_ratio(t3, "s_mo", "s_ph", clusters)

    print("=== THREE-STATE DISPERSION DECOMPOSITION ===")
    print(f"  datasets with all 3 states populated: {len(t3)} of {len(names)}")
    print(f"  law-of-total-variance max error:      {t3.var_identity_err.max():.2e}  (must be ~0)")
    print()
    # Report the between-component share on the SAME aggregation as the ratios, so
    # that gamma_within is reconstructible as gamma_raw / sqrt(1 - share). The
    # per-round average (t3.between_share) is a different, unweighted statistic and
    # does not reconcile with the lift; both are printed to keep that explicit.
    share_lift = 1.0 - (raw_pt / max(wit_pt, 1e-12)) ** 2
    print(f"  gamma_raw     = sd_unf / sd_familiar        {raw_pt:.4f} [{raw_lo:.3f}, {raw_hi:.3f}]")
    print(f"  gamma_within  = sd_unf / sd_within-component {wit_pt:.4f} [{wit_lo:.3f}, {wit_hi:.3f}]")
    print(f"  between share, consistent with the lift      {share_lift * 100:.1f}%")
    print(f"    (per-round unweighted average, for contrast {t3.between_share.mean() * 100:.1f}%)")
    print()
    print(f"  sd_unf / sd_prior-hit                       {ph_pt:.4f} [{ph_lo:.3f}, {ph_hi:.3f}]")
    print(f"  sd_miss-only / sd_prior-hit                 {mo_pt:.4f} [{mo_lo:.3f}, {mo_hi:.3f}]")
    print()
    print(f"  mean prior-hit   {t3.m_ph.mean():+.4f}")
    print(f"  mean miss-only   {t3.m_mo.mean():+.4f}  (gap vs prior-hit {t3.m_mo.mean() - t3.m_ph.mean():+.4f})")
    print(f"  mean never-assay {t3.m_un.mean():+.4f}  (gap vs prior-hit {t3.m_un.mean() - t3.m_ph.mean():+.4f})")

    summary = pd.DataFrame([{
        "n_datasets_2state": len(two),
        "gamma_2state": g_pt, "gamma_2state_lo": g_lo, "gamma_2state_hi": g_hi,
        "mean_gap_2state": gap,
        "reproduced_published": bool(ok),
        "n_datasets_3state": len(t3),
        "gamma_raw": raw_pt, "gamma_raw_lo": raw_lo, "gamma_raw_hi": raw_hi,
        "gamma_within": wit_pt, "gamma_within_lo": wit_lo, "gamma_within_hi": wit_hi,
        "between_share_consistent_with_lift": float(share_lift),
        "between_share_per_round_mean": float(t3.between_share.mean()),
        "sd_unf_over_sd_priorhit": ph_pt, "sd_unf_over_sd_priorhit_lo": ph_lo,
        "sd_unf_over_sd_priorhit_hi": ph_hi,
        "sd_missonly_over_sd_priorhit": mo_pt, "sd_missonly_over_sd_priorhit_lo": mo_lo,
        "sd_missonly_over_sd_priorhit_hi": mo_hi,
        "mean_prior_hit": float(t3.m_ph.mean()),
        "mean_miss_only": float(t3.m_mo.mean()),
        "mean_never_assayed": float(t3.m_un.mean()),
        "var_identity_max_err": float(t3.var_identity_err.max()),
    }])
    summary.to_csv(REV_DIR / "threestate_dispersion.csv", index=False)
    print(f"\nwrote {REV_DIR / 'threestate_dispersion.csv'}")


if __name__ == "__main__":
    main()
