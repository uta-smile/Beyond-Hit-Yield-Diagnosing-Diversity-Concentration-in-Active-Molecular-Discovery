"""C1 inference — hypotheses C1a-C1d under the frozen protocol.

Reads artifacts/c1_campaign_scores.csv and applies §3 of the preregistration:
ratio of sums within dataset, unweighted mean across datasets, paired
protein-clustered bootstrap over 59 clusters with 6,000 resamples, Holm
correction within the C1b and C1c families.

Zero-hit campaigns are RETAINED for hits, raw coverage and allocation residual
(amendment 4); only R is undefined for them, and the ratio-of-sums aggregation
handles that automatically.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trustmol  # noqa: E402,F401  (isort: skip)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BOOT = 10000
RNG = np.random.default_rng(20261125)
CONV = ["CP", "XGB", "RF"]
PAIRS = [("ADCP", "CP"), ("ADXGB", "XGB")]


def clusters() -> dict[str, str]:
    tid = pd.read_csv(ROOT / "artifacts" / "c1_target_identity.csv")
    name = dict(zip(tid.tid, tid.name))
    return name


def boot(vals: dict[str, float], clus: dict[str, str], n: int = BOOT):
    """Resample CLUSTERS with replacement; statistic = unweighted dataset mean."""
    by: dict[str, list[float]] = {}
    for ds, v in vals.items():
        if v is not None and np.isfinite(v):
            by.setdefault(clus.get(ds.split("-")[0], ds.split("-")[0]), []).append(v)
    if not by:
        return None
    keys = list(by)
    pt = float(np.mean([v for vs in by.values() for v in vs]))
    dr = np.empty(n)
    for b in range(n):
        pick = RNG.integers(0, len(keys), len(keys))
        dr[b] = np.mean([v for j in pick for v in by[keys[j]]])
    return dict(point=pt, lo=float(np.percentile(dr, 2.5)),
                hi=float(np.percentile(dr, 97.5)), draws=dr,
                n_ds=sum(len(v) for v in by.values()), n_clus=len(keys))


def p_vs(dr: np.ndarray, null: float) -> float:
    k_lo = int((dr <= null).sum())
    k_hi = int((dr >= null).sum())
    return float(min(1.0, 2.0 * (min(k_lo, k_hi) + 1) / (len(dr) + 1)))


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        prev = max(prev, min(1.0, (len(items) - i) * p))
        out[k] = prev
    return out


def ratios(d: pd.DataFrame, meth: str, cc: str, gc: str) -> dict[str, float]:
    """R_d = sum_r C / sum_r g over that method's eligible replicates."""
    g = d[d.method == meth]
    out = {}
    for ds, sub in g.groupby("dataset"):
        den = sub[gc].sum()
        if den > 0:
            out[ds] = sub[cc].sum() / den
    return out


def paired(d: pd.DataFrame, a: str, b: str, cc: str, gc: str):
    """R_d for both methods over the SAME eligible replicates, and components."""
    da, db = d[d.method == a], d[d.method == b]
    ra, rb, dc, dy, dal = {}, {}, {}, {}, {}
    for ds in sorted(set(da.dataset) & set(db.dataset)):
        sa, sb = da[da.dataset == ds], db[db.dataset == ds]
        common = sorted(set(sa.rep) & set(sb.rep))
        sa, sb = sa[sa.rep.isin(common)], sb[sb.rep.isin(common)]
        if not common:
            continue
        ga, gb = sa[gc].sum(), sb[gc].sum()
        ca, cb = sa[cc].sum(), sb[cc].sum()
        aa, ab = ca - ga, cb - gb
        dc[ds], dy[ds], dal[ds] = ca - cb, ga - gb, aa - ab
        if ga > 0 and gb > 0:
            ra[ds], rb[ds] = ca / ga, cb / gb
    diff = {ds: ra[ds] - rb[ds] for ds in ra}
    return ra, rb, diff, dc, dy, dal


def fmt(r, nd=3):
    if r is None:
        return "n/a"
    return f"{r['point']:.{nd}f} [{r['lo']:.{nd}f}, {r['hi']:.{nd}f}]"


def report(d: pd.DataFrame, clus, cc="C", gc="g", label="PRIMARY",
           out: list[str] | None = None):
    def say(s: str) -> None:
        print(s)
        if out is not None:
            out.append(s)

    say(f"\n{'=' * 72}\n{label}   ({d.dataset.nunique()} datasets, {len(d)} campaigns)\n{'=' * 72}")

    # ---------------- C1a
    r = boot(ratios(d, "Random", cc, gc), clus)
    say(f"\nC1a  Random vs the analytical reference")
    say(f"     R = {fmt(r)}   ({r['n_ds']} datasets, {r['n_clus']} clusters)")
    say(f"     contains 1.0: {r['lo'] <= 1.0 <= r['hi']}  "
        f"(a CI containing 1.0 does NOT demonstrate equality)")

    # ---------------- C1b
    say(f"\nC1b  conventional exploitative methods vs chance "
        f"(concentration needs the UPPER bound < 1.0)")
    res, ps = {}, {}
    for m in CONV + ["ADCP", "ADXGB"]:
        rr = boot(ratios(d, m, cc, gc), clus)
        res[m] = rr
        if m in CONV:
            ps[m] = p_vs(rr["draws"], 1.0)
    hp = holm(ps)
    for m in CONV + ["ADCP", "ADXGB"]:
        rr = res[m]
        extra = ""
        if m in CONV:
            extra = (f"  p={ps[m]:.4f}  Holm={hp[m]:.4f}  "
                     f"{'BELOW CHANCE' if rr['hi'] < 1.0 else 'not demonstrated'}")
        say(f"     {m:<7} R = {fmt(rr)}{extra}")

    # ---------------- C1c
    say(f"\nC1c  ActiveDelta vs its matched conventional model "
        f"(improvement needs the LOWER bound > 0)")
    ps2, store = {}, {}
    for a, b in PAIRS:
        ra, rb, diff, dc, dy, dal = paired(d, a, b, cc, gc)
        rd = boot(diff, clus)
        store[(a, b)] = (rd, dc, dy, dal)
        ps2[f"{a}-{b}"] = p_vs(rd["draws"], 0.0)
    hp2 = holm(ps2)
    for a, b in PAIRS:
        rd = store[(a, b)][0]
        k = f"{a}-{b}"
        say(f"     {a:<6} - {b:<5} dR = {fmt(rd)}  p={ps2[k]:.4f}  Holm={hp2[k]:.4f}  "
            f"{'IMPROVES' if rd['lo'] > 0 else 'not demonstrated'}")

    # ---------------- C1d
    say(f"\nC1d  yield / allocation decomposition of dC")
    for a, b in PAIRS:
        _, dc, dy, dal = store[(a, b)]
        bc, by_, ba = boot(dc, clus), boot(dy, clus), boot(dal, clus)
        resid = max(abs(dc[k] - (dy[k] + dal[k])) for k in dc)
        say(f"     {a} - {b}:  dC = {fmt(bc)}")
        say(f"        yield      {fmt(by_)}")
        say(f"        allocation {fmt(ba)}")
        say(f"        identity residual {resid:.2e}  "
            f"{'OK' if resid < 1e-10 else 'FAIL'}")

    # ---------------- supporting
    say(f"\n     supporting outcomes (means over campaigns)")
    g = d.groupby("method").agg(hits=("m", "mean"), raw_scaffolds=("s5_raw_scaffolds", "mean"),
                                A=("A", "mean"), n=("m", "size"))
    for m, row in g.iterrows():
        say(f"       {m:<7} hits {row.hits:6.2f}   raw scaffolds {row.raw_scaffolds:6.2f}   "
            f"allocation residual {row.A:+7.3f}   n={int(row.n)}")
    return res


def report_saturation_bins(d: pd.DataFrame, clus: dict[str, str], out: list[str]) -> None:
    """Clustered bootstrap 95% CIs across saturation bins for learned ActiveDelta campaigns."""
    lrn = d[d.method != "Random"].copy()
    lrn["sat"] = lrn["m"] / lrn["n_h"]
    bins = [0.0, 0.30, 0.50, 0.70, 0.85, 1.01]
    labels = ["<=30%", "30-50%", "50-70%", "70-85%", ">85%"]
    lrn["bin"] = pd.cut(lrn["sat"], bins=bins, labels=labels, right=True)
    out.append("\nSATURATION BINS (clustered over protein targets, B=10,000)")
    for lbl in labels:
        sub = lrn[lrn["bin"] == lbl]
        ds_means = sub.groupby("dataset")["R"].mean().to_dict()
        b_res = boot(ds_means, clus)
        if b_res is not None:
            # Keep unweighted campaign mean alongside dataset-clustered CI & check
            camp_mean = float(sub["R"].mean())
            out.append(
                f"  {lbl:<8} n_camp={len(sub):4d}  n_ds={len(ds_means):2d}  "
                f"n_clus={b_res['n_clus']:2d}  camp_mean={camp_mean:.3f}  "
                f"ds_clus={b_res['point']:.3f} [{b_res['lo']:.3f}, {b_res['hi']:.3f}]"
            )
            print(out[-1])


def main() -> None:
    d = pd.read_csv(ROOT / "artifacts" / "c1_campaign_scores.csv")
    clus = clusters()
    lines: list[str] = []

    print(f"loaded {len(d)} campaigns; status {dict(d.status.value_counts())}")
    print(f"unmapped acquired rows: {int(d.unmapped.sum())}")
    zero = (d.m == 0).sum()
    print(f"zero-hit campaigns: {zero}  (retained for yield/raw/allocation)")
    print(f"R undefined: {d.R.isna().sum()}")

    dj = d[d.disjoint]
    report(dj, clus, "C", "g", "PRIMARY -- 79 target-disjoint datasets", lines)
    report_saturation_bins(dj, clus, lines)
    report(d[~d.disjoint], clus, "C", "g", "SECONDARY -- 20 overlapping datasets", lines)
    report(dj[dj.low_overlap], clus, "C", "g",
           "S1 -- low-compound-overlap population (<=20%)", lines)
    report(dj, clus, "s2_C", "s2_g", "S2 -- deduplicated by canonical SMILES", lines)
    report(dj, clus, "s3_C", "s3_g", "S3 -- acyclic retained as hits, no family", lines)
    report(dj[~dj.two_seed], clus, "C", "g",
           "S4 -- excluding the 4 two-seed-pair datasets", lines)
    report(dj, clus, "s6_C", "s6_g", "S6 -- Butina families at 0.4", lines)
    report(dj, clus, "s7_C", "s7_g", "S7 -- F_seed = all seed scaffolds", lines)

    (ROOT / "artifacts" / "c1" / "results.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwritten -> artifacts/c1/results.txt")


if __name__ == "__main__":
    main()
