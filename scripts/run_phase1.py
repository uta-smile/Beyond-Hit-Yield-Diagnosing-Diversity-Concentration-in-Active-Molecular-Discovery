"""Phase 1 sweep: how much headroom is there above a simple baseline?

This is not "implement the baselines because the roadmap lists them". The sweep
exists to measure one quantity:

    captured = (best_simple_policy - random) / (oracle - random)

the fraction of the available advantage that a plain surrogate policy already
takes. Whatever is left is the entire space in which reliability-aware planning
and set-level credit assignment could ever demonstrate anything. If simple
policies capture nearly all of it, the framework is being built into a ceiling
and should be rethought before, not after, it is implemented.

Every policy on a given (dataset, seed) sees the identical seed split and
candidate pool, so comparisons are paired.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Import order matters and is load-bearing: importing the package applies the
# BLAS thread limits, and OpenBLAS fixes its thread pool the moment NumPy loads.
# NumPy imported first means the caps silently do nothing.
import trustmol  # noqa: E402,F401  (isort: skip)

import concurrent.futures as cf  # noqa: E402
import multiprocessing as mp  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from trustmol.chem.families import assign  # noqa: E402
from trustmol.data.moleculeace import DATASETS as MACE_SETS  # noqa: E402
from trustmol.data.moleculeace import load_dataset  # noqa: E402
from trustmol.data.retrodmta import POTENCY_COLUMN, TARGETS, load_campaign  # noqa: E402
from trustmol.evaluation.campaign import CampaignSpec, Dataset, run_campaign  # noqa: E402
from trustmol.models.surrogate import featurize, tanimoto  # noqa: E402
from trustmol.runtime import check_matrix  # noqa: E402

N_SEEDS = 10
#: dpp and qpo are the diversity-aware batch baselines. They exist to test
#: whether methods built for this problem already close the family-coverage gap
#: that Phase 1 found; if they do, the set-level contribution is unnecessary.
POLICIES = (
    "random", "greedy", "ucb", "thompson", "dpp", "dpp_struct",
    "dpp_struct_wide", "qpo", "greedy_kcover", "lookahead", "oracle",
)
SPEC = CampaignSpec(seed_size=100, budget=100, batch_size=5)
FAM_CACHE = ROOT / "data" / "processed" / "families"
#: One file per dataset, written as soon as it finishes. A crash or an
#: interrupted run then costs one dataset, not the whole sweep, and rerunning
#: resumes instead of starting over.
PARTS = ROOT / "artifacts" / "phase1_parts"


def detect_censored(y: np.ndarray) -> np.ndarray:
    """Flag values pinned at the assay's lower bound.

    A value repeated many times at exactly the dataset minimum is a '<' result
    clipped to the detection limit, not a measurement. MMP8 has 114 such
    compounds. They stay in the candidate pool — a real project can and does
    waste budget re-testing inactives — but they are withheld from the
    surrogate's training signal, which would otherwise learn the assay floor as
    though it were chemistry.
    """
    lo = y.min()
    at_lo = y == lo
    return at_lo if at_lo.sum() >= max(10, 0.05 * len(y)) else np.zeros(len(y), bool)


def cached_families(name: str, smiles: list[str]) -> np.ndarray:
    FAM_CACHE.mkdir(parents=True, exist_ok=True)
    path = FAM_CACHE / f"{name}.npy"
    if path.exists():
        return np.load(path, allow_pickle=True)
    fam = np.asarray(assign(smiles, "butina", cutoff=0.4))
    np.save(path, fam)
    return fam


def build_one(name: str) -> Dataset:
    """Build a single dataset by name, for workers that must not pickle arrays."""
    for d in _build(only=name):
        return d
    raise KeyError(name)


def build_datasets() -> list[Dataset]:
    return _build(only=None)


def _build(only: str | None) -> list[Dataset]:
    out: list[Dataset] = []
    for t in TARGETS:
        if only is not None and t != only:
            continue
        df, _ = load_campaign(t, cache_dir=ROOT / "data" / "raw")
        col = POTENCY_COLUMN[t]
        lab = df.loc[df[col].notna()].reset_index(drop=True)
        y = lab[col].to_numpy(float)
        out.append(
            Dataset(
                name=t,
                benchmark="RetroDMTA",
                X=featurize(lab["SMILES"].tolist()),
                y=y,
                families=lab["SERIES_ID"].to_numpy(),
                censored=detect_censored(y),
            )
        )
    for name in MACE_SETS:
        if only is not None and name != only:
            continue
        df = load_dataset(name, cache_dir=ROOT / "data" / "raw" / "moleculeace")
        y = df["potency"].to_numpy(float)
        smiles = df["SMILES"].tolist()
        out.append(
            Dataset(
                name=name,
                benchmark="MoleculeACE",
                X=featurize(smiles),
                y=y,
                families=cached_families(name, smiles),
                censored=detect_censored(y),
            )
        )
    return out


def run_one(name: str) -> str:
    """Run every policy and seed for one dataset and checkpoint it.

    Top-level and taking only a name, so it is picklable and so that workers
    rebuild their own arrays instead of shipping a 100 MB kernel through a pipe.
    """
    ds = build_one(name)
    check_matrix(len(ds.y), dtype_bytes=4, what=f"{name} similarity matrix")
    ds.K = tanimoto(ds.X, ds.X)
    # RetroDMTA carries registration dates, so its seed is the project's own
    # history up to a cut. MoleculeACE has none and must seed at random.
    spec = CampaignSpec(**{**SPEC.__dict__, "temporal_seed": ds.benchmark == "RetroDMTA"})
    rows: list[dict] = []
    for policy in POLICIES:
        for seed in range(N_SEEDS):
            rows.extend(run_campaign(ds, policy, spec, seed))
    pd.DataFrame(rows).to_csv(PARTS / f"{name}.csv", index=False)
    return name


def main() -> None:
    print(f"resource limits: {trustmol.LIMITS.describe()}")
    PARTS.mkdir(parents=True, exist_ok=True)

    all_names = [t for t in TARGETS] + list(MACE_SETS)
    todo = [n for n in all_names if not (PARTS / f"{n}.csv").exists()]
    done = len(all_names) - len(todo)

    # Thread scaling on this workload is flat (scripts/bench_threads.py): the
    # Cholesky factorisations are milliseconds of real work, so BLAS threads
    # contend rather than help. Campaigns are independent, so the parallelism
    # that pays is one process per campaign with a single BLAS thread each.
    workers = int(os.environ.get("TRUSTMOL_WORKERS", trustmol.LIMITS.threads))
    workers = max(1, min(workers, len(todo) or 1))

    print(
        f"{len(all_names)} datasets; {len(POLICIES)} policies x {N_SEEDS} seeds; "
        f"{workers} worker process(es) x 1 BLAS thread"
        + (f"  ({done} already complete, resuming)" if done else "")
    )

    t0 = time.time()
    if workers == 1:
        for n in tqdm(todo, desc="datasets"):
            run_one(n)
    else:
        # Children inherit the environment at spawn, and trustmol pins BLAS on
        # import, so this is what makes each worker single-threaded.
        os.environ["TRUSTMOL_MAX_THREADS"] = "1"
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futures = {ex.submit(run_one, n): n for n in todo}
            for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="datasets"):
                fut.result()  # surface worker exceptions rather than hanging

    out = pd.concat(
        [pd.read_csv(PARTS / f"{n}.csv") for n in all_names], ignore_index=True
    )
    dest = ROOT / "artifacts" / "phase1_campaigns.csv"
    out.to_csv(dest, index=False)
    print(f"\n{len(out)} rows, {time.time()-t0:.0f}s this run -> {dest}")

    # --- headroom at the full budget ---
    final = out[out.budget_spent == out.budget_spent.max()]
    piv = final.pivot_table(
        index=["benchmark", "dataset"], columns="policy", values="hits_found"
    )
    piv["best_simple"] = piv[["greedy", "ucb", "thompson"]].max(axis=1)
    piv["captured_%"] = 100 * (piv["best_simple"] - piv["random"]) / (
        piv["oracle"] - piv["random"]
    )
    piv["headroom_hits"] = piv["oracle"] - piv["best_simple"]

    pd.set_option("display.width", 200)
    print("\n" + "=" * 92)
    print(f"HEADROOM AT BUDGET {SPEC.budget} — hits found, mean of {N_SEEDS} seeds")
    print("=" * 92)
    cols = ["random", "greedy", "ucb", "thompson", "oracle", "captured_%", "headroom_hits"]
    print(piv[cols].round(1).to_string())

    print("\n--- summary ---")
    for bm, g in piv.groupby(level=0):
        print(
            f"  {bm:12s}: simple policies capture "
            f"{g['captured_%'].median():.0f}% of the oracle advantage "
            f"(median), leaving {g['headroom_hits'].median():.0f} hits"
        )
    print(
        f"  {'ALL':12s}: captured median {piv['captured_%'].median():.0f}%, "
        f"headroom median {piv['headroom_hits'].median():.0f} hits"
    )
    piv.to_csv(ROOT / "artifacts" / "phase1_headroom.csv")


if __name__ == "__main__":
    main()
