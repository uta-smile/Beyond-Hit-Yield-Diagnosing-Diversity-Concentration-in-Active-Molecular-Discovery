"""Build GLARE's featurized MasterDataset for one target, deterministically.

Mirrors the dataset-construction block of their preprocess_data_enamine.py /
preprocess_data.py exactly, without modifying their code. Run with
PYTHONHASHSEED fixed, or the screening pool will differ between invocations
(see Gate 1d).

Regenerating actives.smi/inactives.smi is NOT possible: the scores file those
are derived from is not shipped in the repository. We therefore start from the
.smi files as published, which is what their own pipeline reads anyway.
"""

import os
import sys
import time

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from data_prep import MasterDataset, get_data, similarity_vectors, split_data  # noqa: E402

LITPCBA = {"ALDH1", "PKM2", "VDR"}


def main() -> None:
    ds = sys.argv[1] if len(sys.argv) > 1 else "Enamine50k"
    seed = os.environ.get("PYTHONHASHSEED", "<unset>")
    print(f"  building {ds}   PYTHONHASHSEED={seed}")
    if seed == "<unset>":
        print("  REFUSING: the pool is non-deterministic without a fixed hash seed")
        sys.exit(2)

    t0 = time.time()
    df = get_data(dataset=ds)
    if ds in LITPCBA:
        scr, tst = 100000, 20000
    else:
        scr, tst = df.shape[0] - 2, 2
    df_screen, df_test = split_data(df, screen_size=scr, test_size=tst, dataset=ds)
    print(f"  pool {len(df_screen)} ({int(df_screen.y.sum())} hits), "
          f"test {len(df_test)}   [{time.time() - t0:.0f}s]")

    t1 = time.time()
    MasterDataset(name="screen", df=df_screen, overwrite=True, dataset=ds)
    print(f"  screen MasterDataset built   [{time.time() - t1:.0f}s]")
    t2 = time.time()
    MasterDataset(name="test", df=df_test, overwrite=True, dataset=ds)
    print(f"  test MasterDataset built     [{time.time() - t2:.0f}s]")

    t3 = time.time()
    try:
        similarity_vectors(df_screen, df_test, dataset=ds)
        print(f"  similarity vectors built     [{time.time() - t3:.0f}s]")
    except Exception as e:  # noqa: BLE001
        print(f"  similarity_vectors failed: {type(e).__name__}: {e}")

    print(f"  TOTAL {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
