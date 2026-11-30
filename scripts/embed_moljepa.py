"""Embed every dataset's SMILES with Mol-JEPA. Runs OUTSIDE the project environment.

Mol-JEPA (Rottach et al., NeurIPS 2026, arXiv:2608.22642) needs transformers==4.50.3 and
torch-geometric, which this project does not depend on. Run it isolated:

    uv run --isolated --no-project --python 3.12 \
      --with "transformers==4.50.3" --with torch --with torch-geometric \
      --with safetensors --with rdkit --with molfeat --with numpy \
      python -I scripts/embed_moljepa.py

Version note: transformers>=4.51 initialises models on the meta device, and Mol-JEPA's
`SpectralEmbedding.__init__` builds buffers with torch.linspace/torch.full and then
multiplies them, which mixes a cpu tensor into a meta context and raises
"Tensor on device cpu is not on the expected device meta!". 4.50.3 is what their
requirements.txt pins and it loads cleanly. `low_cpu_mem_usage=False` alone does not fix
it, nor does a `torch.device("cpu")` context.

ROW ALIGNMENT IS THE WHOLE RISK. Embeddings are joined to labels by position, so a single
dropped molecule shifts every later row onto the wrong label and produces a surrogate
that looks merely weak rather than broken. Every input row therefore gets an output row:
molecules Mol-JEPA cannot process are written as NaN and reported, never skipped.

Writes data/processed/embeddings/moljepa/<dataset>.npy, shape (n_rows, 512), float32.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed" / "smiles"
OUT = ROOT / "data" / "processed" / "embeddings" / "moljepa"
BATCH = 64
DIM = 512


def embed_batch(model, smiles: list[str]) -> np.ndarray:
    with torch.no_grad():
        out = model(smiles)
    return out.cls.detach().cpu().float().numpy()


def main() -> None:
    torch.set_num_threads(6)  # workstation cap; see trustmol/runtime.py
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.txt"))
    if not files:
        raise SystemExit(f"no SMILES dumps in {SRC}; run scripts/dump_smiles.py first")

    model = AutoModel.from_pretrained(
        "Flogrammer/Mol-JEPA", trust_remote_code=True, low_cpu_mem_usage=False
    ).eval()
    print(f"Mol-JEPA loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")

    t0, grand_bad = time.time(), 0
    for f in files:
        name = f.stem
        dest = OUT / f"{name}.npy"
        smiles = f.read_text(encoding="utf-8").splitlines()
        if dest.exists() and np.load(dest).shape[0] == len(smiles):
            print(f"  {name:>18}  cached")
            continue

        emb = np.full((len(smiles), DIM), np.nan, dtype=np.float32)
        bad = []
        for i in range(0, len(smiles), BATCH):
            chunk = smiles[i:i + BATCH]
            try:
                emb[i:i + len(chunk)] = embed_batch(model, chunk)
            except Exception:
                # Fall back to one at a time so one bad molecule cannot void a batch.
                for j, s in enumerate(chunk):
                    try:
                        emb[i + j] = embed_batch(model, [s])[0]
                    except Exception:
                        bad.append(i + j)
        np.save(dest, emb)
        grand_bad += len(bad)
        flag = f"  {len(bad)} unembeddable -> NaN" if bad else ""
        print(f"  {name:>18}  {len(smiles):6d} rows{flag}")

    print(f"\n{len(files)} datasets in {time.time() - t0:.0f}s, "
          f"{grand_bad} unembeddable molecules written as NaN")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
