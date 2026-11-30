"""C1 external confirmation (ICML 2027 wide). Regenerate: uv run --locked python figs/c1_confirmation.py

Panel (a) and (b) recompute from artifacts/c1_campaign_scores.csv (79 target-disjoint datasets).
Panel (c) plots the early-round low-saturation trajectory from artifacts/rev/c1_early_summary.csv.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figs"))

import trustmol  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from orx_figstyle import BASELINE, PALETTE, WIDE, family, figure_grid, panel_labels, save, use_style  # noqa: E402

from scripts.c1_analyze import boot, clusters, paired, ratios  # noqa: E402

METHODS = ["Random", "CP", "ADCP", "XGB", "ADXGB", "RF"]
NICE = {"Random": "Random", "CP": "Chemprop", "ADCP": "AD-Chemprop",
        "XGB": "XGBoost", "ADXGB": "AD-XGBoost", "RF": "Random forest"}


def main() -> None:
    use_style()
    d = pd.read_csv(ROOT / "artifacts" / "c1_campaign_scores.csv")
    d = d[d.disjoint]
    clus = clusters()
    early = pd.read_csv(ROOT / "artifacts" / "rev" / "c1_early_summary.csv")

    res = {m: boot(ratios(d, m, "C", "g"), clus) for m in METHODS}

    fig, axes = figure_grid(1, 3, width=WIDE, ratio=0.31)
    blue = family("blue", 3)
    red = family("red", 2)[1]

    # ---------------- panel a: conditional coverage ratio at B=200
    ax = axes[0]
    cols = {"Random": BASELINE, "CP": blue[1], "XGB": blue[1], "RF": blue[1],
            "ADCP": red, "ADXGB": red}
    ys = np.arange(len(METHODS))[::-1]
    for y, m in zip(ys, METHODS):
        r = res[m]
        ax.errorbar(r["point"], y, xerr=[[r["point"] - r["lo"]], [r["hi"] - r["point"]]],
                    fmt="o", ms=3.8, capsize=2.0, lw=1.0, color=cols[m], zorder=3)
    ax.axvline(1.0, color="0.35", lw=0.9, ls="--", zorder=1)
    ax.text(0.996, len(METHODS) - 0.35, "chance", color="0.35", fontsize=6.0,
            ha="right", va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([NICE[m] for m in METHODS], fontsize=6.5)
    ax.set_ylim(-0.7, len(METHODS) + 0.3)
    ax.set_xlim(0.90, 1.03)
    ax.set_xlabel("$R = C/g(m)$ at $B=200$")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="none", ms=3.8, color=blue[1], label="Base"),
            Line2D([], [], marker="o", ls="none", ms=3.8, color=red, label="ActiveDelta"),
        ],
        loc="upper left", fontsize=6.0, frameon=False, handletextpad=0.25,
    )

    # ---------------- panel b: yield / allocation decomposition
    ax = axes[1]
    rows, labels, colors = [], [], []
    short = {"ADCP": ("AD-CP", "CP"), "ADXGB": ("AD-XGB", "XGB")}
    for a, b in [("ADCP", "CP"), ("ADXGB", "XGB")]:
        _, _, _, dc, dy, dal = paired(d, a, b, "C", "g")
        na, nb = short[a]
        for nm, vals, c in (("total $\\Delta C$", dc, "0.2"),
                            ("  yield ($\\Delta g$)", dy, red),
                            ("  alloc. ($\\Delta A$)", dal, blue[1])):
            rows.append(boot(vals, clus))
            labels.append(f"{na} $-$ {nb} ($\\Delta C$)" if nm.startswith("total") else nm)
            colors.append(c)
    ys = np.arange(len(rows))[::-1]
    for y, r, c in zip(ys, rows, colors):
        ax.errorbar(r["point"], y, xerr=[[r["point"] - r["lo"]], [r["hi"] - r["point"]]],
                    fmt="o", ms=3.8, capsize=2.0, lw=1.0, color=c, zorder=3)
    ax.axvline(0.0, color="0.35", lw=0.9, ls="--", zorder=1)
    ax.axhline(2.5, color="0.82", lw=0.6, ls=":", zorder=1)
    ax.text(0.25, len(rows) - 0.32, "no change", color="0.35", fontsize=6.0,
            ha="left", va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=6.3)
    ax.set_ylim(-0.7, len(rows) + 0.25)
    ax.set_xlabel("$\\Delta$ hit-bearing scaffolds")

    # ---------------- panel c: early-round trajectory across B in {20, 40, 60, 100, 200}
    ax = axes[2]
    bs = [20, 40, 60, 100, 200]
    xs = np.arange(len(bs))
    styles = [
        ("Random", BASELINE, "-", "o", "Random"),
        ("ADCP", red, "-", "s", "AD-CP"),
        ("CP", blue[1], "--", "^", "Chemprop"),
        ("ADXGB", PALETTE["orange"], "-", "P", "AD-XGB"),
        ("XGB", PALETTE["green"], "-.", "D", "XGBoost"),
        ("RF", PALETTE["purple"], ":", "v", "Random forest"),
    ]
    for meth, col, ls, mk, lbl in styles:
        sub = early[early.method == meth].set_index("B").loc[bs]
        ax.errorbar(
            xs, sub["R"],
            yerr=[sub["R"] - sub["R_lo"], sub["R_hi"] - sub["R"]],
            fmt=f"{mk}{ls}", ms=3.0, lw=1.0, capsize=1.5, color=col,
            label=lbl, zorder=3,
        )
    ax.axhline(1.0, color="0.35", lw=0.9, ls="--", zorder=1)
    ax.text(3.45, 1.015, "chance", color="0.35", fontsize=5.8, ha="center", va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(b) for b in bs], fontsize=6.5)
    ax.set_xlim(-0.25, len(bs) - 0.75)
    ax.set_ylim(0.58, 1.07)
    ax.set_xlabel("Acquisition budget $B$")
    ax.set_ylabel("$R = C/g(m)$")
    ax.legend(fontsize=5.3, loc="lower right", frameon=False, ncol=2, columnspacing=0.6, handlelength=1.2)

    panel_labels(axes)
    print(save(fig, "figs/c1_confirmation"))

    for m in METHODS:
        r = res[m]
        print(f"  {m:<7} {r['point']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")


if __name__ == "__main__":
    main()
