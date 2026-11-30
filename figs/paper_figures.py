"""Manuscript Figures 2-5 (ICML 2027 widths). Regenerate: uv run --locked python figs/paper_figures.py

Every value is read directly from the verified CSV summaries in artifacts/rev/
and artifacts/excess_coverage_full.csv. Figure 6 is built by figs/c1_confirmation.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figs"))

import trustmol  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from orx_figstyle import BASELINE, PALETTE, WIDE, family, figure_grid, panel_labels, save, use_style  # noqa: E402

A = ROOT / "artifacts"
REV = A / "rev"

NICE = {
    "random": "Random",
    "POTENCY_ORACLE": "Potency oracle*",
    "ecov_l20.0": "ecov ($\\lambda=20$)",
    "ucb_b8": "UCB ($\\beta=8$)",
    "ecovj_l4.0": "ecov (joint, $\\lambda=4$)",
    "ecovi_l4.0": "ecov (indep., $\\lambda=4$)",
    "tied_e0.4": "Prob. tied ($\\epsilon=0.4$)",
    "ecov_l4.0": "ecov ($\\lambda=4$)",
    "ecov_l4": "ecov ($\\lambda=4$)",
    "plan_indicator": "Planner (indic.)",
    "thompson": "Thompson",
    "plan_sqrt": "Planner (sqrt)",
    "qpo": "qPO",
    "dpp_a0.5": "DPP",
    "tied_e0": "Prob. greedy",
    "pgreedy": "Prob. greedy",
    "ucb_b1": "UCB ($\\beta=1$)",
    "kcover_k1": "Reservation",
    "greedy_mu": "Mean greedy",
}


# ---------------------------------------------------------------- Figure 2 in paper (figure*, WIDE)
def fig1(pareto: pd.DataFrame, endp: pd.DataFrame):
    # Three panels of one quantity: raw counts against chance (a), the ratio
    # those counts imply (b), and the decomposition of the gap (c). (b) used to
    # be a separate column-width figure, which drifted two pages past its
    # citation and left a half-empty column behind it.
    fig, axes = figure_grid(1, 3, width=WIDE, ratio=0.44,
                            gridspec_kw={"width_ratios": [1.26, 1.0, 1.04]})
    ax = axes[0]
    p_idx = pareto.set_index("cell")
    e_idx = endp.set_index("cell")
    blue = family("blue", 2)[1]

    # Reference curves anchored to dataset-matched (hits, g, C_pot_matched) across the frontier
    pot = pd.read_csv(REV / "potency_oracle.csv").set_index("m")
    anchors = [
        "random", "ucb_b8", "ecov_l20.0", "plan_indicator", "thompson",
        "ecov_l4.0", "plan_sqrt", "tied_e0.15", "tied_e0", "greedy_mu", "ucb_b1",
    ]
    anc_df = e_idx.loc[anchors].sort_values("hits")
    m_curve = np.concatenate(([5.0], anc_df["hits"].to_numpy()))
    g_curve = np.concatenate(([pot.loc[5, "g"]], anc_df["g"].to_numpy()))
    cp_curve = np.concatenate(([pot.loc[5, "C_pot"]], anc_df["C_pot_matched"].to_numpy()))

    ax.plot(m_curve, g_curve, "-", color="0.50", lw=1.15, zorder=1,
            label="chance $g(m)$")
    ax.plot(m_curve, cp_curve, "--", color="0.22", lw=1.1, zorder=2,
            label="potency oracle")

    # Swept frontier curves
    ecov_seq = ["ecov_l0.0", "ecov_l0.25", "ecov_l0.5", "ecov_l1.0", "ecov_l2.0", "ecov_l4.0", "ecov_l8.0", "ecov_l20.0"]
    ecov_df = p_idx.loc[ecov_seq]
    ax.plot(ecov_df["hits"], ecov_df["C"], "o-", ms=3.2, lw=1.2, color=blue, zorder=4,
            label="ecov ($\\lambda=0{\\to}20$)")

    ucb_seq = ["ucb_b0.5", "ucb_b1", "ucb_b2", "ucb_b4", "ucb_b8"]
    ucb_df = p_idx.loc[ucb_seq]
    ax.plot(ucb_df["hits"], ucb_df["C"], "s--", ms=2.9, lw=1.05, color=PALETTE["purple"], zorder=3,
            label="UCB ($\\beta=0.5{\\to}8$)")

    tied_seq = ["tied_e0", "tied_e0.05", "tied_e0.1", "tied_e0.15", "tied_e0.25", "tied_e0.4"]
    tied_df = p_idx.loc[tied_seq]
    ax.plot(tied_df["hits"], tied_df["C"], "^-.", ms=3.0, lw=1.05, color=PALETTE["red"], zorder=3,
            label="Prob. tied ($\\epsilon=0{\\to}0.4$)")

    # Core heuristic singletons & Random
    singles = ["thompson", "plan_sqrt", "plan_indicator", "qpo", "dpp_a0.5", "kcover_k1", "greedy_mu"]
    s_df = p_idx.loc[singles]
    ax.plot(s_df["hits"], s_df["C"], "D", ms=3.4, color=PALETTE["green"], zorder=5,
            label="other policies")
    rnd = p_idx.loc["random"]
    ax.plot([rnd["hits"]], [rnd["C"]], "o", ms=4.0, color="0.35", zorder=6)

    # Residual segments A = C - g(m) connecting directly to chance g(m)
    for cell in ("random", "thompson", "greedy_mu", "ecov_l4.0", "ecov_l20.0"):
        rr = p_idx.loc[cell]
        ax.plot([rr["hits"], rr["hits"]], [rr["C"], rr["g"]], ":", color="0.72", lw=0.85, zorder=1)

    # Clean non-overlapping callouts for all key points and singleton diamonds
    callouts = [
        ("random", 0.2, 0.48, "center", "bottom", "0.35", "Random"),
        ("ucb_b8", 0.0, 0.45, "center", "bottom", PALETTE["purple"], "UCB ($\\beta=8$)"),
        ("ecov_l20.0", 0.9, 0.25, "left", "center", blue, "ecov ($\\lambda=20$)"),
        ("ecov_l4.0", 1.1, 0.35, "left", "bottom", blue, "ecov ($\\lambda=4$)"),
        ("plan_indicator", 0.0, 0.42, "center", "bottom", PALETTE["green"], "Planner (indic.)"),
        ("thompson", -0.7, -0.42, "right", "top", PALETTE["green"], "Thompson"),
        ("qpo", -0.5, -0.55, "center", "top", PALETTE["green"], "qPO"),
        ("plan_sqrt", -0.7, 0.25, "right", "bottom", PALETTE["green"], "Planner (sqrt)"),
        ("dpp_a0.5", 0.9, 0.0, "left", "center", PALETTE["green"], "DPP"),
        ("greedy_mu", -0.8, -0.58, "right", "top", PALETTE["green"], "Mean greedy"),
    ]
    for cell, dx, dy, ha, va, col, txt in callouts:
        rr = p_idx.loc[cell]
        ax.text(rr["hits"] + dx, rr["C"] + dy, txt, fontsize=5.6, color=col, ha=ha, va=va)

    ax.set_xlim(7.0, 52.0)
    ax.set_ylim(0.8, 12.6)
    ax.set_xlabel("Hits found $m$")
    ax.set_ylabel("New hit-bearing families $C$")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2)

    # (b) the same campaigns as a ratio to chance, with clustered intervals.
    # Hit counts are not annotated here: they are panel (a)'s x axis.
    ax = axes[1]
    order = [
        "ecov_l20.0", "ucb_b8", "ecovj_l4.0", "ecovi_l4.0", "tied_e0.4",
        "random", "ecov_l4.0", "plan_indicator", "POTENCY_ORACLE",
        "thompson", "plan_sqrt", "qpo", "dpp_a0.5", "tied_e0",
        "ucb_b1", "kcover_k1", "greedy_mu",
    ]
    orc_g = e_idx.loc["greedy_mu"]
    rows = []
    for c in order:
        if c == "POTENCY_ORACLE":
            rows.append(dict(cell=c, R=orc_g["R_pot_matched"],
                             lo=orc_g["R_pot_lo"], hi=orc_g["R_pot_hi"]))
        else:
            r = p_idx.loc[c]
            rows.append(dict(cell=c, R=r["R_rom"], lo=r["R_rom_lo"], hi=r["R_rom_hi"]))
    t = pd.DataFrame(rows)
    yb = np.arange(len(t))[::-1]
    high_set = {"ecov_l20.0", "ucb_b8", "ecovj_l4.0", "ecovi_l4.0", "tied_e0.4"}
    for yy, r in zip(yb, t.itertuples()):
        if r.cell == "random":
            col, mk = BASELINE, "o"
        elif r.cell == "POTENCY_ORACLE":
            col, mk = "0.22", "D"
        elif r.cell in high_set:
            col, mk = PALETTE["red"], "s"
        else:
            col, mk = blue, "o"
        ax.errorbar(r.R, yy, xerr=[[r.R - r.lo], [r.hi - r.R]], fmt=mk, ms=3.0,
                    capsize=1.6, lw=0.9, color=col, zorder=3)
    ax.axvline(1.0, color="0.35", lw=0.9, ls="--", zorder=1)
    ax.text(1.04, -0.5, "chance", color="0.35", fontsize=5.8, ha="left", va="bottom")
    ax.set_yticks(yb)
    ax.set_yticklabels([NICE[c] for c in t.cell], fontsize=5.8)
    ax.set_ylim(-0.9, len(t) - 0.3)
    ax.set_xlim(0.0, 2.02)
    ax.set_xlabel("Coverage ratio $R = C/g(m)$")

    # (c) decomposition against random with net delta C marker
    ax = axes[2]
    show = ["ecov_l20.0", "ecov_l4.0", "thompson", "plan_sqrt", "dpp_a0.5", "tied_e0", "greedy_mu"]
    sub_b = p_idx.loc[show]
    y = np.arange(len(show))[::-1]
    yld = sub_b["dg_vs_rnd"].to_numpy()
    alloc = sub_b["dA_vs_rnd"].to_numpy()
    net = sub_b["dC_vs_rnd"].to_numpy()

    h_yld = ax.barh(y, yld, height=0.52, color=PALETTE["red"], zorder=3, label="yield $\\Delta g$")
    lefts = np.where(alloc >= 0, yld, 0.0)
    h_alloc = ax.barh(y, alloc, left=lefts, height=0.52, color=blue, zorder=3, label="allocation $\\Delta A$")
    h_net = ax.scatter(net, y, marker="D", s=16, color="0.1", zorder=5, label="net $\\Delta C$")

    ax.axvline(0, color="0.35", lw=0.9, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([NICE[c] for c in show], fontsize=6.5)
    ax.set_ylim(-0.65, len(show) - 0.35)
    ax.set_xlim(-8.8, 8.2)
    ax.set_xlabel("$\\Delta C$ vs. Random (families)")
    ax.legend(handles=[h_alloc, h_yld, h_net],
              labels=["allocation $\\Delta A$", "yield $\\Delta g$", "net $\\Delta C$"],
              fontsize=6.0, loc="upper left", frameon=False, borderaxespad=0.2)
    panel_labels(axes)
    print(save(fig, "figs/fig1_framework"))


# ---------------------------------------------------------------- Figure 4 in paper (figure*, WIDE)
def fig3():
    d = pd.read_csv(REV / "uncertainty_interventions.csv")
    fig, axes = figure_grid(1, 3, width=WIDE, ratio=0.33, sharey=True)
    pol_style = {
        "greedy_mu": ("Mean greedy", family("blue", 2)[1], "o", "-"),
        "pgreedy": ("Prob. greedy", PALETTE["orange"], "s", "--"),
        "ucb_b1": ("UCB ($\\beta=1$)", PALETTE["purple"], "^", "-."),
        "thompson": ("Thompson", PALETTE["green"], "D", ":"),
        "ecov_l4": ("ecov ($\\lambda=4$)", PALETTE["red"], "v", "-"),
    }
    specs = [
        ("synth_shrink", "Unfamiliar spread multiplier $\\gamma$", [1.0, 0.75, 0.5, 0.25],
         ["greedy_mu", "pgreedy", "ecov_l4"]),
        ("gp_alpha", "Real GP spread eq. $\\alpha$", [0.0, 0.5, 1.0],
         ["greedy_mu", "pgreedy", "ucb_b1", "thompson", "ecov_l4"]),
        ("gp_var_scale", "Real GP std multiplier $\\tau_\\sigma$", [1.0, 1.33, 2.0, 3.0],
         ["pgreedy", "ucb_b1", "thompson", "ecov_l4"]),
    ]
    handles_map = {}
    for idx, (ax, (kind, xlab, levels, pols)) in enumerate(zip(axes, specs)):
        sub_k = d[d["kind"] == kind]
        x = np.arange(len(levels))
        for p in pols:
            lbl, col, mk, ls = pol_style[p]
            gp = sub_k[sub_k["policy"] == p].set_index("level").loc[levels]
            ms = 4.2 if (kind == "synth_shrink" and p == "greedy_mu") else (2.7 if (kind == "synth_shrink" and p == "pgreedy") else 3.2)
            err = ax.errorbar(
                x, gp["R"], yerr=[gp["R"] - gp["R_lo"], gp["R_hi"] - gp["R"]],
                fmt=f"{mk}{ls}", ms=ms, lw=1.05, capsize=1.8, color=col, label=lbl, zorder=3,
            )
            if p not in handles_map or kind == "gp_alpha":
                handles_map[p] = err
        ax.axhline(1.0, color="0.35", lw=0.9, ls="--", zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lv:g}" for lv in levels], fontsize=6.5)
        ax.set_xlabel(xlab, fontsize=7.0)
        ax.set_ylim(0.0, 2.75)
    axes[0].text(2.35, 1.04, "chance", color="0.35", fontsize=5.8, ha="right", va="bottom")
    axes[0].text(1.45, 0.30, "Mean & Prob. greedy\n(identical ranking)", color="0.30", fontsize=5.5, ha="center", va="top")
    axes[2].text(2.95, 0.45, "Prob. greedy ceiling\n($\\hat{p}_u \\to 0.5$)", color=PALETTE["orange"], fontsize=5.5, ha="right", va="top")
    axes[0].set_ylabel("$R = C/g(m)$")
    panel_labels(axes)
    fig.legend(
        handles=[handles_map[p] for p in ("greedy_mu", "pgreedy", "ucb_b1", "thompson", "ecov_l4")],
        labels=[pol_style[p][0] for p in ("greedy_mu", "pgreedy", "ucb_b1", "thompson", "ecov_l4")],
        loc="outside upper center", fontsize=6.0, ncol=5, frameon=False, handlelength=1.4,
    )
    print(save(fig, "figs/fig3_mechanism"))


# ---------------------------------------------------------------- Figure 5 in paper (figure*, WIDE)
def fig4():
    fig, axes = figure_grid(1, 3, width=WIDE, ratio=0.29)
    blue = family("blue", 2)[1]

    # (a) tail share / pool share by competent surrogate (with realized hits m shown)
    sc = pd.read_csv(REV / "surrogates_competent.csv")
    sur_order = [("gp", "Tanimoto GP"), ("rf", "Random forest"),
                 ("gbdt", "GBDT"), ("mlp_torch", "Deep ensemble")]
    sc_i = sc.set_index("surrogate")
    ax = axes[0]
    y = np.arange(len(sur_order))[::-1]
    for yy, (k, nm) in zip(y, sur_order):
        r = sc_i.loc[k]
        ax.errorbar(r["tail_ratio"], yy, xerr=[[r["tail_ratio"] - r["tail_lo"]], [r["tail_hi"] - r["tail_ratio"]]],
                    fmt="o", ms=3.8, capsize=2.0, lw=1.05, color=blue, zorder=3)
        ax.text(1.22, yy, f"{r['hits']:.1f}", fontsize=5.7, color="0.35", ha="right", va="center")
    ax.axvline(1.0, color="0.35", lw=0.9, ls="--", zorder=1)
    ax.text(0.96, -0.55, "parity", color="0.35", fontsize=5.8, ha="right", va="bottom")
    ax.text(1.22, len(sur_order) - 0.35, "Hits $m$", color="0.35", fontsize=5.6, ha="right", va="bottom", fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([nm for _, nm in sur_order], fontsize=6.5)
    ax.set_ylim(-0.7, len(sur_order) - 0.1)
    ax.set_xlim(0.0, 1.26)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Tail share $\\div$ pool share")

    # (b) fixed-state prevalence vs precision@5 across all 4 competent surrogates
    fs = pd.read_csv(REV / "surrogates_fixed_state.csv").set_index("model")
    fs_order = [
        ("true_prevalence", "True hit prev.", BASELINE),
        ("gp", "Tanimoto GP", PALETTE["red"]),
        ("rf", "Random forest", blue),
        ("gbdt", "GBDT", PALETTE["green"]),
        ("mlp_torch", "Deep ensemble", PALETTE["purple"]),
    ]
    ax = axes[1]
    y = np.arange(len(fs_order))[::-1]
    for yy, (k, nm, col) in zip(y, fs_order):
        r = fs.loc[k]
        ax.errorbar(r["ratio"], yy, xerr=[[r["ratio"] - r["lo"]], [r["hi"] - r["ratio"]]],
                    fmt="o", ms=3.8, capsize=2.0, lw=1.05, color=col, zorder=3)
    ax.axhline(3.5, color="0.80", lw=0.65, ls=":", zorder=1)
    ax.axvline(1.0, color="0.35", lw=0.9, ls="--", zorder=1)
    ax.text(0.96, -0.55, "parity", color="0.35", fontsize=5.8, ha="right", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels([nm for _, nm, _ in fs_order], fontsize=6.5)
    ax.set_ylim(-0.7, len(fs_order) - 0.25)
    ax.set_xlim(0.0, 1.15)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Unf. $\\div$ fam. (prev. / prec.@5)")

    # (c) unconfounded 2x2 representations on matched fixed GP states
    rp = pd.read_csv(REV / "reps_2x2_fixed.csv").set_index("rep")
    rep_order = [
        ("fp", "Morgan + Tan."),
        ("fp_rbf", "Morgan + RBF"),
        ("desc", "Desc. + RBF"),
        ("jepa", "Mol-JEPA + cos."),
        ("jepa_rbf", "Mol-JEPA + RBF"),
        ("fp_jepa", "Morgan + JEPA"),
    ]
    rep_order = [(k, nm) for k, nm in rep_order if k in rp.index]
    ax = axes[2]
    y = np.arange(len(rep_order))[::-1]
    for yy, (k, nm) in zip(y, rep_order):
        r = rp.loc[k]
        ax.errorbar(r["prec_ratio_rom"], yy,
                    xerr=[[r["prec_ratio_rom"] - r["rom_lo"]], [r["rom_hi"] - r["prec_ratio_rom"]]],
                    fmt="o", ms=3.8, capsize=2.0, lw=1.05, color=blue, zorder=3)
    ax.axvline(1.0, color="0.35", lw=0.9, ls="--", zorder=1)
    ax.text(0.96, -0.55, "parity", color="0.35", fontsize=5.8, ha="right", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels([nm for _, nm in rep_order], fontsize=6.3)
    ax.set_ylim(-0.7, len(rep_order) - 0.25)
    ax.set_xlim(0.0, 1.15)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Unf. $\\div$ fam. precision@5")

    panel_labels(axes)
    print(save(fig, "figs/fig4_generalization"))


def main():
    use_style()
    pareto = pd.read_csv(REV / "pareto_summary.csv")
    endp = pd.read_csv(REV / "endpoint_vs_potency_oracle.csv")
    fig1(pareto, endp)
    fig3()
    fig4()


if __name__ == "__main__":
    main()
