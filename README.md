# Beyond Hit Yield: Diagnosing Diversity Concentration in Active Molecular Discovery

Code, benchmark loaders, experiment scripts, summary results, and manuscript source for **"Beyond Hit Yield: Diagnosing Diversity Concentration in Active Molecular Discovery"**.

---

## Repository Structure

The repository is organized into four clean components: **Data & Core Library**, **Experiments**, **Results**, and **Paper & Figures**.

```text
├── trustmol/                  # 1. DATA & CORE LIBRARY
│   ├── data/                  #    MoleculeACE (30 sets) & RetroDMTA (4 sets) loaders
│   ├── chem/                  #    ECFP4, Taylor-Butina 0.4, and Bemis-Murcko scaffolds
│   ├── models/                #    Exact TanimotoGP, RF, GBDT, Deep Ensemble
│   ├── acquisitions/          #    Greedy, Prob. greedy, Prob. tied, UCB, DPP, qPO, Thompson
│   ├── planning/              #    Lookahead planner & expected coverage (ecov / ecovi / ecovj)
│   └── evaluation/            #    Hit-conditioned rarefaction g(m), R=C/g(m), ΔC=Δg+ΔA, bootstrap
│
├── scripts/                   # 2. EXPERIMENTS (Only scripts used in the paper)
│   ├── run_phase1.py              # Dataset & scaffold family loader for the 34 primary benchmarks
│   ├── excess_coverage_full.py    # Hit-conditioned rarefaction g(m), R=C/g(m), and ΔC=Δg+ΔA
│   ├── rev_pareto_and_oracle.py   # Yield-allocation Pareto frontier & matched-m potency oracle
│   ├── e7_fidelity_sweep.py       # 7x5 calibrated & within-family correlated noise grid
│   ├── e8_mean_bias.py            # Familiar vs. unfamiliar calibration & dispersion compression
│   ├── e9_shrinkage_intervention.py # Spread compression (γ) & equalization (α) interventions
│   ├── e10_joint_correction.py    # Protein-disjoint dev/test post hoc rescaling evaluation
│   ├── e13_representations.py     # Molecular descriptors & Mol-JEPA representation evaluation
│   ├── rev_mechanistic_audit.py   # Competent surrogates, 3,355 fixed states, VoI, 2x2 representations
│   ├── c1_run.py / c1_analyze.py  # Archived ActiveDelta reanalysis (79 unseen targets, 1,422 runs)
│   ├── c1_early_rounds.py         # Early-budget trajectories (B=20..200) & hit-saturation analysis
│   ├── rev_glare_audit.py         # Online RL stress test (GLARE on 100k LIT-PCBA ALDH1)
│   ├── rev_presub_fixes.py        # Verification audits (E7 parity, fixed Murcko, opportunity prec@5, calibration)
│   ├── e11b_tail_exclusion.py     # Two-state dispersion/tail exclusion -> artifacts/e11b_tail.csv (source of gamma=0.597)
│   ├── rev_threestate_dispersion.py # 3-state dispersion decomposition (law of total variance; Table A8)
│   ├── rev_primary_floor.py       # Attainment floor R_min on the primary benchmark at realised m
│   ├── rev_external_floor.py      # Attainment floor R_min on the ActiveDelta archive, by budget slice
│   └── rev_conditioned_posterior.py # Conditioned-posterior arm of the synthetic control (Table A4)
│
├── artifacts/                 # 3. RESULTS (Final summary CSVs backing paper figures & tables)
│   ├── dataset_inventory.csv      # 34 primary dataset metadata & protein target mapping
│   ├── c1_target_identity.csv     # 79 ActiveDelta protein target mapping
│   ├── c1_campaign_scores.csv     # 1,782 ActiveDelta campaigns (1,422 protein-disjoint)
│   ├── c1/preregistration.md      # Frozen local ActiveDelta reanalysis protocol
│   ├── phase1_campaigns.csv       # Per-round primary campaign records (realised m and C)
│   ├── e11b_tail.csv              # Two-state dispersion; source of gamma=0.597 (Section 4.2)
│   ├── rev/                       # Final table & figure summaries (Pareto, oracle, surrogates,
│   │                              # fixed-state precision@5, VoI, 2x2 representations, GLARE,
│   │                              # three-state dispersion, primary & external attainment floors)
│                                  # (an archive of superseded results and their producing
│                                  # scripts is distributed separately; see below)
│
├── figs/                      # 4. PAPER & FIGURES
│   ├── paper_figures.py           # Generates Figures 2-5 from artifacts/rev/*.csv
│   ├── c1_confirmation.py         # Generates Figure 6 from ActiveDelta summaries
│   ├── diagnostic_framework.tex   # Generates Figure 1 schematic
│   └── *.pdf                      # Vector PDF figures included in paper.tex
├── paper.tex                  # Manuscript LaTeX source
├── paper.pdf                  # Compiled manuscript PDF
└── refs.bib                   # BibTeX bibliography (43 references)
```

---

## Quick Start

### 1. Environment Setup
Requires Python $\ge 3.12$ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

### 2. Reproducing Summary Results & Figures
All summary CSVs used in the paper tables and figures are stored in `artifacts/rev/` and `artifacts/`. To regenerate all manuscript figures (`figs/*.pdf`) directly from the summary results:

```bash
uv run --locked python figs/paper_figures.py
uv run --locked python figs/c1_confirmation.py
```

### 3. Running Experiments
- **Yield-allocation Pareto frontier, true-potency oracle, and intermediate hit milestones ($m^*$):**
  ```bash
  uv run --locked python scripts/rev_pareto_and_oracle.py
  ```
- **Mechanistic interventions ($\gamma, \alpha, \tau_\sigma$), competent surrogates (GP, RF, GBDT, Deep Ensemble), 3,355 fixed decision states, multiround Value of Information, and $2\times 2$ representation $\times$ kernel grid:**
  ```bash
  uv run --locked python scripts/rev_mechanistic_audit.py
  ```
- **External ActiveDelta reanalysis (79 target-disjoint datasets, 1,422 campaigns) and early-budget trajectories ($B \in \{20, 40, 60, 100, 200\}$):**
  ```bash
  uv run --locked python scripts/c1_analyze.py
  uv run --locked python scripts/c1_early_rounds.py
  ```
- **Online RL stress test (GLARE on 100,000-compound LIT-PCBA ALDH1):**
  ```bash
  uv run --locked python scripts/rev_glare_audit.py
  ```
- **Targeted verification audits (E7 parity, fixed-trajectory Murcko rescoring, opportunity-controlled precision@5, pool-wide calibration, and Gaussian tail check):**
  ```bash
  uv run --locked python scripts/rev_presub_fixes.py
  ```
- **Three-state dispersion decomposition** (separates genuine within-group compression from
  between-component mixture spread in the familiar stratum; reproduces the published two-state
  `gamma = 0.597` as a validation gate before reporting the corrected `gamma_within = 0.742`):
  ```bash
  TRUSTMOL_WORKERS=6 uv run --locked python scripts/rev_threestate_dispersion.py
  ```
- **Attainment floors** (evaluate `R_min` at each campaign's realised `m`; no surrogate is fitted,
  so these are pure combinatorics over the stored pool structure, and both assert `R >= R_min` on
  every record):
  ```bash
  uv run --locked python scripts/rev_primary_floor.py    # primary benchmark  -> Table A7
  uv run --locked python scripts/rev_external_floor.py   # ActiveDelta archive -> Table A6
  uv run --locked python scripts/rev_conditioned_posterior.py  # conditioned arm -> Table A4
  ```
