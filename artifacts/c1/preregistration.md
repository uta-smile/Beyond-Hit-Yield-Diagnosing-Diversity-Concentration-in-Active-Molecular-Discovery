# C1 — External Confirmation and Published-Method Reanalysis

**Preregistration — conditionally approved, amendments 1–8 complete, FROZEN.**

No conditional coverage ratio, allocation residual or decomposition has been
computed. Nothing in this document was written after seeing an outcome quantity.
Everything below was fixed from the published source code, the published raw
artifacts and the three pre-execution gates.

Re-scoring only. **No model training, no acquisition function, no tuning, no sweep.**

---

## 0. Gate results — the facts this protocol is built on

### Gate 1 — compound overlap (complete)

79 target-disjoint datasets, canonical-SMILES comparison against all 34 of ours.

| | |
|---|--:|
| our benchmark, unique canonical structures | 37,917 |
| their compounds (train + test) | 38,939 |
| also present in our benchmark | 7,257 (18.6% pooled) |
| per-dataset overlap | median **6.5%**, mean 17.1%, max 86.6% |
| datasets with 0% overlap | 19/79 |
| datasets ≤ 20% overlap | **58/79** |
| datasets > 50% overlap | 10/79 |

Target-disjointness does **not** imply compound-disjointness. Worst cases:
`CHEMBL5113-1` 86.6%, `CHEMBL224-2` 86.5%, `CHEMBL5113-2` 85.4%,
`CHEMBL2014-1` 77.5%, `CHEMBL222-1` 73.8%.

### Gate 2 — published protocol (complete, read from source)

Resolved by reading `Code/exploitative_active_learning.py` and
`Code/scaffold_analysis.py` rather than the prose of the paper.

| question | answer in their source |
|---|---|
| hit population | `Datasets/Train/{ds}_train.csv` — the **full acquisition pool, seeds included**; *not* the held-out test split |
| hit rule | `full_dataframe.nlargest(len(full_dataframe)//10, 'Y')` — a **count-based top-`n//10`**, not a quantile |
| scaffold | `Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))` |
| acyclic molecules | **not special-cased** — they yield `''` and all collapse into one shared pseudo-scaffold |
| seed exclusion | **none** — their counter runs from row 0, so seed scaffolds count as discoveries |
| budget | 200 iterations, `nlargest(1,'Y_Pred')` per iteration, from a 2-compound seed |
| pool removal | `pd.merge(..., on=['SMILES','Y'], how='outer', indicator=True).query("_merge != 'both'")` |

That last line is the mechanism behind every Gate 3 anomaly: removal matches on
the **(SMILES, Y) pair**, not on row position.

**Two defects in their published analysis script.** Recorded as reproducibility
observations, not as claims about their paper (see §7).

1. `scaffold_analysis.py` hit-labelling:
   ```python
   for k in range(len(df['SMILES'])):
     for index, row in top_ten_percent.iterrows():
       if row['SMILES'] == df['SMILES'][k]: df['Hit'][k] = 'Yes'
       else:                                df['Hit'][k] = 'No'
   ```
   The inner loop reassigns on every pass, so only the final comparison
   survives. A compound is labelled a hit only if it equals the **last** row of
   `top_ten_percent`. Verified under the chained-assignment semantics of the
   pandas generation they used: the loop marks **1** hit where **51**, **23**
   and **32** were actually acquired (`CHEMBL2014-1`, `CHEMBL1821-1`,
   `CHEMBL1889-1`, ADCP R1).

2. The `Unique_Scaffolds_Hits_*` files are written from
   `unique_scaffold_dataframe` (all compounds), not from
   `unique_scaffold_hits_dataframe`, and the summary columns are recomputed over
   a frame that already contains `Mean`/`Median`/`Std`/`SEM`, folding those
   columns back into the row-wise statistics.

**The committed campaign script does not describe the run that produced the
artifacts.** `training_dataframe` and `learning_dataframe` are loaded *outside*
the `for model` loop, so as written each method would inherit the previous
method's acquisitions and end at 402, 602, 802 rows. Every published file has
exactly 202 rows with maximum `Iteration` 200, and no two methods produced
identical selections (pairwise Jaccard median 0.636, max 0.914, zero identical
pairs over 180 comparisons). **The artifacts are therefore authoritative; the
committed script is treated as documentation only.**

### Gate 3 — artifact integrity: **COMPLETE, 1,782/1,782**

99 datasets × 6 methods × 3 replicates. Every partition retrieved and checked;
no fetch failures. (The first run's apparent failures were defects in my own
audit code — see §6b.)

| check | result |
|---|---|
| acquired ∪ remaining == original pool, as structures | **1782/1782** |
| (SMILES, Y) halves disjoint | **1782/1782** |
| (SMILES, Y) union ⊆ original pool | **1782/1782** |
| exactly 2 iteration-less seed rows | **1782/1782** |
| max `Iteration` == 200 | **1782/1782** |
| compounds lost entirely | **0** |
| compounds appearing from nowhere | **0** |
| row-count short by n | 263 partitions, **0 unexplained** — all equal the count of acquired duplicate structures |
| structure in **both** halves | 106 partitions — duplicate rows with **different** `Y`; only the matching pair was removed |
| **target-disjoint subset** | **1422/1422 identity exact** |

Every anomaly is predicted by the `on=['SMILES','Y']` removal in their campaign
loop. **There is no corruption in these artifacts.**

**Seed provenance — 16 partitions, 4 datasets, fully characterised.**
`CHEMBL1293269-1`, `CHEMBL1908389-1`, `CHEMBL2035-1`, `CHEMBL2056-1`, replicate
**R1 only**. Each holds exactly **two** distinct seed pairs:

| group | seed pair |
|---|---|
| ADCP, CP, RF, Random | a pair matching **none** of the three published splits |
| ADXGB, XGB | the **published split-1** pair |

Both seed compounds are in the pool in every case. This looks like a partial
re-run. Two consequences, both pre-registered:

1. The seed set is read from the **result file itself**, never from the split
   file (§2). This is correct regardless of provenance.
2. **The primary C1c comparisons remain matched** — ADCP↔CP share a pair and
   ADXGB↔XGB share a pair. Cross-group comparisons at these 4 (dataset, R1)
   cells are **not** matched and are excluded from any cross-group test, which
   is recorded in the exclusion table rather than handled silently. S4 excludes
   the 4 datasets entirely as a sensitivity.

**Duplicate structures.**

| | ours | theirs |
|---|--:|--:|
| rows | 51,045 | 31,259 (train pools) |
| duplicated canonical structures | **0** | **73** |
| duplicates with disagreeing labels | 0 | 37 (median spread 0.46, max 2.56 log units) |
| duplicates straddling the hit cut | 0 | **4**, in 4 datasets |

Our loaders apply no deduplication because MoleculeACE and RetroDMTA arrive
already deduplicated. Theirs do not. A rule must therefore be imposed on their
side, and it is fixed in §2.

---

## 1. Hypotheses (frozen)

| | hypothesis | prediction |
|---|---|---|
| **C1a** | diagnostic validity | random selection produces conditional coverage consistent with the analytical reference, i.e. $R \approx 1$ |
| **C1b** | external concentration | conventional exploitative methods show below-chance allocation, $R < 1$, on target-disjoint datasets |
| **C1c** | ActiveDelta allocation | ActiveDelta improves hit-conditioned coverage relative to its matched conventional model |
| **C1d** | yield–allocation separation | raw scaffold gains decompose exactly into yield and allocation components |

C1c is a genuine test. ActiveDelta reaching or exceeding chance is a **valuable
positive result**, not a failure — it would establish a boundary condition and
separate successful learning formulations from the interventions E9–E13 found
insufficient. This is recorded here, before scoring, so the outcome cannot be
reframed afterwards.

C1d is an algebraic identity, not an empirical hypothesis. Its implementation
must satisfy it to floating-point tolerance or the implementation is wrong.

---

## 2. Metric definitions (frozen)

Per (dataset, method, replicate):

| symbol | definition |
|---|---|
| $S_0$ | the two seed rows — **the rows of the acquired file with no `Iteration` value**, not the split file |
| $U_0$ | the original acquisition pool `Datasets/Train/{ds}_train.csv` **minus the $S_0$ rows** |
| $F_{\text{seed}}$ | Murcko scaffolds of the seed compounds **that are hits** — see the flag below |
| $T$ | the hit set: `pool.nlargest(len(pool)//10, 'Y')`, computed over the **full pool including seeds**, matching their definition exactly |
| $N_H$ | $\lvert T \cap U_0 \rvert$ — hit **rows available to be bought**, i.e. seeds excluded |
| $h_f$ | available hit rows whose scaffold is $f$, so $\sum_f h_f = N_H$ |
| $m$ | acquired rows (`Iteration` 1–200) that are in $T$ |
| $C$ | distinct scaffolds among those $m$ acquired hits that are **not** in $F_{\text{seed}}$ |
| $B$ | 200 |

**Why $N_H$ excludes seeds.** $m$ counts *newly* acquired hits and $h_f$ counts
*available* hits, so the rarefaction population must be the available one. Using
the seed-inclusive count would inflate the denominator and depress $g(m)$ — the
same class of denominator error this project already made once with the
coverage ceiling. This reading is fixed here, not chosen later.

> ### ⚠ Flag for sign-off — what "seed-covered" means
>
> The brief said "new hit-bearing scaffolds discovered beyond **seed-covered**
> scaffolds", which admits two readings: scaffolds of *all* seed compounds, or
> scaffolds of seed compounds *that are hits*.
>
> **Our own pipeline uses the second**: `campaign.py:196` defines
> `seed_hit_fams = set(ds.families[seed_idx][is_hit[seed_idx]])`, and
> `campaign.py:805` subtracts exactly that set.
>
> This preregistration therefore adopts the **seed-hit** convention, because
> the quantity is *hit-bearing* scaffold discovery: a seed compound that is not
> a hit tells you nothing about whether its scaffold contains one, so excluding
> its scaffold would discard a genuine discovery. Matching our own convention is
> also what makes the confirmation comparable to our 34-dataset results at all.
>
> With only 2 seeds and a 10% hit rate, $F_{\text{seed}}$ will usually be
> **empty**, so this choice is near-inconsequential in practice — but it must be
> stated rather than discovered later. The all-seed-scaffold convention is
> reported as an additional sensitivity (**S7**).

**Conditional reference** (Hurlbert 1971 $E(S_n)$):

$$g(m)=\sum_{f\notin F_{\text{seed}}}\left[1-\frac{\binom{N_H-h_f}{m}}{\binom{N_H}{m}}\right]$$

The sum runs only over families that would be **new**, while the denominator
counts **all** available hits — a random draw can land in a seed-covered family
and waste itself, and the reference must allow that.

$$R=\frac{C}{g(m)} \qquad A = C-g(m)$$

**Decomposition** (exact, by construction, since $A \equiv C-g$):

$$\Delta C = \underbrace{g(m_A)-g(m_B)}_{\text{yield}} \;+\; \underbrace{A_A-A_B}_{\text{allocation}}$$

### Resolutions forced by the gates

| ambiguity | frozen rule |
|---|---|
| tie at the top-decile boundary | replicate `pandas.nlargest(k, 'Y')` with default `keep='first'` — no quantile. **61/99 pools contain ties at the boundary potency**; their rule resolves these by row order, and replicating the call reproduces their hit set exactly |
| **row identity** (amendment 2) | hit status is a property of a pool **row**, not of a `(SMILES, Y)` value. Every seed and purchase is mapped to a **distinct original pool row** by a prespecified deterministic rule: buckets keyed on `(SMILES, Y)` filled in pool order and drained **lowest-index-first**, with seeds and acquisitions assigned from the *same* bucket state so neither can claim the other's row. $N_H$, $h_f$, $m$ and $C$ all derive from that single mapping |
| unmappable row | yields `None`, is **counted and reported**, never silently dropped |
| residual ambiguity | where a `(SMILES, Y)` pair has some copies inside and some outside the hit set, the lowest-index rule is arbitrary. **Measured across all 99 pools: 0 such pairs exist**, so the tie-break cannot affect any result here. Asserted by T11/T11b rather than assumed |
| duplicate structures | **primary:** row-based throughout — $N_H$, $h_f$, $m$ count rows; $C$ counts distinct scaffolds, so duplicates cannot inflate it. **sensitivity:** deduplicate by canonical SMILES with median $Y$ (§5) |
| structure in both halves | the acquired row is acquired; the twin row stays in the pool. Row-based accounting handles this with no special case |
| acyclic molecules | `''`, pooled as one pseudo-scaffold, **matching their implementation**. Sensitivity in §5 |
| seed scaffolds | excluded from $C$ and from the $g(m)$ sum. **This differs from their published counter**, which includes them; their raw convention is also reported, as a supporting outcome |
| $\binom{n}{k}$ with $k>n$ | defined as 0, giving term $=1$. Computed in log-space or with exact integer arithmetic; never a floating `comb` that raises or returns `nan` |

### Edge cases — reported, never silently filled

| case | rule |
|---|---|
| $m=0$ (no hits bought) | $g(0)=0$, $C=0$, $A=0$. **$R$ undefined for that campaign only.** It is **retained in full** for hits, raw coverage and allocation residual |
| $N_H=0$ (no hits in pool) | campaign **not scoreable at all**. Excluded everywhere, counted, reported |
| $F_{\text{seed}}$ covers every hit family | $g(m)=0$, $C=0$. $R$ undefined; retained for yield, raw coverage and $A$ |
| $g(m)=0$ with $C>0$ | impossible; **assertion failure**, not a reported ratio |
| $m>N_H$ | impossible; **assertion failure** |
| unmappable acquired row | counted and reported |
| missing result file | reported and investigated, never imputed |

> ### Amendment 4 — zero-hit campaigns are not dropped
>
> _**A campaign that bought no hits is a real outcome, not a missing value.**_
> It contributes $m=0$, $C=0$, $A=0$, and those zeros belong in the yield, raw
> coverage and allocation-residual comparisons. Dropping unsuccessful campaigns
> from yield comparisons would be selection bias in the direction that
> flatters every method.
>
> The ratio-of-sums aggregation in §3 makes this automatic: a zero-hit
> replicate contributes 0 to both $\sum C$ and $\sum g$, so it is included
> without making the dataset-level ratio undefined. $R_d$ is undefined only
> when **every** eligible replicate of a dataset has $g=0$.

No campaign is ever assigned a default ratio of 1.0, 0.0 or `nan`-dropped
without appearing in the exclusion table.

---

## 3. Statistical rules (frozen)

| parameter | specification |
|---|---|
| primary population | **79 target-disjoint datasets** |
| secondary population | 20 overlapping datasets, reported separately |
| replicates | all three published splits (R1, R2, R3) |
| primary outcome | hit-conditioned scaffold coverage ratio $R$ |
| supporting outcomes | $m$ (hits), raw scaffolds, allocation residual $A$ |
| comparison unit | matched (dataset, replicate) |
| inference | paired **protein-clustered** bootstrap |
| resamples | 6,000, the existing protocol |
| clusters | **protein identity**, 59 clusters over 79 datasets — see the verification below |
| tuning | none |
| training | none |

### Aggregation — stated unambiguously (amendment 3)

**Step 1, within dataset**, combine eligible replicates as a ratio of sums:

$$R_d=\frac{\sum_r C_{dr}}{\sum_r g(m_{dr})}$$

**Step 2, across datasets**, give each eligible dataset equal weight:

$$\bar R=\frac{1}{D}\sum_{d=1}^{D}R_d$$

For paired method comparisons, **the same eligible replicates are used on both
sides**; a replicate missing or ineligible for either method is dropped from
both and recorded in the exclusion table.

**Why ratio of sums.** Averaging per-campaign ratios lets a near-zero $g(m)$
dominate — the failure already met with price-per-family. It also makes
amendment 4 automatic: a zero-hit replicate contributes 0 to both sums and is
retained rather than dropped.

**Why replicates collapse first.** The three splits of one dataset are not
independent problems. Treating them as 237 units would be pseudo-replication of
exactly the kind this project corrected when it stopped treating 34 datasets as
34 independent problems.

### Cluster identity — verified, not assumed (amendment 8)

All 61 ChEMBL target ids were resolved against the ChEMBL API. All 61 are
`SINGLE PROTEIN`; **no two share a UniProt accession**. But accession matching
is not sufficient, because orthologs carry different accessions, and two
ortholog pairs are present:

| protein | ids | organisms | compound overlap |
|---|---|---|--:|
| Adenosine receptor A2a | CHEMBL251, CHEMBL302 | human, rat | 5.6% of the smaller set |
| TRPV1 | CHEMBL4794, CHEMBL5102 | human, rat | 3.6% of the smaller set |

The compound overlap is small, so these are not duplicated data — but they are
the same pharmacological target, and their campaign outcomes may be correlated
through shared SAR even with distinct compounds. **Clustering too finely is the
anti-conservative error**: it would overstate independence and narrow the
intervals. The two pairs are therefore **merged**, giving **59 clusters** over
79 datasets. The 61-cluster version is reported as a robustness note.

Resolved identities are recorded in `artifacts/c1_target_identity.csv`.

### Decision rules — frozen before scoring (amendment 5)

| hypothesis | decision rule |
|---|---|
| **C1a** | report $\bar R$ and its CI relative to 1.0. **No equivalence claim without a prestated margin**, and no margin is introduced after seeing the result |
| **C1b** | concentration is demonstrated only if the **upper** confidence bound is **below 1.0** |
| **C1c** | improvement is demonstrated only if the **lower** confidence bound of the paired difference is **above 0** |
| **C1d** | numerical reconstruction of $\Delta C$ agrees within $10^{-10}$ |

**Multiplicity.** C1b contains three comparisons (CP, XGB, RF) and C1c contains
two (ADCP↔CP, ADXGB↔XGB). **Holm correction is applied within each family**,
and the unadjusted intervals are reported alongside, so neither the adjusted nor
the raw result can be selected after the fact.

### Primary comparisons (frozen, in order)

1. **C1a** — Random vs the analytical reference: is $R=1$ recovered?
2. **C1b** — each conventional method (CP, XGB, RF) vs chance, $R$ vs 1.
3. **C1c** — **ADCP vs CP** and **ADXGB vs XGB**, matched pairs. These isolate the
   ActiveDelta formulation; comparing only against Random would not.
4. **C1d** — decomposition of $\Delta C$ for the two C1c pairs.

### Equivalence discipline

A confidence interval containing 1.0 **fails to demonstrate a difference**. It
does **not** demonstrate equality. No result in C1 will be reported as "the same
as chance" on the strength of an interval containing 1.0. Where an equality
claim is wanted, a margin must be stated and a formal equivalence test run.

---

## 4. Independence framing (frozen)

The 79 datasets are described as **an independent, target-disjoint benchmark of
archived campaigns**, with shared chemical structures and shared ChEMBL
provenance explicitly acknowledged. They are **not** described as independent
data.

| dimension | status |
|---|---|
| protein target overlap | eliminated by construction |
| compound overlap | **measured**: median 6.5%, 21/79 above 20% |
| shared ChEMBL provenance | present throughout; limits generalisation across data sources |
| independent acquisition implementation | **yes** — different group, curation, scaffold rule, initialisation |
| independent assay regime | **no** — all Ki, all ChEMBL |

**Low-compound-overlap sensitivity population, pre-registered at ≤ 20% compound
overlap → 58/79 datasets** (amendment 6). Chosen before any outcome, at the
clearest discontinuity in the overlap histogram (11 datasets in the 10–20% bin,
3 in 20–30%), and a round number fixed in advance rather than tuned.

It is deliberately **not** called a "strict independent" subset. A low overlap
with *our* compounds is not independence: these datasets still share ChEMBL
provenance, curation lineage and assay regime. The name states what was
measured and nothing more.

---

## 5. Pre-registered sensitivity analyses

Run regardless of outcome; all reported.

| # | variation | why |
|---|---|---|
| S1 | **low-compound-overlap population**, ≤ 20% (58/79) | compound reuse with our benchmark |
| S2 | deduplicate by canonical SMILES, median $Y$ | 37 conflicting-label duplicates; 4 straddle the hit cut |
| S3 | acyclic compounds retained as possible hits but contributing **no** scaffold | isolates sensitivity to the scaffold definition |
| S4 | exclude the **4** datasets carrying two seed pairs at R1 | documented, unexplained provenance |
| S5 | their raw convention — seed scaffolds counted, no hit conditioning | connects to their published quantity |
| S6 | Butina families at 0.4 instead of Murcko scaffolds | our benchmark's own family definition |
| S7 | $F_{\text{seed}}$ = scaffolds of **all** seed compounds, not only seed hits | the ambiguity flagged in §2 |

S6 is a cross-definition check, not a correction of their choice. Primary
results use Murcko, matching their implementation.

### S2 — deduplication, specified (amendment 7)

1. Collapse pool rows by **canonical SMILES**; the structure's label is the
   **median** of its copies' $Y$.
2. **Hit status is recomputed from the deduplicated population**: $k'=n'//10$
   over the collapsed pool. It is *not* inherited from the row-based hit set,
   since collapsing changes both the population size and the ranking.
3. A structure appearing in **both** the acquired set and the remaining pool
   (106 partitions) is assigned to **acquired**. It was bought; the campaign
   paid for it and learned its label. Leaving it in the pool would credit the
   campaign with a purchase it is not charged for.
4. Seed structures are assigned to the seed set before acquisitions, on the
   same rule.

### S3 — acyclic handling, specified (amendment 7)

Two different estimands are available and the choice is stated in advance.

- **Not used:** removing acyclic compounds from the evaluation population,
  which changes the hit set, $N_H$ and the budget's meaning all at once.
- **Used:** acyclic compounds are **retained as possible hits** — they count
  toward $m$ and $N_H$ — but contribute **no family**, so they enter neither
  the $g(m)$ sum nor $C$.

This isolates the scaffold definition while holding the hit population fixed,
which is the comparison the sensitivity is for. The primary analysis keeps
their convention, pooling all acyclic compounds into the single `''`
pseudo-scaffold.

---

## 6. Gate 4 — analysis implementation tests: **PASS**

`scripts/c1_score.py`. All tests use **synthetic** pools — validating the scorer
on their real pools would mean computing a conditional coverage ratio, which is
precisely what must not happen before the freeze. The script refuses `--score`
until `artifacts/c1/SIGNED_OFF` exists.

| # | test | result |
|---|---|---|
| T1 | $g(m)$ against **brute-force enumeration** of all $\binom{N_H}{m}$ draws | PASS, max abs diff 4.44e-16 |
| T2 | $g(m)$ against **Monte-Carlo** sampling, 2×10⁵ draws | PASS, analytic 7.3868 vs 7.3883 |
| T3 | $g(0)=0$; $g(N_H)=$ number of non-seed hit families exactly | PASS |
| T4 | one hit family ⇒ $g(m)=1$ for all $m\ge 1$ | PASS |
| T5 | every hit in its own family ⇒ $g(m)=m$ | PASS |
| T6 | $\binom{n}{k}$ with $k>n$ returns 0, not an error or `nan` | PASS |
| T7 | decomposition identity on randomised inputs | PASS, max residual 8.88e-16 |
| T8 | **negative control** — random acquisition must give $R\approx1$ | **PASS, mean $R$ = 0.9999** over 300 draws |
| T9 | **positive control** — planted concentration must give $R\ll1$ | **PASS, mean $R$ = 0.164** over 300 draws |
| T10 | duplicate handling is explicit, not silent | PASS, row-based 1.857 vs dedup 1.900 |
| **T11** | identical `(SMILES, Y)` rows **at the hit cutoff** | PASS — 2 B-rows in the hit set, one purchased, $m=1$ |
| **T11b** | only **one** of two identical copies is a hit | PASS — $k=2$, 1 B-row in the hit set, $m=1$ |
| **T12** | duplicate **seed** rows | PASS — map to distinct pool rows `[0,1,2]` |
| **T13** | duplicate removed from the pool **without being purchased** | PASS — no double-claim, the lost row stays visible |
| **T14** | **conflicting potencies** for one canonical structure | PASS — the weak copy of A scores as a non-hit |
| **T15** | assignment **injective** and label-preserving | PASS — 30 purchases → 30 distinct pool rows |

T8 and T9 are the ones that matter. A scorer hard-wired to return 1.0 would
look like a clean confirmation of C1a; T9 makes that impossible. A scorer that
systematically under-counts would look like a confirmation of C1b; T8 makes
that impossible.

$\binom{N_H-h_f}{m}/\binom{N_H}{m}$ is evaluated as the exact short product
$\prod_{i=0}^{h_f-1}(N_H-m-i)/(N_H-i)$, which avoids factorials of several
hundred and makes the $k>n$ case explicit rather than dependent on a library's
error behaviour.

---

## 6b. A defect found in the audit instrument itself

Recorded because it changes how the Gate 3 numbers must be read.

The first full Gate 3 run reported 27 "missing pool" records and 64 "seed
mismatch" records. **None of them were real.** The `fetch` helper caught every
exception and returned `None`, so under 8 concurrent requests a transient
network failure was indistinguishable from an absent file, and `seed_match` was
computed as `(seeds_file is not None and ...)` — turning a dropped request into
an apparent property of their data.

Checked against the repository's own file listing, **all 99 train pools and all
297 split-0 files exist**. Every `None` was transient.

`fetch` now retries with exponential backoff, treats an HTTP 404 as the only
legitimate "absent", caches that verdict separately, and **raises** on anything
else. Concurrency is reduced to 4. Gate 3 was rerun from scratch.

A separate defect in the same run: the dataset-name parser did not strip the
closing bracket from the final entry of their Python list literal, yielding 98
datasets with one malformed name instead of 99. Fixed.

_**An audit instrument that converts network flakiness into scientific findings
is worse than no instrument.**_ This is logged in full because the project's
standard is that defects in verification code are reported with the same
seriousness as defects in experimental code.

---

## 7. What C1 cannot establish

| finding | confirmable from these records? |
|---|---|
| hit-conditioned concentration | **yes** |
| yield–allocation decomposition | **yes** |
| relative performance of published methods | **yes** |
| predictive upper-tail exclusion | no — no prediction records |
| familiarity-dependent dispersion compression | no |
| within-family ranking deficit | no — no rankings |
| controlled shrinkage mechanism | no |

**C1 is external confirmation of the phenomenon, not of its mechanism.** The
manuscript must say so explicitly.

**One further limit.** Their scaffold summary CSVs are **not committed** to the
repository — only the raw campaign records are. I can demonstrate that the
published analysis script is defective as committed; I **cannot** determine
whether the paper's reported 14.0-vs-8.1 figures were produced by that version
of it. C1 therefore computes the quantity correctly from their raw records and
reports the script defect as a reproducibility observation. **No claim is made
that their published numbers are wrong.**

---

## 8. Sign-off

| gate | status |
|---|---|
| 1 — compound overlap | ✅ **complete** — 79 datasets measured |
| 2 — published protocol | ✅ **complete** — resolved from their source, not their prose |
| 3 — artifact integrity | ✅ **complete** — 1,782/1,782, zero unexplained anomalies |
| 4 — analysis implementation | ✅ **PASS** — T1–T10, including both controls |
| 5 — preregistration | ✅ **amended per conditional approval, 1–8 complete** |
| 6 — sign-off | ✅ **granted, conditional on amendments 1–8** |

### Amendments required at conditional approval — all complete

| # | amendment | resolution |
|---|---|---|
| 1 | remove the contradictory seed-provenance paragraph | **done** — the obsolete 3-dataset/one-pair text is deleted; the verified 4-dataset/two-pair characterisation stands |
| 2 | resolve row-level hit membership; add synthetic boundary tests | **done** — index-based assignment (§2), T11–T15 pass. Measured: **0** split `(SMILES, Y)` pairs across all 99 pools, so the tie-break is empirically inert |
| 3 | define ratio-of-sums within dataset, then unweighted mean | **done** — §3, written as equations |
| 4 | preserve zero-hit campaigns in yield, raw coverage, allocation | **done** — §2 edge-case block; ratio-of-sums makes it automatic |
| 5 | freeze decision rules; Holm within C1b and C1c | **done** — §3 |
| 6 | rename the 20% subset | **done** — "low-compound-overlap sensitivity population" (§4) |
| 7 | specify S2 assignment and S3 estimand | **done** — §5; S3 retains acyclic compounds as possible hits contributing no family |
| 8 | verify protein-level cluster identity | **done** — 61 ids resolved, 2 ortholog pairs merged, **59 clusters** |

### Frozen decisions carried from the first draft

1. **$F_{\text{seed}}$ = seed *hits*, not all seeds** — matches `campaign.py:196`; S7 reports the alternative.
2. **$N_H$ excludes the seed rows.**
3. **Low-compound-overlap threshold = 20%**, 58/79 datasets.
4. **Row-based primary accounting**, dedup as S2.
5. **Cross-group comparisons excluded** at the 4 two-seed-pair datasets at R1; the primary C1c pairs stay matched.
6. **Ratio of sums within dataset, unweighted mean across datasets.**

This file is frozen at its commit hash, recorded in `artifacts/c1/SIGNED_OFF`.
Any later edit appears as a diff against that hash.

**At the moment of freezing, no conditional coverage ratio, allocation residual
or decomposition had been computed on their data.**
