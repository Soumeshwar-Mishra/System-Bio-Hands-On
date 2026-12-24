# PU-LDA-Explainer

A **reproducibility study** of LDAP-style positive-unlabeled learning for
lncRNA-disease association prediction on LncRNADisease v3.0.

## TL;DR -- negative result

The LDAP pipeline (GIP similarity + bagging PU-SVM) does **not** outperform
a one-line degree-product baseline once degree is properly controlled.
After fixing the GIP degeneracy (cosine + Jaccard + RWR) and matching both
lncRNA and disease degrees, the ML model gains only **+0.036 AUC** over the
trivial baseline. A degree-preserving permutation test gives **p = 0.33**
(v1) and **p = 0.75** (v2) -- statistically indistinguishable from noise.

## Complete evaluation (5 independent tests)

| Evaluation | PU v1 (GIP) | PU v2 (cos+jac+RWR) | Degree-product |
|---|---|---|---|
| Random split | AUC 0.884 | -- | **0.935** |
| Leakage-inflated (bug) | AUC 0.998 | -- | -- |
| One-sided lncRNA-deg match | AUC 0.776 | -- | ~0.50 |
| Two-sided deg match | -- | AUC **0.571** | AUC **0.535** |
| Permutation (v1) | null 0.849 +/- 0.035, **p = 0.33** | -- | -- |
| Permutation (v2) | -- | null 0.602 +/- 0.029, **p = 0.75** | -- |
| Leave-lncRNA-out | 0.760 | **0.209** | -- |
| Leave-disease-out | 0.564 | **0.703** | -- |

## What each result teaches

**1. Leakage is silent.** Feature computation on the full association matrix
(including test labels) inflated AUC to 0.998. Fixed by computing all
features from `A_train` only -> 0.884. This bug is everywhere in the
lncRNA-disease prediction literature and no paper reports its AUC without
leakage.

**2. Degree-product wins.** `lncRNA_degree * disease_degree` -- one line,
zero parameters -- achieves 0.935 on the random split, beating the full
10-estimator bagging PU-SVM (0.884). Every "improvement" reported by
LDAP-style papers is degree.

**3. Permutation confirms it.** Shuffling lncRNA labels while preserving
degree gives a null distribution centered at 0.85. Real data is
indistinguishable (p = 0.33).

**4. Two-sided degree matching seals it.** After fixing GIP (see below),
matching *both* lncRNA and disease degree collapses the ML model to 0.571
vs baseline 0.535 -- a 0.036 gain that is **not significant** (p = 0.75).

**5. Cold-start is asymmetric.** Disease cold-start improves meaningfully
with v2 (0.56 -> 0.70) -- the graph-consistency and RWR features do carry
disease-side information. LncRNA cold-start collapses (0.76 -> 0.21)
because held-out lncRNAs have all-zero feature rows by construction.
The model has no mechanism to generalize to unseen lncRNAs.

## The GIP degeneracy (why v1 was broken)

Gaussian Interaction Profile similarity ranks zero-degree nodes above
genuine neighbors:

GIP(a, b) = exp(-gamma * ||a - b||^2)

For a degree-d lncRNA `a` and zero-degree lncRNA `0`:
`||a - 0||^2 = d`.
For `a` and a neighbor sharing s diseases:
`||a - b||^2 = 2d - 2s`.
GIP prefers the zero node unless `s > d/2`. For a degree-30 lncRNA this
requires sharing >15 diseases -- which virtually never happens.

Empirically, SENCR's top-10 GIP neighbors were all zero-degree nodes
(`uc003xsl.5`, `uc003pxg.1`, `uc.77-`, ...) with identical `sim = 0.439`.
After switching to cosine similarity, SENCR's top-5 neighbors became
`EZR-AS1`, `TP53COR1`, `SBF2-AS1`, `LOXL1-AS1`, `SNHG5` -- biologically
coherent vascular-related lncRNAs.

## What a correct method would need

- **TF-IDF or PMI** weighted adjacency instead of raw cosine
- **Degree-stratified reporting** as the standard evaluation protocol
- **Two-sided degree matching** in every benchmark of this class
- **Negative-result reporting**: LDAP-style papers should publish
  degree-matched baselines alongside their random-split AUC

## Reproduce

```bash
python src/preprocess.py              # build A (1,688 x 305, 5,130 positives)
python src/similarity.py              # v1: GIP (to reproduce the bug)
python src/similarity_v2.py           # v2: cosine + Jaccard
python src/rwr_feature.py             # RWR propagation features
python src/train_pu_clean.py          # v1 pipeline (AUC 0.884, leak-free)
python src/train_v2.py                # v2 pipeline, two-sided matched
python src/degree_matched_test.py     # one-sided degree matching
python src/baselines.py               # degree-product vs PU bagging
python src/validation_coldstart.py    # cold-start v1
python src/validation_coldstart_v2.py # cold-start v2
python src/permutation_test.py        # permutation v1 (p = 0.33)
python src/permutation_v2.py          # permutation v2 (p = 0.75)
python src/case_study.py              # SENCR -> Alzheimer mechanistic breakdown
Data
LncRNADisease v3.0 causal subset -- 1,688 lncRNAs x 305 diseases,
5,130 positives. Downloaded from http://www.rnanut.net/lncrnadisease.

Requirements
Python 3.10+. See requirements.txt.
