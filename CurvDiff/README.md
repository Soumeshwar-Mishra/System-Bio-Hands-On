# CurvDiff — Curvature-Aware Differential Co-expression

<p align="center">
  <img src="results/headline_figure.png" alt="CurvDiff headline" width="900"/>
</p>

<p align="center">
  <em>Finds gene pairs that are <b>both rewired and topologically critical</b> —
  by combining differential co-expression with Ollivier–Ricci curvature.</em>
</p>

---

## Motivation

Differential co-expression analysis identifies gene pairs whose correlation
changes between two conditions (healthy vs. disease). Ollivier–Ricci
curvature measures whether an edge sits in a densely reinforced module
(**positive curvature**, robust) or on a structural weak point
(**negative curvature**, bottleneck).

Neither metric alone is sufficient:

- **Differential co-expression** alone flags thousands of pairs, many of
  them noise, and provides no structural context.
- **Curvature** alone describes a static network, not what changed.

**CurvDiff** intersects the two: every differentially co-expressed edge
is annotated with its Ollivier–Ricci curvature, giving a ranked list of
structurally important rewiring events — prime disease-module markers,
drug targets, and synthetic-lethality candidates.

---

## Theory

### 1. Co-expression via Pearson correlation

For genes $i, j$ across $n$ samples of a condition (Tumor or Normal),
with expression vectors $x_i, x_j \in \mathbb{R}^n$:

$$
r_{ij} = \frac{\sum_{k=1}^{n}(x_{ik} - \bar{x}_i)(x_{jk} - \bar{x}_j)}
{\sqrt{\sum_{k=1}^{n}(x_{ik} - \bar{x}_i)^{2}}
\sqrt{\sum_{k=1}^{n}(x_{jk} - \bar{x}_j)^{2}}}
$$

Compute $r^{(T)}$ and $r^{(N)}$ separately for tumor and normal samples.

### 2. Differential co-expression (DCO)

The DCO score of a pair is the absolute change in correlation:

$$
\Delta_{ij} = \left| r_{ij}^{(T)} - r_{ij}^{(N)} \right| \in [0, 2]
$$

- $\Delta_{ij} = 0$: no change in co-expression.
- $\Delta_{ij} = 2$: complete **sign flip** ($+1 \to -1$), a strong rewiring event.
- We keep the **top 2%** of pairs by $\Delta_{ij}$ (~40,000 candidate pairs).

### 3. Sparse mutual kNN co-expression graph

Edges are kept only if **both endpoints** consider the other a top-$k$ partner:

$$
(i,j) \in E \iff j \in \text{kNN}_k(i) \ \text{and} \ i \in \text{kNN}_k(j)
$$

$$
w_{ij} = \max\left( \left| r_{ij}^{(T)} \right|, \left| r_{ij}^{(N)} \right| \right)
$$

With $k = 25$ this yields a **WGCNA-style sparse graph** (average degree ~10) —
dense enough to retain structure, sparse enough to make curvature tractable.

### 4. Ollivier–Ricci curvature (ORC)

For an edge $(x,y)$ in graph $G$, ORC is defined via **optimal transport**
between the local probability measures at $x$ and $y$:

$$
\kappa(x,y) = 1 - \frac{W_1(m_x, m_y)}{d(x,y)}
$$

where:

- $d(x,y) = 1$ for adjacent nodes (edge length),
- $W_1$ is the **1-Wasserstein distance**:

$$
W_1(\mu, \nu) = \inf_{\pi \in \Pi(\mu,\nu)} \sum_{u,v} \pi(u,v) \, d(u,v)
$$

- $\Pi(\mu,\nu)$ is the set of couplings (joint distributions) with marginals $\mu$ and $\nu$,
- $m_x$ is the **lazy random-walk measure** on $x$'s neighbourhood, controlled by $\alpha \in [0,1]$:

$$
m_x^{\alpha}(z) = \alpha \quad \text{if } z = x
$$

$$
m_x^{\alpha}(z) = \frac{1-\alpha}{\text{deg}(x)} \quad \text{if } z \sim x
$$

$$
m_x^{\alpha}(z) = 0 \quad \text{otherwise}
$$

We use $\alpha = 0.5$. Computationally, CurvDiff uses the
**Lin–Lu–Yau approximation** of ORC (implemented in `GraphRicciCurvature`),
which computes $W_1$ as a **linear program** over the local neighbourhood
and reduces the cost from $\mathcal{O}(E \cdot d^{3})$ to
$\mathcal{O}(E \cdot d^{2} \log d)$.

**Intuition:**

| Curvature | Meaning | Biological interpretation |
|---|---|---|
| $\kappa > 0$ | Edge sits in a **densely reinforced** module | Disease-module marker, robust drug target |
| $\kappa = 0$ | Edge is in a **locally tree-like** region | Background / neutral |
| $\kappa < 0$ | Edge acts as a **bottleneck** | Synthetic-lethality / fragility hypothesis |

### 5. Integration and robustness flag

Every differentially co-expressed edge surviving the kNN graph is scored by:

$$
R_{ij} = 1 \quad \text{if } \kappa(i,j) > 0 \ \text{(robust rewired)}
$$

$$
R_{ij} = 0 \quad \text{if } \kappa(i,j) \leq 0 \ \text{(fragile bottleneck)}
$$

The final output is a ranked list of pairs by $\Delta_{ij}$ with
$\kappa$ and $R$ attached.

---

## Forms of curvature in network analysis

Different notions of curvature have been applied to biological networks:

| Curvature | Definition (edge $e=(x,y)$) | Cost | Pros | Cons |
|---|---|---|---|---|
| **Ollivier–Ricci** (used here) | $1 - W_1(m_x,m_y)/d(x,y)$ | High (optimal transport per edge) | Geometric, transport-based, directly interpretable | Needs graph sparsification |
| **Forman–Ricci** | $F(e) = 4 - \text{deg}(x) - \text{deg}(y)$ | Low (combinatorial) | Very fast, $\mathcal{O}(E)$ | No transport geometry |
| **Bakry–Émery** | $K \text{ such that } \Gamma_2(f) \geq K \, \Gamma(f)$ | Medium | Smooth-manifold limit | Needs Laplacian spectrum, global |
| **Discrete scalar curvature** | Node-level degree/edge sums | Very low | Simple, node-level | Loses edge resolution |

### Why Ollivier–Ricci?

1. **Direct geometric meaning** — curvature measures how “convex” the
   neighbourhood is around an edge. Positive means neighbours overlap
   strongly; negative means the edge is the only bridge.
2. **Local** — an edge's curvature depends only on its endpoints'
   neighbourhoods, matching the locality of gene–gene co-expression.
3. **Proven on biological networks** — ORC has been used to detect
   hierarchical modules in metabolic networks, to find driver genes in
   cancer interactomes, and to identify drug-target bottlenecks.

---

## What we did

**Input:** TCGA Oral Squamous Cell Carcinoma (OSCC) RNA-seq expression.

| Condition | Samples | Genes (raw) |
|---|---|---|
| **Tumor** | 337 | 37,697 |
| **Normal** | 32 | 35,579 |
| Common Ensembl IDs | — | **34,525** |
| Top variable genes kept | — | **2,000** |

**Pipeline:**

1. `log2(x+1)` transform (raw-count scale detected).
2. **Differential co-expression** on the 2,000 most variable genes
   → 39,980 candidate pairs (top 2%).
3. **Mutual kNN graph** ($k=25$) on the union of tumor/normal correlations
   → 1,880 nodes, 9,343 edges, average degree 9.9.
4. **Ollivier–Ricci curvature** on every edge ($\alpha = 0.5$).
5. **Integrate** — attach curvature to every DCO pair surviving the graph
   → **807 pairs**.
6. **Symbol annotation** via `mygene`; **pathway enrichment** via
   `gseapy` (`KEGG_2021_Human` + `GO_Biological_Process_2023`).
7. **Headline figure** — scatter (Panel A) + top-20 subnetwork (Panel B).

**Runtime:** < 2 minutes end-to-end on CPU, < 2 GB RAM, no GPU.

---

## Results — TCGA OSCC

### Headline numbers

| Class | Count | Interpretation |
|---|---|---|
| **Robust rewired** ($\kappa > 0$) | **271** | Disease-module markers, robust targets |
| **Fragile bottleneck** ($\kappa \leq 0$) | **536** | Synthetic-lethality / fragility hypotheses |
| **Total integrated pairs** | **807** | |

### Top 5 candidate pairs

| No. | Gene A | Gene B | $\lvert\Delta_{\text{corr}}\rvert$ | $\kappa$ | Class |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **ST6GAL2** | **PLPP4** | 1.082 | −0.087 | Fragile |
| 2 | **LHX1-DT** | **ANKRD34B** | 1.070 | −0.189 | Fragile |
| 3 | **ZFPM2-AS1** | **ANKRD34B** | 1.056 | +0.080 | **Robust** |
| 4 | LOC100289206 | **ANKRD34B** | 1.055 | −0.155 | Fragile |
| 5 | **KRT36** | **TCHHL1** | 1.050 | +0.031 | **Robust** |

- **`|Δcorr| ≈ 1.08` on ST6GAL2–PLPP4** means the correlation **flipped sign**
  between tumor and normal tissue. That is a complete rewiring event, not noise.
- **ANKRD34B** appears in three of the top five pairs — it is the
  **hub gene** of the rewired subnetwork.
- **KRT36–TCHHL1** (robust) is a keratin gene pair — epithelial
  differentiation is one of the strongest axes of OSCC rewiring.

### Pathway enrichment

**Robust rewired gene set (236 symbols):**

| Term | Adjusted p | Overlap |
|---|---|---|
| Salivary secretion | 2.1 × 10⁻⁵ | 10/93 |
| Neuron differentiation (GO:0030182) | 1.3 × 10⁻⁴ | 13/173 |
| Generation of neurons (GO:0048699) | 3.9 × 10⁻⁴ | 12/172 |
| Intermediate filament organization (GO:0045109) | 3.9 × 10⁻⁴ | 8/68 |
| Epithelium development (GO:0060429) | 1.9 × 10⁻² | 9/154 |

**Fragile bottleneck gene set (553 symbols):**

| Term | Adjusted p | Overlap |
|---|---|---|
| Intermediate filament organization (GO:0045109) | 3.1 × 10⁻⁴ | 12/68 |
| Generation of neurons (GO:0048699) | 3.1 × 10⁻⁴ | 19/172 |
| Negative regulation of endopeptidase activity | 8.7 × 10⁻⁴ | 11/66 |
| **Extracellular matrix disassembly (GO:0022617)** | 1.0 × 10⁻³ | 9/44 |
| **Arachidonic acid metabolism** | 5.1 × 10⁻³ | 9/61 |
| **Extracellular matrix organization (GO:0030198)** | 7.8 × 10⁻³ | 16/176 |

### Biological takeaway

The two curvature classes hit **distinct biological programs**:

- **Robust rewired edges** concentrate in **salivary secretion** and
  **epithelial development** — coherent, densely connected modules that
  correspond to well-known OSCC tissue-of-origin signals. These are the
  **disease-module markers**.
- **Fragile bottleneck edges** concentrate in **extracellular matrix
  disassembly**, **arachidonic acid metabolism**, and **endopeptidase
  regulation** — processes known to drive OSCC invasion and are
  **actionable drug targets** (MMP inhibitors, COX-2 inhibitors).
  These are the **synthetic-lethality / fragility hypotheses**.

The **ANKRD34B hub** and the **ST6GAL2–PLPP4 sign-flip** are the two
strongest individual findings.

---

## Reproduce

```bash
# 1. Environment (Python 3.12 — pinned for scipy/GraphRicciCurvature compat)
conda create -n curvdiff python=3.12 -y
conda activate curvdiff
pip install -r requirements.txt

# 2. Data
wget https://github.com/biocoms/WGCNA/raw/main/GeneExpression.zip
unzip GeneExpression.zip

# 3. Pipeline
python src/curvdiff.py        # DCO + kNN graph + ORC + integration
python src/plot_summary.py    # headline figure (scatter + subnetwork)
python src/enrich.py          # pathway enrichment per curvature class
```

## Outputs

| File | Contents |
|---|---|
| `results/oscc_curvdiff_results.csv` | Per-pair Ensembl IDs, $\Delta_{\text{corr}}$, $\kappa$, $R$ |
| `results/oscc_curvdiff_results_symbols.csv` | Same, with HGNC symbols |
| `results/headline_figure.png` | Scatter + top-20 subnetwork |
| `results/oscc_curvdiff_scatter.png` | Full DCO vs curvature scatter |
| `results/oscc_top_candidates.gexf` | Top-20 subnetwork (Cytoscape / Gephi) |
| `results/enrichment_robust.csv` | Pathway enrichment, robust class |
| `results/enrichment_fragile.csv` | Pathway enrichment, fragile class |

## Stack

`GraphRicciCurvature` (ORC) · `networkx` (graphs) · `pandas` (data) ·
`mygene` (symbol mapping) · `gseapy` (enrichment) · `matplotlib` / `seaborn` (viz)


## Citation

1. **Lin, Lu & Yau (2011)** — *Ricci curvature of graphs*, Tohoku Math. J.
2. **Ni, Lin, Gao & Gu (2015)** — *Network reconstruction based on Ricci curvature and application to biological networks*, Sci. Rep.
3. **Sia et al. (2017)** — *GraphRicciCurvature*, GitHub.
4. TCGA OSCC expression matrix from [biocoms/WGCNA](https://github.com/biocoms/WGCNA).