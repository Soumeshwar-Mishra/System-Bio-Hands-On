"""
CurvDiff on TCGA OSCC (Tumor vs Normal) — sparse kNN graph for tractable ORC.
"""

import numpy as np
import pandas as pd
import networkx as nx
from GraphRicciCurvature.OllivierRicci import OllivierRicci

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("results", exist_ok=True)

TUMOR_CSV  = "GeneExpression/OSCC_TCGA_gene_expression_337.csv"
NORMAL_CSV = "GeneExpression/OSCC_TCGA_gene_expression_32.csv"

TOP_N_GENES  = 2000        # pre-filter for tractable curvature
K_NEIGHBORS  = 25          # mutual kNN -> sparse graph
DCO_PERCENTILE = 98        # top 2% differentially co-expressed pairs


def load_expression(path, label):
    df = pd.read_csv(path)
    first = df.columns[0]
    if not pd.api.types.is_numeric_dtype(df[first]):
        df = df.set_index(first)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(thresh=int(0.8 * df.shape[1]))
    df = df.fillna(df.mean())
    if df.values.max() > 50:
        df = np.log2(df + 1)
        print(f"[{label}] log2(x+1) applied")
    print(f"[{label}] {df.shape[0]} genes x {df.shape[1]} samples")
    return df


def mutual_knn_graph(genes, sim, k):
    """
    Build a mutual kNN graph from a similarity matrix.
    An edge (i,j) is kept iff j in top-k of i AND i in top-k of j.
    """
    n = len(genes)
    # For each node, get indices of its k highest similarities (excluding self)
    top_k = np.argsort(-sim, axis=1)[:, 1:k+1]
    knn_sets = [set(row) for row in top_k]

    G = nx.Graph()
    G.add_nodes_from(genes)
    for i in range(n):
        for j in knn_sets[i]:
            if j > i and i in knn_sets[j]:  # mutual
                G.add_edge(genes[i], genes[j], weight=float(sim[i, j]))
    return G


def main():
    tumor  = load_expression(TUMOR_CSV,  "tumor")
    normal = load_expression(NORMAL_CSV, "normal")

    common = tumor.index.intersection(normal.index)
    tumor  = tumor.loc[common]
    normal = normal.loc[common]
    print(f"[align] {len(common)} common Ensembl genes")

    # ---- pre-filter: most variable genes ----
    combined = pd.concat([tumor, normal], axis=1)
    keep = combined.var(axis=1).nlargest(TOP_N_GENES).index
    tumor  = tumor.loc[keep]
    normal = normal.loc[keep]
    print(f"[filter] kept top {len(keep)} most variable genes")

    # ---- STEP 1: differential co-expression ----
    corrT = tumor.T.corr().values
    corrN = normal.T.corr().values
    diff  = np.abs(corrT - corrN)
    np.fill_diagonal(diff, 0.0)

    iu   = np.triu_indices_from(diff, k=1)
    vals = diff[iu]
    thresh = np.percentile(vals, DCO_PERCENTILE)
    mask = vals >= thresh
    genes = tumor.index.tolist()
    diff_pairs = [(genes[i], genes[j], float(d))
                  for i, j, d in zip(iu[0][mask], iu[1][mask], vals[mask])]
    print(f"[dco] {len(diff_pairs)} differentially co-expressed pairs "
          f"(top {100-DCO_PERCENTILE}%, |Δcorr| >= {thresh:.3f})")

    # ---- STEP 2: sparse mutual kNN union graph ----
    union = np.maximum(np.abs(corrT), np.abs(corrN))
    np.fill_diagonal(union, 0.0)

    G = mutual_knn_graph(genes, union, K_NEIGHBORS)
    if G.number_of_edges() == 0:
        raise SystemExit("kNN graph is empty — increase K_NEIGHBORS.")
    lcc = max(nx.connected_components(G), key=len)
    G = G.subgraph(lcc).copy()
    avg_deg = 2 * G.number_of_edges() / G.number_of_nodes()
    print(f"[graph] largest component: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges (avg deg {avg_deg:.1f})")

    # ---- STEP 3: Ollivier-Ricci curvature ----
    print("[orc] computing Ollivier-Ricci curvature ...")
    orc = OllivierRicci(G, alpha=0.5, verbose="ERROR")
    orc.compute_ricci_curvature()
    G_ricci = orc.G
    print(f"[orc] done: {G_ricci.number_of_edges()} edges")

    # ---- STEP 4: integrate ----
    rows = []
    for u, v, dval in diff_pairs:
        if G_ricci.has_edge(u, v):
            curv = G_ricci[u][v].get("ricciCurvature", np.nan)
            rows.append({
                "Gene_A": u, "Gene_B": v,
                "Differential_Coexpression": dval,
                "Ollivier_Ricci_Curvature": curv,
            })

    if not rows:
        raise SystemExit(
            "No differential edge survived the kNN graph. "
            "Increase K_NEIGHBORS or lower DCO_PERCENTILE."
        )

    res = pd.DataFrame(rows).dropna()
    res["Robustness_Flag"] = res["Ollivier_Ricci_Curvature"] > 0.0
    res = res.sort_values("Differential_Coexpression", ascending=False)
    res.to_csv("results/oscc_curvdiff_results.csv", index=False)
    print(f"[save] results/oscc_curvdiff_results.csv  ({len(res)} rows)")

    # ---- STEP 5: visualise ----
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=res, x="Differential_Coexpression",
        y="Ollivier_Ricci_Curvature",
        hue="Robustness_Flag",
        palette={True: "steelblue", False: "crimson"},
        alpha=0.8, edgecolor="white", s=70,
    )
    plt.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    plt.title("CurvDiff — TCGA OSCC (Tumor vs Normal)")
    plt.xlabel("|Δ Correlation|")
    plt.ylabel("Ollivier-Ricci curvature")
    plt.tight_layout()
    plt.savefig("results/oscc_curvdiff_scatter.png", dpi=150)
    plt.close()
    print("[save] results/oscc_curvdiff_scatter.png")

    top = res.head(20)
    keep_nodes = set(top["Gene_A"]) | set(top["Gene_B"])
    sub = G_ricci.subgraph(keep_nodes).copy()
    nx.write_gexf(sub, "results/oscc_top_candidates.gexf")
    print(f"[save] results/oscc_top_candidates.gexf "
          f"({sub.number_of_nodes()} nodes, {sub.number_of_edges()} edges)")

    print("\n=== SUMMARY ===")
    print(f"Robust rewired edges (curv > 0):      {res['Robustness_Flag'].sum()}")
    print(f"Fragile bottleneck edges (curv <= 0): {(~res['Robustness_Flag']).sum()}")
    print("\nTop 5 candidates:")
    print(res.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
