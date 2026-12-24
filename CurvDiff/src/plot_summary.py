import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

res = pd.read_csv("results/oscc_curvdiff_results_symbols.csv")
G = nx.read_gexf("results/oscc_top_candidates.gexf")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Panel A: scatter with top hits annotated
rob = res[res.Robustness_Flag]; frag = res[~res.Robustness_Flag]
ax1.scatter(frag.Differential_Coexpression, frag.Ollivier_Ricci_Curvature,
            c="crimson", alpha=0.6, s=40, label=f"Fragile bottleneck (n={len(frag)})")
ax1.scatter(rob.Differential_Coexpression, rob.Ollivier_Ricci_Curvature,
            c="steelblue", alpha=0.6, s=40, label=f"Robust rewired (n={len(rob)})")
ax1.axhline(0, color="gray", ls="--", lw=1)
for _, r in res.head(5).iterrows():
    ax1.annotate(f"{r.Gene_A_symbol}–{r.Gene_B_symbol}",
                 (r.Differential_Coexpression, r.Ollivier_Ricci_Curvature),
                 fontsize=8, xytext=(5, 5), textcoords="offset points")
ax1.set_xlabel("|Δ Correlation|  (Tumor − Normal)")
ax1.set_ylabel("Ollivier-Ricci curvature")
ax1.set_title("CurvDiff: rewired edges vs structural importance")
ax1.legend()

# Panel B: top candidate network
pos = nx.spring_layout(G, seed=42, k=0.6)
nx.draw_networkx_edges(G, pos, alpha=0.4, width=1, ax=ax2)
nx.draw_networkx_nodes(G, pos, node_color="steelblue", node_size=200, ax=ax2)
nx.draw_networkx_labels(G, pos, font_size=7, ax=ax2)
ax2.set_title("Top-20 candidate subnetwork")
ax2.axis("off")

plt.tight_layout()
plt.savefig("results/headline_figure.png", dpi=200)
print("saved results/headline_figure.png")
