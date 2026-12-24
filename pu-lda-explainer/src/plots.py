"""Regenerate all 5 figures from saved data."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("results")
OUT.mkdir(exist_ok=True)

# Fig 1: evaluation summary
rows = [
    ("Random split", "Degree-product", 0.935),
    ("Random split", "PU v1 (GIP)", 0.884),
    ("Leakage (bug)", "PU v1 (GIP)", 0.998),
    ("One-sided deg match", "Degree-product", 0.50),
    ("One-sided deg match", "PU v1 (GIP)", 0.776),
    ("Two-sided deg match", "Degree-product", 0.535),
    ("Two-sided deg match", "PU v2 (cos+jac+RWR)", 0.571),
]
labels = [f"{r[0]}  [{r[1]}]" for r in rows]
vals = [r[2] for r in rows]
cmap = {"Degree-product": "#e67e22", "PU v1 (GIP)": "#3498db",
        "PU v2 (cos+jac+RWR)": "#27ae60"}
cols = [cmap[r[1]] for r in rows]
fig, ax = plt.subplots(figsize=(10, 5))
y = np.arange(len(rows))
ax.barh(y, vals, color=cols)
ax.axvline(0.5, color="gray", ls="--", lw=0.8)
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel("AUC"); ax.set_xlim(0.45, 1.02)
ax.set_title("AUC across evaluation regimes (ML does not beat degree-product on matched pairs)")
for i, v in enumerate(vals):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
ax.invert_yaxis()
plt.tight_layout(); plt.savefig(OUT / "fig1_evaluation_summary.png", dpi=150); plt.close()

# Fig 2: degree distribution
A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(A.sum(axis=1), bins=40, color="#3498db")
axes[0].set_title("lncRNA degree distribution")
axes[0].set_xlabel("diseases per lncRNA"); axes[0].set_ylabel("count")
axes[1].hist(A.sum(axis=0), bins=40, color="#e67e22")
axes[1].set_title("disease degree distribution")
axes[1].set_xlabel("lncRNAs per disease")
plt.suptitle("Degree heterogeneity -- why lncRNA_degree * disease_degree wins")
plt.tight_layout(); plt.savefig(OUT / "fig2_degree_distribution.png", dpi=150); plt.close()

# Fig 3: SENCR neighbors (GIP vs cosine)
A_train = np.load("data/A_train.npy")
lncs = np.load("data/assoc_matrix.npz", allow_pickle=True)["lnc_names"]
Af = A_train.astype(np.float64)
gamma = 1.0 / (Af.sum(axis=1).mean() + 1e-8)
sq = (Af ** 2).sum(axis=1)
d2 = sq[:, None] + sq[None, :] - 2.0 * (Af @ Af.T)
L_gip = np.exp(-gamma * d2)
norms = np.linalg.norm(Af, axis=1, keepdims=True)
norms = np.where(norms == 0, 1.0, norms)
L_cos = (Af / norms) @ (Af / norms).T

if "SENCR" in lncs:
    i = int(np.where(lncs == "SENCR")[0][0])
    g = L_gip[i].copy(); g[i] = -np.inf
    c = L_cos[i].copy(); c[i] = -np.inf
    tg = np.argsort(-g)[:5]; tc = np.argsort(-c)[:5]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].barh([str(lncs[k]) for k in tg][::-1], [g[k] for k in tg][::-1], color="#3498db")
    axes[0].set_title("GIP: top-5 neighbors of SENCR")
    axes[0].set_xlabel("GIP similarity")
    axes[1].barh([str(lncs[k]) for k in tc][::-1], [c[k] for k in tc][::-1], color="#27ae60")
    axes[1].set_title("Cosine: top-5 neighbors of SENCR")
    axes[1].set_xlabel("cosine similarity")
    plt.suptitle("GIP degeneracy: zero-degree nodes dominate GIP top-5")
    plt.tight_layout(); plt.savefig(OUT / "fig3_sencr_neighbors.png", dpi=150); plt.close()

# Fig 4: permutation nulls
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
v1_real, v1_nulls = 0.8850, np.array([0.8969, 0.8638, 0.8511, 0.8459, 0.7896])
v2_real, v2_nulls = 0.5765, np.array([0.6410, 0.5892, 0.5744])
axes[0].hist(v1_nulls, bins=8, color="lightblue", edgecolor="steelblue")
axes[0].axvline(v1_real, color="red", lw=2, label=f"real = {v1_real:.3f}")
axes[0].set_title("v1 permutation null (p = 0.33)")
axes[0].set_xlabel("AUC"); axes[0].legend()
axes[1].hist(v2_nulls, bins=8, color="lightgreen", edgecolor="green")
axes[1].axvline(v2_real, color="red", lw=2, label=f"real = {v2_real:.3f}")
axes[1].set_title("v2 permutation null (p = 0.75)")
axes[1].set_xlabel("AUC"); axes[1].legend()
plt.tight_layout(); plt.savefig(OUT / "fig4_permutation_nulls.png", dpi=150); plt.close()

# Fig 5: cold-start comparison
modes = ["Leave-lncRNA-out", "Leave-disease-out"]
v1, v2 = [0.760, 0.564], [0.209, 0.703]
x = np.arange(len(modes)); w = 0.35
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - w/2, v1, w, label="PU v1 (GIP)", color="#3498db")
ax.bar(x + w/2, v2, w, label="PU v2 (cos+jac+RWR)", color="#27ae60")
ax.axhline(0.5, color="gray", ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(modes); ax.set_ylabel("AUC")
ax.set_title("Cold-start: v2 fixes disease but breaks lncRNA generalization")
ax.legend()
for i, (a, b) in enumerate(zip(v1, v2)):
    ax.text(i - w/2, a + 0.02, f"{a:.3f}", ha="center", fontsize=8)
    ax.text(i + w/2, b + 0.02, f"{b:.3f}", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "fig5_coldstart.png", dpi=150); plt.close()

print("Saved 5 figures to results/")
