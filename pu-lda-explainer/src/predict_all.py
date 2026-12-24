from _quiet import *
import numpy as np, pickle, pandas as pd, time
from train_pu_clean import gip, build_features_from

def main(top_k=20, hub_degree_cutoff=30, top_n=25):
    with open("results/model_clean.pkl", "rb") as f:
        pu = pickle.load(f)["pu"]

    A = np.load("data/assoc_matrix.npz", allow_pickle=True)
    A_full = A["A"]; lncs = A["lnc_names"]; diss = A["dis_names"]
    n_l, n_d = A_full.shape

    A_train = np.load("data/A_train.npy")
    pos_flat = np.where(A_full.ravel() == 1)[0]

    # score ALL pairs using leak-free features
    print("Scoring all 514,840 pairs...")
    t0 = time.time()
    all_flat = np.arange(n_l * n_d, dtype=np.int64)
    # chunk to keep RAM low
    CHUNK = 50000
    scores = np.zeros(len(all_flat), dtype=np.float32)
    for s in range(0, len(all_flat), CHUNK):
        sl = slice(s, min(s + CHUNK, len(all_flat)))
        X = build_features_from(A_train, all_flat[sl], n_l, n_d, top_k=top_k)
        scores[sl] = pu.predict_proba(X)[:, 1]
    print(f"Scored in {time.time()-t0:.1f}s")

    # exclude pairs already in the FULL causal set (they are not novel)
    already_known = set(pos_flat.tolist())
    # also exclude lncRNAs that are hubs in the full known set
    degree_train = A_train.sum(axis=1)
    degree_full = A_full.sum(axis=1)
    is_hub_lnc = degree_train >= hub_degree_cutoff

    # novel = not known AND lncRNA not a hub
    cand = np.array([k for k in all_flat
                     if int(k) not in already_known
                     and not is_hub_lnc[int(k) // n_d]], dtype=np.int64)

    # top-N by score
    top_idx = cand[np.argsort(-scores[cand])][:top_n]

    # uncertainty for top-N
    X_top = build_features_from(A_train, top_idx, n_l, n_d, top_k=top_k)
    est = np.vstack([e.predict_proba(X_top)[:, 1] for e in pu.estimators_])
    unc = est.std(axis=0)

    rows = []
    for k, (flat, s, u) in enumerate(zip(top_idx, scores[top_idx], unc)):
        i, j = divmod(int(flat), n_d)
        rows.append({
            "lncRNA": str(lncs[i]),
            "disease": str(diss[j]),
            "PU_score": round(float(s), 4),
            "uncertainty_std": round(float(u), 4),
            "lncRNA_known_degree": int(degree_full[i]), "lncRNA_train_degree": int(degree_train[i]),
        })
    df = pd.DataFrame(rows)
    df.to_csv("results/top_novel_predictions_CLEAN.csv", index=False)
    print("\nTop novel (hub-filtered) predictions:")
    print(df.to_string(index=False))
    print(f"\nSaved results/top_novel_predictions_CLEAN.csv")

if __name__ == "__main__":
    main()
