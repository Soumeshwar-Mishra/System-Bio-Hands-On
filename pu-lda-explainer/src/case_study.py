from _quiet import *
import numpy as np, pickle, pandas as pd
from train_pu_clean import gip, build_features_from

def case_study(target_lnc="SENCR", target_dis="Alzheimer Disease"):
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)
    A_full = A["A"]; lncs = A["lnc_names"]; diss = A["dis_names"]
    A_train = np.load("data/A_train.npy")
    n_l, n_d = A_full.shape

    if target_lnc not in lncs or target_dis not in diss:
        print(f"Target not found. lnc={target_lnc} dis={target_dis}")
        return
    i = int(np.where(lncs == target_lnc)[0][0])
    j = int(np.where(diss == target_dis)[0][0])

    # 1. Target's existing associations
    known_full = [str(diss[k]) for k in np.where(A_full[i] == 1)[0]]
    known_train = [str(diss[k]) for k in np.where(A_train[i] == 1)[0]]
    print(f"=== {target_lnc} → {target_dis} ===")
    print(f"Known diseases (full):  {known_full}")
    print(f"Known diseases (train): {known_train}\n")

    # 2. Recompute similarity from A_train
    L_train = gip(A_train)
    D_train = gip(A_train.T)

    # 3. Top-10 lncRNAs most similar to target
    L_ = L_train[i].copy(); L_[i] = -np.inf
    top10_lnc = np.argsort(-L_)[:10]
    print(f"Top-10 lncRNAs most similar to {target_lnc}:")
    for k in top10_lnc:
        sim = L_train[i, k]
        assoc_dis = [str(diss[jj]) for jj in np.where(A_train[k] == 1)[0]]
        has_target_dis = target_dis in assoc_dis
        marker = "  ◀── ASSOCIATED" if has_target_dis else ""
        print(f"  {lncs[k]:15s}  sim={sim:.3f}  known_dis={len(assoc_dis):2d}  "
              f"target_dis_known={'YES' if has_target_dis else 'no'}{marker}")

    # 4. The 6 graph features for this pair
    X = build_features_from(A_train, np.array([i * n_d + j]), n_l, n_d)[0]
    feat_names = ([f"LncTop_{k}" for k in range(20)] + [f"DisTop_{k}" for k in range(20)]
                  + ["g_nb_lnc", "g_nb_dis", "g_w_lnc", "g_w_dis", "g_avgL", "g_avgD"])
    print(f"\nGraph features for {target_lnc} × {target_dis}:")
    for k, name in enumerate(feat_names[40:], 40):
        print(f"  {name:12s} = {X[k]:.4f}")

    # 5. Model prediction (need features for the pair + predict)
    with open("results/model_clean.pkl", "rb") as f:
        pu = pickle.load(f)["pu"]
    score = float(pu.predict_proba(X.reshape(1, -1))[0, 1])
    print(f"\nModel PU_score for {target_lnc} → {target_dis}: {score:.4f}")

if __name__ == "__main__":
    case_study("SENCR", "Alzheimer Disease")
    print("\n" + "="*60 + "\n")
    case_study("CASC2", "Carcinoma, Non-Small-Cell Lung")
