from _quiet import *
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from train_pu_clean import build_features_from

def run_all():
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    n_l, n_d = A.shape
    pos_flat = np.where(A.ravel() == 1)[0]
    all_unlab = np.setdiff1d(np.arange(n_l * n_d), pos_flat)
    rng = np.random.RandomState(42)
    tr_pos, te_pos = train_test_split(pos_flat, test_size=0.2, random_state=42)
    unlab = rng.choice(all_unlab, size=50000, replace=False)
    tr_unlab, te_unlab = train_test_split(unlab, test_size=0.2, random_state=42)

    A_train = np.zeros_like(A, dtype=np.float32)
    for flat in tr_pos:
        i, j = divmod(int(flat), n_d)
        A_train[i, j] = 1.0
    A_bin = (A > 0).astype(np.float32)

    te_all = np.concatenate([te_pos, te_unlab])
    y_te = np.concatenate([np.ones(len(te_pos)), np.zeros(len(te_unlab))])

    def report(name, scores):
        auc = roc_auc_score(y_te, scores)
        aupr = average_precision_score(y_te, scores)
        print(f"  {name:25s} AUC={auc:.4f}  AUPR={aupr:.4f}")

    print("=== Baselines on random split ===")

    # B1: Random
    report("random", rng.rand(len(te_all)))

    # B2: Degree product (famous lncRNA × famous disease)
    deg_l = A_train.sum(axis=1) + 1.0
    deg_d = A_train.sum(axis=0) + 1.0
    b2 = np.array([deg_l[p // n_d] * deg_d[p % n_d] for p in te_all])
    report("degree_product", b2)

    # B3: Similarity-only heuristic (g5: avg sim of i to j's partners)
    X_te = build_features_from(A_train, te_all, n_l, n_d)
    # g5 is column 2*top_k + 4 = 44 in our 46-feature layout
    g5 = X_te[:, 44]
    report("avg_sim_to_partners", g5)

    # B4: Naive logistic regression (treat unlabeled as negative)
    X_tr = np.vstack([build_features_from(A_train, tr_pos, n_l, n_d),
                      build_features_from(A_train, tr_unlab, n_l, n_d)])
    y_tr_naive = np.concatenate([np.ones(len(tr_pos)), np.zeros(len(tr_unlab))])
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(X_tr, y_tr_naive)
    report("logistic_regression", lr.predict_proba(X_te)[:, 1])

    # B5: PU bagging (our method) — reloaded from saved model
    import pickle
    with open("results/model_clean.pkl", "rb") as f:
        pu = pickle.load(f)["pu"]
    report("PU_bagging_SVM", pu.predict_proba(X_te)[:, 1])

if __name__ == "__main__":
    run_all()
