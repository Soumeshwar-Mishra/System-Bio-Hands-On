from _quiet import *
import numpy as np, time
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from pulearn import BaggingPuClassifier
from sklearn.svm import SVC
from train_pu_clean import build_features_from

def run_once(A, seed=42):
    n_l, n_d = A.shape
    pos_flat = np.where(A.ravel() == 1)[0]
    all_unlab = np.setdiff1d(np.arange(n_l * n_d), pos_flat)
    rng = np.random.RandomState(seed)
    tr_pos, te_pos = train_test_split(pos_flat, test_size=0.2, random_state=seed)
    unlab = rng.choice(all_unlab, size=50000, replace=False)
    tr_unlab, te_unlab = train_test_split(unlab, test_size=0.2, random_state=seed)
    A_train = np.zeros_like(A, dtype=np.float32)
    for flat in tr_pos:
        i, j = divmod(int(flat), n_d)
        A_train[i, j] = 1.0
    X_tr = np.vstack([build_features_from(A_train, tr_pos, n_l, n_d),
                      build_features_from(A_train, tr_unlab, n_l, n_d)])
    y_tr = np.concatenate([np.ones(len(tr_pos), np.int8), np.zeros(len(tr_unlab), np.int8)])
    X_te = np.vstack([build_features_from(A_train, te_pos, n_l, n_d),
                      build_features_from(A_train, te_unlab, n_l, n_d)])
    y_te = np.concatenate([np.ones(len(te_pos), np.int8), np.zeros(len(te_unlab), np.int8)])
    pu = BaggingPuClassifier(estimator=SVC(C=10, kernel="rbf", probability=True),
                             n_estimators=5, random_state=seed)
    pu.fit(X_tr, y_tr)
    s = pu.predict_proba(X_te)[:, 1]
    return roc_auc_score(y_te, s), average_precision_score(y_te, s)

def permute_preserving_degree(A, seed):
    """Shuffle lncRNA labels independently — preserves disease degree."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(A.shape[0])
    return A[perm, :]

if __name__ == "__main__":
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    real_auc, real_aupr = run_once(A, seed=42)
    print(f"Real      AUC={real_auc:.4f}  AUPR={real_aupr:.4f}")

    null_aucs = []
    for seed in [1, 2, 3, 4, 5]:
        t0 = time.time()
        A_perm = permute_preserving_degree(A, seed)
        auc, _ = run_once(A_perm, seed=seed)
        null_aucs.append(auc)
        print(f"Perm #{seed}   AUC={auc:.4f}  ({time.time()-t0:.0f}s)")

    null_aucs = np.array(null_aucs)
    p = (np.sum(null_aucs >= real_auc) + 1) / (len(null_aucs) + 1)
    print(f"\nNull distribution: mean={null_aucs.mean():.4f} std={null_aucs.std():.4f}")
    print(f"Permutation p-value: {p:.4f}")
