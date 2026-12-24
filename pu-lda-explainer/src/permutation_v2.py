from _quiet import *
import numpy as np, time
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from pulearn import BaggingPuClassifier
from sklearn.svm import SVC
from train_v2 import build_features_v2, two_sided_degree_match
import rwr_feature

def run_once(A, seed):
    n_l, n_d = A.shape
    pos_flat = np.where(A.ravel() == 1)[0][:3000]
    neg = two_sided_degree_match(pos_flat, A, n_l, n_d, n_neg=len(pos_flat), seed=seed)
    if len(neg) < 0.5 * len(pos_flat):
        return float("nan")
    tr_pos, te_pos = train_test_split(pos_flat, test_size=0.2, random_state=seed)
    tr_neg, te_neg = train_test_split(neg, test_size=0.2, random_state=seed)
    A_train = np.zeros_like(A, dtype=np.float32)
    for flat in tr_pos:
        i, j = divmod(int(flat), n_d); A_train[i, j] = 1.0
    R_train = rwr_feature.rwr_matrix(A_train, alpha=0.7)
    X_tr = np.vstack([build_features_v2(A_train, R_train, tr_pos, n_l, n_d),
                      build_features_v2(A_train, R_train, tr_neg, n_l, n_d)])
    y_tr = np.concatenate([np.ones(len(tr_pos), np.int8), np.zeros(len(tr_neg), np.int8)])
    X_te = np.vstack([build_features_v2(A_train, R_train, te_pos, n_l, n_d),
                      build_features_v2(A_train, R_train, te_neg, n_l, n_d)])
    y_te = np.concatenate([np.ones(len(te_pos), np.int8), np.zeros(len(te_neg), np.int8)])
    pu = BaggingPuClassifier(estimator=SVC(C=10, kernel="rbf", probability=True),
                             n_estimators=5, random_state=seed)
    pu.fit(X_tr, y_tr)
    return roc_auc_score(y_te, pu.predict_proba(X_te)[:, 1])

def permute(A, seed):
    return A[np.random.RandomState(seed).permutation(A.shape[0]), :]

if __name__ == "__main__":
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    real = run_once(A, seed=42)
    print(f"Real (v2, two-sided matched) AUC = {real:.4f}")
    nulls = []
    for s in [1, 2, 3]:
        t0 = time.time()
        auc = run_once(permute(A, s), seed=s)
        nulls.append(auc)
        print(f"Perm #{s}  AUC = {auc:.4f}  ({time.time()-t0:.0f}s)")
    nulls = np.array([x for x in nulls if not np.isnan(x)])
    p = (np.sum(nulls >= real) + 1) / (len(nulls) + 1)
    print(f"\nNull mean={nulls.mean():.4f}  std={nulls.std():.4f}")
    print(f"Permutation p-value = {p:.4f}")
