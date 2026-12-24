from _quiet import *
import numpy as np, time
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from pulearn import BaggingPuClassifier
from sklearn.svm import SVC
from train_pu_clean import gip, build_features_from

def run_once(seed):
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    n_l, n_d = A.shape
    pos_flat = np.where(A.ravel() == 1)[0]
    all_unlab = np.setdiff1d(np.arange(n_l * n_d), pos_flat)
    rng = np.random.RandomState(seed)
    tr_pos, te_pos = train_test_split(pos_flat, test_size=0.2, random_state=seed)
    unlab = rng.choice(all_unlab, size=min(50000, len(all_unlab)), replace=False)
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
                             n_estimators=10, random_state=seed)
    pu.fit(X_tr, y_tr)
    s = pu.predict_proba(X_te)[:, 1]
    return roc_auc_score(y_te, s), average_precision_score(y_te, s)

if __name__ == "__main__":
    aucs, auprs = [], []
    for seed in [0, 1, 2, 42, 123]:
        t0 = time.time()
        auc, aupr = run_once(seed)
        aucs.append(auc); auprs.append(aupr)
        print(f"seed={seed:3d}  AUC={auc:.4f}  AUPR={aupr:.4f}  ({time.time()-t0:.0f}s)")
    print(f"\nAUC  {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"AUPR {np.mean(auprs):.4f} ± {np.std(auprs):.4f}")
