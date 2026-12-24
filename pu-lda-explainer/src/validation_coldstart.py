from _quiet import *
import numpy as np, time
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from pulearn import BaggingPuClassifier
from sklearn.svm import SVC
from train_pu_clean import build_features_from

def eval_coldstart(mode="lncrna", holdout_frac=0.2, seed=42):
    """
    mode='lncrna': hold out a fraction of lncRNAs entirely from training
    mode='disease': hold out a fraction of diseases entirely from training
    Evaluates: can we predict associations for cold-start nodes?
    """
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    n_l, n_d = A.shape
    rng = np.random.RandomState(seed)

    if mode == "lncrna":
        holdout = set(rng.choice(n_l, size=int(n_l * holdout_frac), replace=False))
        holdout_mask = np.array([i in holdout for i in range(n_l)])
        # Positives: A[i,j] == 1 with holdout_mask[i] True are TEST positives
        pos_flat = np.where(A.ravel() == 1)[0]
        tr_pos = np.array([p for p in pos_flat if not holdout_mask[p // n_d]])
        te_pos = np.array([p for p in pos_flat if holdout_mask[p // n_d]])
    else:
        holdout = set(rng.choice(n_d, size=int(n_d * holdout_frac), replace=False))
        holdout_mask = np.array([j in holdout for j in range(n_d)])
        pos_flat = np.where(A.ravel() == 1)[0]
        tr_pos = np.array([p for p in pos_flat if not holdout_mask[p % n_d]])
        te_pos = np.array([p for p in pos_flat if holdout_mask[p % n_d]])

    # build A_train from training positives only
    A_train = np.zeros_like(A, dtype=np.float32)
    for flat in tr_pos:
        i, j = divmod(int(flat), n_d)
        A_train[i, j] = 1.0

    # unlabeled sample: exclude ALL positives
    all_unlab = np.setdiff1d(np.arange(n_l * n_d), pos_flat)
    unlab = rng.choice(all_unlab, size=50000, replace=False)
    tr_unlab, te_unlab = train_test_split(unlab, test_size=0.2, random_state=seed)

    # features from A_train only (leak-free)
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
    return roc_auc_score(y_te, s), average_precision_score(y_te, s), len(te_pos)

if __name__ == "__main__":
    for mode in ["lncrna", "disease"]:
        t0 = time.time()
        auc, aupr, n_te = eval_coldstart(mode=mode)
        print(f"mode={mode:8s}  test_pos={n_te:4d}  AUC={auc:.4f}  AUPR={aupr:.4f}  ({time.time()-t0:.0f}s)")
