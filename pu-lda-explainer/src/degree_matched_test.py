from _quiet import *
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from pulearn import BaggingPuClassifier
from sklearn.svm import SVC
from train_pu_clean import build_features_from

def main():
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    n_l, n_d = A.shape
    pos_flat = np.where(A.ravel() == 1)[0]

    # degree of each positive
    deg_l = A.sum(axis=1); deg_d = A.sum(axis=0)
    pos_deg_l = deg_l[pos_flat // n_d]

    # degree-matched negative sampling: for each positive, sample an unlabeled pair
    # whose lncRNA degree is within ±2 of the positive's lncRNA degree
    all_flat = np.arange(n_l * n_d)
    is_pos = np.zeros(len(all_flat), dtype=bool); is_pos[pos_flat] = True
    unlab = all_flat[~is_pos]
    unlab_deg_l = deg_l[unlab // n_d]

    rng = np.random.RandomState(42)
    matched_neg = []
    for p in pos_flat:
        target_deg = deg_l[p // n_d]
        candidates = unlab[np.abs(unlab_deg_l - target_deg) <= 2]
        if len(candidates) > 0:
            matched_neg.append(rng.choice(candidates))
    matched_neg = np.array(matched_neg)
    print(f"Matched {len(matched_neg)} unlabeled pairs (degree-matched to positives)")

    # split
    tr_pos, te_pos = train_test_split(pos_flat, test_size=0.2, random_state=42)
    tr_neg, te_neg = train_test_split(matched_neg, test_size=0.2, random_state=42)
    A_train = np.zeros_like(A, dtype=np.float32)
    for flat in tr_pos:
        i, j = divmod(int(flat), n_d)
        A_train[i, j] = 1.0

    X_tr = np.vstack([build_features_from(A_train, tr_pos, n_l, n_d),
                      build_features_from(A_train, tr_neg, n_l, n_d)])
    y_tr = np.concatenate([np.ones(len(tr_pos), np.int8), np.zeros(len(tr_neg), np.int8)])
    X_te = np.vstack([build_features_from(A_train, te_pos, n_l, n_d),
                      build_features_from(A_train, te_neg, n_l, n_d)])
    y_te = np.concatenate([np.ones(len(te_pos), np.int8), np.zeros(len(te_neg), np.int8)])

    pu = BaggingPuClassifier(estimator=SVC(C=10, kernel="rbf", probability=True),
                             n_estimators=10, random_state=42)
    pu.fit(X_tr, y_tr)
    s = pu.predict_proba(X_te)[:, 1]
    print(f"Degree-matched AUC  = {roc_auc_score(y_te, s):.4f}")
    print(f"Degree-matched AUPR = {average_precision_score(y_te, s):.4f}")

if __name__ == "__main__":
    main()
