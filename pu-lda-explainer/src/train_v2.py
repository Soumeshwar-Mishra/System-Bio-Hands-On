from _quiet import *
import numpy as np, pickle, time
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from pulearn import BaggingPuClassifier
from sklearn.svm import SVC

def build_features_v2(A_train, R_train, pairs_flat, n_l, n_d, top_k=20):
    """Features from cosine, jaccard, shared-count, and RWR. All from A_train."""
    S = np.load("data/similarities_v2.npz")  # will be recomputed inline, but structure saved
    # Recompute from A_train to stay leak-free
    A_train_f = A_train.astype(np.float64)
    # cosine
    norms = np.linalg.norm(A_train_f, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    An = A_train_f / norms
    L_cos = (An @ An.T).astype(np.float32); np.fill_diagonal(L_cos, 1.0)
    Dn = np.linalg.norm(A_train_f.T, axis=1, keepdims=True)
    Dn = np.where(Dn == 0, 1.0, Dn)
    Dn_T = A_train_f.T / Dn
    D_cos = (Dn_T @ Dn_T.T).astype(np.float32); np.fill_diagonal(D_cos, 1.0)
    # jaccard
    inter_L = A_train_f @ A_train_f.T
    deg_l = A_train_f.sum(axis=1)
    union_L = deg_l[:, None] + deg_l[None, :] - inter_L
    L_jac = np.where(union_L > 0, inter_L / (union_L + 1e-8), 0.0).astype(np.float32)
    np.fill_diagonal(L_jac, 1.0)
    inter_D = A_train_f.T @ A_train_f
    deg_d = A_train_f.sum(axis=0)
    union_D = deg_d[:, None] + deg_d[None, :] - inter_D
    D_jac = np.where(union_D > 0, inter_D / (union_D + 1e-8), 0.0).astype(np.float32)
    np.fill_diagonal(D_jac, 1.0)

    # top-K neighbors by cosine
    L_ = L_cos.copy(); np.fill_diagonal(L_, -np.inf)
    D_ = D_cos.copy(); np.fill_diagonal(D_, -np.inf)
    L_top = np.argsort(-L_, axis=1)[:, :top_k]
    D_top = np.argsort(-D_, axis=1)[:, :top_k]
    L_top_vals = np.take_along_axis(L_cos, L_top, axis=1)
    D_top_vals = np.take_along_axis(D_cos, D_top, axis=1)
    # jaccard of top neighbors
    L_top_jac = np.take_along_axis(L_jac, L_top, axis=1)
    D_top_jac = np.take_along_axis(D_jac, D_top, axis=1)

    # RWR is (n_l, n_d)
    R = R_train.astype(np.float32)

    # graph-consistency features (using cosine-weighted)
    Af = A_train.astype(np.float32)
    g1 = Af[L_top].sum(axis=1)                                 # count of top-K neighbors linked
    g2 = Af[:, D_top].sum(axis=2)
    g3 = np.einsum("ik,ikj->ij", L_top_vals, Af[L_top])
    g4 = np.einsum("jk,ijk->ij", D_top_vals, Af[:, D_top])

    X = np.zeros((len(pairs_flat), 2 * top_k + 6 + 1), dtype=np.float32)
    #   0..top_k-1         : lncRNA top-K cosine sims
    #   top_k..2*top_k-1   : disease top-K cosine sims
    #   2*top_k..+5        : 6 graph features
    #   2*top_k+6          : RWR
    for k, flat in enumerate(pairs_flat):
        i, j = divmod(int(flat), n_d)
        X[k, :top_k]           = L_top_vals[i]
        X[k, top_k:2*top_k]    = D_top_vals[j]
        X[k, 2*top_k]          = g1[i, j]
        X[k, 2*top_k + 1]      = g2[i, j]
        X[k, 2*top_k + 2]      = g3[i, j]
        X[k, 2*top_k + 3]      = g4[i, j]
        X[k, 2*top_k + 4]      = 0.0  # placeholder for g5 (skip for now)
        X[k, 2*top_k + 5]      = 0.0  # placeholder for g6
        X[k, 2*top_k + 6]      = R[i, j]
    return X

def two_sided_degree_match(pos_flat, A, n_l, n_d, n_neg=None, seed=42):
    """For each positive, sample a negative with similar BOTH lncRNA and disease degree."""
    rng = np.random.RandomState(seed)
    pos_flat = np.array(pos_flat)
    pos_i = pos_flat // n_d
    pos_j = pos_flat % n_d
    deg_l = A.sum(axis=1)
    deg_d = A.sum(axis=0)
    pos_deg_l = deg_l[pos_i]
    pos_deg_d = deg_d[pos_j]
    is_pos = np.zeros(n_l * n_d, dtype=bool); is_pos[pos_flat] = True
    unlab = np.where(~is_pos)[0]
    unlab_i = unlab // n_d
    unlab_j = unlab % n_d
    unlab_deg_l = deg_l[unlab_i]
    unlab_deg_d = deg_d[unlab_j]

    n_neg = len(pos_flat) if n_neg is None else n_neg
    matched = []
    for k in range(n_neg):
        p = pos_flat[k % len(pos_flat)]
        target_l = deg_l[p // n_d]
        target_d = deg_d[p % n_d]
        mask = (np.abs(unlab_deg_l - target_l) <= 2) & (np.abs(unlab_deg_d - target_d) <= 2)
        cand = unlab[mask]
        if len(cand) > 0:
            matched.append(rng.choice(cand))
    return np.array(matched, dtype=np.int64)

def evaluate(name, A, n_l, n_d, seed=42):
    pos_flat = np.where(A.ravel() == 1)[0]
    pos_flat = pos_flat[:4100]  # cap

    # Two-sided degree-matched negatives
    neg_matched = two_sided_degree_match(pos_flat, A, n_l, n_d, n_neg=len(pos_flat), seed=seed)
    if len(neg_matched) < 0.8 * len(pos_flat):
        print(f"[{name}] only {len(neg_matched)} matched negatives — skipping")
        return None

    tr_pos, te_pos = train_test_split(pos_flat, test_size=0.2, random_state=seed)
    tr_neg, te_neg = train_test_split(neg_matched, test_size=0.2, random_state=seed)

    A_train = np.zeros_like(A, dtype=np.float32)
    for flat in tr_pos:
        i, j = divmod(int(flat), n_d)
        A_train[i, j] = 1.0
    R_train = np.load("data/R_train.npy")  # fixed A_train split (same seed as before)

    # rebuild R_train from this split's A_train
    import rwr_feature
    R_train = rwr_feature.rwr_matrix(A_train, alpha=0.7)

    X_tr = np.vstack([build_features_v2(A_train, R_train, tr_pos, n_l, n_d),
                      build_features_v2(A_train, R_train, tr_neg, n_l, n_d)])
    y_tr = np.concatenate([np.ones(len(tr_pos), np.int8), np.zeros(len(tr_neg), np.int8)])
    X_te = np.vstack([build_features_v2(A_train, R_train, te_pos, n_l, n_d),
                      build_features_v2(A_train, R_train, te_neg, n_l, n_d)])
    y_te = np.concatenate([np.ones(len(te_pos), np.int8), np.zeros(len(te_neg), np.int8)])

    pu = BaggingPuClassifier(estimator=SVC(C=10, kernel="rbf", probability=True),
                             n_estimators=10, random_state=seed)
    t0 = time.time(); pu.fit(X_tr, y_tr)
    s = pu.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, s)
    aupr = average_precision_score(y_te, s)
    print(f"[{name}] two-sided degree-matched  AUC={auc:.4f}  AUPR={aupr:.4f}  ({time.time()-t0:.0f}s)")
    return auc, aupr, pu

if __name__ == "__main__":
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    n_l, n_d = A.shape

    # Compare old GIP pipeline vs new cosine+RWR pipeline on the SAME degree-matched task
    print("=== Two-sided degree-matched evaluation ===\n")

    # Baseline: degree-product on matched negatives (should be ~0.5)
    pos_flat = np.where(A.ravel() == 1)[0][:4100]
    neg = two_sided_degree_match(pos_flat, A, n_l, n_d, n_neg=len(pos_flat), seed=42)
    te_pos = pos_flat[-820:]; te_neg = neg[-820:]
    dl = A.sum(axis=1); dd = A.sum(axis=0)
    y_all = np.concatenate([np.ones(len(te_pos)), np.zeros(len(te_neg))])
    dp = np.array([dl[p // n_d] * dd[p % n_d] for p in te_pos] +
                  [dl[p // n_d] * dd[p % n_d] for p in te_neg], dtype=np.float32)
    print(f"[degree_product baseline]   AUC={roc_auc_score(y_all, dp):.4f}  "
          f"AUPR={average_precision_score(y_all, dp):.4f}")

    # PU with new features
    evaluate("PU_v2 (cosine+jaccard+RWR)", A, n_l, n_d, seed=42)
