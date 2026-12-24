from _quiet import *
import numpy as np, pickle, time
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from pulearn import BaggingPuClassifier
from sklearn.svm import SVC

def gip(M, gamma=None):
    M = M.astype(np.float64)
    if gamma is None:
        gamma = 1.0 / (M.sum(axis=1).mean() + 1e-8)
    sq = (M ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (M @ M.T)
    return np.exp(-gamma * d2).astype(np.float32)

def build_features_from(A_train, pairs_flat, n_l, n_d, top_k=20):
    """Compute ALL features using ONLY A_train (leak-free)."""
    L = gip(A_train)
    D = gip(A_train.T)

    L_ = L.copy(); np.fill_diagonal(L_, -np.inf)
    D_ = D.copy(); np.fill_diagonal(D_, -np.inf)
    L_top = np.argsort(-L_, axis=1)[:, :top_k]
    D_top = np.argsort(-D_, axis=1)[:, :top_k]
    L_top_vals = np.take_along_axis(L, L_top, axis=1)
    D_top_vals = np.take_along_axis(D, D_top, axis=1)

    Af = A_train.astype(np.float32)
    g1 = Af[L_top].sum(axis=1)
    g2 = Af[:, D_top].sum(axis=2)
    g3 = np.einsum("ik,ikj->ij", L_top_vals, Af[L_top])
    g4 = np.einsum("jk,ijk->ij", D_top_vals, Af[:, D_top])
    nd = Af.sum(axis=0)
    g5 = np.where(nd[None, :] > 0, (L @ Af) / (nd[None, :] + 1e-8), 0.0)
    nl = Af.sum(axis=1)
    g6 = np.where(nl[:, None] > 0, (D @ Af.T).T / (nl[:, None] + 1e-8), 0.0)
    G = np.stack([g1, g2, g3, g4, g5, g6], axis=-1).astype(np.float32)

    X = np.zeros((len(pairs_flat), 2 * top_k + 6), dtype=np.float32)
    for k, flat in enumerate(pairs_flat):
        i, j = divmod(int(flat), n_d)
        X[k, :top_k]        = L_top_vals[i]
        X[k, top_k:2*top_k] = D_top_vals[j]
        X[k, 2*top_k:]      = G[i, j]
    return X

def main():
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    n_l, n_d = A.shape
    pos_flat = np.where(A.ravel() == 1)[0]
    all_unlab = np.setdiff1d(np.arange(n_l * n_d), pos_flat)
    rng = np.random.RandomState(42)

    # 1) Split FIRST — before any features are computed
    tr_pos, te_pos = train_test_split(pos_flat, test_size=0.2, random_state=42)
    unlab = rng.choice(all_unlab, size=min(50000, len(all_unlab)), replace=False)
    tr_unlab, te_unlab = train_test_split(unlab, test_size=0.2, random_state=42)

    # 2) Build A_train from training positives only
    A_train = np.zeros_like(A, dtype=np.float32)
    for flat in tr_pos:
        i, j = divmod(int(flat), n_d)
        A_train[i, j] = 1.0

    print(f"tr_pos={len(tr_pos)}  te_pos={len(te_pos)}  tr_unlab={len(tr_unlab)}  te_unlab={len(te_unlab)}")
    print("Building leak-free features from A_train...")

    X_tr_pos   = build_features_from(A_train, tr_pos,   n_l, n_d)
    X_tr_unlab = build_features_from(A_train, tr_unlab, n_l, n_d)
    X_te_pos   = build_features_from(A_train, te_pos,   n_l, n_d)
    X_te_unlab = build_features_from(A_train, te_unlab, n_l, n_d)

    X_tr = np.vstack([X_tr_pos, X_tr_unlab])
    y_pu = np.concatenate([np.ones(len(X_tr_pos), dtype=np.int8),
                           np.zeros(len(X_tr_unlab), dtype=np.int8)])
    X_te = np.vstack([X_te_pos, X_te_unlab])
    y_te = np.concatenate([np.ones(len(X_te_pos), dtype=np.int8),
                           np.zeros(len(X_te_unlab), dtype=np.int8)])
    print(f"Train shape={X_tr.shape}, Eval shape={X_te.shape}")

    svc = SVC(C=10, kernel="rbf", gamma="scale", probability=True)
    pu = BaggingPuClassifier(estimator=svc, n_estimators=10, random_state=42)
    t0 = time.time()
    pu.fit(X_tr, y_pu)
    print(f"Fit time: {time.time()-t0:.1f}s")

    scores = pu.predict_proba(X_te)[:, 1]
    print(f"ROC-AUC: {roc_auc_score(y_te, scores):.4f} | AUPR: {average_precision_score(y_te, scores):.4f}")

    # Uncertainty on eval set
    est = np.vstack([e.predict_proba(X_te)[:, 1] for e in pu.estimators_])
    unc = est.std(axis=0)
    print(f"Uncertainty on eval: mean={unc.mean():.4f} max={unc.max():.4f}")

    np.save("data/A_train.npy", A_train)
    with open("results/model_clean.pkl", "wb") as f:
        pickle.dump({"pu": pu}, f)
    print("Saved results/model_clean.pkl")

if __name__ == "__main__":
    main()
