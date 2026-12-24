from _quiet import *
import numpy as np

def cosine(A):
    A = A.astype(np.float64)
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    An = A / norms
    S = An @ An.T
    np.fill_diagonal(S, 1.0)
    return S.astype(np.float32)

def jaccard(A):
    A = A.astype(np.float64)
    inter = A @ A.T
    deg = A.sum(axis=1)
    union = deg[:, None] + deg[None, :] - inter
    S = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(S, 1.0)
    return S.astype(np.float32)

def shared_count(A):
    S = (A.astype(np.float64) @ A.astype(np.float64).T).astype(np.float32)
    return S

if __name__ == "__main__":
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    print(f"A: {A.shape}  positives={int(A.sum())}")

    L_cos = cosine(A)
    L_jac = jaccard(A)
    L_shc = shared_count(A)
    D_cos = cosine(A.T)
    D_jac = jaccard(A.T)
    D_shc = shared_count(A.T)

    np.savez("data/similarities_v2.npz",
             L_cos=L_cos, L_jac=L_jac, L_shc=L_shc,
             D_cos=D_cos, D_jac=D_jac, D_shc=D_shc)
    print("Saved data/similarities_v2.npz")

    # sanity: did we fix the SENCR degeneracy?
    lncs = np.load("data/assoc_matrix.npz", allow_pickle=True)["lnc_names"]
    if "SENCR" in lncs:
        i = int(np.where(lncs == "SENCR")[0][0])
        L_ = L_cos[i].copy(); L_[i] = -np.inf
        top5 = np.argsort(-L_)[:5]
        print(f"\nSENCR cosine top-5 neighbors (should be non-zero-degree, biologically related):")
        for k in top5:
            print(f"  {lncs[k]:25s}  cos={L_cos[i,k]:.4f}")
