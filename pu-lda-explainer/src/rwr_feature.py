from _quiet import *
import numpy as np, time

def rwr_matrix(A, alpha=0.7):
    """
    R[i,j] = random-walk-with-restart probability from lncRNA i to disease j.
    Closed form: R = alpha * (I - (1-alpha) * T)^(-1) [disease rows, lncRNA cols]^T
    where T is the column-normalized bipartite adjacency.
    """
    A = A.astype(np.float64)
    n_l, n_d = A.shape
    n = n_l + n_d
    W = np.zeros((n, n), dtype=np.float64)
    W[:n_l, n_l:] = A
    W[n_l:, :n_l] = A.T
    deg = W.sum(axis=0)
    deg[deg == 0] = 1.0
    T = W / deg

    t0 = time.time()
    M = np.eye(n) - (1.0 - alpha) * T
    P = alpha * np.linalg.solve(M, np.eye(n))
    print(f"  RWR solve ({n}x{n}): {time.time()-t0:.1f}s")
    R = P[n_l:, :n_l].T          # (n_l, n_d)
    return R.astype(np.float32)

if __name__ == "__main__":
    A = np.load("data/assoc_matrix.npz", allow_pickle=True)["A"]
    A_train = np.load("data/A_train.npy")
    n_l, n_d = A.shape
    print(f"A_train: {A_train.shape}  positives={int(A_train.sum())}")

    print("Computing RWR on A_train (leak-free)...")
    R_train = rwr_matrix(A_train, alpha=0.7)
    np.save("data/R_train.npy", R_train)
    print(f"R_train saved: {R_train.shape}  range=[{R_train.min():.2e}, {R_train.max():.2e}]")

    # Sanity: SENCR's top-5 predicted diseases
    lncs = np.load("data/assoc_matrix.npz", allow_pickle=True)["lnc_names"]
    diss = np.load("data/assoc_matrix.npz", allow_pickle=True)["dis_names"]
    if "SENCR" in lncs:
        i = int(np.where(lncs == "SENCR")[0][0])
        top5 = np.argsort(-R_train[i])[:5]
        print(f"\nRWR top-5 diseases from SENCR (query on A_train):")
        for j in top5:
            print(f"  {diss[j]:40s}  rwr={R_train[i,j]:.4f}")
