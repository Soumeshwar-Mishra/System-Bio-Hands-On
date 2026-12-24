import numpy as np

def gip_similarity(A, gamma=None):
    """Gaussian Interaction Profile kernel."""
    A = A.astype(np.float64)
    if gamma is None:
        gamma = 1.0 / (A.sum(axis=1).mean() + 1e-8)
    sq = (A**2).sum(axis=1)
    dist2 = sq[:, None] + sq[None, :] - 2.0 * (A @ A.T)
    return np.exp(-gamma * dist2)

def log_euclidean_mean(mats, eps=1e-6):
    """Fuse PSD matrices via log-Euclidean mean (stable Karcher approx)."""
    logs = []
    for m in mats:
        m = m + eps * np.eye(m.shape[0])
        w, v = np.linalg.eigh(m)
        w = np.clip(w, 1e-10, None)
        logs.append(v @ np.diag(np.log(w)) @ v.T)
    avg_log = sum(logs) / len(logs)
    w, v = np.linalg.eigh(avg_log)
    fused = v @ np.diag(np.exp(w)) @ v.T
    fused = (fused + fused.T) / 2.0
    np.fill_diagonal(fused, 1.0)
    return fused

def build_similarities():
    data = np.load("data/assoc_matrix.npz", allow_pickle=True)
    A = data["A"]
    print(f"A shape: {A.shape}, positives: {int(A.sum())}")

    L_gip = gip_similarity(A)
    D_gip = gip_similarity(A.T)
    print(f"L_gip: {L_gip.shape}, D_gip: {D_gip.shape}")

    L_fused = log_euclidean_mean([L_gip])
    D_fused = log_euclidean_mean([D_gip])

    np.savez("data/similarities.npz", L=L_fused, D=D_fused,
             L_gip=L_gip, D_gip=D_gip)
    print("Saved data/similarities.npz")

if __name__ == "__main__":
    build_similarities()
