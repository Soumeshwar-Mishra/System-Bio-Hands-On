import pandas as pd, numpy as np, os, sys

def find_col(cols, *kws):
    for kw in kws:
        for c in cols:
            if kw in c.lower(): return c
    return None

def build_association_matrix():
    path, sep = "data/website_causal_data.tsv", "\t"
    if not os.path.exists(path):
        path, sep = "data/website_simple_data.csv", ","
    print(f"Using {path}")
    df = pd.read_csv(path, sep=sep, low_memory=False)
    print("Initial rows:", len(df), "| columns:", list(df.columns))

    cols = list(df.columns)
    lnc_col  = find_col(cols, "ncrna symbol", "ncrna_symbol", "lncrna", "rna")
    dis_col  = find_col(cols, "disease name", "disease_name", "disease")
    sp_col   = find_col(cols, "species")
    cat_col  = find_col(cols, "category", "categ")
    caus_col = find_col(cols, "causality", "causal")

    # 1. LncRNA-only filter (critical: file contains miRNA, etc.)
    if cat_col:
        before = len(df)
        df = df[df[cat_col].astype(str).str.contains("lnc", case=False, na=False)]
        print(f"LncRNA filter: {before} -> {len(df)}")
    # 2. Human-only
    if sp_col:
        before = len(df)
        df = df[df[sp_col].astype(str).str.contains("Homo", case=False, na=False)]
        print(f"Human filter: {before} -> {len(df)}")
    # 3. Causality filter
    if caus_col:
        vals = df[caus_col].astype(str).str.lower().unique()
        print("causality values:", vals[:10])
        mask = df[caus_col].astype(str).str.lower().isin(["yes","true","1","causal"])
        if mask.sum() > 0:
            df = df[mask]
            print(f"Causal filter -> {len(df)} rows")

    df = df.dropna(subset=[lnc_col, dis_col])
    lncs = sorted(df[lnc_col].astype(str).unique())
    diss = sorted(df[dis_col].astype(str).unique())
    li = {l: i for i, l in enumerate(lncs)}
    di = {d: i for i, d in enumerate(diss)}
    A = np.zeros((len(lncs), len(diss)), dtype=np.int8)
    for _, r in df.iterrows():
        A[li[str(r[lnc_col])], di[str(r[dis_col])]] = 1

    np.savez("data/assoc_matrix.npz", A=A,
             lnc_names=np.array(lncs), dis_names=np.array(diss))
    print(f"\nlncRNAs: {len(lncs)}, diseases: {len(diss)}, "
          f"positives: {int(A.sum())}, density: {A.mean():.6f}")
    print(f"Pair space: {len(lncs)*len(diss):,}")

if __name__ == "__main__":
    build_association_matrix()
