import json
from pathlib import Path
import pandas as pd
import numpy as np

rows = []
for d in sorted(Path(".").glob("results_BIOMD*")):
    p = d / "summary.json"
    if not p.exists():
        continue
    s = json.loads(p.read_text())

    idx_p = d / "sobol_indices.csv"
    n_params, top, flag = 0, "—", ""
    if idx_p.exists():
        idx = pd.read_csv(idx_p)
        n_params = len(idx)
        if n_params == 0:
            flag = "no-sobol"
        else:
            r = idx.iloc[0]
            top = f"{r['parameter']} (ST={r['ST']:.3f})"
            if r["ST"] > 1.05:
                flag = "ST>1: N too small"

    per = s.get("period_h")
    period_ok = "circadian" if per and 22 <= per <= 26 else (
        "metabolic" if per and per >= 28 else
        "no-osc" if per is None else "?"
    )

    rows.append({
        "outdir": d.name,
        "model": s.get("model", "?"),
        "species": s.get("species", "?"),
        "period_h": round(per, 2) if per else None,
        "period_kind": period_ok,
        "n_params": n_params,
        "top_param": top,
        "flag": flag,
    })

df = pd.DataFrame(rows)
print(df.to_string(index=False))
print()
print("Summary counts:")
print("  circadian models:", (df["period_kind"] == "circadian").sum())
print("  metabolic models:", (df["period_kind"] == "metabolic").sum())
print("  models with Sobol: ", (df["n_params"] > 0).sum())
