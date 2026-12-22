from __future__ import annotations

import numpy as np
import pandas as pd
import cobra


def run_diel_fba(signal, out_csv, base_glucose=10.0, base_oxygen=20.0):
    model = cobra.io.load_model("textbook")
    medium0 = dict(model.medium)

    base_glucose = float(medium0.get("EX_glc__D_e", base_glucose))
    base_oxygen = float(medium0.get("EX_o2_e", base_oxygen))

    signal = np.asarray(signal, dtype=float)
    n = signal.size
    rows = []

    for i, s in enumerate(signal):
        medium = dict(medium0)
        medium["EX_glc__D_e"] = max(0.0, base_glucose * (0.2 + 0.8 * float(s)))
        medium["EX_o2_e"] = max(0.0, base_oxygen * (0.2 + 0.8 * float(s)))

        model.medium = medium
        sol = model.optimize()

        rows.append(
            {
                "time_h": 24.0 * i / max(1, n - 1),
                "clock_signal": float(s),
                "glucose_uptake_bound": medium["EX_glc__D_e"],
                "oxygen_uptake_bound": medium["EX_o2_e"],
                "growth_rate": (
                    float(sol.objective_value)
                    if sol.status == "optimal"
                    else np.nan
                ),
                "glucose_flux": float(sol.fluxes.get("EX_glc__D_e", np.nan)),
                "oxygen_flux": float(sol.fluxes.get("EX_o2_e", np.nan)),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df
