from __future__ import annotations

import numpy as np
import pandas as pd
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

from .clock import simulate_clock, _period_and_amplitude


DEFAULT_PARAMS = ["k1", "k13", "k17", "k21", "k27", "k36"]


def _reset(rr):
    try:
        rr.resetAll()
    except Exception:
        rr.reset()


def choose_parameters(rr, requested=None):
    ids = list(rr.getGlobalParameterIds())
    vals = list(rr.getGlobalParameterValues())

    if requested:
        found = [p for p in requested if p in ids]
        if not found:
            raise RuntimeError(
                f"Requested params {requested} not in model global params {ids[:10]}"
            )
        return found[:6]

    names = [p for p in DEFAULT_PARAMS if p in ids]
    if names:
        return names[:6]

    if not ids:
        raise RuntimeError(
            "Model has no global parameters. Pass --params explicitly or use " 
            "a model with global parameters (BIOMD0000000067, BIOMD0000000045)."
        )

    vals_arr = np.asarray(vals, dtype=float)
    valid = np.isfinite(vals_arr) & (np.abs(vals_arr) > 1e-12)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) == 0:
        raise RuntimeError(f"No valid parameters. First 20 values: {vals[:20]}")

    order = valid_idx[np.argsort(np.abs(vals_arr[valid_idx]))[::-1]]
    return [ids[i] for i in order[:6]]


def _zero_indices(names):
    z = np.zeros(len(names))
    return pd.DataFrame({
        "parameter": names,
        "S1": z, "S1_conf": z,
        "ST": z, "ST_conf": z,
    })


def run_sobol(rr, species, outdir, n=16, end=240.0, points=2401, requested=None, metric="period"):
    names = choose_parameters(rr, requested)
    print(f"[chronoflux] Sobol parameters: {names}")

    ids = list(rr.getGlobalParameterIds())
    vals = list(rr.getGlobalParameterValues())
    base_map = dict(zip(ids, vals))
    base = np.array([float(base_map[p]) for p in names])

    lo = np.where(base > 0, 0.8 * base, 0.0)
    hi = np.where(base > 0, 1.2 * base,
                  np.maximum(0.1, 0.1 * np.abs(base) + 0.1))
    hi = np.where(hi <= lo, lo + 0.1, hi)

    problem = {
        "num_vars": len(names),
        "names": names,
        "bounds": [(float(l), float(h)) for l, h in zip(lo, hi)],
    }

    X = sobol_sample.sample(problem, int(n), calc_second_order=False, seed=42)
    print(f"[chronoflux] Simulating {len(X)} Sobol samples (metric={metric})...")

    periods, amplitudes = [], []

    for i, row in enumerate(X):
        _reset(rr)
        for p, v in zip(names, row):
            rr.setValue(p, float(v))
        data = simulate_clock(rr, end=end, points=points)
        period, amp = _period_and_amplitude(data["time"], data[species])
        periods.append(period)
        amplitudes.append(amp)
        if (i + 1) % max(1, len(X) // 5) == 0:
            print(f"[chronoflux]   {i + 1}/{len(X)} samples done")

    periods = np.asarray(periods, dtype=float)
    amplitudes = np.asarray(amplitudes, dtype=float)

    samples = pd.DataFrame(X, columns=names)
    samples["period_h"] = periods
    samples["amplitude"] = amplitudes
    samples.to_csv(outdir / "sobol_samples.csv", index=False)

    Y = periods if metric == "period" else amplitudes
    finite = Y[np.isfinite(Y)]

    if len(finite) < 2:
        print(f"[chronoflux] WARNING: only {len(finite)} finite {metric} values; " 
              "writing zero sensitivity indices")
        idx = _zero_indices(names)
        idx.to_csv(outdir / "sobol_indices.csv", index=False)
        return idx, samples

    if float(np.std(finite)) < 1e-6:
        print(f"[chronoflux] WARNING: {metric} is constant ({finite[0]:.4f}); " 
              "parameters do not affect it. Try --metric amplitude")
        idx = _zero_indices(names)
        idx.to_csv(outdir / "sobol_indices.csv", index=False)
        return idx, samples

    fill = float(np.median(finite))
    Y_filled = np.where(np.isfinite(Y), Y, fill)

    try:
        Si = sobol_analyze.analyze(problem, Y_filled,
                                   calc_second_order=False, seed=42)
        idx = pd.DataFrame({
            "parameter": names,
            "S1": np.asarray(Si["S1"]).ravel(),
            "S1_conf": np.asarray(Si["S1_conf"]).ravel(),
            "ST": np.asarray(Si["ST"]).ravel(),
            "ST_conf": np.asarray(Si["ST_conf"]).ravel(),
        }).sort_values("ST", ascending=False)
    except (ValueError, TypeError) as e:
        print(f"[chronoflux] SALib analyze failed: {e}; writing zeros")
        idx = _zero_indices(names)

    idx.to_csv(outdir / "sobol_indices.csv", index=False)
    return idx, samples
