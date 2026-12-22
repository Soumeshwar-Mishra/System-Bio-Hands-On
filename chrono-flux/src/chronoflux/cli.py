from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .clock import (
    load_clock_model,
    simulate_clock,
    select_clock_species,
    clock_signal,
)
from .sensitivity import run_sobol
from .diel_fba import run_diel_fba

BIOMODELS_URL = (
    "https://www.ebi.ac.uk/biomodels/model/download/"
    "BIOMD0000000073?filename=BIOMD0000000073_url.xml"
)


def _ensure_model(path: Path):
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[chronoflux] downloading {BIOMODELS_URL}")
    urllib.request.urlretrieve(BIOMODELS_URL, path)


def _num(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _plots(data, species, idx, diel, outdir):
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(data["time"], data[species], lw=1)
    ax.set_xlabel("time (h)")
    ax.set_ylabel(species)
    ax.set_title("Baseline clock output")
    fig.tight_layout()
    fig.savefig(figdir / "baseline_clock.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(idx))
    ax.barh(y, idx["ST"], label="total-order ST")
    ax.barh(y, idx["S1"], alpha=0.55, label="first-order S1")
    ax.set_yticks(y)
    ax.set_yticklabels(idx["parameter"])
    ax.invert_yaxis()
    ax.set_xlabel("Sobol index")
    ax.set_title("Global sensitivity of circadian period")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "sobol_sensitivity.png", dpi=150)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(diel["time_h"], diel["growth_rate"], color="C0")
    ax1.set_xlabel("time (h)")
    ax1.set_ylabel("growth rate (1/h)", color="C0")

    ax2 = ax1.twinx()
    ax2.plot(diel["time_h"], diel["clock_signal"], color="C1", ls="--")
    ax2.set_ylabel("normalized clock signal", color="C1")
    ax1.set_title("Diel clock-constrained FBA")

    fig.tight_layout()
    fig.savefig(figdir / "diel_growth.png", dpi=150)
    plt.close(fig)


def _report(summary, idx, diel, outdir):
    top = idx.head(5).to_string(index=False)
    text = f"""# Chrono-Flux report

## What was run
Curated SBML circadian clock model **BIOMD0000000073** was simulated with
Tellurium/libRoadRunner. A clock output was coupled to the COBRApy *E. coli*
core metabolic model through time-varying glucose and oxygen uptake bounds.

## Baseline clock
- output species: `{summary['species']}`
- period: `{summary['period_h']}` h
- amplitude: `{summary['amplitude']}`

## Top period-sensitive parameters
{top}

## Diel FBA
- mean growth rate: `{summary['mean_growth_rate']}` 1/h
- growth range: `{summary['min_growth_rate']}` - `{summary['max_growth_rate']}` 1/h

## Caveat
This is a reproducible cross-formalism coupling benchmark, not a claim that the
mammalian clock directly controls E. coli metabolism. Replace the metabolic
model and the coupling function to make an organism-specific study.
"""
    (outdir / "report.md").write_text(text)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="chronoflux",
        description="Clock-constrained diel FBA pipeline",
    )
    p.add_argument("--model", default="data/BIOMD0000000073_url.xml")
    p.add_argument("--outdir", default="results")
    p.add_argument("--sobol-n", type=int, default=16)
    p.add_argument("--end", type=float, default=240.0)
    p.add_argument("--points", type=int, default=2401)
    p.add_argument("--diel-points", type=int, default=48)
    p.add_argument("--params", nargs="*", default=None)
    p.add_argument("--metric", choices=["period", "amplitude"], default="period")
    args = p.parse_args(argv)

    model_path = Path(args.model)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _ensure_model(model_path)

    rr = load_clock_model(model_path)
    data = simulate_clock(rr, end=args.end, points=args.points)
    species, period, amplitude = select_clock_species(data)

    signal = clock_signal(data, species, n=args.diel_points, last_hours=48.0)

    try:
        idx, samples = run_sobol(
            load_clock_model(model_path),
            species,
            outdir,
            n=args.sobol_n,
            end=args.end,
            points=args.points,
            requested=args.params,
            metric=args.metric,
        )
    except RuntimeError as e:
        print(f"[chronoflux] Sobol skipped: {e}")
        idx = pd.DataFrame(columns=["parameter", "S1", "S1_conf", "ST", "ST_conf"])
        idx.to_csv(outdir / "sobol_indices.csv", index=False)
        samples = pd.DataFrame()

    diel = run_diel_fba(signal, outdir / "diel_fluxes.csv")
    _plots(data, species, idx, diel, outdir)

    summary = {
        "model": model_path.stem.replace("_url", ""),
        "species": species,
        "period_h": _num(period),
        "amplitude": _num(amplitude),
        "sobol_n": args.sobol_n,
        "diel_points": args.diel_points,
        "mean_growth_rate": _num(diel["growth_rate"].mean()),
        "min_growth_rate": _num(diel["growth_rate"].min()),
        "max_growth_rate": _num(diel["growth_rate"].max()),
    }

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    _report(summary, idx, diel, outdir)

    print("[chronoflux] done")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
