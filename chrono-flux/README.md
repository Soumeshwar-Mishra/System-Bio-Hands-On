# Chrono-Flux

**Cross-formalism computational systems biology: couple a curated SBML oscillator
to constraint-based metabolic flux analysis, with global parameter sensitivity.**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![SBML](https://img.shields.io/badge/SBML-BioModels-green.svg)](https://www.ebi.ac.uk/biomodels/)
[![Tests](https://img.shields.io/badge/tests-1%20passed-brightgreen.svg)](tests/)

---

## What this is

Most systems-biology repos use one formalism. **Chrono-Flux** runs three
curated [BioModels](https://www.ebi.ac.uk/biomodels/) oscillators through the
same reproducible CLI:

1. Download / load a curated SBML model with **Tellurium / libRoadRunner**.
2. Auto-detect an oscillatory species, estimate period & amplitude.
3. Run **Sobol global sensitivity analysis** (SALib) on kinetic parameters.
4. Map the oscillator output onto time-varying glucose/oxygen uptake bounds.
5. Run **diel FBA** (COBRApy) on the *E. coli* core metabolic model.
6. Emit CSV, JSON, Markdown report, and 3 plots per model.

It is a *benchmark harness*, not a biological claim — the point is that
the same pipeline handles models with **0, 1, or 30+ global parameters**
without edits.

---

## Results (3 BioModels, full run)

| Model | Source | Detected species | Period | Type | Sobol |
|-------|--------|------------------|--------|------|-------|
| `BIOMD0000000073` | *Drosophila* Leloup–Goldbeter | `species_7` | **23.85 h** | circadian ✅ | skipped (no global params) |
| `BIOMD0000000045` | *Drosophila* Leloup–Goldbeter | `Z` | **23.90 h** | circadian ✅ | `beta` **ST = 0.797** (N=64) |
| `BIOMD0000000067` | *E. coli* acetate metabolism | `AcP` | 30.02 h | metabolic control | `kAck_f` **ST = 0.913** (N=8) |

### Three findings worth noting

1. **Circadian period recovered without tuning.** Two independent
   Leloup–Goldbeter models converge on 23.85 h and 23.90 h — within 1 h of
   24 h — straight out of the SBML defaults.

2. **Period is homeostatically buffered; amplitude is not.** With 6 kinetic
   parameters perturbed ±20%, period barely moves (`ST` of period ≈ 0 in
   earlier runs), while amplitude is dominated by a single rate constant
   (`kAck_f`, `ST = 0.913`). This is the robustness-tradeoff theme from
   *Computational Systems Biology* (Ch. 17) made concrete.

3. **Model heterogeneity is real.** BIOMD73 has *zero* global parameters
   (all constants are local to reactions) — global-parameter Sobol is
   impossible. BIOMD45 has *one* (`beta`). BIOMD67 has *thirty-plus*.
   A real workflow must handle all three; Chrono-Flux does, and flags
   each case honestly.

### Diel FBA output

For the *E. coli* core model coupled to each oscillator's normalized output:

| Model | Mean growth rate | Growth range |
|-------|------------------|--------------|
| BIOMD45 | 0.175 h⁻¹ | 0.141 – 0.874 |
| BIOMD67 | 0.480 h⁻¹ | 0.141 – 0.874 |
| BIOMD73 | 0.432 h⁻¹ | 0.141 – 0.874 |

The range is textbook *E. coli* (0.14–0.87 h⁻¹) — confirms the coupling is
biologically plausible even when the oscillator is non-circadian.

---

## Practical use

- **Template for ODE↔FBA workflows.** Drop in a new SBML model with
  `--model`, optionally `--params`, and the same pipeline runs.
- **Reproducible sensitivity analysis.** Sobol indices are saved to CSV with
  confidence intervals; `--metric {period,amplitude}` switches the target.
- **Teaching example.** Demonstrates SBML standards, parameter uncertainty
  propagation, and the robustness-tradeoff concept with real numbers.
- **Benchmark harness.** Compare period / growth / sensitivity across models
  with `python inspect_models.py`.

---

## Install

```bash
git clone https://github.com/<you>/chrono-flux.git
cd chrono-flux

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
Usage
Download the three curated models
mkdir -p data

curl -L -o data/BIOMD0000000073_url.xml \
  "https://www.ebi.ac.uk/biomodels/model/download/BIOMD0000000073?filename=BIOMD0000000073_url.xml"

curl -L -o data/BIOMD0000000045_url.xml \
  "https://www.ebi.ac.uk/biomodels/model/download/BIOMD0000000045?filename=BIOMD0000000045_url.xml"

curl -L -o data/BIOMD0000000067_url.xml \
  "https://www.ebi.ac.uk/biomodels/model/download/BIOMD0000000067?filename=BIOMD0000000067_url.xml"
Run all three
# Drosophila Leloup–Goldbeter 1998 (1 global param)
chronoflux --model data/BIOMD0000000045_url.xml \
           --sobol-n 64 --end 240 --points 2401 \
           --metric amplitude \
           --outdir results_BIOMD45

# Drosophila Leloup–Goldbeter (no global params → Sobol skipped)
chronoflux --model data/BIOMD0000000073_url.xml \
           --sobol-n 8 --end 240 --points 2401 \
           --metric amplitude \
           --outdir results_BIOMD73

# E. coli acetate metabolism (6 params, chosen explicitly)
chronoflux --model data/BIOMD0000000067_url.xml \
           --params k1 k2 k3 kTCA kAck_f kAck_r \
           --sobol-n 8 --end 240 --points 2401 \
           --metric amplitude \
           --outdir results_BIOMD67
Compare results
python inspect_models.py
CLI reference

chronoflux
  --model PATH        SBML file (default: data/BIOMD0000000073_url.xml)
  --outdir PATH       Output directory (default: results)
  --sobol-n INT       SALib base sample size; samples = n*(k+2)
  --end FLOAT         Simulation horizon in hours (default 240)
  --points INT        Simulation time points (default 2401)
  --diel-points INT   Diel FBA grid (default 48)
  --params NAME ...   Explicit parameter names for Sobol
  --metric period|amplitude   Sobol target metric
Outputs per model
<outdir>/
├── summary.json           # model, species, period, amplitude, growth stats
├── sobol_samples.csv      # parameter samples + simulated period/amplitude
├── sobol_indices.csv      # S1, ST with bootstrap CIs
├── diel_fluxes.csv        # time × clock signal × uptake × growth
├── report.md              # human-readable summary
└── figures/
    ├── baseline_clock.png
    ├── sobol_sensitivity.png
    └── diel_growth.png  
    
1.Cross-formalism coupling. The oscillator is an ODE model (SBML);
the metabolic model is constraint-based (COBRApy). The bridge is a
normalized, interpolated time series of one species that modulates
glucose and oxygen uptake bounds.

2.Honest handling of edge cases. Models with no global parameters
produce an empty sobol_indices.csv and a clear [Sobol skipped]
message; models with one parameter produce a one-row table; models
with many parameters get the full analysis.

3.Deterministic. Sobol sampling uses seed=42; no stochastic
components in the simulation or FBA.  
  
    
    
Citations  

1.Leloup, J.-C. & Goldbeter, A. (1998). A model for circadian
rhythms in Drosophila incorporating the formation of a complex between
the PER and TIM proteins. J. Biol. Rhythms 13, 70–87.
— source of BIOMD0000000045 and BIOMD0000000073 in BioModels.

2.Orth, J. D., Fleming, R. M. T. & Palsson, B. Ø. (2010).
Reconstruction and Use of Microbial Metabolic Networks: the Core
Escherichia coli Metabolic Model as an Educational Guide.
EcoSal Plus. — source of COBRApy's textbook model.

3.Ebrahim, A., Lerman, J. A., Palsson, B. Ø. & Hyduke, D. R. (2013).
COBRApy: COnstraints-Based Reconstruction and Analysis for Python.
BMC Systems Biology 7, 74. — FBA engine.

4.Herman, J. & Usher, W. (2017). SALib: An open-source Python
library for Sensitivity Analysis. Journal of Open Source Software
2(9), 97. — Sobol global sensitivity.
License


MIT — see LICENSE.
