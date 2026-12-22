# Chrono-Flux report

## What was run
Curated SBML circadian clock model **BIOMD0000000073** was simulated with
Tellurium/libRoadRunner. A clock output was coupled to the COBRApy *E. coli*
core metabolic model through time-varying glucose and oxygen uptake bounds.

## Baseline clock
- output species: `[Z]`
- period: `23.899999999999977` h
- amplitude: `0.6801826334499921`

## Top period-sensitive parameters
parameter       S1  S1_conf       ST  ST_conf
     beta 1.121551 0.730723 0.797033 0.361314

## Diel FBA
- mean growth rate: `0.17473475615067824` 1/h
- growth range: `0.14060353596759137` - `0.8739215069670264` 1/h

## Caveat
This is a reproducible cross-formalism coupling benchmark, not a claim that the
mammalian clock directly controls E. coli metabolism. Replace the metabolic
model and the coupling function to make an organism-specific study.
