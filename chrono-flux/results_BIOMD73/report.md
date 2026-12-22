# Chrono-Flux report

## What was run
Curated SBML circadian clock model **BIOMD0000000073** was simulated with
Tellurium/libRoadRunner. A clock output was coupled to the COBRApy *E. coli*
core metabolic model through time-varying glucose and oxygen uptake bounds.

## Baseline clock
- output species: `[species_7]`
- period: `23.85` h
- amplitude: `4.597831261947364`

## Top period-sensitive parameters
Empty DataFrame
Columns: [parameter, S1, S1_conf, ST, ST_conf]
Index: []

## Diel FBA
- mean growth rate: `0.4317637241944395` 1/h
- growth range: `0.14060353596759137` - `0.8739215069682694` 1/h

## Caveat
This is a reproducible cross-formalism coupling benchmark, not a claim that the
mammalian clock directly controls E. coli metabolism. Replace the metabolic
model and the coupling function to make an organism-specific study.
