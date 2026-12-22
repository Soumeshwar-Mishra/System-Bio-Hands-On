# Chrono-Flux report

## What was run
Curated SBML circadian clock model **BIOMD0000000073** was simulated with
Tellurium/libRoadRunner. A clock output was coupled to the COBRApy *E. coli*
core metabolic model through time-varying glucose and oxygen uptake bounds.

## Baseline clock
- output species: `[AcP]`
- period: `30.016666666664957` h
- amplitude: `12.656203291107243`

## Top period-sensitive parameters
parameter        S1  S1_conf       ST  ST_conf
   kAck_f  0.406904 1.820760 0.913149 1.574211
       k1  0.739803 0.905711 0.510701 0.484107
     kTCA -0.090595 0.427938 0.166454 0.331919
       k2 -0.350980 0.330235 0.149550 0.180419
   kAck_r -0.075711 0.154200 0.014979 0.022973

## Diel FBA
- mean growth rate: `0.4800708808557457` 1/h
- growth range: `0.14060353596759137` - `0.8739215069680195` 1/h

## Caveat
This is a reproducible cross-formalism coupling benchmark, not a claim that the
mammalian clock directly controls E. coli metabolism. Replace the metabolic
model and the coupling function to make an organism-specific study.
