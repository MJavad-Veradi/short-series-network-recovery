# limitations

- the system is stationary and linear; it does not test multiple attractors, tipping points, time-varying graphs, or interventions
- one transition is one scheduled prompt, not a fixed four-hour effect
- the observation model reproduces pooled Fisher summaries but underrepresents between-participant variation in temporal persistence
- the slow context is a controlled confounding process, not an identified psychological variable
- sparse VAR is secondary because scaling and context residualization are estimated before blocked cross-validation
- the benchmark uses five variables and six true cross-variable edges; results need not generalize to much larger networks
- exact graph recovery is evaluated under a known lag order and no contemporaneous symptom effects
- some random seeds are shared across design cells; the bootstrap retains the complete profile-replication block
- the Fisher data inform observation profiles, not the simulated causal graph
