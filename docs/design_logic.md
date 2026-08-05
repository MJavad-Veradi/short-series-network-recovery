# design logic

The thought process I have developed for the design of this project:

1. Psychological time series are short, bounded, and incomplete. A useful benchmark must keep those observation problems.
2. Real data do not reveal the true graph. The latent graph therefore has to be simulated and specified in advance.
3. Clean Gaussian simulations remove the applied difficulty. Latent truth and observation are modelled separately.
4. Fisher constrains the observable layer: length, response use, prompt position, and missingness. But it does not define causal truth.
5. The latent target is a stable lag-1 matrix. A stationary linear system keeps the target explicit and excludes attractor and intervention claims.
6. Latent values are mapped to each participant-variable response distribution. This preserves bounds, skew, and heaping.
7. Positive-affect prompt structure and clustered missingness are added because both were present in the data.
8. A persistent common context is added because adjacent dynamics alone did not reproduce both short-term and daily persistence. The context also gives a direct observed-versus-hidden confounding comparison.
9. The observation model matches pooled Fisher summaries but not the full between-person variation. It is used as a controlled stress scenario, not as a population model.
10. Three graph structures, two edge strengths, two self-lag levels, and one heterogeneity sensitivity prevent the result from depending on one matrix.
11. Ordinary VAR, sparse VAR, PCMCI+, and a latent-data VAR upper bound separate data limits from method limits.
12. Cross-variable edges are scored separately from self-lags. Paired simulations and a profile-and-replication bootstrap preserve the dependence structure.
13. F1 is zero when no true edge is detected. Sign and direction are reported both conditionally and across all true edges.
14. F1 is interpreted with recall, false-positive rate, structural Hamming distance, coefficient error, and exact graph recovery.
