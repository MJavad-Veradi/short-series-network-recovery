# results

The benchmark contains 24,000 short stationary linear series and 96,000 method fits.

Short series were difficult even in ideal latent data. For ordinary VAR, mean cross-edge F1 was 0.382 in the ideal condition, 0.333 after participant-like measurement, and 0.270 after prompt structure and serial missingness were added.

The hidden-context condition produced a different type of error. Ordinary-VAR F1 increased from 0.281 with context observed to 0.454 with context hidden, while the false-positive rate increased from 0.055 to 0.107. The hidden context created additional lagged associations. Some coincided with true edges and others appeared on null edges. F1 alone therefore did not measure causal credibility.

Edge magnitude was the strongest design factor. For ordinary VAR, mean F1 was 0.226 for edges of 0.08 and 0.462 for edges of 0.15.

Exact recovery of the complete six-edge graph was rare. The highest exact-recovery rate in any method-condition combination was 0.0037.

The conclusion is conditional: under the stationary linear systems and Fisher-informed observation conditions studied here, short individual time series can contain information about some lagged relations, but complete directed-graph recovery is unreliable.
