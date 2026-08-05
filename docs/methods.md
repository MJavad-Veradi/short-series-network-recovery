# methods

## raw-data preprocessing

Timestamps are used to reconstruct four prompt positions. Days with more than four represented rows are excluded from exact-slot calculations. The at-risk window begins at the first represented prompt and ends at the last represented prompt. Missingness is defined on this grid.

For each variable, participant-centered scores are regressed on reconstructed prompt position and standardized study day. The positive-affect prompt pattern is used in the observation model.

Participant-variable empirical response supports are stored in ranked form. The simulation maps latent percentiles to these observed values.

## latent system

For profile `i`,

$$
\mathbf{x}_{i,t}
=
A_i\mathbf{x}_{i,t-1}
+
\boldsymbol{\lambda}_i c_{i,t}
+
\boldsymbol{\varepsilon}_{i,t}
$$

with

$$
c_{i,t}
=
0.95c_{i,t-1}
+
\eta_{i,t}
$$

Rows of `A` are outcomes and columns are lagged predictors. Every matrix has spectral radius below 0.95. Initial states are drawn from the stationary covariance.

## observation

Latent values are converted to percentiles and mapped to each participant-variable empirical response distribution. Positive affect receives a four-slot prompt effect before this mapping. Missingness is generated at the assessment level with participant-specific rates and a pooled run-length process.

## design

The benchmark crosses three graphs, two edge strengths, two self-lag levels, five observation conditions, two heterogeneity levels, 40 profiles, and five replications. This gives 24,000 series.

Conditions are paired through common random streams. Ideal, measurement, and observation share one no-context latent trajectory. Context-observed and context-hidden share one context-present trajectory. Missing-data conditions share one missingness stream.

## methods

- **latent-data VAR:** ordinary least squares on complete latent states; current context is included when present;
- **ordinary VAR:** one lag-1 regression per outcome, using two-sided `p < 0.05`;
- **sparse VAR:** one lasso regression per outcome, using blocked time-series cross-validation, the one-standard-error rule, and a 60 percent fold-stability requirement;
- **PCMCI+:** ParCorr with lag range 0 to 1 and `p < 0.05`; missing data are split into contiguous complete runs.

## evaluation

The primary target is the 20 possible directed cross-variable edges. Metrics include precision, recall, F1, false-positive rate, structural Hamming distance, exact recovery, signed recovery, directional recovery, and coefficient error where the method returns structural coefficients. Self-lags are reported separately.

Benjamini-Hochberg correction across the 20 cross-variable tests is included as a sensitivity analysis for ordinary VAR and PCMCI+.

F1 is calculated directly from `tp`, `fp`, and `fn`. A fit with no true-positive detection receives F1 equal to zero.

Uncertainty is estimated with 1,000 bootstrap draws that resample profiles and simulation replications while retaining the paired design.
