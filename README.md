# recovering lagged graphs from short psychological time series

This repository asks one narrow question:

> when a lag-1 graph is known and fixed, how much of it can be recovered from short psychological time series after realistic measurement, prompt structure, missingness, and slow context are added?

A graph estimated from real data cannot be checked against the true graph because the true graph is not observed. A clean simulation gives a known graph, but removes the features that make experience-sampling data difficult. This project separates the two parts:

- the latent graph is synthetic, stationary, linear, and known;
- the observation layer is constrained by the Fisher et al. experience-sampling data.

The result is a controlled benchmark. It is not a model of the Fisher participants' causal system.

## model

The latent process is

$$
\mathbf{x}_t = A\mathbf{x}_{t-1} + \boldsymbol{\lambda}c_t + \boldsymbol{\varepsilon}_t
$$


`A` is the known lag-1 graph. `c_t` is an optional persistent context. One transition is one scheduled prompt, not a fixed four-hour interval.

The benchmark studies five conditions:

1. ideal latent data
2. participant-specific bounded measurement
3. measurement with prompt effects and serial missingness
4. the full observation process with context observed
5. the same data with context hidden

## why the Fisher data are used

The Fisher data inform the parts of the benchmark that can be observed directly:

- series length
- personal response range and heaping
- prompt-position effects
- missingness rate and run structure
- short-term and daily persistence targets

The data do not define the true graph. The graph is specified independently so that recovery can be scored without circularity.

## design

The full design contains

$$
3\ \text{graphs}
\times 2\ \text{edge strengths}
\times 2\ \text{self-lag levels}
\times 5\ \text{conditions}
\times 2\ \text{heterogeneity levels}
\times 40\ \text{profiles}
\times 5\ \text{replications}
$$

This gives 24,000 synthetic series and 96,000 method fits.

The methods are a latent-data VAR upper bound, ordinary VAR, stability-filtered sparse VAR, and PCMCI+.

## main result

Short series were difficult before measurement and missingness were added.

For ordinary VAR, mean cross-edge F1 was:

| condition | F1 |
|---|---:|
| ideal latent data | 0.382 |
| participant-like measurement | 0.333 |
| measurement, prompt structure, and missingness | 0.270 |
| context observed | 0.281 |
| context hidden | 0.454 |

The hidden-context result has two parts. F1 increased, but the false-positive rate also increased from 0.055 to 0.107. This condition was constructed so that the signs of the context-induced associations agree with all six true cross-variable edges in each graph. The same context can also induce associations on the 14 null edges. The result therefore demonstrates a specific failure mode of F1 because an omitted persistent process can improve aggregate recovery when it reinforces the true graph, even while making the estimated graph less causally credible. It should not be interpreted as a general effect of hidden context.

Edge magnitude was the dominant factor. For ordinary VAR, mean F1 was 0.226 for edges of 0.08 and 0.462 for edges of 0.15.

Exact recovery of the complete six-edge graph was rare. The highest exact-recovery rate in any method-condition combination was 0.0037.

## interpretation limits

The hidden-context condition is an alignment stress test. The context loads positively on worried, rumination, down, and avoid_activity, and negatively on positive affect. In each of the three graphs, all six true cross-variable edges have the same sign as the lagged association induced by this persistent context. The context can also induce associations on the 14 null cross-variable edges.

The increase in F1 under hidden context is therefore not a general consequence of omitted context. It shows that F1 can improve when an omitted persistent process reinforces the true graph while also creating false edges. Opposing loading structures, multiple contexts, and contexts whose induced associations conflict with the true graph were not examined.

The context persistence (`0.95`), context-loading scale (`0.35`), and prompt amplitude (`0.24`) are fixed nuisance settings. They were selected in a restricted Fisher-constrained calibration against pooled adjacent-prompt persistence, day-level persistence, and the positive-affect prompt pattern. They are not uniquely identified psychological parameters. The benchmark is conditional on these values and does not test sensitivity to context direction, context persistence, innovation covariance, lag order, or prompt-effect magnitude.

## reproducibility

Every transformation done during the project is implemented in `src/` and exposed through one script:

```text
data/raw/fisher_2017_openesm.parquet
    ↓ scripts/prepare_data.py
data/derived/
    ↓ scripts/run_benchmark.py
work/full_benchmark/batches/
    ↓ scripts/analyze_results.py
work/results/tables/
    ↓ scripts/make_figures.py
results/figures/
```

The raw batch files are not committed. A full run produces 600 batch files.

The submitted tables are in `results/reference/tables/`. After a complete reproduction, `scripts/verify_results.py` compares the generated tables with these reference outputs. The aggregation stage checks:

- the intended number of batches, series, fits, and edge rows;
- failed and incomplete runs;
- duplicated series, fits, and edges;
- stability of every simulated matrix;
- the equality of stored F1 with the value calculated from `tp`, `fp`, and `fn`;
- profile-and-replication bootstrap construction;
- paired condition contrasts;
- BH-FDR sensitivity results.


## installation and tests

Python 3.12 was used for the completed run.

```bash
python -m venv .venv
source .venv/bin/activate        # windows: .venv\Scripts\activate
make setup
make test
```

`pytest` also works directly from a clean checkout because `src/` is configured in `pyproject.toml`.

The test suite covers graph construction, stationary simulation, empirical response mapping, missingness, prompt effects, ordinary and sparse VAR, PCMCI+ output shape, seed pairing, restart behaviour, raw-data preprocessing, aggregation, bootstrap handling, and figure generation. The end-to-end test runs a small benchmark from prepared profiles through a final result table.

## reproduction commands

The complete pipeline is:

```bash
make prepare
make benchmark
make analyze
make verify
make figures
```

The same sequence is available as:

```bash
make reproduce
```

`make benchmark` resumes from completed batches. The generated batch files and reproduced tables are written under `work/`, which is excluded from version control.

## repository map

```text
config/       fixed model and benchmark settings
data/         raw Fisher data and submitted derived summaries
docs/         design logic, methods, limitations, and references
notebooks/    thin interfaces to the package pipeline
results/      reference tables, provenance, and generated figures
scripts/      one command for each reproducibility step
src/          the implementation used by scripts, notebooks, and tests
tests/        unit, integration, and end-to-end checks
```

## conclusion

The benchmark supports a conditional claim:

> under the stationary linear systems and Fisher-informed observation conditions studied here, short individual time series can contain information about some lagged relations, but complete directed-graph recovery is unreliable.

The project does not establish that the Fisher participants have the simulated graph, that the slow context is their true latent mechanism, or that a selected lagged edge is a treatment target.

## data and attribution

The harmonized Fisher dataset is distributed by openESM under CC BY-NC 4.0. The article PDF is not included.

Fisher, A. J., Reeves, J. W., Lawyer, G., Medaglia, J. D., & Rubel, J. A. (2017). *Exploring the idiographic dynamics of mood and anxiety via network analysis*. Journal of Abnormal Psychology, 126(8), 1044-1056. https://doi.org/10.1037/abn0000311

openESM dataset page: https://openesmdata.org/datasets/0033_fisher/

## project limits

The system is stationary and linear. It does not test attractors, tipping points, time-varying graphs, or interventions. The observation model is a controlled Fisher-informed stress scenario and underrepresents part of the between-participant variation in temporal persistence.

i treat this repository as a methodological proof of concept. Its purpose is to make the inferential limits explicit before a lagged network is given a clinical interpretation.