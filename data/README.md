# data

`raw/fisher_2017_openesm.parquet` is the harmonized openESM Fisher dataset. It is distributed by openESM under CC BY-NC 4.0.

`make prepare` regenerates the complete observation layer from this file. The preprocessing stage:

1. reconstructs four daily prompt slots from timestamps;
2. defines a conservative participant-specific at-risk window;
3. builds the expected prompt grid;
4. identifies assessment-level missing runs;
5. estimates participant-centered prompt-position effects;
6. stores each participant-variable empirical response support;
7. calculates profile summaries;
8. generates the fixed heterogeneity multipliers from the recorded seed.

The committed CSV files in `derived/` are compact summaries from this step. A fresh run also creates `prompt_grid.parquet`, `response_support.parquet`, `missing_runs.csv`, `missingness.json`, and `schedule_centers.csv`. These files are inputs to the benchmark.

The Fisher data constrain measurement and observation. They do not define the simulated causal graph.

source: https://openesmdata.org/datasets/0033_fisher/
