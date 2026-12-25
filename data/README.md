# Dataset notes

**Source:** `SynthDiabetes2` in the R package `mlbench` (version 2.1-11 or later).

**Synthetic.** The data mimic the structure and missingness of the historic Pima
diabetes dataset. No row corresponds to a real person, so results say nothing
about clinical performance.

**Size:** 768 observations, 8 numeric predictors, 1 target (`diabetes`: `pos` / `neg`).

| File | Created by |
|---|---|
| `SynthDiabetes2.csv` | `source("data/01_load_dataset.R")` |
| `SynthDiabetes2_used.csv` | `source("train_model.R")` |

Missing values are written as empty cells.
Documentation: https://cran.r-universe.dev/mlbench/doc/manual.html
