# Diabetes classification with R and Shiny

End-to-end binary classification in R on `mlbench::SynthDiabetes2` (synthetic data):
audit, EDA, leakage-aware preprocessing, model comparison, tuning, one held-out
test evaluation and a Shiny app.

> Educational demonstration only. Not a medical device: do not use it to diagnose, screen or treat anyone.

![Shiny evaluation tab](docs/app_evaluation.png)

## Quick start

Open RStudio and set the working directory to this folder.

```r
# 1. Install packages once (R 4.3+; mlbench 2.1-11 or later)
install.packages(c(
  "tidymodels", "mlbench", "ranger", "kernlab", "rpart",
  "xgboost", "vip", "dplyr", "ggplot2", "readr",
  "pROC", "probably", "scales", "tidyr",
  "shiny", "bslib", "DT"
))

# 2. Export a local CSV copy of the dataset
source("data/01_load_dataset.R")

# 3. Train, tune and evaluate (a few minutes)
source("train_model.R")

# 4. Launch the app
shiny::runApp()
```

The `models/` folder already holds the results of a full run. **Run step 3 on your
own machine before the app**: the saved model then matches your package versions.

## Publish the app online (shinyapps.io)

1. Create an account on https://www.shinyapps.io, then open *Account > Tokens > Show*.
2. Paste the `rsconnect::setAccountInfo(...)` line it gives you in the RStudio **Console**. Never save it in a file.
3. Run `source("deploy.R")`. The public link is printed at the end.

## Publish from GitHub (Posit Connect Cloud)

Choose this repository, the `main` branch and `app.R` as the primary file.
`manifest.json` lists the R version and packages to install. If you change the
app's packages or retrain the model with other versions, regenerate it with
`rsconnect::writeManifest(appPrimaryDoc = "app.R")`.

## Files

| Path | Role |
|---|---|
| `app.R` | Shiny app: Prediction, Evaluation, Model and data |
| `train_model.R` | Training and evaluation pipeline |
| `manifest.json` | R version and packages for Posit Connect Cloud |
| `deploy.R` | Publishes the app to shinyapps.io |
| `R/helpers.R` | Shared functions |
| `data/01_load_dataset.R` | Loads `SynthDiabetes2` and exports it to CSV |
| `models/` | Metrics, predictions, plots, fitted workflow, `sessionInfo.txt` |
| `Diabetes_Project_Report.docx`, `.pdf` | Project report |
| `Project_Overview.pptx` | One-slide overview |

Beyond the outputs listed in the guide, the pipeline also saves
`best_hyperparameters.csv`, `cv_threshold_analysis.csv`, `variable_importance.csv`
and `variable_importance.png`.

## Design

- Seed 2026; stratified 80/20 split; stratified five-fold cross-validation on the training set.
- Recipe: median imputation, zero-variance removal, normalization, re-estimated in each fold.
- Selection by mean cross-validation ROC-AUC. The test set is used once, at the end.
- `pos` is the event class.

## Troubleshooting

- *"precision() ... no predicted events"* during tuning is harmless: some weak XGBoost
  settings predict no positives in a fold. Selection uses ROC-AUC.
- *Model artifact missing*: run `source("train_model.R")` from this folder.
- *Old mlbench*: `install.packages("mlbench")`, then restart R.
- Results can differ slightly with other R or package versions; see `models/sessionInfo.txt`.
