# train_model.R -- training and evaluation pipeline
# Run from the project root: source("train_model.R")

if (!file.exists("R/helpers.R")) {
  stop("Set the working directory to the project root (the folder with train_model.R).")
}
source("R/helpers.R")
check_packages(c("tidymodels", "mlbench", "ranger", "kernlab", "rpart", "xgboost",
                 "vip", "dplyr", "ggplot2", "readr", "pROC", "probably",
                 "scales", "tidyr"))
suppressPackageStartupMessages({
  library(tidymodels)
  library(readr)
})
tidymodels_prefer()
theme_set(theme_project())
dir.create("models", showWarnings = FALSE)
set.seed(SEED)

# 1. Load and check the data ---------------------------------------------------
message("1/8  Loading data")
diabetes_data <- load_diabetes()
write_csv(diabetes_data, "data/SynthDiabetes2_used.csv", na = "")

# 2. Audit and descriptive statistics --------------------------------------------
message("2/8  Auditing data")
audit <- audit_data(diabetes_data)
write_csv(audit, "models/data_dictionary_audit.csv")

long_data <- diabetes_data |>
  pivot_longer(all_of(PREDICTORS), names_to = "variable", values_to = "value") |>
  mutate(variable = factor(variable, levels = PREDICTORS))

class_summary <- long_data |>
  group_by(variable, diabetes) |>
  summarise(mean = mean(value, na.rm = TRUE), sd = sd(value, na.rm = TRUE),
            median = median(value, na.rm = TRUE), n = sum(!is.na(value)),
            .groups = "drop")
write_csv(class_summary, "models/descriptive_summary_by_class.csv")

# 3. Exploratory plots -------------------------------------------------------------
message("3/8  Drawing EDA plots")
p_outcome <- diabetes_data |>
  count(diabetes) |>
  mutate(label = sprintf("%d (%s)", n, percent(n / sum(n), accuracy = 0.1))) |>
  ggplot(aes(diabetes, n, fill = diabetes)) +
  geom_col(width = 0.5, show.legend = FALSE) +
  geom_text(aes(label = label), vjust = -0.6, colour = "#191919") +
  scale_fill_manual(values = CLASS_COLOURS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
  labs(title = "Outcome distribution", x = "Class", y = "Observations")
save_plot(p_outcome, "models/eda_outcome_distribution.png", 5.5, 4)

p_missing <- audit |>
  filter(variable != TARGET) |>
  mutate(variable = reorder(variable, n_missing),
         label = sprintf("%d (%.1f%%)", n_missing, pct_missing)) |>
  ggplot(aes(n_missing, variable)) +
  geom_col(fill = CLASS_COLOURS[["neg"]], width = 0.6) +
  geom_text(aes(label = label), hjust = -0.1, colour = "#191919", size = 3.6) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.25))) +
  labs(title = "Missing values by variable", x = "Missing observations", y = NULL)
save_plot(p_missing, "models/eda_missingness.png", 7, 4)

p_dist <- long_data |>
  filter(!is.na(value)) |>
  ggplot(aes(diabetes, value, fill = diabetes)) +
  geom_boxplot(width = 0.55, outlier.size = 0.7, outlier.alpha = 0.5,
               linewidth = 0.4, show.legend = FALSE) +
  facet_wrap(~variable, scales = "free_y", ncol = 4,
             labeller = as_labeller(LABELS)) +
  scale_fill_manual(values = CLASS_COLOURS) +
  labs(title = "Predictor distributions by class", x = NULL, y = NULL)
save_plot(p_dist, "models/eda_predictor_distributions.png", 10, 5.5)

# 4. Stratified 80/20 split and five folds -------------------------------------------
message("4/8  Splitting data")
set.seed(SEED)
data_split <- initial_split(diabetes_data, prop = 0.80, strata = diabetes)
train_data <- training(data_split)
test_data  <- testing(data_split)
set.seed(SEED)
folds <- vfold_cv(train_data, v = 5, strata = diabetes)

# 5. Preprocessing: re-estimated inside every fold, so nothing leaks -------------------
diabetes_recipe <- recipe(diabetes ~ ., data = train_data) |>
  step_impute_median(all_numeric_predictors()) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

# 6. Baseline comparison of five algorithms --------------------------------------------
message("5/8  Cross-validating five baseline models")
baseline_specs <- list(
  "Logistic Regression" = logistic_reg() |> set_engine("glm"),
  "Decision Tree"       = decision_tree() |> set_engine("rpart") |>
    set_mode("classification"),
  "Random Forest"       = rand_forest(trees = 500) |>
    set_engine("ranger", num.threads = 1, seed = SEED) |> set_mode("classification"),
  "SVM-RBF"             = svm_rbf() |> set_engine("kernlab") |>
    set_mode("classification"),
  "XGBoost"             = boost_tree(trees = 300) |>
    set_engine("xgboost", nthread = 1) |> set_mode("classification")
)
cv_metrics <- metric_set(roc_auc, pr_auc, accuracy, sensitivity, specificity,
                         f_meas, brier_class)

baseline_workflows <- lapply(baseline_specs, function(spec) {
  workflow() |> add_recipe(diabetes_recipe) |> add_model(spec)
})
baseline_results <- lapply(baseline_workflows, function(wf) {
  set.seed(SEED)
  fit_resamples(wf, folds, metrics = cv_metrics,
                control = control_resamples(save_pred = TRUE))
})
cv_comparison <- bind_rows(lapply(baseline_results, collect_metrics), .id = "model") |>
  select(model, metric = .metric, mean, std_err, n)
write_csv(cv_comparison, "models/cv_model_comparison.csv")

# 7. Tune Random Forest and XGBoost on the training folds only ---------------------------
message("6/8  Tuning Random Forest and XGBoost (this takes a few minutes)")
rf_workflow <- workflow() |>
  add_recipe(diabetes_recipe) |>
  add_model(rand_forest(mtry = tune(), min_n = tune(), trees = 1000) |>
              set_engine("ranger", num.threads = 1, seed = SEED) |>
              set_mode("classification"))
xgb_workflow <- workflow() |>
  add_recipe(diabetes_recipe) |>
  add_model(boost_tree(trees = tune(), tree_depth = tune(), learn_rate = tune(),
                       min_n = tune(), sample_size = tune()) |>
              set_engine("xgboost", nthread = 1) |>
              set_mode("classification"))

rf_grid <- tidyr::crossing(mtry = c(1L, 2L, 3L, 5L, 8L), min_n = c(2L, 10L, 20L, 40L))
set.seed(SEED)
xgb_grid <- grid_space_filling(
  trees(range = c(50L, 800L)), tree_depth(range = c(1L, 6L)),
  learn_rate(range = c(-2.5, -0.7)), min_n(range = c(2L, 30L)),
  sample_size = sample_prop(range = c(0.5, 1)), size = 25
)
run_grid <- function(wf, grid) {
  set.seed(SEED)
  tune_grid(wf, folds, grid = grid, metrics = cv_metrics,
            control = control_grid(save_pred = TRUE))
}
tuned_results <- list("Random Forest (tuned)" = run_grid(rf_workflow, rf_grid),
                      "XGBoost (tuned)"       = run_grid(xgb_workflow, xgb_grid))
tuned_metrics <- bind_rows(lapply(tuned_results, collect_metrics), .id = "model") |>
  select(-any_of(c(".estimator")))
write_csv(tuned_metrics, "models/tuned_cv_metrics.csv")

# 8. Rank candidates by mean CV ROC-AUC and select the winner -----------------------------
message("7/8  Ranking candidates")
best_params <- lapply(tuned_results, select_best, metric = "roc_auc")
tuned_best <- bind_rows(lapply(names(tuned_results), function(name) {
  show_best(tuned_results[[name]], metric = "roc_auc", n = 1) |>
    mutate(model = name, stage = "tuned") |>
    select(model, stage, mean, std_err)
}))
ranking <- cv_comparison |>
  filter(metric == "roc_auc") |>
  mutate(stage = "baseline") |>
  select(model, stage, mean, std_err) |>
  bind_rows(tuned_best) |>
  arrange(desc(mean)) |>
  mutate(rank = row_number(), .before = 1) |>
  rename(cv_roc_auc = mean)
write_csv(ranking, "models/candidate_ranking.csv")
write_csv(bind_rows(best_params, .id = "model") |> select(-any_of(".config")),
          "models/best_hyperparameters.csv")

winner <- ranking$model[1]
message("     Selected: ", winner, sprintf(" (CV ROC-AUC %.3f)", ranking$cv_roc_auc[1]))

if (winner %in% names(tuned_results)) {
  base_wf <- if (startsWith(winner, "Random")) rf_workflow else xgb_workflow
  final_spec <- finalize_workflow(base_wf, best_params[[winner]])
  oof <- collect_predictions(tuned_results[[winner]], parameters = best_params[[winner]])
} else {
  final_spec <- baseline_workflows[[winner]]
  oof <- collect_predictions(baseline_results[[winner]])
}

# Threshold trade-off, from out-of-fold training predictions (test set untouched)
threshold_table <- probably::threshold_perf(
  oof, diabetes, .pred_pos, thresholds = seq(0.1, 0.9, by = 0.05),
  metrics = metric_set(sensitivity, specificity, accuracy, f_meas)
) |>
  transmute(threshold = round(.threshold, 2), metric = .metric, estimate = .estimate) |>
  pivot_wider(names_from = metric, values_from = estimate)
write_csv(threshold_table, "models/cv_threshold_analysis.csv")

# 9. Fit on all training data; evaluate ONCE on the test set -------------------------------
message("8/8  Final fit and test evaluation")
set.seed(SEED)
final_fit <- fit(final_spec, train_data)

test_predictions <- predict(final_fit, test_data, type = "prob") |>
  mutate(truth = test_data$diabetes, .pred_class = classify(.pred_pos, 0.5))
write_csv(test_predictions |> select(truth, .pred_pos, .pred_neg, .pred_class),
          "models/test_predictions.csv")

prob_metrics  <- metric_set(roc_auc, pr_auc, brier_class)
label_metrics <- metric_set(accuracy, sensitivity, specificity, precision, f_meas)
test_metrics <- bind_rows(
  prob_metrics(test_predictions, truth = truth, .pred_pos),
  label_metrics(test_predictions, truth = truth, estimate = .pred_class)
) |>
  select(metric = .metric, estimate = .estimate) |>
  mutate(ci_low = NA_real_, ci_high = NA_real_)
roc_ci <- pROC::ci.auc(pROC::roc(test_predictions$truth, test_predictions$.pred_pos,
                                 levels = c("neg", "pos"), direction = "<", quiet = TRUE))
test_metrics$ci_low[test_metrics$metric == "roc_auc"]  <- roc_ci[1]
test_metrics$ci_high[test_metrics$metric == "roc_auc"] <- roc_ci[3]
write_csv(test_metrics, "models/test_metrics.csv")

write_csv(test_predictions |> count(truth, predicted = .pred_class, .drop = FALSE),
          "models/confusion_matrix.csv")
save_plot(plot_roc(test_predictions, test_metrics$estimate[test_metrics$metric == "roc_auc"]),
          "models/test_roc_curve.png", 5.5, 5.5)

# Permutation importance (training data): drop in ROC-AUC when a column is shuffled
set.seed(SEED)
importance <- vip::vi_permute(
  final_fit, train = train_data, target = "diabetes", metric = "roc_auc",
  event_level = "first", nsim = 20,
  pred_wrapper = function(object, newdata) predict(object, newdata, type = "prob")$.pred_pos
)
write_csv(importance, "models/variable_importance.csv")
p_importance <- ggplot(importance, aes(Importance, reorder(Variable, Importance))) +
  geom_col(fill = CLASS_COLOURS[["neg"]], width = 0.6) +
  geom_text(aes(label = sprintf("%.3f", Importance),
                hjust = ifelse(Importance < 0, 1.15, -0.15)), size = 3.6, colour = "#191919") +
  scale_x_continuous(expand = expansion(mult = c(0.08, 0.15))) +
  labs(title = paste("Permutation importance:", winner),
       x = "Mean drop in ROC-AUC when the variable is shuffled", y = NULL)
save_plot(p_importance, "models/variable_importance.png", 7, 4)

saveRDS(final_fit, "models/final_workflow.rds")
writeLines(capture.output(sessionInfo()), "models/sessionInfo.txt")

message("\nDone. Selected model: ", winner)
print(as.data.frame(test_metrics), digits = 3)
message("Launch the app with shiny::runApp()")
