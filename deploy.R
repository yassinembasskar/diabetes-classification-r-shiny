# deploy.R -- publish the app to shinyapps.io
# First run train_model.R on this machine, then connect your account once in the
# Console with rsconnect::setAccountInfo(...). Never write the token in a file.

if (!requireNamespace("rsconnect", quietly = TRUE)) install.packages("rsconnect")
if (!file.exists("models/final_workflow.rds")) stop('Run source("train_model.R") first.')
if (nrow(rsconnect::accounts()) == 0) {
  stop("No account connected. See the README, section 'Publish the app online'.")
}

rsconnect::deployApp(
  appName  = "diabetes-classification",
  appFiles = c("app.R", "R/helpers.R", "data/SynthDiabetes2_used.csv",
               "models/final_workflow.rds", "models/test_metrics.csv",
               "models/candidate_ranking.csv", "models/data_dictionary_audit.csv",
               "models/test_predictions.csv")
)
