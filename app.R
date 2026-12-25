# app.R -- Shiny application (run train_model.R first)

library(shiny)
library(bslib)
library(DT)
suppressPackageStartupMessages(library(tidymodels))
# Engines of the saved model: named here so that rsconnect installs them online
requireNamespace("ranger", quietly = TRUE)
requireNamespace("xgboost", quietly = TRUE)
requireNamespace("kernlab", quietly = TRUE)
source("R/helpers.R")

ARTIFACT <- "models/final_workflow.rds"
has_model <- file.exists(ARTIFACT)

if (has_model) {
  final_model  <- readRDS(ARTIFACT)
  test_metrics <- readr::read_csv("models/test_metrics.csv", show_col_types = FALSE)
  ranking      <- readr::read_csv("models/candidate_ranking.csv", show_col_types = FALSE)
  audit        <- readr::read_csv("models/data_dictionary_audit.csv", show_col_types = FALSE)
  test_pred    <- readr::read_csv("models/test_predictions.csv", show_col_types = FALSE) |>
    mutate(truth = factor(truth, levels = c("pos", "neg")))
  used_data    <- readr::read_csv("data/SynthDiabetes2_used.csv", show_col_types = FALSE)
  RANGES       <- lapply(used_data[PREDICTORS], range, na.rm = TRUE)
}

metric_value <- function(name) test_metrics$estimate[test_metrics$metric == name]

DISCLAIMER <- paste("Educational demonstration on synthetic data. Not a medical device:",
                    "do not use it to diagnose, screen or treat anyone.")

# User interface ----------------------------------------------------------------
STEPS    <- c(pregnant = 1, glucose = 1, pressure = 1, triceps = 1,
              insulin = 1, mass = 0.1, pedigree = 0.01, age = 1)
DEFAULTS <- c(pregnant = 3, glucose = 120, pressure = 72, triceps = 29,
              insulin = 125, mass = 32, pedigree = 0.37, age = 33)

predictor_input <- function(id) {
  numericInput(id, LABELS[[id]], value = DEFAULTS[[id]], min = 0, step = STEPS[[id]])
}

prediction_tab <- function() {
  layout_columns(
    col_widths = c(7, 5),
    card(
      card_header("Predictor values"),
      do.call(layout_columns, c(list(col_widths = 6), lapply(PREDICTORS, predictor_input))),
      helpText("A blank field is filled with the training median, as in the pipeline."),
      sliderInput("threshold", "Illustrative threshold", 0.05, 0.95, 0.50, 0.05),
      actionButton("run", "Run prediction", class = "btn-primary")
    ),
    card(card_header("Result"), uiOutput("result"))
  )
}

evaluation_tab <- function() {
  box <- function(title, name) value_box(title, sprintf("%.3f", metric_value(name)))
  tagList(
    layout_columns(
      box("ROC-AUC", "roc_auc"), box("PR-AUC", "pr_auc"), box("Accuracy", "accuracy"),
      box("F1 score", "f_meas"), box("Brier score", "brier_class")
    ),
    layout_columns(
      col_widths = c(6, 6),
      card(card_header("ROC curve"), plotOutput("roc", height = 400)),
      card(
        card_header("Effect of the threshold"),
        sliderInput("eval_threshold", "Threshold", 0.05, 0.95, 0.50, 0.05),
        tableOutput("confusion"),
        tableOutput("threshold_metrics"),
        helpText("The boxes above use the 0.50 threshold.")
      )
    ),
    card(card_header("Held-out test predictions"), DTOutput("predictions", fill = FALSE))
  )
}

model_tab <- function() {
  layout_columns(
    col_widths = c(6, 6),
    card(
      card_header("Model selection"),
      p("Selected model: ", strong(ranking$model[1])),
      p("Highest mean ROC-AUC over stratified five-fold cross-validation on the",
        "training data. The test set was not used for selection."),
      tableOutput("ranking")
    ),
    card(
      card_header("Dataset"),
      p("mlbench::SynthDiabetes2 is a synthetic dataset that mimics the structure and",
        "missingness of the historic Pima data. No row corresponds to a real person."),
      tableOutput("audit")
    ),
    card(
      card_header("Limitations"),
      tags$ul(
        tags$li("Synthetic data: results say nothing about clinical performance."),
        tags$li("No external or prospective validation, fairness audit or clinical utility study."),
        tags$li("A model probability is not a medically established individual risk.")
      )
    )
  )
}

ui <- if (!has_model) {
  page_fluid(
    h3("Model artifact missing"),
    p("Run ", code('source("train_model.R")'),
      " from the project root, then launch the app again.")
  )
} else {
  page_navbar(
    title = "Diabetes classification", id = "tabs", fillable = FALSE,
    theme = bs_theme(version = 5, primary = "#1b64be",
                     base_font = font_collection("system-ui", "Segoe UI", "Arial", "sans-serif")),
    header = div(class = "alert alert-warning py-2 mx-3 mt-3", role = "note", DISCLAIMER),
    nav_panel("Prediction", prediction_tab()),
    nav_panel("Evaluation", evaluation_tab()),
    nav_panel("Model and data", model_tab())
  )
}

# Server --------------------------------------------------------------------------
server <- function(input, output, session) {
  if (!has_model) return()

  # Prediction: only recomputed when the button is clicked
  prediction <- eventReactive(input$run, {
    values <- lapply(setNames(PREDICTORS, PREDICTORS), function(id) {
      v <- input[[id]]
      if (is.null(v) || length(v) == 0) NA_real_ else as.numeric(v)
    })
    problems <- validate_input(values)
    validate(need(length(problems) == 0, paste(problems, collapse = "\n")))
    outside <- PREDICTORS[vapply(PREDICTORS, function(id) {
      v <- values[[id]]
      !is.na(v) && (v < RANGES[[id]][1] || v > RANGES[[id]][2])
    }, logical(1))]
    list(prob = predict(final_model, tibble::as_tibble(values), type = "prob")$.pred_pos,
         outside = outside,
         blank = PREDICTORS[vapply(values, is.na, logical(1))])
  })

  output$result <- renderUI({
    if (input$run == 0) return(p("Enter values and click Run prediction."))
    res <- prediction()
    label <- as.character(classify(res$prob, input$threshold))
    colour <- if (label == "pos") "#b8440c" else "#1b64be"
    tagList(
      p(class = "text-muted mb-1", "Predicted probability of the pos class"),
      div(style = "font-size:3rem;font-weight:700;line-height:1.1;",
          scales::percent(res$prob, accuracy = 0.1)),
      div(class = "progress my-3",
          div(class = "progress-bar",
              style = sprintf("width:%.1f%%;background-color:%s", 100 * res$prob, colour))),
      p("Predicted class: ", strong(style = paste0("color:", colour), label),
        sprintf(" at threshold %.2f", input$threshold)),
      if (length(res$blank)) p(class = "small", "Filled with the training median: ",
                               paste(LABELS[res$blank], collapse = ", ")),
      if (length(res$outside)) p(class = "small text-danger",
                                 "Outside the range seen in the dataset: ",
                                 paste(LABELS[res$outside], collapse = ", "))
    )
  })

  # Evaluation
  output$roc <- renderPlot(
    plot_roc(test_pred, metric_value("roc_auc"), input$eval_threshold), res = 96)

  current <- reactive(class_metrics(test_pred$truth, test_pred$.pred_pos, input$eval_threshold))

  output$confusion <- renderTable({
    m <- current()
    data.frame(` ` = c("Actual pos", "Actual neg"),
               `Predicted pos` = c(m$tp, m$fp), `Predicted neg` = c(m$fn, m$tn),
               check.names = FALSE)
  }, digits = 0, width = "100%")

  output$threshold_metrics <- renderTable({
    m <- current()
    data.frame(Accuracy = m$accuracy, Sensitivity = m$sensitivity,
               Specificity = m$specificity, Precision = m$precision, F1 = m$f1)
  }, digits = 3, width = "100%")

  output$predictions <- renderDT({
    datatable(
      transmute(test_pred, Actual = truth, `P(pos)` = .pred_pos,
                Predicted = classify(.pred_pos, input$eval_threshold),
                Correct = ifelse(Actual == Predicted, "yes", "no")),
      filter = "top", rownames = FALSE, options = list(pageLength = 10)
    ) |> formatRound("P(pos)", 3)
  })

  # Model and data
  output$ranking <- renderTable(
    transmute(ranking, Rank = as.integer(rank), Model = model,
              `CV ROC-AUC` = sprintf("%.3f", cv_roc_auc), `Std. error` = sprintf("%.3f", std_err)),
    width = "100%")
  output$audit <- renderTable(
    transmute(audit, Variable = variable, Class = class, Missing = as.integer(n_missing),
              `Missing (%)` = sprintf("%.1f", pct_missing)),
    width = "100%")
}

shinyApp(ui, server)
