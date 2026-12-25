# R/helpers.R -- shared helper functions (used by the loader, training script and app)

SEED       <- 2026
PREDICTORS <- c("pregnant", "glucose", "pressure", "triceps",
                "insulin", "mass", "pedigree", "age")
TARGET     <- "diabetes"

LABELS <- c(
  pregnant = "Pregnancies",
  glucose  = "Glucose (mg/dL)",
  pressure = "Diastolic BP (mm Hg)",
  triceps  = "Triceps skinfold (mm)",
  insulin  = "2-hour insulin (mu U/ml)",
  mass     = "BMI (kg/m\u00b2)",
  pedigree = "Pedigree function",
  age      = "Age (years)"
)

CLASS_COLOURS <- c(neg = "#257de0", pos = "#f47230")

# Stop with a clear message if packages are missing -------------------------
check_packages <- function(pkgs) {
  missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing) > 0) {
    stop("Missing package(s): ", paste(missing, collapse = ", "),
         "\nInstall with install.packages(c(",
         paste0('"', missing, '"', collapse = ", "), "))", call. = FALSE)
  }
  invisible(TRUE)
}

# Load mlbench::SynthDiabetes2 and check its schema --------------------------
load_diabetes <- function() {
  check_packages("mlbench")
  if (utils::packageVersion("mlbench") < "2.1.11") {
    stop("SynthDiabetes2 needs mlbench 2.1-11 or later. ",
         'Run install.packages("mlbench") and restart R.', call. = FALSE)
  }
  env <- new.env()
  utils::data("SynthDiabetes2", package = "mlbench", envir = env)
  validate_dataset(env$SynthDiabetes2)
}

# Check columns, labels and size; put "pos" first so it is the event level ----
validate_dataset <- function(df) {
  missing_cols <- setdiff(c(PREDICTORS, TARGET), names(df))
  if (length(missing_cols) > 0) {
    stop("Missing column(s): ", paste(missing_cols, collapse = ", "), call. = FALSE)
  }
  labels <- sort(unique(as.character(df[[TARGET]])))
  if (!identical(labels, c("neg", "pos"))) {
    stop("Expected target labels neg/pos, found: ",
         paste(labels, collapse = ", "), call. = FALSE)
  }
  if (nrow(df) != 768L) warning("Expected 768 rows, found ", nrow(df), call. = FALSE)
  df <- df[, c(PREDICTORS, TARGET)]
  df[PREDICTORS] <- lapply(df[PREDICTORS], as.numeric)
  df[[TARGET]] <- factor(as.character(df[[TARGET]]), levels = c("pos", "neg"))
  df
}

# Variable classes and missing values ----------------------------------------
audit_data <- function(df) {
  n_missing <- vapply(df, function(x) sum(is.na(x)), integer(1))
  data.frame(
    variable    = names(df),
    class       = vapply(df, function(x) class(x)[1], character(1)),
    n_missing   = n_missing,
    pct_missing = round(100 * n_missing / nrow(df), 2),
    n_distinct  = vapply(df, function(x) length(unique(stats::na.omit(x))), integer(1)),
    row.names   = NULL
  )
}

# Classify probabilities at a threshold ("pos" is the event) ------------------
classify <- function(prob_pos, threshold = 0.5) {
  factor(ifelse(prob_pos >= threshold, "pos", "neg"), levels = c("pos", "neg"))
}

# Threshold metrics from first principles -------------------------------------
class_metrics <- function(truth, prob_pos, threshold = 0.5) {
  pred <- classify(prob_pos, threshold)
  tp <- sum(pred == "pos" & truth == "pos"); fp <- sum(pred == "pos" & truth == "neg")
  fn <- sum(pred == "neg" & truth == "pos"); tn <- sum(pred == "neg" & truth == "neg")
  ratio <- function(a, b) if (b == 0) NA_real_ else a / b
  data.frame(
    threshold   = threshold, tp = tp, fp = fp, fn = fn, tn = tn,
    accuracy    = ratio(tp + tn, tp + fp + fn + tn),
    sensitivity = ratio(tp, tp + fn),
    specificity = ratio(tn, tn + fp),
    precision   = ratio(tp, tp + fp),
    f1          = ratio(2 * tp, 2 * tp + fp + fn)
  )
}

# Check values typed in the app; returns a character vector of problems -------
validate_input <- function(x) {
  problems <- character(0)
  bad <- names(x)[vapply(x, function(v) !is.na(v) && v < 0, logical(1))]
  if (length(bad)) problems <- c(problems, paste("Negative value for:",
                                                 paste(LABELS[bad], collapse = ", ")))
  if (all(is.na(unlist(x)))) problems <- c(problems, "Enter at least one predictor value.")
  problems
}

# Shared plot style ------------------------------------------------------------
theme_project <- function(base_size = 12) {
  ggplot2::theme_minimal(base_size = base_size) +
    ggplot2::theme(
      panel.grid.minor   = ggplot2::element_blank(),
      panel.grid.major   = ggplot2::element_line(colour = "#e9e9e9", linewidth = 0.3),
      plot.title         = ggplot2::element_text(face = "bold", colour = "#191919"),
      plot.title.position = "plot",
      plot.subtitle      = ggplot2::element_text(colour = "#666666"),
      axis.text          = ggplot2::element_text(colour = "#444444"),
      axis.title         = ggplot2::element_text(colour = "#444444"),
      strip.text         = ggplot2::element_text(face = "bold", hjust = 0),
      legend.position    = "top",
      legend.justification = "left"
    )
}

save_plot <- function(plot, path, width = 7, height = 4.5) {
  ggplot2::ggsave(path, plot, width = width, height = height, dpi = 200, bg = "white")
}

# ROC plot, used by both the training script and the app -----------------------
plot_roc <- function(pred, auc, threshold = NULL) {
  curve <- yardstick::roc_curve(pred, truth, .pred_pos)
  p <- ggplot2::ggplot(curve, ggplot2::aes(1 - specificity, sensitivity)) +
    ggplot2::geom_abline(linetype = "dashed", colour = "#9c9c9c") +
    ggplot2::geom_path(colour = CLASS_COLOURS[["neg"]], linewidth = 1) +
    ggplot2::coord_equal() +
    ggplot2::labs(x = "1 - specificity (false positive rate)",
                  y = "Sensitivity (true positive rate)",
                  title = sprintf("Test ROC curve (AUC = %.3f)", auc)) +
    theme_project()
  if (!is.null(threshold)) {
    m <- class_metrics(pred$truth, pred$.pred_pos, threshold)
    p <- p + ggplot2::annotate("point", x = 1 - m$specificity, y = m$sensitivity,
                               size = 4, colour = CLASS_COLOURS[["pos"]]) +
      ggplot2::labs(subtitle = sprintf("Orange point: threshold %.2f", threshold))
  }
  p
}
