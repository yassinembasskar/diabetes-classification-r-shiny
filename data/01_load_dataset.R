# data/01_load_dataset.R -- export mlbench::SynthDiabetes2 to CSV
# Run from the project root: source("data/01_load_dataset.R")

if (!file.exists("R/helpers.R")) {
  stop("Set the working directory to the project root (the folder with app.R).")
}
source("R/helpers.R")

diabetes_data <- load_diabetes()
utils::write.csv(diabetes_data, "data/SynthDiabetes2.csv", row.names = FALSE, na = "")
message("Wrote data/SynthDiabetes2.csv: ", nrow(diabetes_data), " rows, ",
        ncol(diabetes_data), " columns.")
