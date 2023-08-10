# Import "mice" library
library(mice, warn.conflicts = TRUE)
library(data.table)

# Open .csv file. read and store content in `ckd_data`
ckd_data <- read.csv(
    file = "./quantum/@ckd/data/ckd_full.csv",
    header = TRUE,
    sep = ","
)

# Exclude the `class` from the dataset and
# reassign to create new dataframe
ckd_data <- subset(ckd_data, select = -class)

# The aim of the next section is to understand the pattern of missing data
# in the dataset
# ---------------------------------------------------------
# Convert to data.table
data_table <- data.table(ckd_data)
# Select n randow rows from the data.table
random_selected_data <- data_table[sample(nrow(data_table), 25)]
# Determine the pattern of missing data
md.pattern(random_selected_data)