# Cross-Sectional Ranking & Fama-MacBeth Factor Regression in R
# Uses tidyverse, lmtest, sandwich for Newey-West robust t-statistics

suppressPackageStartupMessages({
  library(tidyverse)
  library(lmtest)
  library(sandwich)
})

# Fama-MacBeth Regression Function
fama_macbeth_r <- function(panel_data, factor_cols, ret_col = "fwd_ret") {
  dates <- unique(panel_data$date)
  betas_list <- list()
  
  for (dt in dates) {
    sub_df <- panel_data %>% filter(date == dt) %>% drop_na(all_of(c(ret_col, factor_cols)))
    if (nrow(sub_df) >= length(factor_cols) + 5) {
      formula_str <- paste(ret_col, "~", paste(factor_cols, collapse = " + "))
      fit <- lm(as.formula(formula_str), data = sub_df)
      betas_list[[as.character(dt)]] <- coef(fit)
    }
  }
  
  betas_df <- bind_rows(betas_list)
  mean_betas <- colMeans(betas_df, na.rm = TRUE)
  
  # Newey-West standard errors for time-series of betas
  t_stats <- numeric(length(mean_betas))
  names(t_stats) <- names(mean_betas)
  
  for (col in names(mean_betas)) {
    ts_fit <- lm(betas_df[[col]] ~ 1)
    nw_se <- sqrt(diag(vcovHAC(ts_fit)))
    t_stats[col] <- mean_betas[col] / nw_se
  }
  
  return(list(mean_betas = mean_betas, t_stats = t_stats, betas_df = betas_df))
}

cat("R Fama-MacBeth module loaded successfully.\n")
