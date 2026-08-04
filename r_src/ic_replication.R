# Independent R Replication of Out-of-Sample Rank IC and Ensemble Cross-Check

suppressPackageStartupMessages({
  library(tidyverse)
})

compute_daily_rank_ic_r <- function(df, score_col = "score", ret_col = "fwd_ret") {
  df %>%
    group_by(date) %>%
    summarise(
      ic = cor(.data[[score_col]], .data[[ret_col]], method = "spearman", use = "complete.obs"),
      .groups = "drop"
    )
}

summarize_ic_r <- function(ic_df) {
  ic_vals <- ic_df$ic[!is.na(ic_df$ic)]
  mean_ic <- mean(ic_vals)
  std_ic <- sd(ic_vals)
  ic_ir <- mean_ic / (std_ic + 1e-12)
  t_stat <- ic_ir * sqrt(length(ic_vals))
  
  return(c(mean_ic = mean_ic, ic_ir = ic_ir, t_stat = t_stat, hit_rate = mean(ic_vals > 0)))
}

cat("R IC Replication script initialized.\n")
