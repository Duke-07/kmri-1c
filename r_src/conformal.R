# Calibration and Conformal Prediction in R

suppressPackageStartupMessages({
  library(tidyverse)
})

# Split-conformal threshold calculation
conformal_outperformer_set_r <- function(p_cal, y_cal, p_test, alpha = 0.20) {
  # Non-conformity score
  s_cal <- ifelse(y_cal == 1, 1 - p_cal, p_cal)
  n <- length(s_cal)
  
  q_level <- ceiling((n + 1) * (1 - alpha)) / n
  q_hat <- quantile(s_cal, probs = min(q_level, 1.0), type = 1)
  
  admit <- p_test >= (1 - q_hat)
  return(list(admit = admit, q_hat = q_hat))
}

cat("R Conformal Selection module loaded successfully.\n")
