# Cross check of the Python model in base R (no packages needed).
# Run from the repo root after `python run_all.py`:
#   Rscript r/check_model.R
# The rate ratios should match outputs/rate_ratios_serious.csv and
# outputs/rate_ratios_drink_related.csv, and the last block should match
# outputs/test3_mediation.csv.

df <- read.csv("outputs/nightly_counts.csv")
df$venue <- relevel(factor(df$venue), ref = "Lantern Yard")

rhs <- "event + saturday + sunday + term + freshers + high_risk + big_event + football + salary_payday + loan_weekend + party_season + staff_per_100 + venue"

fit_rr <- function(outcome, extra = "") {
  f <- as.formula(paste(outcome, "~", rhs, extra))
  fit <- glm(f, family = quasipoisson, offset = log(admissions), data = df)
  se <- sqrt(diag(vcov(fit)))
  z <- qnorm(0.975)  # Wald intervals, to match statsmodels
  out <- data.frame(
    rate_ratio = exp(coef(fit)),
    ci_low = exp(coef(fit) - z * se),
    ci_high = exp(coef(fit) + z * se)
  )[-1, ]
  cat(sprintf("\n== %s %s (dispersion %.3f)\n", outcome, extra, summary(fit)$dispersion))
  print(round(out, 3))
}

fit_rr("serious")
fit_rr("drink_related")
fit_rr("drink_related", "+ log(drinks_per_head)")
