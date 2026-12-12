# Cross check of the Python model in base R (the last block uses lme4 if installed).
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

# Cross check of the Bayesian model (src/bayes.py) with a frequentist mixed
# model: negative binomial counts with a random effect for each weekend, from
# lme4 if it is installed. The fixed effects should be close to the Bayesian
# medians in outputs/bayes_drink_related.csv for the average venue, and the
# weekend standard deviation close to outputs/bayes_diagnostics.csv. They will
# not match exactly, because the Bayesian model also lets the money effects
# vary by venue and has priors.
if (requireNamespace("lme4", quietly = TRUE)) {
  df$staff_c <- df$staff_per_100 - 1.30
  f <- as.formula(paste("drink_related ~", sub("staff_per_100", "staff_c", rhs),
                        "+ offset(log(admissions)) + (1 | weekend)"))
  fit <- suppressWarnings(lme4::glmer.nb(f, data = df))
  cat("\n== drink_related, negative binomial with a weekend random effect (lme4)\n")
  print(round(exp(lme4::fixef(fit))[-1], 3))
  cat(sprintf("weekend sd %.3f\n", attr(lme4::VarCorr(fit)$weekend, "stddev")))
}
