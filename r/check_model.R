# Cross check of the Python model in base R (no packages needed).
# Run from the repo root after `python run_all.py`:
#   Rscript r/check_model.R
# The rate ratios should match outputs/rate_ratios_serious.csv.

df <- read.csv("outputs/nightly_counts.csv")
df$venue <- relevel(factor(df$venue), ref = "Northgate Club")

fit <- glm(serious ~ event + payday + saturday + term + staff_per_100 + venue,
           family = quasipoisson, offset = log(admissions), data = df)

dispersion <- summary(fit)$dispersion
se <- sqrt(diag(vcov(fit)))
z <- qnorm(0.975)  # Wald intervals, to match statsmodels

out <- data.frame(
  rate_ratio = exp(coef(fit)),
  ci_low = exp(coef(fit) - z * se),
  ci_high = exp(coef(fit) + z * se)
)[-1, ]

cat(sprintf("Dispersion: %.3f\n\n", dispersion))
print(round(out, 3))
