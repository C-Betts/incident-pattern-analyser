"""Bayesian version of the model, for the small datasets a real venue would have.

The quasi Poisson model answers "is this effect different from zero?" with a
p value. A venue manager with one year of logs, and only about 25 student loan
weekends in it, is better served by a different question: "given what we have
seen so far, how likely is it that loan weekends raise incidents, and by how
much?" A Bayesian model answers that directly, and it can be updated month by
month as the logs come in.

Three things change compared with the quasi Poisson model:

1. Partial pooling. Each venue gets its own effect for each kind of money, but
   the venue effects are pulled towards the pattern the mechanism predicts from
   the customer mix (bigger loan effects where there are more students). A venue
   with little data borrows strength from the others.
2. The shared weekend shock is modelled directly, as a random effect for each
   weekend, rather than allowed for by clustering the standard errors.
3. Counts are negative binomial, which handles nights varying more than a
   Poisson process would.

The priors are weakly informative: they say a payday is unlikely to double or
halve incidents (a normal prior with standard deviation 0.5 on the log rate
ratio), and leave the data to decide the rest. The pilot analysis also tries a
sceptical prior and a vague one to show how much the answer depends on it.

Run from the repo root (takes a few minutes):
    python src/bayes.py            (or python run_all.py --bayes)
"""

import os

# One maths thread per sampling chain. Without this, four chains each try to
# use every core at once and sampling slows to a crawl. It has to be set before
# numpy is first imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import patsy

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_data as g  # noqa: E402
import model as m  # noqa: E402
import power  # noqa: E402

warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
import pymc as pm  # noqa: E402

CONTROLS = ["event", "saturday", "sunday", "term", "freshers", "high_risk", "big_event", "football",
            "staff_per_100"]
MONEY_SHARE = {"loan_weekend": "student_share", "salary_payday": "student_share",
               "party_season": "corporate_share"}
SAMPLE = dict(draws=1000, tune=1000, chains=4, cores=4, target_accept=0.9, progressbar=False)
PRIORS = {"Sceptical (sd 0.25)": 0.25, "Weakly informative (sd 0.5)": 0.5, "Vague (sd 2)": 2.0}
PILOT_VENUE = "Northgate Club"
PILOT_MONTHS = [3, 6, 9, 12, 24]


def _design(df: pd.DataFrame, cols: list) -> np.ndarray:
    X = df[cols].astype(float).copy()
    X["staff_per_100"] = X["staff_per_100"] - g.STAFF_CENTRE  # centred, as in the generator
    return X.values


def fit_hierarchical(df: pd.DataFrame, outcome: str, seed: int = 1) -> dict:
    """Four venues, venue specific money effects pooled towards the mechanism."""
    venues = sorted(df.venue.unique())
    v_idx = df.venue.map({v: i for i, v in enumerate(venues)}).values
    w_codes, w_levels = pd.factorize(df.weekend)
    shares = df.groupby("venue")[["student_share", "corporate_share"]].first().loc[venues]
    X = _design(df, CONTROLS)
    y = df[outcome].values
    base = np.log(y.mean() / df.admissions.mean())

    with pm.Model() as model:
        venue_int = pm.Normal("venue_intercept", base, 1.0, shape=len(venues))
        beta = pm.Normal("beta", 0, 1.0, shape=len(CONTROLS))
        log_mu = venue_int[v_idx] + pm.math.dot(X, beta) + np.log(df.admissions.values)
        for flag, share_col in MONEY_SHARE.items():
            s = shares[share_col].values
            centred = s - s.mean()
            avg = pm.Normal(f"{flag}_average", 0, 0.5)          # effect at an average venue
            slope = pm.Normal(f"{flag}_slope", 0, 1.0)          # how it changes with the share
            tau = pm.HalfNormal(f"{flag}_tau", 0.1)             # venue departures from the pattern
            z = pm.Normal(f"{flag}_z", 0, 1, shape=len(venues))
            theta = pm.Deterministic(f"{flag}_venue", avg + slope * centred + tau * z)
            log_mu = log_mu + theta[v_idx] * df[flag].values
        sigma_w = pm.HalfNormal("weekend_sd", 0.3)
        u = pm.Normal("weekend_z", 0, 1, shape=len(w_levels))
        log_mu = log_mu + sigma_w * u[w_codes]
        alpha = pm.Gamma("alpha", 2, 0.2)
        pm.NegativeBinomial("y", mu=pm.math.exp(log_mu), alpha=alpha, observed=y)
        idata = pm.sample(random_seed=seed, **SAMPLE)
    return dict(idata=idata, venues=venues, controls=CONTROLS)


def summarise_hierarchical(fit: dict) -> pd.DataFrame:
    """Rate ratios with 95% credible intervals and the probability of each direction."""
    post = fit["idata"].posterior
    rows = []

    def add(name, draws, venue=""):
        rr = np.exp(np.asarray(draws).ravel())
        lo, med, hi = np.percentile(rr, [2.5, 50, 97.5])
        rows.append(dict(term=name, venue=venue, rate_ratio=med, ci_low=lo, ci_high=hi,
                         prob_above_1=float((rr > 1).mean())))

    for i, c in enumerate(fit["controls"]):
        add(m.LABELS[c], post["beta"].values[..., i])
    for flag in MONEY_SHARE:
        add(m.LABELS[flag] + " (average venue)", post[f"{flag}_average"].values)
        for j, v in enumerate(fit["venues"]):
            add(m.LABELS[flag], post[f"{flag}_venue"].values[..., j], v)
    out = pd.DataFrame(rows)
    out.attrs["weekend_sd"] = float(post["weekend_sd"].median())
    out.attrs["max_rhat"] = float(pm.rhat(fit["idata"]).to_array().max())
    out.attrs["min_ess"] = float(pm.ess(fit["idata"]).to_array().min())
    out.attrs["divergences"] = int(fit["idata"].sample_stats.diverging.sum())
    return out


# ---------------------------------------------------------------------------
# The pilot: one venue, building up month by month

PILOT_COLS = CONTROLS + list(MONEY_SHARE)


def _pilot_model(df: pd.DataFrame, prior_sd: float, outcome: str = "drink_related"):
    """One venue, so no pooling: money effects get the prior and the data only.
    Built with mutable data so that one compiled model can be reused."""
    w_codes, w_levels = pd.factorize(df.weekend)
    X = _design(df, PILOT_COLS)
    y = df[outcome].values
    with pm.Model() as model:
        Xd = pm.MutableData("X", X)
        off = pm.MutableData("offset", np.log(df.admissions.values))
        wk = pm.MutableData("wk", w_codes)
        yd = pm.MutableData("y_obs", y)
        intercept = pm.Normal("intercept", np.log(max(y.mean(), 0.1) / df.admissions.mean()), 1.0)
        sds = np.array([prior_sd if c in MONEY_SHARE else 1.0 for c in PILOT_COLS])
        beta = pm.Normal("beta", 0, sds, shape=len(PILOT_COLS))
        sigma_w = pm.HalfNormal("weekend_sd", 0.3)
        u = pm.Normal("weekend_z", 0, 1, shape=len(w_levels))
        log_mu = intercept + pm.math.dot(Xd, beta) + off + sigma_w * u[wk]
        alpha = pm.Gamma("alpha", 2, 0.2)
        pm.NegativeBinomial("y", mu=pm.math.exp(log_mu), alpha=alpha, observed=yd)
    return model


def _pilot_summary(idata, flag: str = "loan_weekend") -> dict:
    d = np.exp(idata.posterior["beta"].values[..., PILOT_COLS.index(flag)].ravel())
    lo, med, hi = np.percentile(d, [2.5, 50, 97.5])
    return dict(rate_ratio=med, ci_low=lo, ci_high=hi, prob_above_1=float((d > 1).mean()),
                prob_above_10pct=float((d > 1.10).mean()))


def pilot_months(df: pd.DataFrame, seed: int = 2) -> pd.DataFrame:
    """Student loan effect at the student venue after 3, 6, 9, 12 and 24 months,
    from the Bayesian model and from quasi Poisson."""
    venue = df[df.venue == PILOT_VENUE].sort_values("date")
    start = pd.Timestamp(venue.date.min())
    rows = []
    for months in PILOT_MONTHS:
        sub = venue[pd.to_datetime(venue.date) < start + pd.DateOffset(months=months)].reset_index(drop=True)
        with _pilot_model(sub, PRIORS["Weakly informative (sd 0.5)"]):
            idata = pm.sample(random_seed=seed, **SAMPLE)
        b = _pilot_summary(idata)
        rhs = m.usable_rhs(sub, " + ".join(PILOT_COLS))
        f = m.fit_quasi_poisson(sub, "drink_related", rhs)
        lo, hi = np.exp(f.conf_int().loc["loan_weekend"])
        rows.append(dict(months=months, nights=len(sub), loan_nights=int(sub.loan_weekend.sum()),
                         bayes_rr=b["rate_ratio"], bayes_low=b["ci_low"], bayes_high=b["ci_high"],
                         prob_above_1=b["prob_above_1"], prob_above_10pct=b["prob_above_10pct"],
                         qp_rr=float(np.exp(f.params["loan_weekend"])), qp_low=lo, qp_high=hi,
                         qp_p=float(f.pvalues["loan_weekend"])))
        print(f"  pilot, {months} months done")
    return pd.DataFrame(rows)


def prior_sensitivity(df: pd.DataFrame, months: int = 12, seed: int = 3) -> pd.DataFrame:
    venue = df[df.venue == PILOT_VENUE].sort_values("date")
    start = pd.Timestamp(venue.date.min())
    sub = venue[pd.to_datetime(venue.date) < start + pd.DateOffset(months=months)].reset_index(drop=True)
    rows = []
    for name, sd in PRIORS.items():
        with _pilot_model(sub, sd):
            idata = pm.sample(random_seed=seed, **SAMPLE)
        rows.append(dict(prior=name, **_pilot_summary(idata)))
    return pd.DataFrame(rows).set_index("prior")


def pilot_calibration(n_sims: int = 40, seed: int = 21) -> pd.DataFrame:
    """One student venue, one year, realistic effect sizes, simulated many times.

    Compares the decision a manager would make with each method: quasi Poisson
    says "found" when p < 0.05; the Bayesian rule says "act" when the posterior
    probability that loan weekends raise incidents is above 90%. Also run in a
    world with no money effects at all, to count false alarms, and checks that
    the 95% credible intervals contain the truth about 95% of the time.
    """
    rows = []
    worlds = {"Realistic effects": dict(power.SCENARIOS["Realistic"]),
              "No money effects": dict(power.SCENARIOS["Realistic"], money_scale=0.0)}
    for world, settings in worlds.items():
        rng = np.random.default_rng(seed)
        with power.assumptions(**settings):
            df0 = power.simulate(rng, 1, [PILOT_VENUE])
            model = _pilot_model(df0, PRIORS["Weakly informative (sd 0.5)"])
            qp_hits = bayes_hits = covered = 0
            probs = []
            for i in range(n_sims):
                df = df0 if i == 0 else power.simulate(rng, 1, [PILOT_VENUE])
                truth = g.true_rate_ratio(df, "loan_weekend", "_c_loan", m.DRINK_TYPES) if world.startswith("Real") else 1.0
                with model:
                    pm.set_data({"X": _design(df, PILOT_COLS), "offset": np.log(df.admissions.values),
                                 "y_obs": df.drink_related.values})
                    idata = pm.sample(random_seed=seed + i, **SAMPLE)
                b = _pilot_summary(idata)
                f = m.fit_quasi_poisson(df, "drink_related", m.usable_rhs(df, " + ".join(PILOT_COLS)))
                qp_hits += f.pvalues["loan_weekend"] < 0.05 and f.params["loan_weekend"] > 0
                bayes_hits += b["prob_above_1"] > 0.9
                covered += b["ci_low"] <= truth <= b["ci_high"]
                probs.append(b["prob_above_1"])
        rows.append(dict(world=world, quasi_poisson_found=qp_hits / n_sims, bayes_act=bayes_hits / n_sims,
                         mean_prob_above_1=float(np.mean(probs)), interval_coverage=covered / n_sims))
        print(f"  calibration, {world} done")
    return pd.DataFrame(rows).set_index("world")


def main(df: pd.DataFrame, out_dir: Path, n_sims: int = 40) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Bayesian model: drink related incidents, four venues...")
    drink = summarise_hierarchical(fit_hierarchical(df, "drink_related"))
    print("Bayesian model: serious incidents, four venues...")
    serious = summarise_hierarchical(fit_hierarchical(df, "serious"))
    diag = pd.DataFrame([dict(outcome=o, weekend_sd=t.attrs["weekend_sd"], max_rhat=t.attrs["max_rhat"],
                              min_ess=t.attrs["min_ess"], divergences=t.attrs["divergences"])
                         for o, t in [("drink_related", drink), ("serious", serious)]])
    drink.round(4).to_csv(out_dir / "bayes_drink_related.csv", index=False)
    serious.round(4).to_csv(out_dir / "bayes_serious.csv", index=False)
    diag.round(4).to_csv(out_dir / "bayes_diagnostics.csv", index=False)
    print("Bayesian pilot at the student venue...")
    pilot_months(df).round(4).to_csv(out_dir / "bayes_pilot.csv", index=False)
    prior_sensitivity(df).round(4).to_csv(out_dir / "bayes_priors.csv")
    pilot_calibration(n_sims).round(4).to_csv(out_dir / "bayes_calibration.csv")
    print(f"Written the bayes_*.csv files in {out_dir}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    main(pd.read_csv(root / "outputs" / "nightly_counts.csv"), root / "outputs")
