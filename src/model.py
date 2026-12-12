"""Model what drives incidents, using a quasi Poisson regression.

Counts per venue night are modelled with admissions as the exposure (an
offset of log admissions), so coefficients are effects on the incident RATE
per customer, not on the raw count. Quasi Poisson keeps the Poisson mean
structure but estimates the dispersion from the data (Pearson chi squared
divided by residual degrees of freedom), so standard errors are not
overconfident when nights vary more than a pure Poisson process allows.

Standard errors are clustered by weekend. Every venue in the city shares the
same weather and the same weekend, so nights in one weekend are not
independent, and treating them as independent makes intervals too narrow.

Version 2 adds three tests of the mechanism in docs/model.md: fresh money
raises drinks per head, and drinks per head raise drink related incidents.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

MONEY = ["loan_weekend", "salary_payday", "party_season"]
FORMULA_RHS = ("event + saturday + sunday + term + freshers + high_risk + big_event + football + salary_payday + loan_weekend"
               " + party_season + staff_per_100 + C(venue)")

DRINK_TYPES = {"violence", "harassment", "medical", "ejection"}
OTHER_TYPES = {"weapon", "drugs", "theft"}

LABELS = {
    "event": "Event night",
    "saturday": "Saturday (vs Friday)",
    "sunday": "Sunday (vs Friday)",
    "term": "University term time",
    "freshers": "Freshers week",
    "high_risk": "Old Firm or fight night",
    "big_event": "Big city event (concert or Games)",
    "football": "Football home game (Celtic, Rangers, Scotland)",
    "salary_payday": "Salary payday weekend",
    "loan_weekend": "Student loan weekend",
    "party_season": "Christmas party season",
    "staff_per_100": "One extra door supervisor per 100 customers",
    "np.log(drinks_per_head)": "Drinks per head (elasticity)",
}


def label(term: str) -> str:
    if term.startswith("C(venue)[T."):
        return term[len("C(venue)[T."):-1] + " (vs Lantern Yard)"
    return LABELS.get(term, term)


def nightly_counts(nights: pd.DataFrame, reports: pd.DataFrame) -> pd.DataFrame:
    r = reports.assign(
        drink_related=reports.predicted_type.isin(DRINK_TYPES).astype(int),
        other=reports.predicted_type.isin(OTHER_TYPES).astype(int))
    counts = r.groupby("night_id").agg(
        incidents=("report_id", "size"), serious=("serious", "sum"),
        drink_related=("drink_related", "sum"), other=("other", "sum"),
        ejection=("predicted_type", lambda t: int((t == "ejection").sum())))
    df = nights.merge(counts, on="night_id", how="left")
    cols = ["incidents", "serious", "drink_related", "other", "ejection"]
    df[cols] = df[cols].fillna(0).astype(int)
    return df


def usable_rhs(df: pd.DataFrame, rhs: str) -> str:
    """Drop flags that never change in this data (for example no events in a
    short sample), along with any interaction that uses them."""
    constant = {c for c in df.columns if df[c].nunique() <= 1}
    terms = [t for t in rhs.split(" + ") if not set(t.split(":")) & constant]
    return " + ".join(terms)


def fit_quasi_poisson(df: pd.DataFrame, outcome: str, rhs: str = FORMULA_RHS, cluster: bool = True):
    """Quasi Poisson fit. With cluster=True (the default) the standard errors
    are clustered by weekend; with cluster=False they are the ordinary quasi
    Poisson ones, which assume every night is independent."""
    rhs = usable_rhs(df, rhs)
    model = smf.glm(f"{outcome} ~ {rhs}", data=df, family=sm.families.Poisson(),
                    offset=np.log(df.admissions))
    if cluster and "weekend" in df and df.weekend.nunique() > 1:
        groups = pd.factorize(df.weekend)[0]
        return model.fit(scale="X2", cov_type="cluster", cov_kwds={"groups": groups})
    return model.fit(scale="X2")


def rate_ratios(result) -> pd.DataFrame:
    ci = result.conf_int()
    table = pd.DataFrame({
        "rate_ratio": np.exp(result.params),
        "ci_low": np.exp(ci[0]),
        "ci_high": np.exp(ci[1]),
        "p_value": result.pvalues,
    }).drop(index="Intercept")
    table.index = [label(i) for i in table.index]
    table["change_pct"] = (table.rate_ratio - 1) * 100
    return table


def dependence_check(df: pd.DataFrame, outcome: str = "serious") -> dict:
    """How much do nights in the same weekend move together, and how much
    wider do the intervals get once that is allowed for?"""
    clustered = fit_quasi_poisson(df, outcome)
    naive = fit_quasi_poisson(df, outcome, cluster=False)
    r = pd.Series(naive.resid_pearson, index=df.index)
    by_weekend = r.groupby(df.weekend)
    # correlation between a night's residual and the average of the other nights that weekend
    total, count = by_weekend.transform("sum"), by_weekend.transform("size")
    others = (total - r) / (count - 1)
    within = float(np.corrcoef(r, others)[0, 1])
    # does one weekend carry over into the next? (venue weekend averages, lag one week)
    wk = r.groupby([df.venue, df.weekend]).mean().groupby(level=0)
    lag = pd.concat([g.droplevel(0).reset_index(drop=True) for _, g in wk], axis=1)
    lag1 = float(np.nanmean([lag[c].autocorr(1) for c in lag]))
    se_ratio = {LABELS.get(t, t): float(clustered.bse[t] / naive.bse[t])
                for t in ["staff_per_100", "high_risk", "loan_weekend", "salary_payday", "party_season"]
                if t in naive.bse}
    return dict(within_weekend=within, next_weekend=lag1, se_ratio=se_ratio)


def test_prevention(df: pd.DataFrame) -> dict:
    """Test 4: do more door staff prevent incidents, or only record more of them?

    More staff can mean fewer fights (prevention) or more fights written down
    (recording). Ejections are almost all recording: a supervisor who removes
    someone is doing the job, not stopping a fight. If extra staff only made
    things easier to record, serious incidents and ejections would rise by the
    same proportion. So the test is the gap between the staffing effect on
    serious incidents and on ejections, fitted together with errors clustered
    by weekend. A gap below 1 is evidence of prevention, even if serious
    incidents on their own do not seem to fall.
    """
    long = pd.concat([df.assign(kind="ejection", count=df.ejection),
                      df.assign(kind="serious", count=df.serious)], ignore_index=True)
    rhs = usable_rhs(df, FORMULA_RHS)
    fit = fit_quasi_poisson(long, "count", f"C(kind) * ({rhs})")
    names = list(fit.params.index)
    gap = "C(kind)[T.serious]:staff_per_100"

    def effect(terms):
        c = np.zeros(len(names))
        for t in terms:
            c[names.index(t)] = 1
        t = fit.t_test(c)
        lo, hi = t.conf_int()[0]
        return dict(rate_ratio=float(np.exp(t.effect[0])), ci_low=float(np.exp(lo)),
                    ci_high=float(np.exp(hi)), p_value=float(t.pvalue))

    return {"Serious incidents": effect(["staff_per_100", gap]),
            "Ejections": effect(["staff_per_100"]),
            "Gap (serious relative to ejections)": effect([gap])}


def naive_staffing_ratio(df: pd.DataFrame) -> float:
    """Staffing effect with no controls: shows why the full model matters."""
    result = fit_quasi_poisson(df, "serious", rhs="staff_per_100")
    return float(np.exp(result.params["staff_per_100"]))


# ---------------------------------------------------------------------------
# Tests of the mechanism

INTERACTIONS = {"loan_weekend": ("loan_weekend:student_share", "student_share"),
                "salary_payday": ("salary_payday:student_share", "student_share"),
                "party_season": ("party_season:corporate_share", "corporate_share")}
WHO_RHS = FORMULA_RHS + "".join(f" + {i}" for i, _ in INTERACTIONS.values())


def test_who(df: pd.DataFrame) -> pd.DataFrame:
    """Prediction 1: each kind of money matters most where its customers are.

    The student loan effect should grow with the student share, the salary
    effect should shrink as the student share grows, and the party season
    effect should grow with the corporate share. Each money flag is interacted
    with its share, and the effect at each venue is worked out from the two
    coefficients.
    """
    fit = fit_quasi_poisson(df, "drink_related", WHO_RHS)
    names = list(fit.params.index)
    rows = []
    for venue, v in df.groupby("venue").first().iterrows():
        for flag, (inter, share_col) in INTERACTIONS.items():
            c = np.zeros(len(names))
            c[names.index(flag)] = 1
            c[names.index(inter)] = v[share_col]
            t = fit.t_test(c)
            lo, hi = t.conf_int()[0]
            rows.append(dict(venue=venue, money=LABELS[flag], flag=flag,
                             student_share=v["student_share"], corporate_share=v["corporate_share"],
                             rate_ratio=float(np.exp(t.effect[0])), ci_low=float(np.exp(lo)),
                             ci_high=float(np.exp(hi))))
    out = pd.DataFrame(rows)
    out.attrs["interactions"] = {
        LABELS[f]: (float(fit.params[i]), float(fit.pvalues[i])) for f, (i, _) in INTERACTIONS.items()}
    return out


def test_which(df: pd.DataFrame) -> pd.DataFrame:
    """Prediction 2: money effects show up in drink related incidents only."""
    rows = []
    for outcome, name in [("drink_related", "Drink related"), ("other", "Weapons, drugs and theft")]:
        rr = rate_ratios(fit_quasi_poisson(df, outcome))
        for m in MONEY:
            r = rr.loc[LABELS[m]]
            rows.append(dict(outcome=name, money=LABELS[m], flag=m, rate_ratio=r.rate_ratio,
                             ci_low=r.ci_low, ci_high=r.ci_high, p_value=r.p_value))
    return pd.DataFrame(rows)


def test_mediation(df: pd.DataFrame) -> pd.DataFrame:
    """Prediction 3: once drinks per head is in the model, the money effects vanish.

    If money only matters because it buys drinks, then holding drinks per head
    fixed should leave nothing for the paydays to explain. This needs till
    data, which venues already hold.
    """
    before = rate_ratios(fit_quasi_poisson(df, "drink_related"))
    after = rate_ratios(fit_quasi_poisson(df, "drink_related", FORMULA_RHS + " + np.log(drinks_per_head)"))
    rows = []
    for m in MONEY:
        b, a = before.loc[LABELS[m]], after.loc[LABELS[m]]
        rows.append(dict(money=LABELS[m], flag=m, without_drinks=b.rate_ratio, without_low=b.ci_low,
                         without_high=b.ci_high, with_drinks=a.rate_ratio, with_low=a.ci_low,
                         with_high=a.ci_high, with_p=a.p_value))
    out = pd.DataFrame(rows).set_index("money")
    d = after.loc[LABELS["np.log(drinks_per_head)"]]
    out.attrs["elasticity"] = tuple(float(np.log(x)) for x in (d.rate_ratio, d.ci_low, d.ci_high))
    return out


def hotspots(reports: pd.DataFrame) -> dict:
    order = ["22", "23", "00", "01", "02", "03"]
    by_hour = reports.assign(hour=reports.time.str[:2]).groupby("hour").size().reindex(order)
    serious = reports[reports.serious == 1]
    by_location = serious.groupby("location").size().sort_values(ascending=False)
    by_type = reports.predicted_type.value_counts()
    return dict(by_hour=by_hour, serious_by_location=by_location, by_type=by_type)
