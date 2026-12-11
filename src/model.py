"""Model what drives incidents, using a quasi Poisson regression.

Counts per venue night are modelled with admissions as the exposure (an
offset of log admissions), so coefficients are effects on the incident RATE
per customer, not on the raw count. Quasi Poisson keeps the Poisson mean
structure but estimates the dispersion from the data (Pearson chi squared
divided by residual degrees of freedom), so standard errors are not
overconfident when nights vary more than a pure Poisson process allows.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

FORMULA_RHS = "event + payday + saturday + term + staff_per_100 + C(venue)"

LABELS = {
    "event": "Event night",
    "payday": "Payday weekend",
    "saturday": "Saturday (vs Friday)",
    "term": "University term time",
    "staff_per_100": "One extra door supervisor per 100 customers",
    "C(venue)[T.Old Mill Late Bar]": "Old Mill Late Bar (vs Northgate Club)",
    "C(venue)[T.Quay Street Bar]": "Quay Street Bar (vs Northgate Club)",
}


def nightly_counts(nights: pd.DataFrame, reports: pd.DataFrame) -> pd.DataFrame:
    counts = reports.groupby("night_id").agg(
        incidents=("report_id", "size"), serious=("serious", "sum"))
    df = nights.merge(counts, on="night_id", how="left").fillna({"incidents": 0, "serious": 0})
    df[["incidents", "serious"]] = df[["incidents", "serious"]].astype(int)
    return df


def fit_quasi_poisson(df: pd.DataFrame, outcome: str, rhs: str = FORMULA_RHS):
    return smf.glm(f"{outcome} ~ {rhs}", data=df, family=sm.families.Poisson(),
                   offset=np.log(df.admissions)).fit(scale="X2")


def rate_ratios(result) -> pd.DataFrame:
    ci = result.conf_int()
    table = pd.DataFrame({
        "rate_ratio": np.exp(result.params),
        "ci_low": np.exp(ci[0]),
        "ci_high": np.exp(ci[1]),
        "p_value": result.pvalues,
    }).drop(index="Intercept")
    table.index = [LABELS.get(i, i) for i in table.index]
    table["change_pct"] = (table.rate_ratio - 1) * 100
    return table


def naive_staffing_ratio(df: pd.DataFrame) -> float:
    """Staffing effect with no controls: shows why the full model matters."""
    result = fit_quasi_poisson(df, "serious", rhs="staff_per_100")
    return float(np.exp(result.params["staff_per_100"]))


def hotspots(reports: pd.DataFrame) -> dict:
    order = ["22", "23", "00", "01", "02", "03"]
    by_hour = reports.assign(hour=reports.time.str[:2]).groupby("hour").size().reindex(order)
    serious = reports[reports.serious == 1]
    by_location = serious.groupby("location").size().sort_values(ascending=False)
    by_type = reports.predicted_type.value_counts()
    return dict(by_hour=by_hour, serious_by_location=by_location, by_type=by_type)
