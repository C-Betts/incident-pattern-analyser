"""Power analysis: how much data does each finding need?

Simulates many datasets from the same mechanism at different sizes, fits the
model to each and counts how often each effect is detected (p < 0.05, in the
right direction). It also checks, at the main design, whether the estimates
are unbiased and whether the 95% intervals contain the truth 95% of the time.

To keep this fast it simulates counts directly from the true incident types,
so it skips the free text and the classifier. Run from the repo root:
    python src/power.py            (or python run_all.py --power)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_data as g  # noqa: E402
import model as m  # noqa: E402

N_SIMS = 200
YEARS = [0.5, 1, 2, 3, 4]
DESIGNS = {"All four venues": list(g.VENUES), "One student venue": ["Northgate Club"]}

TESTS = {
    # name: (outcome, term, direction): direction +1 higher, -1 lower, 0 placebo (any)
    "Staffing (serious incidents)": ("serious", "staff_per_100", -1),
    "Old Firm or fight night (serious incidents)": ("serious", "high_risk", 1),
    "Salary payday weekend": ("drink_related", "salary_payday", 1),
    "Student loan weekend": ("drink_related", "loan_weekend", 1),
    "Christmas party season": ("drink_related", "party_season", 1),
    "Loan effect grows with student share": ("drink_related", "loan_weekend:student_share", 1),
    "False alarm: salary on weapons, drugs, theft": ("other", "salary_payday", 0),
}
CHECKS = {
    "One extra door supervisor per 100 customers": ("serious", "staff_per_100", "staff"),
    "Old Firm or fight night (serious incidents)": ("serious", "high_risk", "high_risk"),
    "Student loan weekend": ("drink_related", "loan_weekend", "_c_loan"),
    "Salary payday weekend": ("drink_related", "salary_payday", "_c_salary"),
    "Christmas party season": ("drink_related", "party_season", "_c_cards"),
}


def simulate(rng: np.random.Generator, years: float, venues: list) -> pd.DataFrame:
    nights = g.make_nights(rng, years=years, venues=venues)
    mu = g.expected_counts(nights)
    frailty = rng.gamma(g.DISPERSION_SHAPE, 1 / g.DISPERSION_SHAPE, len(nights))
    counts = pd.DataFrame(rng.poisson(mu.values * frailty[:, None]), columns=mu.columns)
    nights["serious"] = counts[list(g.SERIOUS_TYPES)].sum(axis=1)
    nights["drink_related"] = counts[list(m.DRINK_TYPES)].sum(axis=1)
    nights["other"] = counts[list(m.OTHER_TYPES)].sum(axis=1)
    return nights


def rhs_for(venues: list, interaction: bool) -> str:
    rhs = m.FORMULA_RHS if len(venues) > 1 else m.FORMULA_RHS.replace(" + C(venue)", "")
    return rhs + " + loan_weekend:student_share" if interaction else rhs


def detected(fit, term: str, direction: int) -> bool:
    if term not in fit.params or not np.isfinite(fit.pvalues[term]) or fit.pvalues[term] >= 0.05:
        return False
    return direction == 0 or np.sign(fit.params[term]) == direction


def run_power(n_sims: int = N_SIMS, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for design, venues in DESIGNS.items():
        for years in YEARS:
            hits = {t: 0 for t in TESTS}
            for _ in range(n_sims):
                df = simulate(rng, years, venues)
                fits = {}
                for name, (outcome, term, direction) in TESTS.items():
                    inter = ":" in term
                    if inter and len(venues) == 1:
                        continue
                    key = (outcome, inter)
                    if key not in fits:
                        fits[key] = m.fit_quasi_poisson(df, outcome, rhs_for(venues, inter))
                    hits[name] += detected(fits[key], term, direction)
            for name in TESTS:
                if ":" in TESTS[name][1] and len(venues) == 1:
                    continue
                rows.append(dict(design=design, years=years, nights=int(round(52 * years)) * 3 * len(venues),
                                 test=name, power=hits[name] / n_sims))
            print(f"  {design}, {years} years done")
    return pd.DataFrame(rows)


def run_checks(n_sims: int = N_SIMS, seed: int = 11) -> pd.DataFrame:
    """Bias and interval coverage at the main design (two years, four venues)."""
    rng = np.random.default_rng(seed)
    rec = {k: [] for k in CHECKS}
    for _ in range(n_sims):
        df = simulate(rng, 2, list(g.VENUES))
        fits = {}
        for name, (outcome, term, comp) in CHECKS.items():
            if outcome not in fits:
                fits[outcome] = m.fit_quasi_poisson(df, outcome)
            f = fits[outcome]
            lo, hi = f.conf_int().loc[term]
            if comp == "staff":
                truth = np.exp(g.TRUE_EFFECTS["staff_serious"])
            elif comp == "high_risk":
                truth = np.exp(g.CITY_EFFECTS["high_risk_serious"])
            else:
                truth = g.true_rate_ratio(df, term, comp, m.DRINK_TYPES)
            rec[name].append((np.exp(f.params[term]), truth, np.exp(lo) <= truth <= np.exp(hi)))
    rows = []
    for name, vals in rec.items():
        a = np.array(vals, dtype=float)
        rows.append(dict(effect=name, mean_estimate=a[:, 0].mean(), true_value=a[:, 1].mean(),
                         spread_sd=a[:, 0].std(), coverage=a[:, 2].mean()))
    return pd.DataFrame(rows).set_index("effect")


def main(out_dir: Path, n_sims: int = N_SIMS) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Power analysis ({n_sims} simulated datasets per design)...")
    run_power(n_sims).to_csv(out_dir / "power.csv", index=False)
    run_checks(n_sims).round(4).to_csv(out_dir / "simulation_check.csv")
    print(f"Written {out_dir / 'power.csv'} and {out_dir / 'simulation_check.csv'}")


if __name__ == "__main__":
    main(Path(__file__).resolve().parent.parent / "outputs")
