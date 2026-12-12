"""Power analysis: how much data does each finding need?

Simulates many datasets from the same mechanism at different sizes, fits the
model to each and counts how often each effect is detected (p < 0.05, in the
right direction). It also checks, at the main design, whether the estimates
are unbiased and whether the 95% intervals contain the truth 95% of the time.

The effect sizes are assumptions, so the power analysis is run twice: once
with the effects the main simulation uses (a stress test, with a staffing
effect far bigger than any real one would be) and once with smaller,
realistic effects. It also checks the prevention versus recording test in
three made up worlds where the truth is known.

To keep this fast it simulates counts directly from the true incident types,
so it skips the free text and the classifier. Run from the repo root:
    python src/power.py            (or python run_all.py --power)
"""

import contextlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_data as g  # noqa: E402
import model as m  # noqa: E402

N_SIMS = 200
YEARS = [0.5, 1, 2, 3, 4, 6]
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

# Effect sizes. "Stress test" is what the main simulation uses. "Realistic"
# is closer to what the evidence on door staff and drinking would suggest:
# one extra supervisor per 100 customers cuts serious incidents by 15%, every
# money effect is half as big, and Old Firm nights are 1.25 times as risky.
SCENARIOS = {
    "Stress test": {},
    "Realistic": {"staff_serious": np.log(0.85), "money_scale": 0.5, "high_risk_serious": np.log(1.25)},
}

# Worlds for the prevention versus recording test. "Recording" is how much
# more gets written down per extra supervisor per 100 customers, for every type.
WORLDS = {
    "Big prevention (main simulation)": None,
    "Small prevention, hidden by recording": dict(staff_serious=0.15 + np.log(0.85), staff_ejection=0.15,
                                                  staff_other=0.15),
    "Recording only, no prevention": dict(staff_serious=0.15, staff_ejection=0.15, staff_other=0.15),
}


@contextlib.contextmanager
def assumptions(staff_serious=None, money_scale=1.0, high_risk_serious=None, staff_ejection=None,
                staff_other=None):
    """Temporarily change the true effects in the generator."""
    saved = (dict(g.TRUE_EFFECTS), dict(g.MONEY_EFFECTS), dict(g.CITY_EFFECTS))
    try:
        for k, v in [("staff_serious", staff_serious), ("staff_ejection", staff_ejection),
                     ("staff_other", staff_other)]:
            if v is not None:
                g.TRUE_EFFECTS[k] = v
        for k in g.MONEY_EFFECTS:
            g.MONEY_EFFECTS[k] *= money_scale
        if high_risk_serious is not None:
            g.CITY_EFFECTS["high_risk_serious"] = high_risk_serious
        yield
    finally:
        for live, old in zip((g.TRUE_EFFECTS, g.MONEY_EFFECTS, g.CITY_EFFECTS), saved):
            live.clear()
            live.update(old)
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
    nights["ejection"] = counts["ejection"]
    return nights


def rhs_for(venues: list, interaction: bool) -> str:
    rhs = m.FORMULA_RHS if len(venues) > 1 else m.FORMULA_RHS.replace(" + C(venue)", "")
    return rhs + " + loan_weekend:student_share" if interaction else rhs


def detected(fit, term: str, direction: int) -> bool:
    if term not in fit.params or not np.isfinite(fit.pvalues[term]) or fit.pvalues[term] >= 0.05:
        return False
    return direction == 0 or np.sign(fit.params[term]) == direction


def run_power(n_sims: int = N_SIMS, seed: int = 7) -> pd.DataFrame:
    rows = []
    for scenario, settings in SCENARIOS.items():
        with assumptions(**settings):
            for r in _power_rows(n_sims, np.random.default_rng(seed)):
                rows.append(dict(scenario=scenario, **r))
    return pd.DataFrame(rows)


def _power_rows(n_sims: int, rng: np.random.Generator) -> list:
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
    return rows


def run_checks(n_sims: int = N_SIMS, seed: int = 11) -> pd.DataFrame:
    """Bias and interval coverage at the main design (two years, four venues)."""
    rng = np.random.default_rng(seed)
    rec = {k: [] for k in CHECKS}
    for _ in range(n_sims):
        df = simulate(rng, 2, list(g.VENUES))
        fits = {}
        for name, (outcome, term, comp) in CHECKS.items():
            if outcome not in fits:
                fits[outcome] = (m.fit_quasi_poisson(df, outcome),
                                 m.fit_quasi_poisson(df, outcome, cluster=False))
            f, naive = fits[outcome]
            lo, hi = f.conf_int().loc[term]
            nlo, nhi = naive.conf_int().loc[term]
            if comp == "staff":
                truth = np.exp(g.TRUE_EFFECTS["staff_serious"])
            elif comp == "high_risk":
                truth = np.exp(g.CITY_EFFECTS["high_risk_serious"])
            else:
                truth = g.true_rate_ratio(df, term, comp, m.DRINK_TYPES)
            rec[name].append((np.exp(f.params[term]), truth, np.exp(lo) <= truth <= np.exp(hi),
                              np.exp(nlo) <= truth <= np.exp(nhi)))
    rows = []
    for name, vals in rec.items():
        a = np.array(vals, dtype=float)
        rows.append(dict(effect=name, mean_estimate=a[:, 0].mean(), true_value=a[:, 1].mean(),
                         spread_sd=a[:, 0].std(), coverage=a[:, 2].mean(), coverage_unclustered=a[:, 3].mean()))
    return pd.DataFrame(rows).set_index("effect")


def run_detection(n_sims: int = N_SIMS, seed: int = 13) -> pd.DataFrame:
    """How often does each staffing test say what, in worlds where the truth is known?"""
    rows = []
    for world, settings in WORLDS.items():
        rng = np.random.default_rng(seed)
        fell = rose = gap = 0
        with assumptions(**(settings or {})):
            for _ in range(n_sims):
                res = m.test_prevention(simulate(rng, 2, list(g.VENUES)))
                s, d = res["Serious incidents"], res["Gap (serious relative to ejections)"]
                fell += s["p_value"] < 0.05 and s["rate_ratio"] < 1
                rose += s["p_value"] < 0.05 and s["rate_ratio"] > 1
                gap += d["p_value"] < 0.05 and d["rate_ratio"] < 1
        rows.append(dict(world=world, serious_falls=fell / n_sims, serious_rises=rose / n_sims,
                         prevention_found=gap / n_sims))
        print(f"  {world} done")
    return pd.DataFrame(rows).set_index("world")


def main(out_dir: Path, n_sims: int = N_SIMS) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Power analysis ({n_sims} simulated datasets per design)...")
    run_power(n_sims).to_csv(out_dir / "power.csv", index=False)
    run_checks(n_sims).round(4).to_csv(out_dir / "simulation_check.csv")
    run_detection(n_sims).round(4).to_csv(out_dir / "test4_worlds.csv")
    print(f"Written power.csv, simulation_check.csv and test4_worlds.csv in {out_dir}")


if __name__ == "__main__":
    main(Path(__file__).resolve().parent.parent / "outputs")
