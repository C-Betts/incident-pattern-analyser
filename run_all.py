"""Run the whole pipeline: generate data, classify, model, report.

    python run_all.py           main pipeline (uses the last power analysis if there is one)
    python run_all.py --power   also rerun the power analysis (about ten minutes)
    python run_all.py --bayes   also rerun the Bayesian model (about fifteen minutes)
"""

import os
import sys
from pathlib import Path

if "--bayes" in sys.argv:  # one maths thread per sampling chain (see src/bayes.py)
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import classify  # noqa: E402
import generate_data  # noqa: E402
import model  # noqa: E402
import power  # noqa: E402
if "--bayes" in sys.argv:
    import bayes  # noqa: E402
import report  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "outputs"
COMPONENTS = {"loan_weekend": "_c_loan", "salary_payday": "_c_salary", "party_season": "_c_cards"}


def true_values(nights: pd.DataFrame) -> dict:
    """True effects in the simulation, to set against the estimates."""
    truth = {"staff": float(np.exp(generate_data.TRUE_EFFECTS["staff_serious"])),
             "event": float(np.exp(generate_data.TRUE_EFFECTS["event_serious"])),
             "high_risk": float(np.exp(generate_data.CITY_EFFECTS["high_risk_serious"])),
             "big_event": float(np.exp(generate_data.CITY_EFFECTS["big_event"])),
             "football": float(np.exp(generate_data.CITY_EFFECTS["football"])),
             "staff_ejection": float(np.exp(generate_data.TRUE_EFFECTS["staff_ejection"]))}
    for flag, comp in COMPONENTS.items():
        truth[flag] = generate_data.true_rate_ratio(nights, flag, comp, model.DRINK_TYPES)
        truth[(flag, "other")] = generate_data.true_rate_ratio(nights, flag, comp, model.OTHER_TYPES)
        for venue in generate_data.VENUES:
            sub = nights[nights.venue == venue]
            truth[(flag, venue)] = generate_data.true_rate_ratio(sub, flag, comp, model.DRINK_TYPES)
    return truth


def load_bayes() -> dict:
    files = {k: OUT / f"bayes_{k}.csv" for k in
             ("drink_related", "serious", "pilot", "priors", "calibration", "diagnostics")}
    if not all(f.exists() for f in files.values()):
        return None
    calib = pd.read_csv(files["calibration"], index_col=0)
    return dict(drink=pd.read_csv(files["drink_related"]).fillna({"venue": ""}),
                serious=pd.read_csv(files["serious"]).fillna({"venue": ""}),
                pilot=pd.read_csv(files["pilot"]), priors=pd.read_csv(files["priors"], index_col=0),
                calibration=calib, diagnostics=pd.read_csv(files["diagnostics"]), n_sims=40)


def main(run_power: bool = False, run_bayes: bool = False) -> None:
    nights_truth = generate_data.main(DATA)
    nights = pd.read_csv(DATA / "nights.csv")
    reports = classify.classify(pd.read_csv(DATA / "reports.csv"))
    ev = classify.evaluate(reports)
    print(f"Classifier accuracy: {ev['accuracy']:.1%}")

    df = model.nightly_counts(nights, reports)
    fit_s = model.fit_quasi_poisson(df, "serious")
    fit_d = model.fit_quasi_poisson(df, "drink_related")
    fit_a = model.fit_quasi_poisson(df, "incidents")
    rr_s, rr_d, rr_a = model.rate_ratios(fit_s), model.rate_ratios(fit_d), model.rate_ratios(fit_a)
    who, which, mediation = model.test_who(df), model.test_which(df), model.test_mediation(df)
    prevention, dependence = model.test_prevention(df), model.dependence_check(df)

    OUT.mkdir(exist_ok=True)
    if run_power:
        power.main(OUT)
    if run_bayes:
        bayes.main(df, OUT)
    reports.to_csv(OUT / "reports_classified.csv", index=False)
    df.to_csv(OUT / "nightly_counts.csv", index=False)
    rr_s.round(4).to_csv(OUT / "rate_ratios_serious.csv", index_label="term")
    rr_d.round(4).to_csv(OUT / "rate_ratios_drink_related.csv", index_label="term")
    rr_a.round(4).to_csv(OUT / "rate_ratios_all.csv", index_label="term")
    who.round(4).to_csv(OUT / "test1_who.csv", index=False)
    which.round(4).to_csv(OUT / "test2_which.csv", index=False)
    mediation.round(4).to_csv(OUT / "test3_mediation.csv")
    pd.DataFrame(prevention).T.round(4).to_csv(OUT / "test4_prevention.csv", index_label="staffing effect on")

    power_path, check_path, worlds_path = OUT / "power.csv", OUT / "simulation_check.csv", OUT / "test4_worlds.csv"
    ctx = dict(
        n_nights=len(nights), n_reports=len(reports), eval=ev, n_high_risk=int(nights.high_risk.sum()),
        n_football=int(nights.football.sum()), prevention=prevention, dependence=dependence,
        worlds=pd.read_csv(worlds_path, index_col=0) if worlds_path.exists() else None,
        bayes=load_bayes(),
        rr_serious=rr_s, rr_drink=rr_d, rr_all=rr_a,
        dispersion=fit_s.scale, dispersion_drink=fit_d.scale, dispersion_all=fit_a.scale,
        naive_staff=model.naive_staffing_ratio(df), hotspots=model.hotspots(reports),
        who=who, which=which, mediation=mediation, truth=true_values(nights_truth),
        power=pd.read_csv(power_path) if power_path.exists() else None,
        sim_check=pd.read_csv(check_path, index_col=0) if check_path.exists() else None,
    )
    path = report.build(ctx, OUT)
    print("\nDrink related incidents, rate ratios:")
    print(rr_d[["rate_ratio", "ci_low", "ci_high"]].round(2).to_string())
    print(f"\nReport written to {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(run_power="--power" in sys.argv, run_bayes="--bayes" in sys.argv)
