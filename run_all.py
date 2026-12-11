"""Run the whole pipeline: generate data, classify, model, report."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import classify  # noqa: E402
import generate_data  # noqa: E402
import model  # noqa: E402
import report  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "outputs"


def main() -> None:
    generate_data.main(DATA)
    nights = pd.read_csv(DATA / "nights.csv")
    reports = classify.classify(pd.read_csv(DATA / "reports.csv"))
    ev = classify.evaluate(reports)
    print(f"Classifier accuracy: {ev['accuracy']:.1%}")

    df = model.nightly_counts(nights, reports)
    fit_s = model.fit_quasi_poisson(df, "serious")
    fit_a = model.fit_quasi_poisson(df, "incidents")
    rr_s, rr_a = model.rate_ratios(fit_s), model.rate_ratios(fit_a)

    OUT.mkdir(exist_ok=True)
    reports.to_csv(OUT / "reports_classified.csv", index=False)
    df.to_csv(OUT / "nightly_counts.csv", index=False)
    rr_s.round(4).to_csv(OUT / "rate_ratios_serious.csv", index_label="term")
    rr_a.round(4).to_csv(OUT / "rate_ratios_all.csv", index_label="term")

    ctx = dict(
        n_nights=len(nights), n_reports=len(reports), eval=ev,
        rr_serious=rr_s, rr_all=rr_a, dispersion=fit_s.scale, dispersion_all=fit_a.scale,
        naive_staff=model.naive_staffing_ratio(df), hotspots=model.hotspots(reports),
    )
    path = report.build(ctx, OUT)
    print("\nSerious incidents, rate ratios:")
    print(rr_s[["rate_ratio", "ci_low", "ci_high"]].round(2).to_string())
    print(f"\nReport written to {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
