"""Model the booking venue: what kind of booking leads to trouble, and what the
log can and cannot tell us when most incidents are never written down.

Each booking (one room on one night) is a row. Counts come from the incident
log after the keyword classifier, with guests as the exposure, so the effects
are on incidents per guest. Standard errors are clustered by week, because
every room in the building shares the same night and the same week.

Four checks:
    1. Effects on serious incidents, estimated from the log, set against the truth.
    2. What under recording does: the same model on everything that happened
       (only possible in a simulation), on the log, and on the log with the head
       doorman in the model.
    3. The clicker: how much the log misses, and Test 4 (prevention against
       recording) using clicks instead of written ejections.
    4. A booking risk score: trained on the first year, tested on the second,
       set against simply ranking bookings by guest count, and turned into a
       recommended number of door staff.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import booking_sim as sim
import classify

RHS = ("C(kind, Treatment('corporate_dinner')) + C(package, Treatment('cash_bar')) + finish_late"
       " + thursday + saturday + sunday + salary_payday + loan_weekend + high_risk_booked + high_risk_walk_in"
       " + staff_per_100")
DOORMAN = " + C(head_doorman)"

LABELS = {"finish_late": "Each hour past midnight", "thursday": "Thursday (vs Friday)",
          "saturday": "Saturday (vs Friday)", "sunday": "Sunday (vs Friday)",
          "salary_payday": "Salary payday", "loan_weekend": "Student loan weekend",
          "high_risk_booked": "Old Firm or fight night (booked rooms)",
          "high_risk_walk_in": "Old Firm or fight night (bar and club)",
          "staff_per_100": "One extra door supervisor per 100 guests"}


def label(term: str) -> str:
    if term.startswith("C(kind"):
        return sim.KIND_LABELS[term.split("[T.")[1][:-1]] + " (vs dinner)"
    if term.startswith("C(package"):
        return sim.PACKAGE_LABELS[term.split("[T.")[1][:-1]] + " (vs cash bar)"
    return LABELS.get(term, term)


def counts(bookings: pd.DataFrame, reports: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Serious, ejection and total counts per booking from classified reports."""
    r = reports.assign(serious=reports.predicted_type.isin(classify.SERIOUS_TYPES).astype(int),
                       ejection=(reports.predicted_type == "ejection").astype(int))
    c = r.groupby("booking_id").agg(**{f"{prefix}_all": ("predicted_type", "size"),
                                       f"{prefix}_serious": ("serious", "sum"),
                                       f"{prefix}_ejection": ("ejection", "sum")})
    out = bookings.merge(c, on="booking_id", how="left")
    out["high_risk_booked"] = out.high_risk * (1 - out.walk_in)
    out["high_risk_walk_in"] = out.high_risk * out.walk_in
    cols = [f"{prefix}_all", f"{prefix}_serious", f"{prefix}_ejection"]
    out[cols] = out[cols].fillna(0).astype(int)
    return out


def link_log(log: pd.DataFrame, bookings: pd.DataFrame) -> tuple:
    """Link each written report to its booking by date and room. Reports that
    do not say which room cannot be linked and are counted, then left out."""
    key = bookings[["booking_id", "date", "room"]]
    named = log[log.room.fillna("") != ""].drop(columns="booking_id", errors="ignore")
    linked = named.merge(key, on=["date", "room"], how="inner")
    return linked, int((log.room.fillna("") == "").sum())


def fit(df: pd.DataFrame, outcome: str, rhs: str = RHS):
    # leave out plain flags that never change in this data (for example no
    # booked room on an Old Firm night in a short sample)
    rhs = " + ".join(t for t in rhs.split(" + ") if t not in df or df[t].nunique() > 1)
    model = smf.glm(f"{outcome} ~ {rhs}", data=df, family=sm.families.Poisson(),
                    offset=np.log(df.guests))
    groups = pd.factorize(df.week)[0]
    return model.fit(scale="X2", cov_type="cluster", cov_kwds={"groups": groups})


def table(result) -> pd.DataFrame:
    ci = result.conf_int()
    keep = [t for t in result.params.index if t != "Intercept" and not t.startswith("C(head_doorman")]
    t = pd.DataFrame({"rate_ratio": np.exp(result.params[keep]), "ci_low": np.exp(ci.loc[keep, 0]),
                      "ci_high": np.exp(ci.loc[keep, 1]), "p_value": result.pvalues[keep]})
    t.index = [label(i) for i in t.index]
    return t


# ---------------------------------------------------------------------------
# The truth, worked out from the simulation by counterfactuals

def _ratio(b: pd.DataFrame, rows, change: dict, types: set, drop: tuple = ()) -> float:
    sub = b.loc[rows]
    actual = sim.expected_counts(sub)[list(types)].sum().sum()
    cf = sub.copy()
    for col, val in change.items():
        cf[col] = val(cf) if callable(val) else val
    base = sim.expected_counts(cf, drop=drop)[list(types)].sum().sum()
    return float(actual / base)


def truth(b: pd.DataFrame, types: set = sim.SERIOUS_TYPES) -> dict:
    """True rate ratios on all incidents of the given types, recorded or not."""
    out = {}
    for k in sim.KINDS[1:]:
        if k in ("club_night", "bar"):
            continue  # walk in rooms differ from dinners in too many ways to read as one number
        out[label(f"C(kind, Treatment('corporate_dinner'))[T.{k}]")] = _ratio(
            b, b.kind == k, {"kind": "corporate_dinner"}, types)
    for p in ("drinks_package", "open_bar"):
        out[label(f"C(package, Treatment('cash_bar'))[T.{p}]")] = _ratio(
            b, b.package == p, {"package": "cash_bar"}, types)
    out[LABELS["finish_late"]] = _ratio(b, b.finish_late >= 1, {"finish_late": lambda d: d.finish_late - 1}, types)
    out[LABELS["salary_payday"]] = _ratio(b, b.salary_payday == 1, {}, types, drop=("_c_salary",))
    out[LABELS["loan_weekend"]] = _ratio(b, b.loan_weekend == 1, {}, types, drop=("_c_loan",))
    out[LABELS["staff_per_100"]] = _ratio(b, b.index, {"staff_per_100": lambda d: d.staff_per_100 - 1}, types)
    # Old Firm nights are left out of the truth table: most are Sundays, when few
    # rooms are booked, so there are too few booked Old Firm nights to estimate
    return out


# ---------------------------------------------------------------------------
# The checks

def effects_check(df: pd.DataFrame, b_truth: pd.DataFrame) -> pd.DataFrame:
    """Serious incidents: the truth, a perfect log, the real log, and the real
    log with the head doorman in the model."""
    true = truth(b_truth)
    fits = {"Everything that happened": fit(df, "all_serious"),
            "Written log": fit(df, "log_serious"),
            "Written log, head doorman in the model": fit(df, "log_serious", RHS + DOORMAN)}
    out = pd.DataFrame({"truth": pd.Series(true)})
    for name, f in fits.items():
        t = table(f)
        out[name] = t.rate_ratio
        out[name + " low"] = t.ci_low
        out[name + " high"] = t.ci_high
    out.attrs["dispersion"] = {k: float(f.scale) for k, f in fits.items()}
    return out.loc[[i for i in out.index if i in true]]


def recording_check(df: pd.DataFrame, inc: pd.DataFrame) -> dict:
    """How much of what happens reaches the log, by type, by head doorman and on busy nights."""
    inc = inc.merge(df[["booking_id", "head_doorman", "venue_guests"]], on="booking_id")
    by_type = inc.groupby("severity").recorded.agg(["size", "mean"])
    by_doorman = inc[inc.severity == "violence_minor"].groupby("head_doorman").recorded.mean()
    busy = inc.assign(busy=inc.venue_guests > sim.BUSY_GUESTS).groupby("busy").recorded.mean()
    # The pattern of what gets written down distorts the "all incidents" count:
    # compare the open bar effect on every incident with the one the log shows
    all_fit = table(fit(df, "all_all")).rate_ratio
    log_fit = table(fit(df, "log_all")).rate_ratio
    return dict(overall=float(inc.recorded.mean()), by_type=by_type, by_doorman=by_doorman,
                busy=busy, all_incidents=all_fit, log_incidents=log_fit)


def clicker_check(df: pd.DataFrame, clicks: pd.DataFrame, inc: pd.DataFrame) -> dict:
    """How much the log misses, and Test 4 with clicks in place of written ejections."""
    c = df.merge(clicks[["booking_id", "clicks"]], on="booking_id", how="inner")
    used = c.dropna(subset=["clicks"]).copy()
    put_out = inc[inc.true_type.isin(sim.CLICKER_TYPES)].groupby("booking_id").size()
    used["true_put_out"] = used.booking_id.map(put_out).fillna(0)
    logged = used.log_ejection.sum()
    out = dict(nights=len(c), used=len(used), clicks=int(used.clicks.sum()),
               true_put_out=int(used.true_put_out.sum()), logged_ejections=int(logged),
               logged_serious=int(used.log_serious.sum()))

    def test4(data, eject_col):
        long = pd.concat([data.assign(kind2="ejection", n=data[eject_col]),
                          data.assign(kind2="serious", n=data.log_serious)], ignore_index=True)
        rhs = ("C(kind) + C(package) + finish_late + saturday + staff_per_100")
        f = fit(long, "n", f"C(kind2) * ({rhs})")
        gap = "C(kind2)[T.serious]:staff_per_100"
        lo, hi = f.conf_int().loc[gap]
        return dict(gap=float(np.exp(f.params[gap])), low=float(np.exp(lo)), high=float(np.exp(hi)),
                    p=float(f.pvalues[gap]))

    out["test4_pilot"] = test4(used.assign(clicks=used.clicks.astype(int)), "clicks")
    # What two full years of clicks would give: the clicker as if it had run from the start
    full = df.copy()
    full["clicks"] = full.booking_id.map(put_out).fillna(0).astype(int)
    out["test4_two_years"] = test4(full, "clicks")
    out["test4_log"] = test4(df, "log_ejection")
    return out


RISK_RHS = ("C(kind, Treatment('corporate_dinner')) + C(package, Treatment('cash_bar')) + finish_late"
            " + saturday + high_risk_booked + high_risk_walk_in + staff_per_100")


def top_share(serious, score) -> float:
    """Share of serious incidents in the fifth of bookings ranked highest by score."""
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    serious = np.asarray(serious)
    return float(serious[order[:round(len(order) / 5)]].sum() / serious.sum())


def risk_score(df: pd.DataFrame) -> dict:
    """Train on year one, score year two, and check the ranking holds up."""
    train, test = df[df.date < "2026-01-01"], df[df.date >= "2026-01-01"].copy()
    test = test[test.kind.isin(train.kind) & test.package.isin(train.package)]  # a type never seen cannot be scored
    f = fit(train, "log_serious", RISK_RHS)
    test["expected"] = f.predict(test, offset=np.log(test.guests))
    booked = test[test.walk_in == 0].copy()
    booked["band"] = pd.qcut(booked.expected.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    bands = booked.groupby("band", observed=True).agg(bookings=("booking_id", "size"),
                                                       predicted=("expected", "sum"),
                                                       recorded=("log_serious", "sum"))
    top = booked[booked.band == 5]
    share_top = float(top.log_serious.sum() / booked.log_serious.sum())
    corr = float(np.corrcoef(booked.expected, booked.all_serious)[0, 1])
    return dict(fit=f, bands=bands, share_top=share_top, corr=corr, n_test=len(booked),
                share_guests=top_share(booked.log_serious, booked.guests))


# Share of the serious incidents in the simulated log that are kept for training
LOG_SIZES = (1.0, 0.3, 0.1)


def score_comparison_one(seed: int) -> list:
    """One simulated dataset: the risk score against ranking by guest count, and
    against the true risk, which no real score could beat on average. The score
    is trained on the first year with some serious incidents dropped at random
    (a quieter venue), and every ranking is judged on the full second year log."""
    b, inc, log, _ = simulate(seed)
    df, _, _ = build(b, inc, log)
    true = pd.Series(sim.expected_counts(b)[list(sim.SERIOUS_TYPES)].sum(axis=1).values, index=b.booking_id)
    year_one = df[df.date < "2026-01-01"]
    test = df[(df.date >= "2026-01-01") & (df.walk_in == 0)]
    test = test[test.kind.isin(year_one.kind) & test.package.isin(year_one.package)]
    rows = []
    for size in LOG_SIZES:
        rng = np.random.default_rng([seed, int(size * 10)])
        train = year_one.assign(log_serious=rng.binomial(year_one.log_serious, size))
        score = fit(train, "log_serious", RISK_RHS).predict(test, offset=np.log(test.guests))
        rows.append(dict(sim=seed, log_size=size, train_serious=int(train.log_serious.sum()),
                         risk_score=top_share(test.log_serious, score),
                         guest_count=top_share(test.log_serious, test.guests),
                         true_risk=top_share(test.log_serious, test.booking_id.map(true))))
    return rows


def score_comparison(n_sims: int = 200, first_seed: int = 5000, workers: int = 4) -> pd.DataFrame:
    """score_comparison_one on many simulated datasets, a few at a time."""
    with ProcessPoolExecutor(workers) as pool:
        rows = pool.map(score_comparison_one, range(first_seed, first_seed + n_sims), chunksize=5)
        return pd.DataFrame([r for part in rows for r in part])


EXAMPLES = [
    dict(name="Wedding, 220 guests, drinks package, finishes 1am", kind="wedding", package="drinks_package",
         guests=220, finish_late=1),
    dict(name="Wedding, 220 guests, open bar, finishes 2am", kind="wedding", package="open_bar",
         guests=220, finish_late=2),
    dict(name="Works night out, 120 guests, open bar, finishes 2am", kind="works_night_out",
         package="open_bar", guests=120, finish_late=2),
    dict(name="Birthday party, 90 guests, cash bar, finishes 1am", kind="birthday", package="cash_bar",
         guests=90, finish_late=1),
    dict(name="Corporate dinner, 150 guests, drinks package, finishes midnight", kind="corporate_dinner",
         package="drinks_package", guests=150, finish_late=0),
    dict(name="Graduation ball, 350 guests, drinks package, finishes 2am", kind="ball",
         package="drinks_package", guests=350, finish_late=2),
]


def staffing_advice(f, target: float = 0.3) -> pd.DataFrame:
    """Door staff needed to bring the expected number of written serious
    incidents down to `target` per booking, using the staffing effect from the
    model. Saturdays, no Old Firm game, and at least one supervisor."""
    b = f.params["staff_per_100"]
    rows = []
    for ex in EXAMPLES:
        row = pd.DataFrame([dict(ex, saturday=1, high_risk_booked=0, high_risk_walk_in=0, staff_per_100=1.0)])
        at_one = float(f.predict(row, offset=np.log(row.guests))[0])
        # expected = at_one * exp(b * (ratio - 1)); solve for the ratio that gives the target
        ratio = max(1.0, 1 + np.log(target / at_one) / b) if b < 0 else 1.0
        staff = int(np.ceil(ratio * ex["guests"] / 100))
        rows.append(dict(booking=ex["name"], expected_at_1_per_100=at_one,
                         staff_per_100=ratio, door_staff=max(staff, 1)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Repeat the whole thing on many simulated datasets

def simulate(seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    b = sim.make_bookings(rng)
    inc = sim.make_incidents(rng, b)
    return b, inc, sim.incident_log(rng, inc), sim.make_clicker(rng, b, inc)


def build(b: pd.DataFrame, inc: pd.DataFrame, log: pd.DataFrame) -> tuple:
    """Booking counts from every incident and from the written log."""
    bookings = b.drop(columns=[c for c in b if c.startswith("_")])
    linked, unlinked = link_log(log.fillna({"room": ""}), bookings)
    linked = classify.classify(linked)
    df = counts(bookings, classify.classify(inc), "all")
    return counts(df, linked, "log"), linked, unlinked


def repeat_check(n_sims: int = 100, first_seed: int = 5000) -> tuple:
    """Bias and interval coverage for serious incidents, from every incident and
    from the written log, plus how often Test 4 finds prevention and how much
    of the risk sits in the top fifth of bookings."""
    rows, t4 = [], []
    for s in range(first_seed, first_seed + n_sims):
        b, inc, log, clicks = simulate(s)
        df, _, _ = build(b, inc, log)
        true = truth(b)
        for name, outcome, rhs in [("Everything that happened", "all_serious", RHS),
                                   ("Written log", "log_serious", RHS + DOORMAN)]:
            t = table(fit(df, outcome, rhs))
            for effect, tv in true.items():
                r = t.loc[effect]
                rows.append(dict(sim=s, data=name, effect=effect, truth=tv, estimate=r.rate_ratio,
                                 covered=int(r.ci_low <= tv <= r.ci_high), found=int(r.p_value < 0.05)))
        c = clicker_check(df, clicks, inc)
        r = risk_score(df)
        t4.append(dict(sim=s, log=int(c["test4_log"]["p"] < 0.05 and c["test4_log"]["gap"] < 1),
                       pilot=int(c["test4_pilot"]["p"] < 0.05 and c["test4_pilot"]["gap"] < 1),
                       two_years=int(c["test4_two_years"]["p"] < 0.05 and c["test4_two_years"]["gap"] < 1),
                       log_share=c["logged_ejections"] / c["true_put_out"],
                       top_fifth=r["share_top"]))
    rows, t4 = pd.DataFrame(rows), pd.DataFrame(t4)
    summary = rows.groupby(["effect", "data"]).agg(
        truth=("truth", "mean"), mean_estimate=("estimate", lambda x: float(np.exp(np.log(x).mean()))),
        coverage=("covered", "mean"), found=("found", "mean")).reset_index()
    return summary, t4


# ---------------------------------------------------------------------------
# Is it the write up? Same incidents, only the recording changes

RECORDING = {
    "Everything written down": {k: 1.0 for k in sim.RECORD_PROB},
    "Every fight written down, big or small": dict(sim.RECORD_PROB, violence_minor=0.97),
    "As simulated (only big things written down)": dict(sim.RECORD_PROB),
    "Only big fights and weapons written down": dict(
        {k: 0.05 for k in sim.RECORD_PROB}, violence_major=0.97, weapon=0.97, harassment=0.5),
}


def rerecord(rng, b: pd.DataFrame, inc: pd.DataFrame, probs: dict) -> pd.DataFrame:
    """Redraw which incidents get written down under different recording
    chances, keeping the incidents themselves exactly the same. Head doormen
    and busy nights still matter, unless everything is written down."""
    x = inc.merge(b[["booking_id", "_doorman", "venue_guests"]], on="booking_id")
    p = x.severity.map(probs).astype(float)
    if (p < 1).any():
        z = (np.log(p / (1 - p)) + x._doorman + sim.BUSY_EFFECT * (x.venue_guests > sim.BUSY_GUESTS))
        p = 1 / (1 + np.exp(-z))
    out = inc.copy()
    out["recorded"] = (rng.random(len(out)) < p.values).astype(int)
    return out


def recording_scenarios(n_sims: int = 200, first_seed: int = 5000) -> pd.DataFrame:
    """The staffing effect on serious incidents from the written log, when only
    the recording changes."""
    rows = []
    staff = LABELS["staff_per_100"]
    for s in range(first_seed, first_seed + n_sims):
        rng = np.random.default_rng(s)
        b = sim.make_bookings(rng)
        inc = sim.make_incidents(rng, b)
        bookings = b.drop(columns=[c for c in b if c.startswith("_")])
        true = truth(b)[staff]
        for name, probs in RECORDING.items():
            r = np.random.default_rng([s, len(name)])
            log = sim.incident_log(r, rerecord(r, b, inc, probs))
            linked, _ = link_log(log, bookings)
            df = counts(bookings, classify.classify(linked), "log")
            t = table(fit(df, "log_serious", RHS + DOORMAN)).loc[staff]
            rows.append(dict(sim=s, scenario=name, truth=true, serious=int(df.log_serious.sum()),
                             estimate=t.rate_ratio, low=t.ci_low, high=t.ci_high,
                             found=int(t.p_value < 0.05 and t.rate_ratio < 1),
                             covered=int(t.ci_low <= true <= t.ci_high)))
    rows = pd.DataFrame(rows)
    order = list(RECORDING)
    summary = rows.groupby("scenario").agg(
        serious_written=("serious", "mean"),
        estimate=("estimate", lambda x: float(np.exp(np.log(x).mean()))),
        width=("high", "size"), found=("found", "mean"), coverage=("covered", "mean"), truth=("truth", "mean"))
    summary["width"] = rows.assign(w=rows.high / rows.low).groupby("scenario").w.median()
    return summary.loc[order]
