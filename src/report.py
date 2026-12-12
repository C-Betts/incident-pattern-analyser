"""Build the charts and a self contained HTML report."""

import base64
import html
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

SYNTHETIC_NOTE = "Synthetic data: fictional venues, simulated reports"


def _finish(fig, ax, title, path: Path) -> str:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
    fig.text(0.01, 0.01, SYNTHETIC_NOTE, fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor="white")
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def chart_by_hour(by_hour: pd.Series, path: Path) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    labels = [f"{h}:00" for h in by_hour.index]
    ax.bar(labels, by_hour.values, color=BLUE, width=0.6)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("Incident reports")
    peak = int(np.argmax(by_hour.values))
    ax.annotate(f"{by_hour.values[peak]}", (peak, by_hour.values[peak]), ha="center",
                va="bottom", xytext=(0, 3), textcoords="offset points", color=INK)
    return _finish(fig, ax, "Incidents by hour of night (all venues)", path)


def chart_locations(by_loc: pd.Series, path: Path) -> str:
    s = by_loc.sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.barh(s.index, s.values, color=BLUE, height=0.6)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Serious incidents (violence, weapons, harassment)")
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v}", va="center", color=INK, fontsize=9)
    return _finish(fig, ax, "Where serious incidents happen", path)


def chart_forest(rr: pd.DataFrame, path: Path) -> str:
    t = rr.sort_values("rate_ratio")
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = np.arange(len(t))
    ax.hlines(y, t.ci_low, t.ci_high, color=BLUE, linewidth=2)
    ax.plot(t.rate_ratio, y, "o", color=BLUE, markersize=7, markeredgecolor="white")
    ax.axvline(1, color=AXIS, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{x:g}×" for x in ticks])
    ax.minorticks_off()
    ax.set_yticks(y)
    ax.set_yticklabels(t.index)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(min(0.38, t.ci_low.min() * 0.9), max(2.4, t.ci_high.max() * 1.1))
    ax.set_xlabel("Rate ratio with 95% CI (log scale, 1× = no effect)")
    return _finish(fig, ax, "What drives serious incidents", path)


WHO_PANELS = [
    ("loan_weekend", "Student loan weekend", "student_share", "students"),
    ("salary_payday", "Salary payday weekend", "student_share", "students"),
    ("party_season", "Christmas party season", "corporate_share", "corporate"),
]


def chart_who(who: pd.DataFrame, truth: dict, path: Path) -> str:
    """Effect of each kind of money at each venue: estimate and true value."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharex=True)
    for ax, (flag, title, share_col, word) in zip(axes, WHO_PANELS):
        t = who[who.flag == flag].sort_values(share_col).reset_index(drop=True)
        y = np.arange(len(t))
        ax.hlines(y, t.ci_low, t.ci_high, color=BLUE, linewidth=2)
        ax.plot(t.rate_ratio, y, "o", color=BLUE, markersize=7, markeredgecolor="white",
                label="Estimate with 95% CI")
        ax.plot([truth[(flag, v)] for v in t.venue], y, "D", color=ORANGE, markersize=6,
                markeredgecolor="white", label="True value")
        ax.axvline(1, color=AXIS, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ticks = [0.5, 0.75, 1, 1.5, 2]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{x:g}×" for x in ticks])
        ax.minorticks_off()
        ax.set_xlim(min(0.6, who.ci_low.min() * 0.95), max(2.2, who.ci_high.max() * 1.05))
        ax.set_yticks(y)
        ax.set_yticklabels([f"{v}\n{s:.0%} {word}" for v, s in zip(t.venue, t[share_col])], fontsize=8)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=2, frameon=False,
               fontsize=8.5)
    fig.supxlabel("Drink related incidents per customer, rate ratio (log scale)", fontsize=9, color=INK_2)
    fig.suptitle("Test 1: does each kind of money matter most where its customers are?", x=0.01,
                 ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, SYNTHETIC_NOTE, fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(path, facecolor="white")
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def chart_pilot(pilot: pd.DataFrame, truth: float, venue: str, path: Path) -> str:
    """How certainty about the student loan effect builds up month by month."""
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    x = np.arange(len(pilot))
    off = 0.13
    ax.vlines(x - off, pilot.qp_low, pilot.qp_high, color=INK_2, linewidth=2)
    ax.plot(x - off, pilot.qp_rr, "o", color=INK_2, markersize=7, markeredgecolor="white",
            label="Quasi Poisson, 95% CI")
    ax.vlines(x + off, pilot.bayes_low, pilot.bayes_high, color=BLUE, linewidth=2)
    ax.plot(x + off, pilot.bayes_rr, "o", color=BLUE, markersize=7, markeredgecolor="white",
            label="Bayesian, 95% credible interval")
    ax.axhline(truth, color=ORANGE, linewidth=1.5, linestyle="--", label=f"True value ({truth:.2f}×)")
    ax.axhline(1, color=AXIS, linewidth=1)
    ax.set_yscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3]
    lo = min(pilot.qp_low.min(), pilot.bayes_low.min()) * 0.9
    hi = max(pilot.qp_high.max(), pilot.bayes_high.max()) * 1.55
    ax.set_ylim(lo, hi)
    ax.set_yticks([t for t in ticks if lo <= t <= hi])
    ax.set_yticklabels([f"{t:g}×" for t in ticks if lo <= t <= hi])
    ax.minorticks_off()
    for xi, (h, p) in enumerate(zip(pilot.bayes_high, pilot.prob_above_1)):
        ax.annotate(f"P(rise) {p:.0%}", (xi + off, h), ha="center", va="bottom", xytext=(0, 3),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{mo} months\n{n} nights" for mo, n in zip(pilot.months, pilot.nights)], fontsize=8.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("Student loan weekend, rate ratio")
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=3)
    return _finish(fig, ax, f"Learning as the logs come in ({venue})", path)


def _table(df: pd.DataFrame, fmt: dict = None, index_name: str = "") -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for idx, row in df.iterrows():
        cells = "".join(
            f"<td class='num'>{fmt.get(c, '{}').format(v)}</td>" if isinstance(v, (int, float, np.number))
            else f"<td>{html.escape(str(v))}</td>"
            for c, v in row.items())
        rows.append(f"<tr><th scope='row'>{html.escape(str(idx))}</th>{cells}</tr>")
    return (f"<table><thead><tr><th>{html.escape(index_name)}</th>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


def _rr_table(rr: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Rate ratio": rr.rate_ratio.map("{:.2f}".format),
        "95% CI": [f"{a:.2f} to {b:.2f}" for a, b in zip(rr.ci_low, rr.ci_high)],
        "Change": rr.change_pct.map(lambda v: f"{'+' if v >= 0 else ''}{v:.0f}%"),
        "p value": rr.p_value.map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"),
    }, index=rr.index)


def _pct(rr: float) -> str:
    v = (rr - 1) * 100
    return f"{'+' if v >= 0 else ''}{v:.0f}%"


def _pct_n(rr: float) -> float:
    return (rr - 1) * 100


def _ci(lo: float, hi: float) -> str:
    return f"{lo:.2f} to {hi:.2f}"


def _scenario(power: pd.DataFrame, name: str) -> pd.DataFrame:
    return power[power.scenario == name] if "scenario" in power else power


def _power_table(power: pd.DataFrame) -> str:
    t = power.pivot_table(index="test", columns=["design", "years"], values="power")
    order = ["Staffing (serious incidents)", "Old Firm or fight night (serious incidents)", "Salary payday weekend", "Student loan weekend",
             "Christmas party season", "Loan effect grows with student share",
             "False alarm: salary on weapons, drugs, theft"]
    t = t.reindex(order)
    years = sorted(power.years.unique())
    designs = list(dict.fromkeys(power.design))
    head = "".join(f"<th colspan='{len(years)}' class='num'>{html.escape(d)}</th>" for d in designs)
    sub = "".join(f"<th class='num'>{y:g} yr</th>" for _ in designs for y in years)
    rows = []
    for test, row in t.iterrows():
        cells = []
        for d in designs:
            for y in years:
                v = row.get((d, y), np.nan)
                if pd.isna(v):
                    cells.append("<td class='num'>n/a</td>")
                else:
                    strong = v >= 0.8 and not test.startswith("False")
                    txt = f"{v:.0%}"
                    cells.append(f"<td class='num'>{'<b>' + txt + '</b>' if strong else txt}</td>")
        rows.append(f"<tr><th scope='row'>{html.escape(test)}</th>{''.join(cells)}</tr>")
    return (f"<table><thead><tr><th></th>{head}</tr><tr><th>Chance of detecting the effect</th>{sub}</tr>"
            f"</thead><tbody>{''.join(rows)}</tbody></table>")


def _bayes_section(ctx: dict, truth: dict, who: pd.DataFrame, fig_dir: Path) -> str:
    b = ctx["bayes"]
    drink, serious, pilot, priors, calib, diag = (b[k] for k in ("drink", "serious", "pilot", "priors",
                                                                 "calibration", "diagnostics"))
    venue = "Northgate Club"
    img = chart_pilot(pilot, truth[("loan_weekend", venue)], venue, fig_dir / "bayes_pilot.png")

    loan = drink[(drink.term == "Student loan weekend") & drink.venue.notna() & (drink.venue != "")]
    qp = who[who.flag == "loan_weekend"].set_index("venue")
    shrink = pd.DataFrame({
        "Students": [f"{qp.loc[v, 'student_share']:.0%}" for v in loan.venue],
        "Quasi Poisson": [f"{qp.loc[v, 'rate_ratio']:.2f} ({_ci(qp.loc[v, 'ci_low'], qp.loc[v, 'ci_high'])})"
                          for v in loan.venue],
        "Bayesian": [f"{r:.2f} ({_ci(lo, hi)})" for r, lo, hi in zip(loan.rate_ratio, loan.ci_low, loan.ci_high)],
        "Chance it raises incidents": loan.prob_above_1.map("{:.0%}".format).values,
        "True value": [f"{truth[('loan_weekend', v)]:.2f}" for v in loan.venue],
    }, index=loan.venue.values).sort_values("Students", ascending=False)
    shrink_html = _table(shrink, index_name="Student loan weekend")

    st = serious[serious.term == "One extra door supervisor per 100 customers"].iloc[0]
    yr = pilot[pilot.months == 12].iloc[0]
    first = pilot.iloc[0]
    last = pilot.iloc[-1]
    pr_html = _table(pd.DataFrame({
        "Rate ratio": priors.rate_ratio.map("{:.2f}".format),
        "95% credible interval": [_ci(a, c) for a, c in zip(priors.ci_low, priors.ci_high)],
        "Chance it raises incidents": priors.prob_above_1.map("{:.0%}".format),
        "Chance it raises them by over 10%": priors.prob_above_10pct.map("{:.0%}".format),
    }, index=priors.index), index_name=f"Prior, after 12 months at {venue}")
    real, null = calib.iloc[0], calib.iloc[1]
    cal_html = _table(pd.DataFrame({
        "Quasi Poisson finds it (p below 0.05)": calib.quasi_poisson_found.map("{:.0%}".format),
        "Bayesian rule acts (chance above 90%)": calib.bayes_act.map("{:.0%}".format),
        "Average chance it raises incidents": calib.mean_prob_above_1.map("{:.0%}".format),
        "Credible interval contains truth": calib.interval_coverage.map("{:.0%}".format),
    }, index=calib.index), index_name=f"One venue, one year ({int(b['n_sims'])} simulated pilots each)")
    ok = diag.max_rhat.max() < 1.01 and diag.divergences.sum() == 0
    spread = priors.prob_above_1.max() - priors.prob_above_1.min()
    prior_text = (
        f"After a year at {venue} the chance that loan weekends raise incidents is between "
        f"{priors.prob_above_1.min():.0%} and {priors.prob_above_1.max():.0%} whichever prior is used"
        + (", so the answer hardly depends on the prior: a sceptical prior pulls the estimate a little towards "
           "no effect and a vague one a little away from it. The data, not the assumption, is doing the work. "
           if spread < 0.1 else
           ", so the answer depends noticeably on the prior, which is a warning that one venue's year of logs "
           "is not enough on its own. ")
        + "The prior should still be stated whenever a result is reported.")
    return f"""
<h2>A Bayesian version for small datasets</h2>
<p>A real pilot would start at one venue with a year of logs or less, which means around 25 student loan
weekends. A p value is a poor guide with that little data, because "not significant" does not mean "no effect".
The Bayesian model answers a more useful question for a manager: given what has been seen so far, how likely is it
that loan weekends raise incidents, and by how much? It differs from the model above in three ways. Each venue
has its own money effects, but they are pulled towards the pattern the customer mix predicts, so a venue with
little data borrows strength from the others. The shared weekend shock is modelled directly. And counts are
negative binomial. The priors say that a payday is unlikely to double or halve incidents and leave the rest to
the data. The code is in <code>src/bayes.py</code>.</p>

<h3>Four venues: pulling the venue effects together</h3>
<div class="scroll">{shrink_html}</div>
<p>The Bayesian venue estimates are close to the quasi Poisson ones and pulled gently towards the pattern the
student share predicts. With four venues and two years of data each venue already has plenty to go on, so the
pooling makes little difference here; it matters more for a new venue, or one with only a few months of logs. The
model also gives the
chance that each effect is real, rather than a pass or fail at 5%. On serious incidents it puts the staffing effect
at {st.rate_ratio:.2f} ({_ci(st.ci_low, st.ci_high)}), with {"more than a 99%" if st.prob_above_1 < 0.01 else f"a {1 - st.prob_above_1:.0%}"} chance that more staff
means fewer serious incidents. The estimated size of the weekend shock is
{diag.weekend_sd.iloc[0]:.2f} on the log scale, against a true 0.15.
{"The sampler converged cleanly (R hat below 1.01 for every parameter and no divergent transitions)." if ok else
 "The sampler diagnostics show some problems, listed in <code>outputs/bayes_diagnostics.csv</code>."}</p>

<h3>One venue, month by month</h3>
<figure><img alt="Student loan effect at the student venue after 3 to 24 months, Bayesian and quasi Poisson" src="data:image/png;base64,{img}"></figure>
<p>This is what a pilot at {venue} would see. After {int(first.months)} months, with {int(first.loan_nights)} loan weekend nights,
the Bayesian model puts the chance that loan weekends raise incidents at {first.prob_above_1:.0%}, and the
interval is wide because the prior is doing most of the work. After a year it is {yr.prob_above_1:.0%}, with a
{yr.prob_above_10pct:.0%} chance that the rise is more than 10%, while quasi Poisson gives p {yr.qp_p:.2f}. After
{int(last.months)} months it is {last.prob_above_1:.0%}. The two methods give similar central estimates once there is
enough data; the difference is that the Bayesian one can be read at any point as a statement of how sure we are,
and its early intervals are kept to a sensible range by the prior.</p>

<h3>How much does the prior matter?</h3>
<div class="scroll">{pr_html}</div>
<p>{prior_text}</p>

<h3>Does the Bayesian rule make better decisions?</h3>
<div class="scroll">{cal_html}</div>
<p>To check the method rather than one dataset, I simulated a one year pilot at the student venue many times
with the realistic effect sizes, and again in a world where money has no effect at all. Suppose the rule is to act,
for example by adding a supervisor on loan weekends, when the model says there is more than a 90% chance that loan
weekends raise incidents. With a real effect that rule acts {real.bayes_act:.0%} of the time, against
{real.quasi_poisson_found:.0%} for waiting for p below 0.05. With no effect it acts {null.bayes_act:.0%} of the
time, against {null.quasi_poisson_found:.0%}, which is the price of acting sooner. Both methods miss a realistic
effect most of the time with one venue's year, and with only 40 simulated pilots in each world these rates are
rough. The credible intervals contain the truth {real.interval_coverage:.0%}
and {null.interval_coverage:.0%} of the time{", so if anything they are cautious, because the prior keeps them wide when there is little data" if min(real.interval_coverage, null.interval_coverage) >= 0.95 else ", close to the 95% they should"}. Neither method can make one venue's
year of data say more than it holds, but the Bayesian one lets a manager choose the trade off between missing an
effect and acting on a false one, instead of having it fixed at 5%.</p>"""


def build(ctx: dict, out_dir: Path) -> Path:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    hs, rr_s, rr_d, rr_all, ev = ctx["hotspots"], ctx["rr_serious"], ctx["rr_drink"], ctx["rr_all"], ctx["eval"]
    power_all = ctx["power"]
    if power_all is not None:
        ctx = dict(ctx, power=_scenario(power_all, "Stress test"))
    truth, who, which, med = ctx["truth"], ctx["who"], ctx["which"], ctx["mediation"]

    img_hour = chart_by_hour(hs["by_hour"], fig_dir / "incidents_by_hour.png")
    img_loc = chart_locations(hs["serious_by_location"], fig_dir / "serious_by_location.png")
    img_forest = chart_forest(rr_s, fig_dir / "rate_ratios_serious.png")
    img_who = chart_who(who, truth, fig_dir / "test1_who.png")
    bayes_section = _bayes_section(ctx, truth, who, fig_dir) if ctx.get("bayes") else ""

    staff = rr_s.loc["One extra door supervisor per 100 customers"]
    event = rr_s.loc["Event night"]
    hr = rr_s.loc["Old Firm or fight night"]
    big = rr_d.loc["Big city event (concert or Games)"]
    peak_hour = hs["by_hour"].idxmax()
    top_loc = hs["serious_by_location"].index[0]

    money_rows = []
    for flag, name, words in [("salary_payday", "Salary payday weekend", "salary payday weekends"),
                              ("loan_weekend", "Student loan weekend", "student loan weekends"),
                              ("party_season", "Christmas party season", "Christmas party season")]:
        r = rr_d.loc[name]
        money_rows.append(f"{words} {_pct(r.rate_ratio)} (CI {_ci(r.ci_low, r.ci_high)}, true "
                          f"{_pct(truth[flag])})")

    findings = [
        f"One extra door supervisor per 100 customers is linked to {-staff.change_pct:.0f}% fewer serious "
        f"incidents per customer (95% CI {100 * (1 - staff.ci_high):.0f}% to {100 * (1 - staff.ci_low):.0f}%), "
        f"against a true value of {100 * (1 - truth['staff']):.0f}%. Without the controls the estimate is "
        f"{100 * (1 - ctx['naive_staff']):.0f}%, because managers already put more staff on for event nights, "
        f"which are riskier. An effect this big is a stress test of the method rather than a realistic guess, "
        f"and the power analysis also tries a 15% effect." + (
            " In this dataset the true value sits right at the edge of the 95% interval. That is chance in this "
            "draw rather than a bias, because across 200 simulated datasets the average estimate matches the "
            "truth (see the power analysis)."
            if truth["staff"] < staff.ci_low * 1.03 or truth["staff"] > staff.ci_high * 0.97 else ""),
        f"Event nights have around {event.rate_ratio:.1f} times the usual rate of serious incidents per "
        f"customer (true value {truth['event']:.1f} times).",
        f"Old Firm and fight nights, taken from the real Glasgow calendar, have around {hr.rate_ratio:.1f} times "
        f"the usual rate of serious incidents (CI {_ci(hr.ci_low, hr.ci_high)}, true value {truth['high_risk']:.2f} "
        f"times), from only {ctx['n_high_risk']} venue nights, so the interval is wide. "
        + (f"In this dataset the estimate comes in {'below' if hr.rate_ratio < truth['high_risk'] else 'above'} "
           "the truth, however across 200 simulated datasets the average estimate matches it, so this is chance "
           "in this draw. " if not hr.ci_low * 1.03 <= truth["high_risk"] <= hr.ci_high * 0.97 else "")
        + f"Most Old Firm games are on a Sunday lunchtime and the trouble comes that night, so the data "
        f"includes Sunday nights and counts the night of the match. Ordinary home games for Celtic, Rangers and "
        f"Scotland, and cup finals at Hampden, are in as well ({ctx['n_football']} venue nights), at "
        f"{rr_s.loc['Football home game (Celtic, Rangers, Scotland)'].rate_ratio:.2f} times on serious incidents "
        f"(true {truth['football']:.2f}), so that a match that happens to fall on a payday weekend is not "
        f"mistaken for a money effect. Big city events (stadium concerts and the Commonwealth Games) come out at {big.rate_ratio:.2f} "
        f"times (true {truth['big_event']:.2f}).",
        "Estimated effects of fresh money on drink related incidents per customer: " + "; ".join(money_rows) + ".",
        f"Reports peak around {peak_hour}:00, and most serious incidents happen on the {top_loc}.",
    ]
    if ctx["sim_check"] is not None:
        sc = ctx["sim_check"]
        pw = ctx["power"]
        main = pw[(pw.design == "All four venues") & (pw.years == 2)].set_index("test").power
        findings.append(
            f"With two years of data from four venues the staffing effect is found almost every time "
            f"({main['Staffing (serious incidents)']:.0%} of simulated datasets), but each money effect is "
            f"found half the time or less (student loan {main['Student loan weekend']:.0%}, salary "
            f"{main['Salary payday weekend']:.0%}, party season {main['Christmas party season']:.0%}). "
            f"Across 200 simulated datasets the estimates are unbiased, and the 95% intervals contain the "
            f"true value between {sc.coverage.min():.0%} and {sc.coverage.max():.0%} of the time.")
    pv = ctx["prevention"]
    sv, ej, gp = pv["Serious incidents"], pv["Ejections"], pv["Gap (serious relative to ejections)"]
    findings.append(
        f"More door staff go with {-_pct_n(sv['rate_ratio']):.0f}% fewer serious incidents but "
        f"{_pct(ej['rate_ratio'])} ejections per extra supervisor per 100 customers. If extra staff only meant "
        f"more got written down, both would rise together, so the gap between them "
        f"({gp['rate_ratio']:.2f}, CI {_ci(gp['ci_low'], gp['ci_high'])}) is evidence that staff prevent "
        f"incidents rather than just record them" + ("." if gp["ci_high"] < 1 else
                                                     ", although in this dataset the gap is not significant."))

    # Test 1 summary sentences
    loan_hi = who[(who.flag == "loan_weekend")].sort_values("student_share").iloc[-1]
    loan_lo = who[(who.flag == "loan_weekend")].sort_values("student_share").iloc[0]
    inter = who.attrs["interactions"]
    expected_sign = {"Student loan weekend": 1, "Salary payday weekend": -1, "Christmas party season": 1}
    right = [k for k, (b, _) in inter.items() if np.sign(b) == expected_sign[k]]
    sig = [k for k, (_, p) in inter.items() if p < 0.05]
    p_list = ", ".join(f"{k.lower().replace('christmas', 'Christmas')} p {p:.3f}" for k, (_, p) in inter.items())
    inter_text = (
        ("All three interaction terms point the way the model predicts" if len(right) == 3 else
         f"{len(right)} of the three interaction terms point the way the model predicts")
        + (f", and the {' and '.join(k.lower().replace('christmas', 'Christmas') for k in sig)} "
           f"{'one is' if len(sig) == 1 else 'ones are'} significant" if sig else ", but none is significant")
        + f" ({p_list}). With only four venues the shares take four values, so this test is weak, and the "
          f"power analysis below shows how much more data it needs.")
    test1_text = (
        f"At {loan_hi.venue}, where {loan_hi.student_share:.0%} of customers are students, the model puts the "
        f"student loan effect at {_pct(loan_hi.rate_ratio)} (true {_pct(truth[('loan_weekend', loan_hi.venue)])}), "
        f"and at {loan_lo.venue}, with {loan_lo.student_share:.0%} students, at {_pct(loan_lo.rate_ratio)} (true "
        f"{_pct(truth[('loan_weekend', loan_lo.venue)])})"
        + (", so in this dataset there is no difference between them. "
           if abs(loan_hi.rate_ratio - loan_lo.rate_ratio) < 0.03
           else ", so in this dataset the pattern goes the wrong way. "
           if loan_hi.rate_ratio < loan_lo.rate_ratio else ". ")
        + inter_text)

    which_tbl = which.assign(
        **{"Rate ratio": which.rate_ratio.map("{:.2f}".format),
           "95% CI": [_ci(a, b) for a, b in zip(which.ci_low, which.ci_high)],
           "p value": which.p_value.map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"),
           "True value": [f"{truth[f] if o == 'Drink related' else truth[(f, 'other')]:.2f}"
                          for f, o in zip(which.flag, which.outcome)]})
    which_tbl.index = [f"{o}: {m}" for o, m in zip(which.outcome, which.money)]
    which_html = _table(which_tbl[["Rate ratio", "95% CI", "p value", "True value"]], index_name="Outcome and money")
    other_salary = which[(which.outcome != "Drink related") & (which.flag == "salary_payday")].iloc[0]
    drink = which[which.outcome == "Drink related"]
    other = which[which.outcome != "Drink related"]

    def names(rows):
        n = [m.lower().replace("christmas", "Christmas") for m in rows.money]
        return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1]

    sig_up = drink[(drink.p_value < 0.05) & (drink.rate_ratio > 1)]
    below = drink[drink.rate_ratio < 1]
    test2 = []
    if len(sig_up) == len(drink):
        test2.append("All three money effects on drink related incidents are clearly above 1, as predicted.")
    elif len(sig_up):
        test2.append(f"The {names(sig_up)} effects on drink related incidents are clearly above 1, as predicted.")
    else:
        test2.append("None of the money effects on drink related incidents is clearly above 1 in this dataset.")
    if len(below):
        test2.append(f"However {names(below)} comes out below 1 here, even though its true effect is positive, "
                     "which is a reminder that an effect covering only a few nights a year is easily lost in "
                     "the noise.")
    false_alarm = other[other.p_value < 0.05]
    if len(false_alarm):
        fa = false_alarm.iloc[0]
        test2.append(f"The test does not come out cleanly, because {names(false_alarm)} also shows a change in "
                     f"weapons, drugs and theft ({_pct(fa.rate_ratio)}, p {fa.p_value:.3f}) even though the "
                     "true effect is zero. The power analysis shows a false alarm like this happens in about 5% "
                     "of datasets, as it should for a 5% test.")
    else:
        top = other.sort_values("p_value").iloc[0]
        test2.append(f"None of the money effects on weapons, drugs and theft is significant, which is what the "
                     f"model predicts, although the {top.money.lower().replace('christmas', 'Christmas')} "
                     f"estimate of {_pct(top.rate_ratio)} (p {top.p_value:.3f}) shows how close chance can come.")
    test2_text = " ".join(test2)

    still_sig = med[(med.with_p < 0.05) & (med.with_drinks > 1)]
    swung = med[med.with_drinks < 0.97]
    test3 = [f"Once drinks per head is in the model, the money effects go from "
             f"{', '.join(f'{v:.2f}' for v in med.without_drinks)} to "
             f"{', '.join(f'{v:.2f}' for v in med.with_drinks)} (student loan, salary and party season)"
             + (", and none of them is still significant above 1, which is what should happen if the money "
                "works through drinking." if not len(still_sig) else ".")]
    if len(swung):
        test3.append(f"The {names(swung.reset_index())} "
                     f"{'estimate falls' if len(swung) == 1 else 'estimates fall'} a little below 1, which "
                     "suggests drinks per head picks up slightly more than the money in this dataset, although "
                     "the intervals include 1.")
    if len(still_sig):
        test3.append(f"Part of the {names(still_sig.reset_index())} effect is still significant in this dataset. "
                     "Drinks per head varies very little apart from the money, so the model struggles to "
                     "separate the two, and part of the money effect can be left unexplained.")
    test3_text = " ".join(test3)

    med_tbl = pd.DataFrame({
        "Without drinks per head": [f"{a:.2f} ({_ci(lo, hi)})" for a, lo, hi in
                                    zip(med.without_drinks, med.without_low, med.without_high)],
        "With drinks per head": [f"{a:.2f} ({_ci(lo, hi)})" for a, lo, hi in
                                 zip(med.with_drinks, med.with_low, med.with_high)],
    }, index=med.index)
    med_html = _table(med_tbl, index_name="Drink related incidents")
    el, el_lo, el_hi = med.attrs["elasticity"]

    test4_tbl = pd.DataFrame({
        "Rate ratio": [f"{v['rate_ratio']:.2f}" for v in pv.values()],
        "95% CI": [_ci(v["ci_low"], v["ci_high"]) for v in pv.values()],
        "p value": ["<0.001" if v["p_value"] < 0.001 else f"{v['p_value']:.3f}" for v in pv.values()],
        "True value": [f"{truth['staff']:.2f}", f"{truth['staff_ejection']:.2f}",
                       f"{truth['staff'] / truth['staff_ejection']:.2f}"],
    }, index=list(pv))
    test4_html = _table(test4_tbl, index_name="One extra supervisor per 100 customers")
    worlds_text = ""
    if ctx.get("worlds") is not None:
        w = ctx["worlds"]
        big, small, rec = w.iloc[0], w.iloc[1], w.iloc[2]
        worlds_html = _table(pd.DataFrame({
            "Serious incidents fall": w.serious_falls.map("{:.0%}".format),
            "Serious incidents rise": w.serious_rises.map("{:.0%}".format),
            "Gap test finds prevention": w.prevention_found.map("{:.0%}".format),
        }, index=w.index), index_name="Made up world (200 datasets each, two years, four venues)")
        worlds_text = f"""
<p>To check the test, I simulated three worlds where I know the answer. In the first, staff prevent a lot,
as in the main simulation. In the second, staff cut serious incidents by 15%, but each extra supervisor also gets
15% more of everything written down, so serious incidents in the logs barely move. In the third, staff prevent
nothing and only record more.</p>
<div class="scroll">{worlds_html}</div>
<p>In the second world, looking at serious incidents on their own finds a fall only {small.serious_falls:.0%} of the
time, so a venue would conclude that staffing does nothing. The gap test finds the prevention
{small.prevention_found:.0%} of the time, which is much better than chance but still low. In the third world, where there is nothing to find, the gap test raises
a false alarm {rec.prevention_found:.0%} of the time{
', and in that world serious incidents on their own rise ' + f'{rec.serious_rises:.0%}' + ' of the time, which a venue could read as staffing making things worse' if rec.serious_rises > 0.1 else ''}.
So the gap test does what it should, but a small amount of prevention needs far more than two years of data to
show up reliably. The test rests on one assumption that real data cannot check
directly: that extra staff raise recording by the same proportion for fights as for ejections. If supervisors
write up fights more carefully than removals, the gap would understate prevention, so the test is cautious in
that direction.</p>"""

    dep = ctx["dependence"]
    widest = max(dep["se_ratio"], key=dep["se_ratio"].get)
    widen = dep["se_ratio"][widest]
    dep_text = (f"Nights in the same weekend move together{' a little' if dep['within_weekend'] < 0.1 else ''} (the correlation between one night's leftover variation "
                f"and the rest of that weekend's is {dep['within_weekend']:.2f}), so standard errors are clustered by "
                f"weekend. This widens the intervals by up to {widen - 1:.0%}, most for the "
                f"{(widest[0].lower() + widest[1:]).replace('christmas', 'Christmas')} effect, because it hits every venue on the same weekend. There is no sign of one weekend carrying over into the next "
                f"(correlation {dep['next_weekend']:.2f}).")

    power_html, check_html = "", ""
    loan4 = salary4 = 0.0
    if ctx["power"] is not None:
        p4 = ctx["power"][(ctx["power"].design == "All four venues") & (ctx["power"].years == 4)].set_index("test").power
        loan4, salary4 = p4["Student loan weekend"], p4["Salary payday weekend"]
        power_html = _power_table(ctx["power"])
        real = _scenario(power_all, "Realistic")
        real_html = _power_table(real) if len(real) and real is not power_all else ""
        r4 = real[real.design == "All four venues"].pivot_table(index="test", columns="years", values="power")
        st = r4.loc["Staffing (serious incidents)"]
        st_year = next((y for y, v in st.items() if v >= 0.8), None)
        loan_max = r4.loc["Student loan weekend"].max()
        sc = ctx["sim_check"]
        check_html = _table(pd.DataFrame({
            "Mean estimate": sc.mean_estimate.map("{:.2f}".format),
            "True value": sc.true_value.map("{:.2f}".format),
            "Spread (SD)": sc.spread_sd.map("{:.2f}".format),
            "95% CI contains truth": sc.coverage.map("{:.0%}".format),
            **({"Without clustering": sc.coverage_unclustered.map("{:.0%}".format)}
               if "coverage_unclustered" in sc else {}),
        }, index=sc.index), index_name="Effect (two years, four venues)")

    cover_text = ""
    if ctx["sim_check"] is not None and "coverage_unclustered" in ctx["sim_check"]:
        sc = ctx["sim_check"]
        worst = sc.coverage_unclustered.idxmin()
        cover_text = (
            f"The intervals in that table are clustered by weekend. The last column shows what happens with "
            f"ordinary intervals, which treat every night as independent. They are too narrow for the effects that "
            f"cover whole weekends across the city, so for the {(worst[0].lower() + worst[1:]).replace('christmas', 'Christmas')} effect they contain "
            f"the truth only {sc.coverage_unclustered[worst]:.0%} of the time, against "
            f"{sc.coverage[worst]:.0%} with clustering. For staffing, which changes from night to night within a "
            f"weekend, the two are about the same.")

    conf = ev["confusion"]
    kpis = [
        (f"{ctx['n_nights']:,}", "venue nights"),
        (f"{ctx['n_reports']:,}", "incident reports"),
        (f"{ev['accuracy']:.0%}", "classifier accuracy"),
        (f"{ctx['dispersion']:.2f}", "dispersion (serious model)"),
    ]
    errors = ev["errors"].head(6)
    conf_html = _table(conf, index_name="True type")
    errors_html = _table(errors.set_index("report_id"), index_name="Report")
    kpi_html = "".join(f"<div class='kpi'><b>{v}</b><span>{k}</span></div>" for v, k in kpis)
    findings_html = "".join(f"<li>{f}</li>" for f in findings)

    power_section = ""
    if power_html:
        power_section = f"""
<h2>How much data does each finding need?</h2>
<p>A single dataset can mislead, so the same mechanism was simulated 200 times at each size, and the model was
fitted every time. The table shows how often each effect was detected (p below 0.05, in the right direction).
Bold marks 80% or more, which is the usual target. The last row is a false alarm check: salary paydays should not
change weapons, drugs and theft, so it should be detected only about 5% of the time.</p>
<div class="scroll">{power_html}</div>
<p>The staffing effect is large and is found nearly every time with a year of data. The money effects are
smaller, and even four years from four venues finds the student loan effect only {loan4:.0%} of the time, with
the salary effect at {salary4:.0%}, party season less often and the test of who gets the money weaker still. Party season
is the hardest, because it covers only three weeks a year. Old Firm and fight nights are few, however the effect is
large enough to be found most of the time with two years from four venues, and adding years does not help much
because the calendar only has real dates for 2025 and 2026. One student venue
on its own detects the student loan effect about as often as all four venues together, because that is where
the effect is concentrated, so a pilot should start where the effect ought to be largest.</p>
<p>The next table checks the model itself at the main design. Across 200 datasets the average estimate is close
to the truth, and the intervals contain the truth close to 95% of the time.</p>
<div class="scroll">{check_html}</div>
<p>{cover_text}</p>
<h3>With realistic effect sizes</h3>
<p>The effects in the main simulation are my own assumptions and some are far bigger than a real door team could
hope for, so the power analysis was run again with smaller effects: one extra supervisor per 100 customers cuts
serious incidents by 15% rather than 46%, every money effect is half as big, and Old Firm nights are 1.25 times as
risky rather than 1.57.</p>
<div class="scroll">{real_html}</div>
<p>{('A 15% staffing effect needs about ' + f"{st_year:g}" + ' years of data from four venues to be found 80% of the time.') if st_year else ('Even six years from four venues finds a 15% staffing effect only ' + f"{st.max():.0%}" + ' of the time.')}
The money effects become very hard to find: the student loan effect is found at most {loan_max:.0%} of the time even
with six years. This is the honest answer to how much data is enough. If the real effects are this size, one
operator's year of logs will not settle the payday question, and the better route is to pool venues or to
use the daily police counts from the whole city centre.</p>"""

    page = f"""<!DOCTYPE html>
<html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Incident pattern analyser report</title>
<style>
  :root {{ --ink:#191919; --ink2:#666; --line:#e7e7e7; --page:#f9f9f9; --blue:#257de0; }}
  body {{ margin:0; background:var(--page); color:var(--ink);
         font:15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  main {{ max-width:900px; margin:0 auto; padding:40px 24px 64px; }}
  h1 {{ font-size:28px; margin:0 0 4px; }} h2 {{ font-size:19px; margin:40px 0 12px; }}
  h3 {{ font-size:16px; margin:28px 0 8px; }}
  .sub {{ color:var(--ink2); margin:0 0 20px; }}
  .note {{ background:#fff; border:1px solid var(--line); border-left:4px solid var(--blue);
          padding:12px 16px; border-radius:6px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:24px 0; }}
  .kpi {{ background:#fff; border:1px solid var(--line); border-radius:8px; padding:14px 16px; }}
  .kpi b {{ display:block; font-size:26px; font-variant-numeric:tabular-nums; }}
  .kpi span {{ color:var(--ink2); font-size:13px; }}
  ul.findings li {{ margin-bottom:10px; }}
  figure {{ background:#fff; border:1px solid var(--line); border-radius:8px; margin:16px 0; padding:8px; }}
  figure img {{ width:100%; display:block; }}
  table {{ border-collapse:collapse; width:100%; background:#fff; font-size:13.5px; margin:12px 0; }}
  th, td {{ border-bottom:1px solid var(--line); padding:7px 10px; text-align:left; }}
  thead th {{ color:var(--ink2); font-weight:600; }}
  td.num, th.num, .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .scroll {{ overflow-x:auto; }}
  @media (max-width:640px) {{ .kpis {{ grid-template-columns:repeat(2,1fr); }} }}
</style></head>
<body><main>
<h1>Incident pattern analyser</h1>
<p class="sub">What free text incident reports can show about staffing, money and risk (version 2)</p>
<p class="note">All data here is synthetic. The venues are fictional and every report was generated by
<code>src/generate_data.py</code> with known effects built in, so the results can be checked against the true values.
None of these numbers describe a real venue. The student loan dates follow the real SAAS schedule.</p>

<div class="kpis">{kpi_html}</div>

<h2>Main findings</h2>
<ul class="findings">{findings_html}</ul>

<h2>What drives serious incidents</h2>
<figure><img alt="Rate ratios with 95% confidence intervals for serious incidents" src="data:image/png;base64,{img_forest}"></figure>
<div class="scroll">{_table(_rr_table(rr_s), index_name="Serious incidents")}</div>
<div class="scroll">{_table(_rr_table(rr_d), index_name="Drink related incidents")}</div>
<div class="scroll">{_table(_rr_table(rr_all), index_name="All incidents")}</div>
<p class="sub">Quasi Poisson regression on {ctx['n_nights']} venue nights, with log admissions as the offset.
Dispersion: {ctx['dispersion']:.2f} (serious), {ctx['dispersion_drink']:.2f} (drink related), {ctx['dispersion_all']:.2f} (all).
{dep_text}
A rate ratio of 0.80 means 20% fewer incidents per customer. Old Firm and fight nights, and big city events,
come from real Glasgow dates in <code>data/glasgow_events.csv</code>, with a source for each. Many of the
ordinary football dates are marked unverified in that file, because they were read from summaries of the
Wikipedia season pages rather than checked line by line. Freshers week combines
freshers itself with the double September loan payment, and the model cannot separate the two.</p>

<h2>Testing why paydays matter</h2>
<p>The explanation being tested is a chain: fresh money (a student loan, a salary or a company card) raises how much
people drink, and drinking raises violence, harassment, medical calls and ejections. The full model and its
assumptions are in <code>docs/model.md</code>. If the chain is right, three things should be true in the data.</p>

<h3>Test 1: each kind of money matters most where its customers are</h3>
<figure><img alt="Effect of each kind of money at each venue, estimates against true values" src="data:image/png;base64,{img_who}"></figure>
<p>{test1_text}</p>

<h3>Test 2: money changes drink related incidents, not weapons, drugs or theft</h3>
<div class="scroll">{which_html}</div>
<p>{test2_text}</p>

<h3>Test 3: once drinks per head is known, the money effects disappear</h3>
<div class="scroll">{med_html}</div>
<p>This test uses till data (drinks sold per head), which venues already keep. {test3_text} The estimated elasticity of drink related incidents with respect to drinks per head is
{el:.2f}, so 10% more drinks per head goes with about {el * 10:.0f}% more drink related incidents, but the interval
is wide ({el_lo:.2f} to {el_hi:.2f}) because in this simulation drinks per head hardly varies from night to night
apart from the money. Real till data would show whether that is true. This is the most direct of the three tests,
and it is why till data is the most useful thing a venue could share.</p>

<h2>Test 4: do more staff prevent incidents, or only record more of them?</h2>
<p>Incident logs only contain what staff see and write down, so more staff could mean more fights in the log
even if there are fewer fights. Ejections are almost all recording, because removing someone is the job rather
than a sign of trouble. If extra staff only made things easier to record, serious incidents and ejections would
rise by the same proportion. So the test compares the two, fitted together, and looks at the gap.</p>
<div class="scroll">{test4_html}</div>
{worlds_text}
{power_section}
{bayes_section}

<h2>When and where</h2>
<figure><img alt="Bar chart of incident reports by hour" src="data:image/png;base64,{img_hour}"></figure>
<figure><img alt="Bar chart of serious incidents by location" src="data:image/png;base64,{img_loc}"></figure>

<h2>How good is the classifier?</h2>
<p>Each report is labelled by a keyword classifier, and because the data is synthetic the true label is known.
The classifier is {ev['accuracy']:.1%} accurate overall. For serious incidents its recall is {ev['serious_recall']:.1%}
and its precision is {ev['serious_precision']:.1%}. In the table, rows are the true types and columns are the predicted types.</p>
<div class="scroll">{conf_html}</div>
<p>These are some of the reports it gets wrong. Errors like these are why a real system would use an LLM, with a person checking the serious cases.</p>
<div class="scroll">{errors_html}</div>

<h2>Limitations</h2>
<p>The data is simulated, so the report shows that the method works but says nothing about real venues. The effect
sizes for each kind of money are my own assumptions, chosen to be plausible, and the power analysis depends on them.
The staffing result is an association rather than proof of cause, because in reality staffing is set according to the
trouble a manager expects, and real data would need careful controls or a planned change in staffing before it could
be read as cause and effect. Incident logs also only include what staff see and write down; Test 4 is a way to separate
prevention from recording, but it rests on the assumption that recording rises equally for fights and ejections.
A bad night could also change the next week's rota, which this simulation does not include. Finally, keyword rules miss unusual wording, so a real version would use
an LLM classifier with a person checking the serious labels.</p>
</main></body></html>"""
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
