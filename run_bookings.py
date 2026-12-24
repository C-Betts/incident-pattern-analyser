"""Run the booking venue pipeline: simulate, classify the log, model, write results.

    python run_bookings.py            main run (uses the last repeat check if there is one)
    python run_bookings.py --repeat   also rerun the check on 200 simulated datasets (a few minutes)

Writes data/bookings/ and outputs/bookings/ (CSV files, a chart and results.md).
Everything is simulated: see src/booking_sim.py and docs/bookings.md.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import booking_model as bm  # noqa: E402
import booking_sim as sim  # noqa: E402
import classify  # noqa: E402

DATA, OUT = ROOT / "data" / "bookings", ROOT / "outputs" / "bookings"
N_SIMS = 200


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def rr_text(x: float) -> str:
    return f"{(x - 1) * 100:+.0f}%"


def chart(effects: pd.DataFrame, path: Path) -> None:
    """Estimates from the written log against the truth, one row per effect."""
    rows = effects.index[::-1]
    y = np.arange(len(rows))
    col = "Written log, head doorman in the model"
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(rows) + 1.3))
    ax.hlines(y, effects.loc[rows, col + " low"], effects.loc[rows, col + " high"], color="#2a6f97", lw=2)
    ax.plot(effects.loc[rows, col], y, "o", color="#2a6f97", ms=8, label="Estimate from the written log")
    ax.plot(effects.loc[rows, "truth"], y, "D", color="#222222", mfc="white", ms=7, mew=1.6,
            label="True effect in the simulation")
    ax.axvline(1, color="#999999", lw=1, zorder=0)
    ax.set_xscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=9)
    ax.set_xlabel("Rate ratio for serious incidents per guest (log scale)")
    ax.set_title("Serious incidents: estimates from the written log against the truth", loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_recording(scen: pd.DataFrame, path: Path) -> None:
    """How often the staffing effect is found, as less and less is written down."""
    names = ["Everything written down", "Every fight written down", "As simulated: only big things",
             "Only big fights and weapons"]
    y = np.arange(len(scen))[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    ax.barh(y, scen.found * 100, color="#2a6f97", height=0.55)
    for yi, (_, r) in zip(y, scen.iterrows()):
        ax.text(r.found * 100 + 1, yi, f"{r.found * 100:.0f}%   ({r.serious_written:.0f} written, "
                f"estimate {r.estimate:.2f})", va="center", fontsize=8.5, color="#222222")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Chance of finding the staffing effect (two years, 200 simulated datasets)")
    ax.set_title("Less written down: same estimate, less certainty", loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    b, inc = sim.main(DATA)
    log = pd.read_csv(DATA / "incident_log.csv", keep_default_na=False)
    clicks = pd.read_csv(DATA / "clicker.csv")

    df, linked, unlinked = bm.build(b, inc, log)
    ev = classify.evaluate(linked)

    effects = bm.effects_check(df, b)
    rec = bm.recording_check(df, inc)
    clk = bm.clicker_check(df, clicks, inc)
    risk = bm.risk_score(df)
    advice = bm.staffing_advice(risk["fit"])
    if "--repeat" in sys.argv or not (OUT / "repeat_check.csv").exists():
        summary, t4 = bm.repeat_check(N_SIMS)
        OUT.mkdir(parents=True, exist_ok=True)
        summary.round(4).to_csv(OUT / "repeat_check.csv", index=False)
        t4.round(4).to_csv(OUT / "repeat_test4.csv", index=False)
    if "--repeat" in sys.argv or not (OUT / "recording_scenarios.csv").exists():
        bm.recording_scenarios(N_SIMS).round(4).to_csv(OUT / "recording_scenarios.csv")
    if "--repeat" in sys.argv or not (OUT / "score_comparison.csv").exists():
        bm.score_comparison(N_SIMS).round(4).to_csv(OUT / "score_comparison.csv", index=False)
    scen = pd.read_csv(OUT / "recording_scenarios.csv", index_col=0)
    chart_recording(scen, OUT / "recording_scenarios.png")
    repeat = (pd.read_csv(OUT / "repeat_check.csv"), pd.read_csv(OUT / "repeat_test4.csv"), scen,
              pd.read_csv(OUT / "score_comparison.csv"))

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "booking_counts.csv", index=False)
    effects.round(4).to_csv(OUT / "effects_serious.csv", index_label="effect")
    rec["by_type"].round(4).to_csv(OUT / "recording_by_type.csv")
    risk["bands"].round(3).to_csv(OUT / "risk_bands.csv")
    advice.round(3).to_csv(OUT / "staffing_advice.csv", index=False)
    chart(effects, OUT / "effects_serious.png")

    write_results(df, log, unlinked, ev, effects, rec, clk, risk, advice, repeat)
    print((OUT / "results.md").read_text())


def score_text(risk, comp) -> list:
    """The risk score against ranking bookings by guest count, for results.md."""
    g = comp.groupby("log_size", sort=False)[["train_serious", "risk_score", "guest_count", "true_risk"]].mean()
    full = comp[comp.log_size == 1.0]
    gap = full.risk_score - full.guest_count
    se = gap.std() / np.sqrt(len(gap))
    lines = [
        "",
        "### Does the score beat the guest count?",
        "",
        "Bigger bookings have more incidents, and a manager already knows the headcount, so the fair test is "
        "whether the score beats simply ranking bookings by the number of guests. In this dataset the biggest "
        f"fifth of bookings had {pct(risk['share_guests'])} of the serious incidents, against "
        f"{pct(risk['share_top'])} for the score. Across {len(full)} simulated datasets, with the score trained "
        "on the full log and on logs with fewer serious incidents in them, the share in the top fifth was:",
        "",
        "| Serious incidents in the training year | Risk score | Guest count only | True risk (the best possible) |",
        "| --- | --- | --- | --- |",
    ]
    for _, r in g.iterrows():
        lines.append(f"| {r.train_serious:.0f} | {r.risk_score:.1%} | {r.guest_count:.1%} | {r.true_risk:.1%} |")
    lines += [
        "",
        f"With the full log the score minus the guest count is {gap.mean() * 100:+.1f} percentage points (95% "
        f"interval {(gap.mean() - 1.96 * se) * 100:+.1f} to {(gap.mean() + 1.96 * se) * 100:+.1f}). So the score "
        "does not beat the guest count here, and it falls further behind when the venue has fewer serious "
        "incidents to learn from. Even the true risk only does a little better, because in this simulation most "
        "of the difference between bookings is their size. A score would have to earn its place by finding "
        "bookings that are riskier than their size suggests, and a real pilot should test it against the guest "
        "count and the manager's own judgement.",
    ]
    return lines


def write_results(df, log, unlinked, ev, effects, rec, clk, risk, advice, repeat) -> None:
    e = effects
    rs, t4r, scen, comp = repeat
    full, logc, hd = "Everything that happened", "Written log", "Written log, head doorman in the model"
    n_walk = int(df.walk_in.sum())
    lines = [
        "# Booking venue results (simulated data)",
        "",
        "Everything here comes from simulated data, with effects built in so the answers can be checked. "
        "None of it is a finding about a real venue. Rerun with `python run_bookings.py`; the design is "
        "in `docs/bookings.md`.",
        "",
        "## The data",
        "",
        f"Two years of one fictional venue, room by room: {len(df):,} room nights, of which "
        f"{len(df) - n_walk:,} are booked functions and {n_walk:,} are walk in nights in the bar and club. "
        f"Across them {rec['by_type']['size'].sum():,} incidents happened and {len(log):,} were written down "
        f"({pct(rec['overall'])}). {unlinked} reports did not say which room they came from and could not be "
        f"linked to a booking. The keyword classifier got {pct(ev['accuracy'])} of the written reports right.",
        "",
        "## What gets written down",
        "",
        "| What happened | Incidents | Share written down |",
        "| --- | --- | --- |",
    ]
    names = {"ejection": "Ejection or person asked to leave", "violence_minor": "Small fight, no injury",
             "violence_major": "Big fight (injury, glass or police)", "weapon": "Weapon",
             "harassment": "Harassment", "drugs": "Drugs", "medical": "Medical", "theft": "Theft"}
    for k in ["ejection", "violence_minor", "medical", "drugs", "theft", "harassment", "violence_major", "weapon"]:
        r = rec["by_type"].loc[k]
        lines.append(f"| {names[k]} | {int(r['size']):,} | {pct(r['mean'])} |")
    d = rec["by_doorman"]
    lines += [
        "",
        f"Small fights were written down {pct(d.min())} of the time under the most relaxed head doorman and "
        f"{pct(d.max())} under the strictest. On nights with more than {sim.BUSY_GUESTS:,} guests in the "
        f"building, {pct(rec['busy'][True])} of incidents were written down, against {pct(rec['busy'][False])} "
        "on quieter nights.",
        "",
        "## Serious incidents: the log against the truth",
        "",
        "Serious means violence, weapons and harassment, as the classifier labels them. The truth is the "
        "effect on every serious incident, written down or not.",
        "",
        "| Effect | Truth | Everything that happened | Written log | Written log with head doorman |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, r in e.iterrows():
        lines.append(f"| {name} | {r.truth:.2f} | {r[full]:.2f} | {r[logc]:.2f} "
                     f"({r[logc + ' low']:.2f} to {r[logc + ' high']:.2f}) | {r[hd]:.2f} "
                     f"({r[hd + ' low']:.2f} to {r[hd + ' high']:.2f}) |")
    inside = ((e[hd + " low"] <= e.truth) & (e.truth <= e[hd + " high"])).sum()
    disp = e.attrs["dispersion"]
    staff = e.loc[bm.LABELS["staff_per_100"]]
    lines += [
        "",
        f"The intervals from the written log with the head doorman in the model contain the true value for "
        f"{inside} of the {len(e)} effects. The staffing estimate is {staff[hd]:.2f} against a true "
        f"{staff.truth:.2f}. Because big fights are nearly always written down, the log is a fair record "
        f"of serious incidents, and under recording mostly costs precision rather than causing bias. "
        f"Dispersion is {disp[logc]:.2f} for the written log.",
        "",
        "![Estimates against the truth](effects_serious.png)",
        "",
        f"One dataset can be lucky or unlucky, so the whole pipeline was rerun on {len(t4r)} simulated "
        "datasets. Mean estimate is the geometric mean across them, coverage is how often the 95% interval "
        "contained the truth, and found is how often the effect was significant at 5%.",
        "",
        "| Effect | Truth | Mean estimate, written log | Coverage | Found, written log | Found, everything that happened |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for eff in e.index:
        w = rs[(rs.effect == eff) & (rs.data == logc)].iloc[0]
        a = rs[(rs.effect == eff) & (rs.data == full)].iloc[0]
        lines.append(f"| {eff} | {w.truth:.2f} | {w.mean_estimate:.2f} | {pct(w.coverage)} | "
                     f"{pct(w.found)} | {pct(a.found)} |")
    w = rs[rs.data == logc]
    lines += [
        "",
        f"Coverage from the written log runs from {pct(w.coverage.min())} to {pct(w.coverage.max())}, so the "
        "intervals are honest. The price of under recording shows in the last two columns: effects are "
        "found less often from the written log than they would be if everything were written down.",
        "",
        "## Is the drop down to less being written up?",
        "",
        "To check, the same incidents were kept and only the share written down was changed. Each row "
        f"below is {len(t4r)} simulated datasets, with the head doorman in the model and a true staffing "
        f"effect of {scen.truth.iloc[0]:.2f} (25% fewer serious incidents).",
        "",
        "| What gets written down | Serious incidents written (average) | Staffing estimate | "
        "Interval width (high divided by low) | Coverage | Staffing effect found |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in scen.iterrows():
        lines.append(f"| {name} | {r.serious_written:.0f} | {r.estimate:.2f} | {r.width:.2f} | "
                     f"{pct(r.coverage)} | {pct(r.found)} |")
    a, z = scen.iloc[0], scen.iloc[-1]
    lines += [
        "",
        f"The staffing estimate stays between {scen.estimate.min():.2f} and {scen.estimate.max():.2f} in "
        "every row, so writing less down does not make staff look less effective. What falls is the number "
        f"of serious incidents in the data, from {a.serious_written:.0f} to {z.serious_written:.0f}, which "
        f"widens the interval and cuts the chance of finding the effect from {pct(a.found)} to "
        f"{pct(z.found)}. The drop is down to less being written up, and nothing else changes between the "
        "rows.",
        "",
        "![Less written down](recording_scenarios.png)",
        "",
        "This holds because the simulation assumes recording has nothing to do with staffing, and door "
        "work backs that up: only the bigger things get written up whatever the number of staff, so a short "
        "staffed team writes up about the same amount. If that turned out to be wrong at a real venue, "
        "short staffed nights would look calmer than they were and the estimate itself would shrink "
        "towards no effect, which the clicker would show.",
        "",
        "## Why the total count of incidents misleads",
        "",
        "The written log is mostly the serious end, so a model of all written incidents measures something "
        "different from a model of all incidents. Some effects on every incident against the same effects "
        "on the written log:",
        "",
        "| Effect | Every incident | Written log |",
        "| --- | --- | --- |",
    ]
    for k in [bm.label("C(package, Treatment('cash_bar'))[T.open_bar]"), bm.LABELS["staff_per_100"],
              bm.LABELS["finish_late"], bm.label("C(kind, Treatment('corporate_dinner'))[T.wedding]")]:
        lines.append(f"| {k} | {rec['all_incidents'][k]:.2f} | {rec['log_incidents'][k]:.2f} |")
    t4p, t4f, t4l = clk["test4_pilot"], clk["test4_two_years"], clk["test4_log"]
    lines += [
        "",
        "Staffing shows it most. More staff cut serious incidents but spot and remove more people, so on "
        "every incident the two pull against each other, while the written log, which hardly includes "
        "ejections, shows mainly the fall.",
        "",
        "## The ejection clicker",
        "",
        f"The clicker ran from {sim.CLICKER_START} to the end of 2026 on {clk['nights']} room nights and was "
        f"used on {clk['used']}. On those nights {clk['true_put_out']:,} people were put out, the clicker "
        f"counted {clk['clicks']:,}, and the log has {clk['logged_ejections']} written ejections. So the log "
        f"holds about {pct(clk['logged_ejections'] / clk['true_put_out'])} of ejections and the clicker "
        f"about {pct(clk['clicks'] / clk['true_put_out'])}.",
        "",
        "Test 4 asks whether more staff prevent incidents or only record more of them, by comparing the "
        "staffing effect on serious incidents with the effect on ejections. A gap below 1 means prevention. "
        "The true gap is 0.75 / 1.16 = 0.65.",
        "",
        "| Ejections counted by | Gap | 95% interval | p value |",
        "| --- | --- | --- | --- |",
        f"| Written log, two years | {t4l['gap']:.2f} | {t4l['low']:.2f} to {t4l['high']:.2f} | {t4l['p']:.3f} |",
        f"| Clicker, four month pilot | {t4p['gap']:.2f} | {t4p['low']:.2f} to {t4p['high']:.2f} | {t4p['p']:.3f} |",
        f"| Clicker, if it ran for two years | {t4f['gap']:.2f} | {t4f['low']:.2f} to {t4f['high']:.2f} | {t4f['p']:.3f} |",
        "",
        f"Across the {len(t4r)} simulated datasets, Test 4 found prevention {pct(t4r.log.mean())} of the "
        f"time using written ejections, {pct(t4r.pilot.mean())} with the four month clicker pilot and "
        f"{pct(t4r.two_years.mean())} with two years of clicks. The log held on average "
        f"{pct(t4r.log_share.mean())} of the people put out.",
        "",
        "Written ejections do about as well as two years of clicks here because whether an ejection is "
        "written up has nothing to do with staffing, which matches door work: the few that get written "
        "down are the bigger ones, whatever the number of staff. The clicker still counts ten times as "
        "many, and it does not depend on anyone deciding an ejection was worth writing up. Four months of "
        "clicks is too short on its own, and two years of clicks would answer the question more often "
        "than not.",
        "",
        "## A risk score for each booking",
        "",
        f"A model trained on the 2025 log scored the {risk['n_test']} booked functions in 2026 before they "
        f"happened. The fifth of bookings it rated riskiest had {pct(risk['share_top'])} of the serious "
        f"incidents written down in 2026 (on average {pct(t4r.top_fifth.mean())} across the "
        f"{len(t4r)} simulated datasets).",
        "",
        "| Risk band (1 lowest) | Bookings | Serious incidents predicted | Written down |",
        "| --- | --- | --- | --- |",
    ]
    for band, r in risk["bands"].iterrows():
        lines.append(f"| {band} | {int(r.bookings)} | {r.predicted:.1f} | {int(r.recorded)} |")
    lines += score_text(risk, comp)
    lines += [
        "",
        "Turned into staffing, with the model's own staffing effect, for a Saturday booking and a target "
        "of no more than 0.3 written serious incidents per booking:",
        "",
        "| Booking | Expected at 1 supervisor per 100 | Door staff needed |",
        "| --- | --- | --- |",
    ]
    for _, r in advice.iterrows():
        lines.append(f"| {r.booking} | {r.expected_at_1_per_100:.2f} | {r.door_staff} |")
    lines += [
        "",
        "These numbers only show how the tool would work. The effects are invented, and a real venue would "
        "need its own data and a manager's judgement on top.",
        "",
    ]
    (OUT / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
