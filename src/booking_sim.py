"""Simulate one large booking venue, room by room and night by night.

Everything here is made up. The venue is fictional and stands in for a big
city centre venue where most of the trade is booked: weddings, works nights
out, birthdays, balls and dinners in the function rooms, with a public bar and
a basement club for walk in customers. Each row is one room on one night (a
"booking"), so the type of night, the headcount, the bar package and the finish
time are all known in advance.

What makes this simulation different from the four venue one is the incident
log. From door work, most ejections are never written down: someone cut off and
asked to leave usually just goes, and a report is only filled in when something
big happens, like a fight. So every incident here has a chance of being
recorded that rises with how serious it is, varies by head doorman, and falls
on very busy nights. The data also has an ejection clicker for the last four
months: one supervisor per room presses a button each time someone is put out,
and the total is written on the end of night sheet.

Outputs (in data/bookings/):
    bookings.csv     one row per room night: type, guests, package, finish, staff, till
    incident_log.csv the reports that were actually written down (what a venue holds)
    clicker.csv      nightly ejection clicks per room, from the pilot start date
    all_incidents.csv every incident, recorded or not (only possible in a simulation)
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import generate_data as g

SEED = 2027
START, END = "2025-01-02", "2026-12-31"
CLICKER_START = "2026-09-01"
OPEN_DAYS = {3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"}

# Rooms: capacity, how the room is used, students in the crowd, and the staffing
# rule managers use (door staff per 100 guests before any adjustment)
ROOMS = {
    "Ballroom": dict(capacity=420, walk_in=False, staff_ratio=0.95),
    "Gallery": dict(capacity=160, walk_in=False, staff_ratio=0.95),
    "Private room": dict(capacity=60, walk_in=False, staff_ratio=0.95),
    "Club": dict(capacity=650, walk_in=True, staff_ratio=1.35, students=0.45, days=(4, 5)),
    "Bar": dict(capacity=300, walk_in=True, staff_ratio=1.15, students=0.20, days=(3, 4, 5, 6)),
}
BOOKED_ROOMS = [r for r, v in ROOMS.items() if not v["walk_in"]]

# Chance a function room is booked, by day of the week
BOOK_PROB = {3: 0.30, 4: 0.65, 5: 0.85, 6: 0.20}

KINDS = ["corporate_dinner", "wedding", "works_night_out", "birthday", "ball", "club_night", "bar"]
KIND_LABELS = {
    "corporate_dinner": "Corporate or charity dinner",
    "wedding": "Wedding",
    "works_night_out": "Works night out",
    "birthday": "Birthday party",
    "ball": "Student or graduation ball",
    "club_night": "Club night (walk in)",
    "bar": "Public bar (walk in)",
}
STUDENTS = {"corporate_dinner": 0.0, "wedding": 0.05, "works_night_out": 0.0, "birthday": 0.30,
            "ball": 0.90}
PACKAGES = ["cash_bar", "drinks_package", "open_bar"]
PACKAGE_LABELS = {"cash_bar": "Cash bar", "drinks_package": "Drinks package or tokens",
                  "open_bar": "Open bar"}
PACKAGE_MIX = {  # cash, package, open
    "corporate_dinner": (0.30, 0.50, 0.20),
    "wedding": (0.15, 0.50, 0.35),
    "works_night_out": (0.35, 0.40, 0.25),
    "works_night_out_party": (0.20, 0.35, 0.45),  # company cards in the Christmas party season
    "birthday": (0.60, 0.35, 0.05),
    "ball": (0.30, 0.60, 0.10),
}
FINISH = {  # hours after midnight and their chances
    "corporate_dinner": ((0, 1), (0.7, 0.3)),
    "wedding": ((0, 1, 2), (0.2, 0.6, 0.2)),
    "works_night_out": ((1, 2), (0.5, 0.5)),
    "birthday": ((0, 1, 2), (0.2, 0.5, 0.3)),
    "ball": ((1, 2), (0.3, 0.7)),
}

# THE TRUTH. Incidents per guest depend on the type of night directly, and on
# drinks per head (the same mechanism as the main simulation). Drinks per head
# depend on the type of night, the bar package, how late it runs and fresh money.
KIND_RISK = {"corporate_dinner": 0.0, "wedding": 0.30, "works_night_out": 0.25, "birthday": 0.50,
             "ball": 0.55, "club_night": 0.65, "bar": 0.30}
KIND_DRINKS = {"corporate_dinner": 0.0, "wedding": 0.10, "works_night_out": 0.10, "birthday": 0.05,
               "ball": 0.05, "club_night": 0.10, "bar": 0.0}
PACKAGE_DRINKS = {"cash_bar": 0.0, "drinks_package": 0.15, "open_bar": 0.40}
LATE_DRINKS = 0.08        # each hour past midnight adds to drinks per head
LATE_RISK = 0.10          # and adds risk directly (tiredness, the crowd that stays)
BASE_DRINKS = 3.2
MONEY = {"loan": 0.40, "salary": 0.15}
EFFECTS = {
    "saturday": 0.05, "sunday": 0.0, "thursday": -0.05,
    "high_risk_walk_in_serious": 0.40, "high_risk_walk_in_other": 0.20, "high_risk_booked": 0.10,
    "staff_serious": np.log(0.75),   # one extra supervisor per 100 guests: 25% fewer serious incidents
    "staff_ejection": 0.15,          # and more people spotted and put out
    "staff_other": -0.05,
}
STAFF_CENTRE = 1.10
WEEK_SHOCK_SD = 0.15
DISPERSION_SHAPE = 5.0

# True rates per 1,000 guests on a cash bar corporate dinner finishing at midnight.
# Ejections are much more common than in the main simulation because this time
# every one is counted, written down or not.
BASE_RATES = {"violence": 0.9, "weapon": 0.05, "harassment": 0.35, "drugs": 0.35, "medical": 0.8,
              "theft": 0.35, "ejection": 5.0}
SERIOUS_TYPES = g.SERIOUS_TYPES
MAJOR_VIOLENCE = 0.35     # share of fights that are big (injury, police, glass)

# RECORDING. Chance an incident is written down, before the head doorman and
# busy night adjustments (on the log odds scale).
RECORD_PROB = {"ejection": 0.10, "violence_minor": 0.35, "violence_major": 0.97, "weapon": 0.97,
               "harassment": 0.75, "drugs": 0.50, "medical": 0.60, "theft": 0.50}
HEAD_DOORMEN = ["HD1", "HD2", "HD3", "HD4", "HD5", "HD6", "HD7"]
HEAD_DOORMAN_SD = 0.7     # some write everything up, some hardly anything
BUSY_GUESTS, BUSY_EFFECT = 1200, -0.6   # nights with more guests than this in the building
ROOM_MISSING = 0.07       # reports that do not say which room

# THE CLICKER. People put out of the venue: every ejection, and the person
# removed after a fight or a harassment report.
CLICKER_TYPES = {"ejection", "violence", "harassment"}
CLICKER_USED, CLICKER_PRESS = 0.90, 0.95

MINOR_FIGHTS = [
    ("Brief fight at the {loc} between two guests, separated by staff with no injuries.", None),
    ("Two males shoved each other at the {loc}, calmed down by staff and allowed to stay.", None),
    ("Pushing and a short fight at the {loc} after a spilled drink, both spoken to.", None),
]


def logit(p):
    return np.log(p / (1 - p))


def make_bookings(rng: np.random.Generator) -> pd.DataFrame:
    days = [d for d in pd.date_range(START, END) if d.dayofweek in OPEN_DAYS]
    payments = g.saas_payments(2024, 2027)
    high_risk_dates, _, _ = g.city_calendar()
    weeks = sorted({(d - pd.Timedelta(days=d.dayofweek)).date().isoformat() for d in days})
    shocks = {w: rng.normal(0, WEEK_SHOCK_SD) for w in weeks}
    doorman_effect = {h: rng.normal(0, HEAD_DOORMAN_SD) for h in HEAD_DOORMEN}
    rows = []
    for ts in days:
        d = ts.date()
        dow = ts.dayofweek
        week = (ts - pd.Timedelta(days=dow)).date().isoformat()
        party, high_risk = g.party_season(d), d in high_risk_dates
        salary = 25 <= d.day <= 31 or d.day <= 1
        loan_days, _ = g.loan_status(d, payments)
        head = HEAD_DOORMEN[rng.integers(len(HEAD_DOORMEN))]
        season = 1.25 if d.month == 12 else (1.15 if d.month in (6, 7, 8, 9) else 1.0)
        for room, r in ROOMS.items():
            if r["walk_in"]:
                if dow not in r["days"]:
                    continue
                kind, students = ("club_night" if room == "Club" else "bar"), r["students"]
                package, finish = "cash_bar", (3 if room == "Club" else (2 if dow in (4, 5) else 1))
                fill = {3: 0.45, 4: 0.75, 5: 0.85, 6: 0.40}[dow] * (1.15 if party else 1)
                fill *= 1.1 if high_risk else 1
                guests = int(min(r["capacity"] * fill * rng.lognormal(0, 0.15), r["capacity"] * 0.98))
            else:
                if rng.random() > min(BOOK_PROB[dow] * season, 0.95):
                    continue
                kind = pick_kind(rng, room, d, dow)
                students = STUDENTS[kind]
                mix = PACKAGE_MIX["works_night_out_party" if kind == "works_night_out" and party else kind]
                package = PACKAGES[rng.choice(3, p=mix)]
                hours, p = FINISH[kind]
                finish = int(rng.choice(hours, p=p))
                low = 0.35 if room == "Ballroom" else 0.45
                guests = int(r["capacity"] * rng.uniform(low, 1.0))
            # Fresh money on the weekend it lands: students spend their loan, everyone else their pay
            c_loan = MONEY["loan"] * students * (loan_days <= 6)
            c_salary = MONEY["salary"] * (1 - students) * salary
            noise = rng.normal(0, 0.06)
            log_drinks = (KIND_DRINKS[kind] + PACKAGE_DRINKS[package] + LATE_DRINKS * finish
                          + c_loan + c_salary + noise)
            # Managers staff up for nights they think are risky: this confounds a naive comparison
            ratio = r["staff_ratio"] + rng.normal(0, 0.22)
            ratio += 0.30 * (kind in ("birthday", "ball")) + 0.20 * (package == "open_bar")
            ratio += 0.08 * finish + 0.25 * high_risk
            minimum = 2 if r["walk_in"] else 1
            staff = max(minimum, int(round(max(ratio, 0.4) * guests / 100)))
            rows.append(dict(
                date=d.isoformat(), day=OPEN_DAYS[dow], week=week, room=room, kind=kind,
                walk_in=int(r["walk_in"]), guests=guests, package=package, finish_late=finish,
                door_staff=staff, head_doorman=head,
                thursday=int(dow == 3), saturday=int(dow == 5), sunday=int(dow == 6),
                salary_payday=int(salary), loan_weekend=int(loan_days <= 6), party_season=int(party),
                high_risk=int(high_risk), student_share=students,
                drinks_sold=int(round(BASE_DRINKS * np.exp(log_drinks) * guests)),
                _c_loan=c_loan, _c_salary=c_salary, _noise=noise, _shock=shocks[week],
                _doorman=doorman_effect[head],
            ))
    b = pd.DataFrame(rows)
    b["staff_per_100"] = (b.door_staff / b.guests * 100).round(3)
    b["drinks_per_head"] = (b.drinks_sold / b.guests).round(3)
    b["venue_guests"] = b.groupby("date").guests.transform("sum")
    b.insert(0, "booking_id", [f"B{i:05d}" for i in range(1, len(b) + 1)])
    return b


def pick_kind(rng, room, d, dow) -> str:
    party = g.party_season(d)
    if room == "Ballroom":
        w = {"wedding": 0.40, "works_night_out": 0.15, "corporate_dinner": 0.25, "ball": 0.10, "birthday": 0.10}
        if d.month in (5, 6, 7, 8, 9) and dow == 5:
            w["wedding"] += 0.6
        if d.month in (6, 7, 11, 12) or (d.month == 3):
            w["ball"] += 0.25
    elif room == "Gallery":
        w = {"wedding": 0.15, "works_night_out": 0.25, "corporate_dinner": 0.25, "birthday": 0.35}
    else:
        w = {"works_night_out": 0.30, "corporate_dinner": 0.30, "birthday": 0.40}
    if party:
        w["works_night_out"] = w.get("works_night_out", 0) + 2.0
    if dow == 3:
        w["corporate_dinner"] = w.get("corporate_dinner", 0) + 0.4
    kinds, p = list(w), np.array(list(w.values()))
    return kinds[rng.choice(len(kinds), p=p / p.sum())]


def expected_counts(b: pd.DataFrame, drop: tuple = ()) -> pd.DataFrame:
    """Expected count of each true incident type in each booking (recorded or not).

    `drop` removes money components, and the caller can change columns (kind,
    package, finish_late, staff_per_100) to get counterfactuals, which is how
    the true effects are worked out.
    """
    e = EFFECTS
    log_drinks = (b.kind.map(KIND_DRINKS) + b.package.map(PACKAGE_DRINKS) + LATE_DRINKS * b.finish_late
                  + b._noise + sum(b[c] for c in ("_c_loan", "_c_salary") if c not in drop))
    staff_gap = b.staff_per_100 - STAFF_CENTRE
    out = {}
    for t, base in BASE_RATES.items():
        log_mu = np.log(base * b.guests / 1000) + b.kind.map(KIND_RISK) + LATE_RISK * b.finish_late
        log_mu += g.DRINK_ELASTICITY[t] * log_drinks
        log_mu += e["saturday"] * b.saturday + e["sunday"] * b.sunday + e["thursday"] * b.thursday
        serious = t in SERIOUS_TYPES
        hr_walk = e["high_risk_walk_in_serious"] if serious else e["high_risk_walk_in_other"]
        log_mu += b.high_risk * np.where(b.walk_in == 1, hr_walk, e["high_risk_booked"])
        if serious:
            log_mu += e["staff_serious"] * staff_gap
        else:
            log_mu += (e["staff_ejection"] if t == "ejection" else e["staff_other"]) * staff_gap
        log_mu += b._shock
        out[t] = np.exp(log_mu)
    return pd.DataFrame(out, index=b.index)


def record_prob(severity: str, doorman: float, venue_guests: int) -> float:
    z = logit(RECORD_PROB[severity]) + doorman + BUSY_EFFECT * (venue_guests > BUSY_GUESTS)
    return float(1 / (1 + np.exp(-z)))


def make_incidents(rng: np.random.Generator, b: pd.DataFrame) -> pd.DataFrame:
    mus = expected_counts(b)
    rows = []
    for i, bk in b.iterrows():
        frailty = rng.gamma(DISPERSION_SHAPE, 1 / DISPERSION_SHAPE)
        for itype, mu in mus.loc[i].items():
            for _ in range(rng.poisson(mu * frailty)):
                severity = itype
                if itype == "violence":
                    severity = "violence_major" if rng.random() < MAJOR_VIOLENCE else "violence_minor"
                if severity == "violence_minor":
                    text = MINOR_FIGHTS[rng.integers(len(MINOR_FIGHTS))][0]
                    loc = rng.choice(list(g.LOCATIONS["violence"]), p=list(g.LOCATIONS["violence"].values()))
                    text = text.format(loc=loc)
                    hour = int(rng.choice(g.HOURS, p=g.HOUR_WEIGHTS["late"]))
                    time = f"{hour:02d}:{int(rng.integers(0, 60)):02d}"
                elif itype == "ejection":
                    # Plain ejection wording only. Ejections are five times as common here as in
                    # the main simulation, so the one awkward template ("said he had a knife")
                    # would swamp the serious count. Classifier errors are checked in the main run.
                    text, loc = g.TEMPLATES["ejection"][rng.integers(len(g.TEMPLATES["ejection"]))]
                    loc = loc or rng.choice(list(g.LOCATIONS["ejection"]), p=list(g.LOCATIONS["ejection"].values()))
                    text = text.format(loc=loc)
                    hour = int(rng.choice(g.HOURS, p=g.HOUR_WEIGHTS["door"]))
                    time = f"{hour:02d}:{int(rng.integers(0, 60)):02d}"
                else:
                    text, loc, time = g.write_report(rng, itype)
                recorded = rng.random() < record_prob(severity, bk._doorman, bk.venue_guests)
                rows.append(dict(booking_id=bk.booking_id, date=bk.date, room=bk.room, time=time,
                                 location=loc, text=text, true_type=itype, severity=severity,
                                 recorded=int(recorded)))
    inc = pd.DataFrame(rows)
    inc.insert(0, "incident_id", [f"I{i:06d}" for i in range(1, len(inc) + 1)])
    return inc


def incident_log(rng: np.random.Generator, inc: pd.DataFrame) -> pd.DataFrame:
    """What the venue actually holds: recorded incidents only, some with no room."""
    log = inc[inc.recorded == 1].copy()
    log["room"] = np.where(rng.random(len(log)) < ROOM_MISSING, "", log.room)
    log = log.drop(columns=["recorded", "severity"])
    log.insert(0, "report_id", [f"R{i:05d}" for i in range(1, len(log) + 1)])
    return log.reset_index(drop=True)


def make_clicker(rng: np.random.Generator, b: pd.DataFrame, inc: pd.DataFrame) -> pd.DataFrame:
    """Nightly clicks per room from the pilot start. A missed night is blank."""
    put_out = inc[inc.true_type.isin(CLICKER_TYPES)].groupby("booking_id").size()
    pilot = b[b.date >= CLICKER_START]
    rows = []
    for _, bk in pilot.iterrows():
        used = rng.random() < CLICKER_USED
        n = int(put_out.get(bk.booking_id, 0))
        rows.append(dict(booking_id=bk.booking_id, date=bk.date, room=bk.room,
                         clicks=int(rng.binomial(n, CLICKER_PRESS)) if used else np.nan))
    return pd.DataFrame(rows)


def main(out_dir: Path) -> tuple:
    rng = np.random.default_rng(SEED)
    b = make_bookings(rng)
    inc = make_incidents(rng, b)
    log = incident_log(rng, inc)
    clicks = make_clicker(rng, b, inc)
    out_dir.mkdir(parents=True, exist_ok=True)
    b.drop(columns=[c for c in b if c.startswith("_")]).to_csv(out_dir / "bookings.csv", index=False)
    log.to_csv(out_dir / "incident_log.csv", index=False)
    clicks.to_csv(out_dir / "clicker.csv", index=False)
    inc.to_csv(out_dir / "all_incidents.csv", index=False)
    print(f"Generated {len(b)} room nights, {len(inc)} incidents, {len(log)} written down.")
    return b, inc


if __name__ == "__main__":
    main(Path(__file__).resolve().parent.parent / "data" / "bookings")
