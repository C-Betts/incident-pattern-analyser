"""Generate a synthetic nightlife incident dataset.

Everything here is made up. The venues are fictional, and no real logs,
names or locations are used. The data has known effects built in (see
TRUE_EFFECTS), so we can check whether the analysis recovers them.

Outputs:
    data/nights.csv    one row per venue night (admissions, staffing, flags)
    data/reports.csv   one row per incident report (free text plus true type)
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026

# capacity, typical fill, door supervisors per 100 customers, baseline risk (log
# scale), share of students and of corporate customers, and drinks per head on
# an ordinary night with no fresh money about
VENUES = {
    "Northgate Club": dict(capacity=1100, fill=0.62, staff_ratio=1.15, risk=0.15, event_prob=0.16,
                           students=0.65, corporate=0.05, drinks=4.2),
    "Quay Street Bar": dict(capacity=650, fill=0.70, staff_ratio=1.30, risk=0.00, event_prob=0.12,
                            students=0.10, corporate=0.55, drinks=3.6),
    "Old Mill Late Bar": dict(capacity=420, fill=0.66, staff_ratio=1.45, risk=-0.15, event_prob=0.10,
                              students=0.35, corporate=0.20, drinks=3.9),
    "Lantern Yard": dict(capacity=800, fill=0.64, staff_ratio=1.25, risk=0.05, event_prob=0.12,
                         students=0.25, corporate=0.40, drinks=3.8),
}

# Base incident rates per 1,000 admissions on a typical Friday
BASE_RATES = {
    "violence": 1.00,
    "weapon": 0.12,
    "harassment": 0.35,
    "drugs": 0.70,
    "medical": 0.80,
    "theft": 0.45,
    "ejection": 1.00,
}
SERIOUS_TYPES = {"violence", "weapon", "harassment"}
DRINK_TYPES = {"violence", "harassment", "medical", "ejection"}

# THE MECHANISM. Fresh money raises drinks per head, and drinks per head raise
# the rate of drink related incidents. Money enters log drinks per head as
#   loan   * student share   * freshness   (SAAS student loan, see loan_money)
#   salary * non student share             (salary payday weekend)
#   cards  * corporate share               (Christmas party season)
#   freshers * student share               (freshers week)
MONEY_EFFECTS = {"loan": 0.50, "salary": 0.20, "cards": 0.40, "freshers": 0.40}
LOAN_DECAY_DAYS = 5.0     # loan money is spent fast: freshness = exp(-days since payment / 5)
LOAN_SEPT_SCALE = 1.5     # the September instalment is double
ADMISSIONS_RESPONSE = 0.4  # fresh money also brings more people out
DRINKS_NOISE = 0.06

# Elasticity of each incident type with respect to drinks per head. Weapons,
# drugs and theft do not depend on how much people drink in this simulation,
# which is the basis of the second testable prediction.
DRINK_ELASTICITY = {
    "violence": 1.0, "harassment": 0.8, "medical": 1.3, "ejection": 1.0,
    "weapon": 0.0, "drugs": 0.0, "theft": 0.0,
}

# Direct effects on the log rate. exp(0.64) is about 1.9; exp(-0.62) is about
# 0.54, i.e. one extra door supervisor per 100 customers cuts serious incidents
# by about 46%.
TRUE_EFFECTS = {
    "event_serious": 0.64,
    "event_other": 0.25,
    "saturday": 0.10,
    "sunday": 0.0,   # smaller crowds on a Sunday (see SUNDAY_CROWD), same risk per customer
    "term_drugs": 0.20,
    "term_other": 0.05,
    "staff_serious": -0.62,
    "staff_ejection": 0.15,  # more staff spot and remove more people
    "staff_other": -0.05,
}
STAFF_CENTRE = 1.30
SUNDAY_CROWD = 0.55  # Sunday admissions as a share of a Friday
DISPERSION_SHAPE = 5.0  # night level gamma noise, creates overdispersion

# CITY EVENTS. Real Glasgow dates from data/glasgow_events.csv (sources in the
# file). Old Firm games are almost always on a Sunday lunchtime, and from
# Caleb's door experience the trouble comes on the night after the game, so
# the data includes Sunday nights and an Old Firm night is the night of the
# match. Fight nights also count on the night itself. Both are "high risk"
# nights. Big events (stadium concerts, the Commonwealth Games) count on the night.
EVENTS_FILE = Path(__file__).resolve().parent.parent / "data" / "glasgow_events.csv"
CITY_EFFECTS = {
    "high_risk_serious": 0.45,   # exp(0.45) is about 1.57
    "high_risk_other": 0.20,
    "big_event": 0.15,
    "football": 0.10,            # ordinary Celtic, Rangers and Scotland home games, cup finals
}
CITY_ADMISSIONS = {"high_risk": 1.10, "big_event": 1.15, "football": 1.05}
CITY_STAFFING = {"high_risk": 0.20, "big_event": 0.10, "football": 0.05}  # managers staff up for known dates

# NIGHTS ARE NOT INDEPENDENT. Weather, city mood and whatever else is going on
# in Glasgow that weekend hit every venue on the Friday, Saturday and Sunday
# together. This shared shock is on the log rate and is never seen by the model,
# so nights in the same weekend are correlated and ordinary standard errors are
# too narrow. The model clusters its standard errors by weekend to allow for it.
WEEKEND_SHOCK_SD = 0.15

HOURS = [22, 23, 0, 1, 2, 3]
HOUR_WEIGHTS = {
    "door": [0.20, 0.26, 0.25, 0.17, 0.10, 0.02],
    "late": [0.05, 0.12, 0.22, 0.30, 0.23, 0.08],
    "default": [0.08, 0.15, 0.24, 0.27, 0.19, 0.07],
}
TYPE_HOURS = {"weapon": "door", "ejection": "door", "violence": "late", "medical": "late"}

LOCATIONS = {
    "violence": {"dance floor": 0.35, "smoking area": 0.25, "bar": 0.20, "queue": 0.10, "toilets": 0.10},
    "weapon": {"front door": 0.70, "toilets": 0.15, "smoking area": 0.15},
    "harassment": {"dance floor": 0.60, "bar": 0.25, "smoking area": 0.15},
    "drugs": {"toilets": 0.60, "front door": 0.25, "dance floor": 0.15},
    "medical": {"dance floor": 0.30, "toilets": 0.25, "stairs": 0.20, "bar": 0.15, "smoking area": 0.10},
    "theft": {"dance floor": 0.40, "bar": 0.30, "cloakroom": 0.30},
    "ejection": {"front door": 0.45, "bar": 0.25, "dance floor": 0.20, "smoking area": 0.10},
}

# Report templates: (text, fixed location or None). {loc} is filled from the
# location. "Hard" templates are realistic but awkward wording that a keyword
# classifier can get wrong, so the classifier accuracy is honest.
TEMPLATES = {
    "violence": [
        ("Fight broke out at the {loc} between two males, both separated and ejected.", None),
        ("Male punched another customer at the {loc}. Victim had a cut lip. Police informed.", None),
        ("Assault reported near the {loc}. Aggressor detained until police arrived.", None),
        ("Two groups squaring up at the {loc}, punches thrown before staff intervened.", None),
        ("Female struck with a glass at the {loc}. Area cleared and CCTV saved.", None),
        ("Customer headbutted a member of door staff at the {loc}. Restrained and handed to police.", None),
    ],
    "violence_hard": [
        ("Altercation at the {loc}, one male needed first aid for a head injury.", None),
        ("Male fell over at the {loc} after being shoved by another customer, first aid given.", None),
    ],
    "weapon": [
        ("Knife found during search at the front door. Entry refused and police called.", "front door"),
        ("Customer seen with a blade at the {loc}. Detained, weapon secured, police attended.", None),
        ("Search found a knuckle duster on a male at the front door. Refused entry, police informed.", "front door"),
        ("Bottle held as a weapon at the {loc}. Male detained and police called.", None),
    ],
    "weapon_hard": [
        ("Male tried to hand something sharp to a friend through the fence at the {loc}, item seized.", None),
    ],
    "harassment": [
        ("Female reported being touched inappropriately on the {loc}. Male identified and ejected.", None),
        ("Customer reported unwanted sexual comments from a group at the {loc}.", None),
        ("Female said a male kept following her around the {loc} and would not leave her alone.", None),
        ("Groping reported at the {loc}. CCTV reviewed and suspect removed.", None),
    ],
    "harassment_hard": [
        ("Female upset at the {loc} and asked staff for help getting home, said a man had been bothering her.", None),
    ],
    "drugs": [
        ("Suspected cocaine found in a cubicle in the toilets, bagged and logged.", "toilets"),
        ("Male seen passing small bags to others at the {loc}. Searched, substances found, police informed.", None),
        ("Drugs found during search at the front door. Entry refused, items handed to police.", "front door"),
        ("Powder residue found on the cistern in the toilets. Area checked more often.", "toilets"),
        ("Customer caught taking pills at the {loc}. Ejected and pills seized.", None),
    ],
    "drugs_hard": [
        ("Male found in a cubicle in the toilets with a rolled up note and a bank card, ejected.", "toilets"),
    ],
    "medical": [
        ("Female collapsed at the {loc}, first aid given, recovered and left with friends.", None),
        ("Customer cut hand on broken glass at the {loc}. First aid given.", None),
        ("Male very intoxicated and unable to stand at the {loc}, ambulance called.", None),
        ("Customer fainted near the {loc}, placed in recovery position, paramedics attended.", None),
        ("Female twisted ankle on the stairs, first aid given.", "stairs"),
    ],
    "medical_hard": [
        ("Male slumped against the wall at the {loc}, friends took him home.", None),
    ],
    "theft": [
        ("Customer reported phone stolen at the {loc}. CCTV request logged.", None),
        ("Bag snatched from a table at the {loc}. Suspect not found.", None),
        ("Male caught pickpocketing at the {loc}. Detained and police called.", None),
        ("Jacket taken from the cloakroom using a fake ticket.", "cloakroom"),
        ("Customer reported wallet missing after leaving it at the {loc}.", None),
    ],
    "theft_hard": [
        ("Customer says her purse was lifted while she was dancing, she thinks by a male who punched the air and ran off.", "dance floor"),
    ],
    "ejection": [
        ("Male refused entry at the front door for being too intoxicated.", "front door"),
        ("Customer ejected from the {loc} for abusive behaviour towards bar staff.", None),
        ("Group refused entry after being aggressive in the queue.", "queue"),
        ("Male ejected for standing on furniture at the {loc} and ignoring warnings.", None),
        ("Customer asked to leave the {loc} for being drunk and disorderly.", None),
        ("Underage customer found with fake ID at the front door, ID confiscated and entry refused.", "front door"),
    ],
    "ejection_hard": [
        ("Male threatened staff saying he had a knife, nothing found on search. Ejected.", "front door"),
    ],
}
HARD_SHARE = 0.11


def in_term(d) -> bool:
    """Rough Scottish university term dates."""
    m, day = d.month, d.day
    if m in (1, 2, 3, 10, 11):
        return not (m == 1 and day < 12)
    if m == 4:
        return day <= 4
    if m == 9:
        return day >= 15
    if m == 12:
        return day <= 15
    return False


def saas_payments(first_year: int, last_year: int) -> list:
    """SAAS student loan payment dates and relative amounts.

    Based on Caleb's own 2025/26 payments: a double instalment in mid September
    (around the 15th), then the 7th of each month from October to May, moved
    back to the Friday before when the 7th falls on a weekend.
    """
    out = []
    for y in range(first_year, last_year + 1):
        sept = date(y, 9, 15)
        while sept.weekday() >= 5:
            sept += timedelta(days=1)
        out.append((sept, LOAN_SEPT_SCALE))
        for yy, m in [(y, 10), (y, 11), (y, 12)] + [(y + 1, mm) for mm in range(1, 6)]:
            d = date(yy, m, 7)
            if d.weekday() == 5:
                d -= timedelta(days=1)
            elif d.weekday() == 6:
                d -= timedelta(days=2)
            out.append((d, 1.0))
    return sorted(out)


def loan_status(d, payments: list) -> tuple:
    """Days since the last loan payment, and the fresh loan money on that night."""
    past = [(p, a) for p, a in payments if p <= d]
    if not past:
        return 99, 0.0
    p, amount = past[-1]
    days = (d - p).days
    money = amount * np.exp(-days / LOAN_DECAY_DAYS) if days <= 9 else 0.0
    return days, money


def party_season(d) -> bool:
    """Christmas works nights out, when company cards are behind the bar."""
    return (d.month == 11 and d.day >= 28) or (d.month == 12 and d.day <= 20)


def freshers_week(d) -> bool:
    return d.month == 9 and 15 <= d.day <= 21


def city_calendar(path: Path = EVENTS_FILE) -> tuple:
    """Sets of dates that are high risk, big event and ordinary football nights."""
    ev = pd.read_csv(path, parse_dates=["date"])
    high_risk, big, football = set(), set(), set()
    for _, e in ev.iterrows():
        d = e.date.date()
        if e.category == "old_firm":
            high_risk.add(d)
        elif e.category == "fight_night":
            high_risk.add(d)
        elif e.category == "football":
            football.add(d)
        else:
            big.add(d)
    return high_risk, big, football - high_risk


def make_nights(rng: np.random.Generator, years: float = 2, venues: list = None,
                start: str = "2025-01-03") -> pd.DataFrame:
    venues = venues or list(VENUES)
    fridays = pd.date_range(start, periods=int(round(52 * years)), freq="7D")
    payments = saas_payments(fridays[0].year - 1, fridays[-1].year + 1)
    high_risk_dates, big_dates, football_dates = city_calendar()
    shocks = {fri: rng.normal(0, WEEKEND_SHOCK_SD) for fri in fridays}
    m = MONEY_EFFECTS
    rows = []
    for venue in venues:
        v = VENUES[venue]
        for fri in fridays:
            salary = 25 <= fri.day <= 31  # the weekend after the usual payday
            for ts in (fri, fri + pd.Timedelta(days=1), fri + pd.Timedelta(days=2)):
                d = ts.date()
                saturday, sunday = ts.dayofweek == 5, ts.dayofweek == 6
                event = rng.random() < v["event_prob"]
                term = in_term(d)
                days, loan_money = loan_status(d, payments)
                party, freshers = party_season(d), freshers_week(d)
                high_risk, big_event = d in high_risk_dates, d in big_dates
                football = d in football_dates
                # Components of log drinks per head, kept so the truth can be checked
                c_loan = m["loan"] * v["students"] * loan_money
                c_salary = m["salary"] * (1 - v["students"]) * salary
                c_cards = m["cards"] * v["corporate"] * party
                c_freshers = m["freshers"] * v["students"] * freshers
                money = c_loan + c_salary + c_cards + c_freshers

                expected = v["capacity"] * v["fill"]
                expected *= (1.12 if saturday else 1) * (SUNDAY_CROWD if sunday else 1)
                expected *= (1.25 if event else 1) * (1.08 if term else 1)
                expected *= np.exp(ADMISSIONS_RESPONSE * money)
                expected *= (CITY_ADMISSIONS["high_risk"] if high_risk else 1)
                expected *= (CITY_ADMISSIONS["big_event"] if big_event else 1)
                expected *= (CITY_ADMISSIONS["football"] if football else 1)
                admissions = expected * rng.lognormal(0, 0.12)
                admissions = int(min(admissions, v["capacity"] * 0.98))
                drinks_per_head = v["drinks"] * np.exp(money + rng.normal(0, DRINKS_NOISE))
                # Managers staff up for events: this confounds a naive comparison
                ratio = v["staff_ratio"] + (0.25 if event else 0) + rng.normal(0, 0.30)
                ratio += CITY_STAFFING["high_risk"] * high_risk + CITY_STAFFING["big_event"] * big_event
                ratio += CITY_STAFFING["football"] * football
                staff = max(2, int(round(max(ratio, 0.5) * admissions / 100)))
                rows.append(dict(
                    date=d.isoformat(), weekend=fri.date().isoformat(), venue=venue, saturday=int(saturday), sunday=int(sunday),
                    event=int(event),
                    term=int(term), freshers=int(freshers), high_risk=int(high_risk),
                    big_event=int(big_event), football=int(football), salary_payday=int(salary),
                    loan_weekend=int(days <= 6), loan_days=days, party_season=int(party),
                    student_share=v["students"], corporate_share=v["corporate"],
                    admissions=admissions, door_staff=staff,
                    drinks_sold=int(round(drinks_per_head * admissions)),
                    _c_loan=c_loan, _c_salary=c_salary, _c_cards=c_cards, _c_freshers=c_freshers,
                    _noise=np.log(drinks_per_head / v["drinks"]) - money, _shock=shocks[fri],
                ))
    nights = pd.DataFrame(rows)
    nights["staff_per_100"] = (nights.door_staff / nights.admissions * 100).round(3)
    nights["drinks_per_head"] = (nights.drinks_sold / nights.admissions).round(3)
    nights.insert(0, "night_id", np.arange(1, len(nights) + 1))
    return nights


TRUTH_COLS = ["_c_loan", "_c_salary", "_c_cards", "_c_freshers", "_noise"]


def expected_counts(nights: pd.DataFrame, drop: tuple = ()) -> pd.DataFrame:
    """Expected count of each incident type on each night (vectorised).

    `drop` removes money components (for example ("_c_loan",)) to get the
    counterfactual night without that money, which is how the true effects
    are worked out.
    """
    e = TRUE_EFFECTS
    staff_gap = nights.staff_per_100 - STAFF_CENTRE
    log_drinks = nights[[c for c in TRUTH_COLS if c not in drop]].sum(axis=1)
    risk = nights.venue.map(lambda v: VENUES[v]["risk"])
    out = {}
    for t, base in BASE_RATES.items():
        log_mu = np.log(base * nights.admissions / 1000) + risk
        log_mu += e["saturday"] * nights.saturday + e["sunday"] * nights.sunday
        log_mu += DRINK_ELASTICITY[t] * log_drinks
        if t in SERIOUS_TYPES:
            log_mu += e["event_serious"] * nights.event + e["staff_serious"] * staff_gap
        else:
            log_mu += e["event_other"] * nights.event
            log_mu += (e["staff_ejection"] if t == "ejection" else e["staff_other"]) * staff_gap
        log_mu += (e["term_drugs"] if t == "drugs" else e["term_other"]) * nights.term
        c = CITY_EFFECTS
        log_mu += (c["high_risk_serious"] if t in SERIOUS_TYPES else c["high_risk_other"]) * nights.high_risk
        log_mu += c["big_event"] * nights.big_event + c["football"] * nights.football
        log_mu += nights._shock
        out[t] = np.exp(log_mu)
    return pd.DataFrame(out, index=nights.index)


def true_rate_ratio(nights: pd.DataFrame, flag: str, component: str, types: set) -> float:
    """True effect of fresh money on the nights it applies to.

    Compares expected incidents per customer with and without that money, on
    the nights where `flag` is 1. Admissions are held fixed, so this is the
    effect on the rate per customer, which is what the model estimates.
    """
    sub = nights[nights[flag] == 1]
    cols = list(types)
    actual = expected_counts(sub)[cols].sum().sum()
    without = expected_counts(sub, drop=(component,))[cols].sum().sum()
    return float(actual / without)


def write_report(rng: np.random.Generator, itype: str) -> tuple:
    pool = TEMPLATES[f"{itype}_hard"] if rng.random() < HARD_SHARE else TEMPLATES[itype]
    text, fixed_loc = pool[rng.integers(len(pool))]
    if fixed_loc:
        loc = fixed_loc
    else:
        locs = LOCATIONS[itype]
        loc = rng.choice(list(locs), p=list(locs.values()))
    hours = HOUR_WEIGHTS[TYPE_HOURS.get(itype, "default")]
    hour = int(rng.choice(HOURS, p=hours))
    minute = int(rng.integers(0, 60))
    return text.format(loc=loc), loc, f"{hour:02d}:{minute:02d}"


def make_reports(rng: np.random.Generator, nights: pd.DataFrame) -> pd.DataFrame:
    mus = expected_counts(nights)
    rows = []
    for i, night in nights.iterrows():
        frailty = rng.gamma(DISPERSION_SHAPE, 1 / DISPERSION_SHAPE)
        for itype, mu in mus.loc[i].items():
            for _ in range(rng.poisson(mu * frailty)):
                text, loc, time = write_report(rng, itype)
                rows.append(dict(night_id=night.night_id, date=night.date, venue=night.venue,
                                 time=time, location=loc, text=text, true_type=itype))
    reports = pd.DataFrame(rows)
    # Sort within each night by clock time across midnight
    reports["_order"] = reports.time.str[:2].astype(int).map(lambda h: h if h >= 12 else h + 24)
    reports = reports.sort_values(["night_id", "_order", "time"]).drop(columns="_order")
    reports.insert(0, "report_id", [f"R{i:05d}" for i in range(1, len(reports) + 1)])
    return reports.reset_index(drop=True)


def main(out_dir: Path) -> pd.DataFrame:
    """Write the data and return the nights with the hidden truth columns."""
    rng = np.random.default_rng(SEED)
    nights = make_nights(rng)
    reports = make_reports(rng, nights)
    out_dir.mkdir(parents=True, exist_ok=True)
    nights.drop(columns=TRUTH_COLS + ["_shock"]).to_csv(out_dir / "nights.csv", index=False)
    reports.to_csv(out_dir / "reports.csv", index=False)
    print(f"Generated {len(nights)} venue nights and {len(reports)} incident reports.")
    return nights


if __name__ == "__main__":
    main(Path(__file__).resolve().parent.parent / "data")
