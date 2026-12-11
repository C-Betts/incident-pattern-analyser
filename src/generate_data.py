"""Generate a synthetic nightlife incident dataset.

Everything here is made up. The venues are fictional, and no real logs,
names or locations are used. The data has known effects built in (see
TRUE_EFFECTS), so we can check whether the analysis recovers them.

Outputs:
    data/nights.csv    one row per venue night (admissions, staffing, flags)
    data/reports.csv   one row per incident report (free text plus true type)
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026

VENUES = {
    # capacity, typical fill, door supervisors per 100 customers, baseline risk (log scale)
    "Northgate Club": dict(capacity=1100, fill=0.62, staff_ratio=1.15, risk=0.15, event_prob=0.16),
    "Quay Street Bar": dict(capacity=650, fill=0.70, staff_ratio=1.30, risk=0.00, event_prob=0.12),
    "Old Mill Late Bar": dict(capacity=420, fill=0.66, staff_ratio=1.45, risk=-0.15, event_prob=0.10),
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

# Effects on the log rate. exp(0.64) is about 1.9; exp(-0.62) is about 0.54,
# i.e. one extra door supervisor per 100 customers cuts serious incidents by
# about 46%; exp(0.17) is about 1.19.
TRUE_EFFECTS = {
    "event_serious": 0.64,
    "event_other": 0.25,
    "payday": 0.17,
    "saturday": 0.10,
    "term_drugs": 0.20,
    "term_other": 0.05,
    "staff_serious": -0.62,
    "staff_ejection": 0.15,  # more staff spot and remove more people
    "staff_other": -0.05,
}
STAFF_CENTRE = 1.30
DISPERSION_SHAPE = 5.0  # night level gamma noise, creates overdispersion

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


def in_term(d: pd.Timestamp) -> bool:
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


def make_nights(rng: np.random.Generator) -> pd.DataFrame:
    fridays = pd.date_range("2024-01-05", periods=104, freq="7D")
    rows = []
    for venue, v in VENUES.items():
        for fri in fridays:
            payday = 25 <= fri.day <= 31  # the weekend after the usual payday
            for date in (fri, fri + pd.Timedelta(days=1)):
                saturday = date.dayofweek == 5
                event = rng.random() < v["event_prob"]
                term = in_term(date)
                expected = v["capacity"] * v["fill"]
                expected *= (1.12 if saturday else 1) * (1.25 if event else 1)
                expected *= (1.10 if payday else 1) * (1.08 if term else 1)
                admissions = expected * rng.lognormal(0, 0.12)
                admissions = int(min(admissions, v["capacity"] * 0.98))
                # Managers staff up for events: this confounds a naive comparison
                ratio = v["staff_ratio"] + (0.25 if event else 0) + rng.normal(0, 0.30)
                staff = max(2, int(round(max(ratio, 0.5) * admissions / 100)))
                rows.append(dict(
                    date=date.date().isoformat(), venue=venue, saturday=int(saturday),
                    payday=int(payday), event=int(event), term=int(term),
                    admissions=admissions, door_staff=staff,
                ))
    nights = pd.DataFrame(rows)
    nights["staff_per_100"] = (nights.door_staff / nights.admissions * 100).round(3)
    nights.insert(0, "night_id", np.arange(1, len(nights) + 1))
    return nights


def expected_counts(night: pd.Series) -> dict:
    e = TRUE_EFFECTS
    staff_gap = night.staff_per_100 - STAFF_CENTRE
    out = {}
    for t, base in BASE_RATES.items():
        log_mu = np.log(base * night.admissions / 1000) + VENUES[night.venue]["risk"]
        log_mu += e["payday"] * night.payday + e["saturday"] * night.saturday
        if t in SERIOUS_TYPES:
            log_mu += e["event_serious"] * night.event + e["staff_serious"] * staff_gap
        else:
            log_mu += e["event_other"] * night.event
            log_mu += (e["staff_ejection"] if t == "ejection" else e["staff_other"]) * staff_gap
        log_mu += (e["term_drugs"] if t == "drugs" else e["term_other"]) * night.term
        out[t] = np.exp(log_mu)
    return out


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
    rows = []
    for _, night in nights.iterrows():
        frailty = rng.gamma(DISPERSION_SHAPE, 1 / DISPERSION_SHAPE)
        for itype, mu in expected_counts(night).items():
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


def main(out_dir: Path) -> None:
    rng = np.random.default_rng(SEED)
    nights = make_nights(rng)
    reports = make_reports(rng, nights)
    out_dir.mkdir(parents=True, exist_ok=True)
    nights.to_csv(out_dir / "nights.csv", index=False)
    reports.to_csv(out_dir / "reports.csv", index=False)
    print(f"Generated {len(nights)} venue nights and {len(reports)} incident reports.")


if __name__ == "__main__":
    main(Path(__file__).resolve().parent.parent / "data")
