# The booking venue simulation

The main simulation follows four venues night by night. This one follows a single large venue room by room, because many big city centre venues make most of their money from bookings, and a booking tells you a great deal before the night starts: what kind of event it is, how many guests are coming, what the bar arrangement is and when it finishes. That opens up a more practical question than the payday one, which is what kind of booking leads to trouble and how many door staff it needs.

Everything here is simulated. The venue is fictional, and the effects are my own assumptions, built in so the method can be checked against a known answer. The code is in `src/booking_sim.py` and `src/booking_model.py`, and `python run_bookings.py` writes the results to `outputs/bookings/results.md`.

## The venue

There are three function rooms (a ballroom for about 420, a gallery for about 160 and a private room for about 60), a public bar open Thursday to Sunday and a basement club on Fridays and Saturdays. Each room on each open night is one row, called a booking, from January 2025 to December 2026. The function rooms are booked for weddings, works nights out, birthday parties, student or graduation balls and corporate or charity dinners, with weddings mostly on summer Saturdays and works nights out crowding into the Christmas party season. Each booking has a headcount, a bar package (cash bar, drinks package or tokens, or open bar), a finish time and a number of door staff. Managers put more staff on birthdays, balls, open bars, late finishes and Old Firm nights, so a simple comparison of staffing and incidents is confounded, as it would be in real life.

## How incidents happen

Incidents per guest depend on the type of booking, on how late it runs and on drinks per head, which in turn depend on the bar package, the finish time and fresh money (student loan weekends for students, salary weekends for everyone else). Drinks raise drink related incidents (violence, harassment, medical calls and ejections) but not weapons, drugs or theft, as in the main simulation. One extra door supervisor per 100 guests cuts serious incidents by 25%, which is a more realistic size than the 46% in the main simulation, and raises ejections by 16%, because more staff spot and remove more people. Every room in the building shares a weekly shock, so the model clusters its standard errors by week.

## How incidents get written down

From door work, most ejections are never recorded. Someone cut off and asked to leave usually just leaves, and a report is normally only filled in when something big happens, like a fight. The simulation builds that in. Every incident happens whether or not anyone writes it down, and the chance it reaches the log depends on what it was:

| What happened | Chance of being written down |
| --- | --- |
| Ejection or person asked to leave | 10% |
| Small fight with no injury | 35% |
| Drugs or theft | 50% |
| Medical | 60% |
| Harassment | 75% |
| Big fight (injury, glass or police) or weapon | 97% |

Those are the chances under an average head doorman on an ordinary night. Head doormen differ, with some writing up far more than others, and on nights with more than 1,200 guests in the building fewer things are written down. About 7% of reports do not say which room they came from, so they cannot be linked to a booking and are left out. The simulation assumes that whether something is written down does not depend on how many staff are on. From door work that is how it goes: the bigger things get written up whatever the staffing, so a short staffed team writes up about the same amount.

## The ejection clicker

From September 2026 one door supervisor in each room carries a tally clicker, presses it every time someone is put out of the venue (an ejection, or the person removed after a fight or a harassment report) and writes the total on the end of night sheet. The clicker is forgotten on about one night in ten and misses about one press in twenty. This tests an idea from door work: ejections go unrecorded because writing them up is not worth the time when nothing serious happens, and a click takes no time at all.

## What the model does

Counts per booking come from the keyword classifier, with guests as the exposure, and the model is a quasi Poisson regression with errors clustered by week. It controls for the type of booking, the bar package, the finish time, the day of the week, the paydays, Old Firm nights and staffing, and optionally the head doorman. Four checks follow:

1. **The log against the truth.** Effects on serious incidents estimated from the written log, set against the true effects and against the same model fitted to everything that happened, which only a simulation can see. The whole pipeline is repeated on 200 simulated datasets to measure bias, interval coverage and how often each effect is found.
2. **Why the total count misleads.** The same model on all incidents and on all written incidents, to show that the written log measures a different thing.
3. **The clicker.** How much of what happens reaches the log, and Test 4 from the main project (do more staff prevent incidents or only record more of them?) using clicks instead of written ejections.
4. **A booking risk score.** A model trained on 2025 scores the 2026 bookings before they happen. It is compared with simply ranking bookings by guest count, which a manager can do without a model, and with the true risk, which is the best any score could do. The staffing effect turns a score into a recommended number of door staff for a booking.

## Assumptions to check with a real venue

- Big fights are nearly always written down. If they are not, the log undercounts the outcome that matters most.
- Whether something is written down does not depend on staffing. From door work this is right: only the bigger things get written up whatever the number of staff, so a short staffed team writes up about the same amount. If a real venue turned out to be different, the staffing effect from the written log would be biased towards no effect, and the clicker would show it.
- Each report says which room it came from, or can be matched to a booking by its time and location.
- The type of booking, the headcount, the bar package and the finish time are recorded in the booking system and match what happened on the night.
- Staffing is set by rules a manager could describe, so the model can control for the reasons behind it.
