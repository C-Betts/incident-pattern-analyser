# The model behind version 2

The first version of this project found that payday weekends had more incidents, however it did not say why, and a number without a reason is hard to act on. Version 2 writes the reason down as a model, builds it into the simulation, and then tests it in three ways that could fail. The idea came out of a conversation with an expert in AI and computing systems, who suggested turning the analysis into a proper mathematical model and asking what it would need in order to work on the small amount of data a real venue would have.

## The mechanism

The argument is that fresh money raises how much people drink, and that drinking raises the incidents that come from drinking. Three kinds of fresh money matter in Glasgow city centre.

1. Student loans. SAAS pays Scottish students a double instalment in mid September and then pays on the 7th of each month from October to May, moving the payment back to the Friday before when the 7th falls on a weekend. There are no payments in June, July or August.
2. Salaries, which for most people arrive at the end of the month, so the last weekend of the month is the salary payday weekend.
3. Company cards, which are most often behind the bar during the Christmas party season, from the end of November to around 20 December.

Each venue has its own mix of customers, so each kind of money should matter more at some venues than at others. For venue *v* on night *t*, with student share *s*, corporate share *c* and loan freshness *f* (which falls away as the loan gets older), drinks per head *D* are

```
log D[v,t] = log D0[v] + a_loan * s[v] * f[t] + a_salary * (1 - s[v]) * payday[t]
                       + a_cards * c[v] * party[t] + a_freshers * s[v] * freshers[t] + noise
```

and the expected number of incidents of type *k* is

```
log E[y[k,v,t]] = log admissions[v,t] + b0[k] + venue[v] + g[k] * (log D[v,t] - log D0[v])
                  + direct effects (event, Saturday, term, door staff per 100 customers)
```

The elasticity *g* is the percentage rise in an incident type for a 1% rise in drinks per head. In the simulation it is about 1 for violence, harassment, medical calls and ejections, and 0 for weapons, drugs and theft, because people usually arrive with a weapon or drugs already and theft depends on the crowd rather than on how much it drinks.

## City events

Some nights are busy across the whole city, so they are taken from a real calendar in `data/glasgow_events.csv`, with a source for every date, rather than made up. Old Firm games and fight nights are treated as high risk nights, which raise serious incidents directly, and stadium concerts and the Commonwealth Games are treated as big events. Managers know these dates in advance and put more staff on, which is the same confounding as with a venue's own event nights.

The calendar showed something I had not expected. Eight of the ten Old Firm games in 2025 and 2026 were on a Sunday lunchtime and one was on a Thursday, so only one fell on a Friday or Saturday night. From my own door work the trouble comes on the night after the game, so the data includes Sunday nights as well as Fridays and Saturdays, and an Old Firm night is the night of the match. Sunday crowds are assumed to be about 55% of a Friday's, with the same risk per customer.

The values used for every *a* and *g* are in `src/generate_data.py`. They are my own assumptions, chosen to be plausible rather than measured, which matters because the power analysis depends on them.

## Three predictions that could fail

If the mechanism is right, three things should be true in real data, and if any of them is false then the explanation is wrong or incomplete.

1. Each kind of money matters most where its customers are. The student loan effect should be largest at student venues, the salary effect should be largest where there are fewest students, and the party season effect should be largest at venues with a corporate crowd. This is tested by interacting each money flag with the venue's customer mix.
2. Money changes drink related incidents and not weapons, drugs or theft. If paydays raised every type of incident equally then the cause would more likely be bigger crowds, which the admissions offset already allows for, rather than drinking.
3. Once drinks per head is in the model, the money effects disappear. If money only matters because it buys drinks, then holding drinks per head fixed should leave nothing for the paydays to explain. This needs till data, which venues already keep, and it is the most direct of the three tests.

There is a further prediction that the simulation builds in but the model does not yet test separately. When the 7th falls on a weekend the loan lands on the Friday, so students have the money on the night itself rather than three or four days earlier, and the student loan effect should be larger in those months.

## Assumptions needed to fit limited data

A single venue might have around 150 venue nights a year, and only around twenty five of those fall on a student loan weekend, so the model only works if some structure is assumed rather than learned from the data. These are the assumptions it makes, and what would break each one.

1. Effects multiply rather than add, which is what the log link means. A payday that raises the rate by 20% does so on a quiet night and on a busy one. This would fail if, for example, paydays only mattered on nights that were already busy.
2. Nights are independent once the covariates are known. In reality a bad night can lead to more staff the next week, or a fight can carry over into a second night, and either would make the intervals too narrow.
3. Effects are shared across venues, apart from the differences the customer mix explains. Without this the model would need to estimate every effect separately at every venue, and there is not enough data for that.
4. Reporting stays consistent over time. If a new manager starts logging every refused entry, the data will show a rise in incidents that has nothing to do with paydays.
5. There are no unmeasured causes that line up with paydays, which is needed if the results are to be read as cause and effect. A big football fixture that happened to fall on payday weekends would be mistaken for a payday effect, which is why the Old Firm and big event dates are now in the model. The calendar is still incomplete, because it leaves out ordinary Celtic and Rangers home games, Scotland matches and most Hydro and SEC events.
6. The variation around the expected count is roughly a constant multiple of the Poisson variation, which is what quasi Poisson assumes. The estimated dispersion of about 1.2 to 1.5 is consistent with this.

A Bayesian version of the model would be a more honest way to fit very small datasets, because it would let the effects be pulled towards sensible prior values instead of being estimated from a handful of nights. That is the next step.

## How much data is enough

The power analysis in `src/power.py` simulates the same mechanism many times at different sizes and counts how often each effect is found. With two years of data from four venues the staffing effect is found almost every time and the Old Firm effect 72% of the time, however each money effect is found only about half the time, and the test of who gets the money needs considerably more. One student venue on its own finds the student loan effect about as often as all four venues together, because that is where the effect is concentrated, so a real pilot should start at the venue where the effect ought to be largest.

## Data that could be used on real venues

The most useful is till data, which gives drinks per head for the third test, followed by the venue's own incident logs. Public sources can then add the calendar and the setting. These are workplace employment in finance and professional services by small area from the Business Register and Employment Survey (on Nomis), which shows where corporate customers come from, and the published SAAS payment schedule. Fixtures at Hampden, Celtic Park and Ibrox are also public, as are events at the Hydro, the SEC and the Barrowland, and university term dates, and some of these are already in the events calendar. Police Scotland does not publish street level crime data, and its published figures are monthly by ward, which is too coarse for a payday effect within the month, so daily counts for the city centre would need a Freedom of Information request.
