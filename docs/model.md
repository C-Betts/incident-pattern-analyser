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

Ordinary football is in the calendar too: Celtic and Rangers home games in every competition, Scotland matches at Hampden and the cup finals there, 114 games in all, of which 73 fall on a Friday, Saturday or Sunday. They raise crowds and serious incidents a little and managers add a few staff for them. The point of including them is not the football effect itself but to stop a match that happens to fall on a payday weekend being read as a money effect. About two thirds of these dates were read from summaries of the Wikipedia season pages rather than checked line by line, and the file marks them as unverified.

The values used for every *a* and *g* are in `src/generate_data.py`. They are my own assumptions, chosen to be plausible rather than measured, which matters because the power analysis depends on them.

## Three predictions that could fail

If the mechanism is right, three things should be true in real data, and if any of them is false then the explanation is wrong or incomplete.

1. Each kind of money matters most where its customers are. The student loan effect should be largest at student venues, the salary effect should be largest where there are fewest students, and the party season effect should be largest at venues with a corporate crowd. This is tested by interacting each money flag with the venue's customer mix.
2. Money changes drink related incidents and not weapons, drugs or theft. If paydays raised every type of incident equally then the cause would more likely be bigger crowds, which the admissions offset already allows for, rather than drinking.
3. Once drinks per head is in the model, the money effects disappear. If money only matters because it buys drinks, then holding drinks per head fixed should leave nothing for the paydays to explain. This needs till data, which venues already keep, and it is the most direct of the three tests.

There is a further prediction that the simulation builds in but the model does not yet test separately. When the 7th falls on a weekend the loan lands on the Friday, so students have the money on the night itself rather than three or four days earlier, and the student loan effect should be larger in those months.

## A fourth test: prevention or recording?

Incident logs only contain what staff see and write down, so more door staff could mean more fights in the log even when there are fewer fights. Ejections are almost all recording, because removing someone is the job itself. If extra staff only made incidents easier to record, serious incidents and ejections would rise by the same proportion, so the gap between the two staffing effects, fitted together, measures prevention. This works even when the two pull against each other so that serious incidents in the log barely move. It rests on one assumption: that extra staff raise recording by the same proportion for fights as for ejections. The test is checked in `src/power.py` against three made up worlds where the answer is known.

## Assumptions needed to fit limited data

A single venue might have around 150 venue nights a year, and only around twenty five of those fall on a student loan weekend, so the model only works if some structure is assumed rather than learned from the data. These are the assumptions it makes, and what would break each one.

1. Effects multiply rather than add, which is what the log link means. A payday that raises the rate by 20% does so on a quiet night and on a busy one. This would fail if, for example, paydays only mattered on nights that were already busy.
2. Nights in different weekends are independent once the covariates are known. Nights in the same weekend are not: weather, city mood and whatever else is on in Glasgow hit every venue on the Friday, Saturday and Sunday together. The simulation now includes a shared weekend shock, and the model clusters its standard errors by weekend, which keeps the intervals honest. A bad night that changes the next week's rota would still break this, and the model checks for it by looking at whether one weekend's leftover variation predicts the next one's.
3. Effects are shared across venues, apart from the differences the customer mix explains. Without this the model would need to estimate every effect separately at every venue, and there is not enough data for that.
4. Reporting stays consistent over time. If a new manager starts logging every refused entry, the data will show a rise in incidents that has nothing to do with paydays.
5. There are no unmeasured causes that line up with paydays, which is needed if the results are to be read as cause and effect. A big football fixture that happened to fall on payday weekends would be mistaken for a payday effect, which is why the Old Firm, big event and ordinary football dates are now in the model. The calendar still leaves out most Hydro and SEC events.
6. The variation around the expected count is roughly a constant multiple of the Poisson variation, which is what quasi Poisson assumes. The estimated dispersion of about 1.2 to 1.5 is consistent with this.

## A Bayesian version for small datasets

A single venue's year of logs is too little for p values to be much use, because "not significant" does not mean "no effect". The Bayesian model in `src/bayes.py` answers the question a manager actually has: given what has been seen so far, how likely is it that loan weekends raise incidents, and by how much? It is fitted with PyMC and differs from the quasi Poisson model in three ways.

1. Partial pooling. Each venue has its own effect for each kind of money, written as an average effect, plus a slope on the venue's student or corporate share, plus a venue departure that is kept small. A venue with little data is pulled towards the pattern the mechanism predicts from its customer mix.
2. The shared weekend shock is a random effect for each weekend rather than something allowed for by clustering.
3. Counts are negative binomial.

The priors on the money effects are normal with a standard deviation of 0.5 on the log rate ratio, which says that a payday is unlikely to double or halve incidents. On the main data the model converges cleanly, recovers the weekend shock (0.14 against a true 0.15) and agrees closely with a frequentist mixed model fitted in R with lme4.

The more useful result is the pilot. Fitted to the student venue month by month, the chance that loan weekends raise incidents goes from 54% after three months to 83% after a year and 95% after two years, while the quasi Poisson p value is still 0.24 after a year. After a year the answer is between 78% and 84% whatever prior is used, so it is the data rather than the assumption doing the work. Simulating a one year pilot 40 times with realistic effects, a rule of acting when the chance is above 90% acts 12% of the time, against 2% for waiting for p below 0.05, and in a world with no money effect it acts 8% of the time against 5%. Neither method can make one venue's year say more than it holds, but the Bayesian one lets a manager choose that trade off rather than having it fixed at 5%.

## How much data is enough

The power analysis in `src/power.py` simulates the same mechanism many times at different sizes and counts how often each effect is found. With two years of data from four venues and the effect sizes of the main simulation, the staffing effect is found every time and the Old Firm effect 72% of the time, however each money effect is found less than half the time, and the test of who gets the money needs considerably more. Those effect sizes are my own assumptions, and the staffing one in particular is far bigger than a real door team could expect, so the analysis is repeated with realistic effects: one extra supervisor per 100 customers cutting serious incidents by 15%, every money effect half as big, and Old Firm nights 1.25 times as risky. Then even six years from four venues finds the staffing effect only 75% of the time and the student loan effect 31% of the time. How much data is enough depends almost entirely on how big the real effects are, which is the strongest argument for pooling venues or using the city wide police counts. One student venue on its own finds the student loan effect about as often as all four venues together, because that is where the effect is concentrated, so a real pilot should start at the venue where the effect ought to be largest.

## Data that could be used on real venues

The most useful is till data, which gives drinks per head for the third test, followed by the venue's own incident logs. Public sources can then add the calendar and the setting. These are workplace employment in finance and professional services by small area from the Business Register and Employment Survey (on Nomis), which shows where corporate customers come from, and the published SAAS payment schedule. Fixtures at Hampden, Celtic Park and Ibrox are also public, as are events at the Hydro, the SEC and the Barrowland, and university term dates, and some of these are already in the events calendar. Police Scotland does not publish street level crime data, and its published figures are monthly by ward, which is too coarse for a payday effect within the month, so daily counts for the city centre would need a Freedom of Information request.
