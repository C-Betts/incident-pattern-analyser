# Booking venue results (simulated data)

Everything here comes from simulated data, with effects built in so the answers can be checked. None of it is a finding about a real venue. Rerun with `python run_bookings.py`; the design is in `docs/bookings.md`.

## The data

Two years of one fictional venue, room by room: 1,270 room nights, of which 645 are booked functions and 625 are walk in nights in the bar and club. Across them 6,515 incidents happened and 1,835 were written down (28%). 136 reports did not say which room they came from and could not be linked to a booking. The keyword classifier got 94% of the written reports right.

## What gets written down

| What happened | Incidents | Share written down |
| --- | --- | --- |
| Ejection or person asked to leave | 4,435 | 12% |
| Small fight, no injury | 437 | 42% |
| Medical | 702 | 59% |
| Drugs | 212 | 55% |
| Theft | 187 | 54% |
| Harassment | 245 | 76% |
| Big fight (injury, glass or police) | 264 | 97% |
| Weapon | 33 | 94% |

Small fights were written down 13% of the time under the most relaxed head doorman and 64% under the strictest. On nights with more than 1,200 guests in the building, 24% of incidents were written down, against 31% on quieter nights.

## Serious incidents: the log against the truth

Serious means violence, weapons and harassment, as the classifier labels them. The truth is the effect on every serious incident, written down or not.

| Effect | Truth | Everything that happened | Written log | Written log with head doorman |
| --- | --- | --- | --- | --- |
| Wedding (vs dinner) | 1.48 | 1.47 | 1.70 (0.91 to 3.15) | 1.72 (0.92 to 3.19) |
| Works night out (vs dinner) | 1.41 | 1.76 | 2.63 (1.39 to 4.96) | 2.69 (1.41 to 5.12) |
| Birthday party (vs dinner) | 1.73 | 2.08 | 2.22 (1.08 to 4.55) | 2.17 (1.05 to 4.49) |
| Student or graduation ball (vs dinner) | 1.82 | 2.07 | 2.79 (1.13 to 6.90) | 3.11 (1.23 to 7.85) |
| Drinks package or tokens (vs cash bar) | 1.15 | 1.03 | 0.91 (0.59 to 1.42) | 0.89 (0.57 to 1.38) |
| Open bar (vs cash bar) | 1.45 | 1.78 | 1.92 (1.20 to 3.08) | 1.82 (1.14 to 2.91) |
| Each hour past midnight | 1.19 | 1.25 | 1.14 (0.89 to 1.46) | 1.11 (0.87 to 1.42) |
| Salary payday | 1.10 | 1.11 | 1.08 (0.87 to 1.34) | 1.07 (0.86 to 1.32) |
| Student loan weekend | 1.13 | 1.05 | 1.02 (0.78 to 1.33) | 0.93 (0.74 to 1.18) |
| One extra door supervisor per 100 guests | 0.75 | 0.66 | 0.64 (0.44 to 0.93) | 0.62 (0.43 to 0.90) |

The intervals from the written log with the head doorman in the model contain the true value for 9 of the 10 effects. The staffing estimate is 0.62 against a true 0.75. Because big fights are nearly always written down, the log is a fair record of serious incidents, and under recording mostly costs precision rather than causing bias. Dispersion is 1.11 for the written log.

![Estimates against the truth](effects_serious.png)

One dataset can be lucky or unlucky, so the whole pipeline was rerun on 200 simulated datasets. Mean estimate is the geometric mean across them, coverage is how often the 95% interval contained the truth, and found is how often the effect was significant at 5%.

| Effect | Truth | Mean estimate, written log | Coverage | Found, written log | Found, everything that happened |
| --- | --- | --- | --- | --- | --- |
| Wedding (vs dinner) | 1.48 | 1.53 | 95% | 30% | 48% |
| Works night out (vs dinner) | 1.41 | 1.47 | 93% | 22% | 32% |
| Birthday party (vs dinner) | 1.73 | 1.77 | 90% | 38% | 62% |
| Student or graduation ball (vs dinner) | 1.81 | 1.89 | 94% | 40% | 59% |
| Drinks package or tokens (vs cash bar) | 1.15 | 1.15 | 92% | 12% | 13% |
| Open bar (vs cash bar) | 1.45 | 1.41 | 94% | 26% | 40% |
| Each hour past midnight | 1.19 | 1.19 | 96% | 24% | 35% |
| Salary payday | 1.10 | 1.10 | 96% | 12% | 18% |
| Student loan weekend | 1.13 | 1.13 | 93% | 17% | 21% |
| One extra door supervisor per 100 guests | 0.75 | 0.77 | 94% | 34% | 56% |

Coverage from the written log runs from 90% to 96%, so the intervals are honest. The price of under recording shows in the last two columns: effects are found less often from the written log than they would be if everything were written down.

## Is the drop down to less being written up?

To check, the same incidents were kept and only the share written down was changed. Each row below is 200 simulated datasets, with the head doorman in the model and a true staffing effect of 0.75 (25% fewer serious incidents).

| What gets written down | Serious incidents written (average) | Staffing estimate | Interval width (high divided by low) | Coverage | Staffing effect found |
| --- | --- | --- | --- | --- | --- |
| Everything written down | 839 | 0.77 | 1.67 | 95% | 52% |
| Every fight written down, big or small | 735 | 0.76 | 1.72 | 93% | 51% |
| As simulated (only big things written down) | 485 | 0.77 | 1.93 | 92% | 34% |
| Only big fights and weapons written down | 322 | 0.76 | 2.16 | 94% | 26% |

The staffing estimate stays between 0.76 and 0.77 in every row, so writing less down does not make staff look less effective. What falls is the number of serious incidents in the data, from 839 to 322, which widens the interval and cuts the chance of finding the effect from 52% to 26%. The drop is down to less being written up, and nothing else changes between the rows.

![Less written down](recording_scenarios.png)

This holds because the simulation assumes recording has nothing to do with staffing, and door work backs that up: only the bigger things get written up whatever the number of staff, so a short staffed team writes up about the same amount. If that turned out to be wrong at a real venue, short staffed nights would look calmer than they were and the estimate itself would shrink towards no effect, which the clicker would show.

## Why the total count of incidents misleads

The written log is mostly the serious end, so a model of all written incidents measures something different from a model of all incidents. Some effects on every incident against the same effects on the written log:

| Effect | Every incident | Written log |
| --- | --- | --- |
| Open bar (vs cash bar) | 1.45 | 1.81 |
| One extra door supervisor per 100 guests | 1.04 | 0.81 |
| Each hour past midnight | 1.23 | 1.28 |
| Wedding (vs dinner) | 1.52 | 1.30 |

Staffing shows it most. More staff cut serious incidents but spot and remove more people, so on every incident the two pull against each other, while the written log, which hardly includes ejections, shows mainly the fall.

## The ejection clicker

The clicker ran from 2026-09-01 to the end of 2026 on 209 room nights and was used on 193. On those nights 881 people were put out, the clicker counted 844, and the log has 87 written ejections. So the log holds about 10% of ejections and the clicker about 96%.

Test 4 asks whether more staff prevent incidents or only record more of them, by comparing the staffing effect on serious incidents with the effect on ejections. A gap below 1 means prevention. The true gap is 0.75 / 1.16 = 0.65.

| Ejections counted by | Gap | 95% interval | p value |
| --- | --- | --- | --- |
| Written log, two years | 0.65 | 0.43 to 0.99 | 0.043 |
| Clicker, four month pilot | 0.42 | 0.22 to 0.83 | 0.013 |
| Clicker, if it ran for two years | 0.60 | 0.45 to 0.79 | 0.000 |

Across the 200 simulated datasets, Test 4 found prevention 48% of the time using written ejections, 14% with the four month clicker pilot and 58% with two years of clicks. The log held on average 8% of the people put out.

Written ejections do about as well as two years of clicks here because whether an ejection is written up has nothing to do with staffing, which matches door work: the few that get written down are the bigger ones, whatever the number of staff. The clicker still counts ten times as many, and it does not depend on anyone deciding an ejection was worth writing up. Four months of clicks is too short on its own, and two years of clicks would answer the question more often than not.

## A risk score for each booking

A model trained on the 2025 log scored the 325 booked functions in 2026 before they happened. The fifth of bookings it rated riskiest had 45% of the serious incidents written down in 2026 (on average 46% across the 200 simulated datasets).

| Risk band (1 lowest) | Bookings | Serious incidents predicted | Written down |
| --- | --- | --- | --- |
| 1 | 65 | 2.2 | 1 |
| 2 | 65 | 5.7 | 3 |
| 3 | 65 | 12.6 | 11 |
| 4 | 65 | 21.6 | 24 |
| 5 | 65 | 41.8 | 32 |

### Does the score beat the guest count?

Bigger bookings have more incidents, and a manager already knows the headcount, so the fair test is whether the score beats simply ranking bookings by the number of guests. In this dataset the biggest fifth of bookings had 41% of the serious incidents, against 45% for the score. Across 200 simulated datasets, with the score trained on the full log and on logs with fewer serious incidents in them, the share in the top fifth was:

| Serious incidents in the training year | Risk score | Guest count only | True risk (the best possible) |
| --- | --- | --- | --- |
| 243 | 45.9% | 46.8% | 50.2% |
| 73 | 40.7% | 46.8% | 50.2% |
| 24 | 34.6% | 46.8% | 50.2% |

With the full log the score minus the guest count is -0.9 percentage points (95% interval -1.7 to -0.1). So the score does not beat the guest count here, and it falls further behind when the venue has fewer serious incidents to learn from. Even the true risk only does a little better, because in this simulation most of the difference between bookings is their size. A score would have to earn its place by finding bookings that are riskier than their size suggests, and a real pilot should test it against the guest count and the manager's own judgement.

Turned into staffing, with the model's own staffing effect, for a Saturday booking and a target of no more than 0.3 written serious incidents per booking:

| Booking | Expected at 1 supervisor per 100 | Door staff needed |
| --- | --- | --- |
| Wedding, 220 guests, drinks package, finishes 1am | 0.28 | 3 |
| Wedding, 220 guests, open bar, finishes 2am | 0.67 | 8 |
| Works night out, 120 guests, open bar, finishes 2am | 0.51 | 4 |
| Birthday party, 90 guests, cash bar, finishes 1am | 0.18 | 1 |
| Corporate dinner, 150 guests, drinks package, finishes midnight | 0.11 | 2 |
| Graduation ball, 350 guests, drinks package, finishes 2am | 0.68 | 12 |

These numbers only show how the tool would work. The effects are invented, and a real venue would need its own data and a manager's judgement on top.
