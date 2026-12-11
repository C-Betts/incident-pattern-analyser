# Incident pattern analyser: one page summary

Caleb Betts, December 2026. Python (pandas, statsmodels and matplotlib), with the model cross checked in R.

## The problem

Security teams write an incident report each time something happens, whether that is a fight, a refused entry or a medical call. In my experience as an SIA licensed door supervisor these reports are mostly filed and seldom analysed, even though together they could help answer questions that managers currently decide on instinct, such as how many staff an event night needs and which parts of a venue need the most cover.

## What I built

I built a pipeline that turns free text incident reports into evidence. Real incident logs are confidential, so I simulated 624 venue nights at three fictional venues, with 1,926 reports, and built known effects into the data. Because the true answer is known, I could test whether the method actually finds it.

Each report is classified as one of seven incident types using keyword rules. These are 92% accurate overall and pick up 93% of serious incidents, and the mistakes mostly come from reports written in unusual ways. The counts for each night then go into a quasi Poisson regression with admissions as the exposure, which means every effect is measured as a change in risk per customer. I chose quasi Poisson because the nights vary more than a pure Poisson model allows (the estimated dispersion is 1.13), and ignoring this would make the confidence intervals too narrow.

## What it found

On the synthetic data, one extra door supervisor per 100 customers is linked to 44% fewer serious incidents (95% CI 27% to 57%), against a true value of 46%. Event nights have around 1.6 times the usual rate of serious incidents, and payday weekends have around 26% more incidents overall. The true values for these are 1.9 times and 19%, and both are inside the confidence intervals.

The most useful result for me was what happened without the controls. A simple model of staffing on its own gives a smaller effect of 40%, because managers already put more staff on for event nights, which are riskier. The regression separates the two, and this kind of bias is exactly what could lead a business to the wrong conclusion from its own data.

## Why it matters for risk

The project follows the same steps as non financial risk work, which involves taking messy operational records, classifying events consistently, measuring what drives them and being clear about uncertainty. The same approach could be applied to operational loss events, control failures or complaints. It also has clear limits. The staffing result is an association rather than proof of cause, staff can only log what they see, and a classifier would need a person to check serious labels before anyone acted on them.

## Next steps

I plan to replace the keyword rules with an LLM classifier checked by a person, and add public data such as football fixtures, term dates and weather. After that the same method could be used on other security records to help plan staffing, for example screening counts and gatehouse logs.
