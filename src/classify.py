"""Classify free text incident reports into incident types.

This is a transparent keyword baseline. Rules are checked in priority order
(the most serious type wins when a report mentions several). To swap in an
LLM, replace classify_report() with a function that takes the text and
returns one of TYPES; the rest of the pipeline is unchanged. In a real
deployment, a person would check low confidence and serious labels.
"""

import re

import pandas as pd

TYPES = ["weapon", "harassment", "violence", "theft", "drugs", "medical", "ejection"]
SERIOUS_TYPES = {"violence", "weapon", "harassment"}

KEYWORDS = {
    "weapon": ["knife", "blade", "weapon", "knuckle duster", "machete"],
    "harassment": ["touched inappropriately", "sexual", "groping", "groped", "following her",
                   "would not leave her alone", "harass"],
    "violence": ["fight", "punch", "assault", "struck", "headbutt", "shoved", "squaring up",
                 "hit ", "kicked", "glassed"],
    "theft": ["stolen", "snatched", "pickpocket", "taken from", "missing", "theft"],
    "drugs": ["cocaine", "drug", "substance", "pills", "powder", "small bags"],
    "medical": ["first aid", "collapsed", "ambulance", "fainted", "paramedic", "unable to stand",
                "recovery position", "injury"],
    "ejection": ["ejected", "refused entry", "asked to leave", "fake id", "disorderly",
                 "abusive"],
}
PATTERNS = {t: re.compile("|".join(re.escape(k) for k in KEYWORDS[t]), re.I) for t in TYPES}


def classify_report(text: str) -> str:
    for t in TYPES:
        if PATTERNS[t].search(text):
            return t
    return "other"


def classify(reports: pd.DataFrame) -> pd.DataFrame:
    out = reports.copy()
    out["predicted_type"] = out.text.map(classify_report)
    out["serious"] = out.predicted_type.isin(SERIOUS_TYPES).astype(int)
    return out


def evaluate(reports: pd.DataFrame) -> dict:
    """Compare predictions with the true labels (only possible on synthetic data)."""
    correct = reports.predicted_type == reports.true_type
    true_serious = reports.true_type.isin(SERIOUS_TYPES)
    pred_serious = reports.predicted_type.isin(SERIOUS_TYPES)
    confusion = pd.crosstab(reports.true_type, reports.predicted_type)
    return dict(
        accuracy=correct.mean(),
        serious_recall=(pred_serious & true_serious).sum() / true_serious.sum(),
        serious_precision=(pred_serious & true_serious).sum() / pred_serious.sum(),
        confusion=confusion,
        errors=reports.loc[~correct, ["report_id", "text", "true_type", "predicted_type"]],
    )
