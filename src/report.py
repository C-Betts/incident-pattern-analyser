"""Build the charts and a self contained HTML report."""

import base64
import html
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#257de0"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

SYNTHETIC_NOTE = "Synthetic data: fictional venues, simulated reports"


def _finish(fig, ax, title, path: Path) -> str:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
    fig.text(0.01, 0.01, SYNTHETIC_NOTE, fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor="white")
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def chart_by_hour(by_hour: pd.Series, path: Path) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    labels = [f"{h}:00" for h in by_hour.index]
    ax.bar(labels, by_hour.values, color=BLUE, width=0.6)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("Incident reports")
    peak = int(np.argmax(by_hour.values))
    ax.annotate(f"{by_hour.values[peak]}", (peak, by_hour.values[peak]), ha="center",
                va="bottom", xytext=(0, 3), textcoords="offset points", color=INK)
    return _finish(fig, ax, "Incidents by hour of night (all venues)", path)


def chart_locations(by_loc: pd.Series, path: Path) -> str:
    s = by_loc.sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.barh(s.index, s.values, color=BLUE, height=0.6)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Serious incidents (violence, weapons, harassment)")
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v}", va="center", color=INK, fontsize=9)
    return _finish(fig, ax, "Where serious incidents happen", path)


def chart_forest(rr: pd.DataFrame, path: Path) -> str:
    t = rr.sort_values("rate_ratio")
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = np.arange(len(t))
    ax.hlines(y, t.ci_low, t.ci_high, color=BLUE, linewidth=2)
    ax.plot(t.rate_ratio, y, "o", color=BLUE, markersize=7, markeredgecolor="white")
    ax.axvline(1, color=AXIS, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{x:g}×" for x in ticks])
    ax.minorticks_off()
    ax.set_yticks(y)
    ax.set_yticklabels(t.index)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0.38, 2.4)
    ax.set_xlabel("Rate ratio with 95% CI (log scale, 1× = no effect)")
    return _finish(fig, ax, "What drives serious incidents", path)


def _table(df: pd.DataFrame, fmt: dict = None, index_name: str = "") -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for idx, row in df.iterrows():
        cells = "".join(
            f"<td class='num'>{fmt.get(c, '{}').format(v)}</td>" if isinstance(v, (int, float, np.number))
            else f"<td>{html.escape(str(v))}</td>"
            for c, v in row.items())
        rows.append(f"<tr><th scope='row'>{html.escape(str(idx))}</th>{cells}</tr>")
    return (f"<table><thead><tr><th>{html.escape(index_name)}</th>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


def _rr_table(rr: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Rate ratio": rr.rate_ratio.map("{:.2f}".format),
        "95% CI": [f"{a:.2f} to {b:.2f}" for a, b in zip(rr.ci_low, rr.ci_high)],
        "Change": rr.change_pct.map(lambda v: f"{'+' if v >= 0 else ''}{v:.0f}%"),
        "p value": rr.p_value.map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"),
    }, index=rr.index)


def build(ctx: dict, out_dir: Path) -> Path:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    hs, rr_s, rr_all, ev = ctx["hotspots"], ctx["rr_serious"], ctx["rr_all"], ctx["eval"]

    img_hour = chart_by_hour(hs["by_hour"], fig_dir / "incidents_by_hour.png")
    img_loc = chart_locations(hs["serious_by_location"], fig_dir / "serious_by_location.png")
    img_forest = chart_forest(rr_s, fig_dir / "rate_ratios_serious.png")

    staff = rr_s.loc["One extra door supervisor per 100 customers"]
    event = rr_s.loc["Event night"]
    payday = rr_all.loc["Payday weekend"]
    peak_hour = hs["by_hour"].idxmax()
    top_loc = hs["serious_by_location"].index[0]

    findings = [
        f"One extra door supervisor per 100 customers is linked to {-staff.change_pct:.0f}% fewer serious "
        f"incidents per customer (95% CI {100 * (1 - staff.ci_high):.0f}% to {100 * (1 - staff.ci_low):.0f}%), "
        f"after controlling for the venue, event nights and the calendar. Without those controls the estimate "
        f"falls to {100 * (1 - ctx['naive_staff']):.0f}%, because managers already put more staff on for event "
        f"nights, which are riskier.",
        f"Event nights have around {event.rate_ratio:.1f} times the usual rate of serious incidents per "
        f"customer, on top of the bigger crowd.",
        f"Payday weekends have around {payday.change_pct:.0f}% more incidents overall per customer.",
        f"Reports peak around {peak_hour}:00, and most serious incidents happen on the {top_loc}.",
    ]

    conf = ev["confusion"]
    kpis = [
        (f"{ctx['n_nights']:,}", "venue nights"),
        (f"{ctx['n_reports']:,}", "incident reports"),
        (f"{ev['accuracy']:.0%}", "classifier accuracy"),
        (f"{ctx['dispersion']:.2f}", "dispersion (serious model)"),
    ]
    errors = ev["errors"].head(6)
    conf_html = _table(conf, index_name="True type")
    errors_html = _table(errors.set_index("report_id"), index_name="Report")
    kpi_html = "".join(f"<div class='kpi'><b>{v}</b><span>{k}</span></div>" for v, k in kpis)
    findings_html = "".join(f"<li>{f}</li>" for f in findings)

    page = f"""<!DOCTYPE html>
<html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Incident pattern analyser report</title>
<style>
  :root {{ --ink:#191919; --ink2:#666; --line:#e7e7e7; --page:#f9f9f9; --blue:#257de0; }}
  body {{ margin:0; background:var(--page); color:var(--ink);
         font:15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  main {{ max-width:860px; margin:0 auto; padding:40px 24px 64px; }}
  h1 {{ font-size:28px; margin:0 0 4px; }} h2 {{ font-size:19px; margin:40px 0 12px; }}
  .sub {{ color:var(--ink2); margin:0 0 20px; }}
  .note {{ background:#fff; border:1px solid var(--line); border-left:4px solid var(--blue);
          padding:12px 16px; border-radius:6px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:24px 0; }}
  .kpi {{ background:#fff; border:1px solid var(--line); border-radius:8px; padding:14px 16px; }}
  .kpi b {{ display:block; font-size:26px; font-variant-numeric:tabular-nums; }}
  .kpi span {{ color:var(--ink2); font-size:13px; }}
  ul.findings li {{ margin-bottom:10px; }}
  figure {{ background:#fff; border:1px solid var(--line); border-radius:8px; margin:16px 0; padding:8px; }}
  figure img {{ width:100%; display:block; }}
  table {{ border-collapse:collapse; width:100%; background:#fff; font-size:13.5px; margin:12px 0; }}
  th, td {{ border-bottom:1px solid var(--line); padding:7px 10px; text-align:left; }}
  thead th {{ color:var(--ink2); font-weight:600; }}
  td.num, .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .scroll {{ overflow-x:auto; }}
  @media (max-width:640px) {{ .kpis {{ grid-template-columns:repeat(2,1fr); }} }}
</style></head>
<body><main>
<h1>Incident pattern analyser</h1>
<p class="sub">What free text incident reports can show about staffing and risk</p>
<p class="note">All data here is synthetic. The venues are fictional and every report was generated by
<code>src/generate_data.py</code> with known effects built in, so the results can be checked against the true values.
None of these numbers describe a real venue.</p>

<div class="kpis">{kpi_html}</div>

<h2>Main findings</h2>
<ul class="findings">{findings_html}</ul>

<h2>What drives serious incidents</h2>
<figure><img alt="Rate ratios with 95% confidence intervals for serious incidents" src="data:image/png;base64,{img_forest}"></figure>
<div class="scroll">{_table(_rr_table(rr_s), index_name="Serious incidents")}</div>
<div class="scroll">{_table(_rr_table(rr_all), index_name="All incidents")}</div>
<p class="sub">Quasi Poisson regression on {ctx['n_nights']} venue nights, with log admissions as the offset.
Dispersion: {ctx['dispersion']:.2f} (serious), {ctx['dispersion_all']:.2f} (all). A rate ratio of 0.80 means 20% fewer incidents per customer.</p>

<h2>When and where</h2>
<figure><img alt="Bar chart of incident reports by hour" src="data:image/png;base64,{img_hour}"></figure>
<figure><img alt="Bar chart of serious incidents by location" src="data:image/png;base64,{img_loc}"></figure>

<h2>How good is the classifier?</h2>
<p>Each report is labelled by a keyword classifier, and because the data is synthetic the true label is known.
The classifier is {ev['accuracy']:.1%} accurate overall. For serious incidents its recall is {ev['serious_recall']:.1%}
and its precision is {ev['serious_precision']:.1%}. In the table, rows are the true types and columns are the predicted types.</p>
<div class="scroll">{conf_html}</div>
<p>These are some of the reports it gets wrong. Errors like these are why a real system would use an LLM, with a person checking the serious cases.</p>
<div class="scroll">{errors_html}</div>

<h2>Limitations</h2>
<p>The data is simulated, so the report shows that the method works but says nothing about real venues. The staffing
result is an association rather than proof of cause, because in reality staffing is set according to the trouble a manager
expects, and real data would need careful controls or a planned change in staffing before it could be read as cause and
effect. Incident logs also only include what staff see and write down, which means more staff could lead to more incidents
being recorded. Finally, keyword rules miss unusual wording, so the next step is an LLM classifier with a person checking
the serious labels.</p>
</main></body></html>"""
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
