"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).
"""

import html
import os
import time
from datetime import datetime

import gradio as gr
import pandas as pd

import env
import logbook
import monitor
import pipeline
from application import ApplicationError, parse_application

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Loan Screening Copilot"
DESCRIPTION = (
    "For credit analysts at a consumer lender. A risk model scores the loan application and "
    "Gemini writes a short credit memo; unclear or invalid cases go to a person."
)

REVIEW_LABELS = {
    "grey_zone": "Risk score in the grey zone",
    "llm_unavailable": "Credit memo unavailable",
    "memo_contradicts_score": "Memo disagrees with the score",
    "invalid_input": "Not a valid application",
}
BAND_LABELS = {"approve": "Approve", "review": "Review", "decline": "Decline"}
FEATURE_LABELS = {
    "loan_amnt": "Loan amount", "term": "Term", "int_rate": "Interest rate",
    "grade": "Credit grade", "annual_inc": "Annual income", "dti": "Debt-to-income",
    "emp_length": "Years employed", "home_ownership": "Home ownership", "purpose": "Purpose",
    # drift features (monitor.py)
    "grade_num": "Credit grade", "p_default": "Model probability of default", "confidence": "Model confidence",
    "n_words": "Words in invalid inputs",
}
SCALE_MAX = 0.60      # the risk scale shows 0% to 60%; higher probabilities sit at the right end
PORTFOLIO_AVG = 0.19  # default rate of the training data (models/metrics.json: 0.1948)

try:  # shown in the header; the model is loaded once and reused by pipeline.component_a
    MODEL_VERSION = pipeline._bundle()["version"]
except Exception:  # noqa: BLE001 - the header must never stop the app from starting
    MODEL_VERSION = "credit model"


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


# --- Look and feel -------------------------------------------------------------

# Same look as the team's slide deck: graphite background, cream text, white accent,
# green / amber / red for approve / review / decline, Libre Franklin.
_GRAPHITE = dict(
    body_background_fill="#1C1F22",
    body_text_color="#F2F1ED",
    body_text_color_subdued="#8D9395",
    background_fill_primary="#2A2E32",
    background_fill_secondary="#2F3438",
    border_color_primary="rgba(255,255,255,0.11)",
    border_color_accent="#F2F1ED",
    color_accent_soft="#3E4449",
    block_background_fill="#2A2E32",
    block_border_color="rgba(255,255,255,0.11)",
    block_label_background_fill="#33383D",
    block_label_text_color="#BCC0BF",
    block_title_text_color="#F2F1ED",
    block_info_text_color="#8D9395",
    block_shadow="none",
    panel_background_fill="#2F3438",
    input_background_fill="#33383D",
    input_border_color="rgba(255,255,255,0.14)",
    input_border_color_focus="#BCC0BF",
    input_placeholder_color="#8D9395",
    button_primary_background_fill="#F2F1ED",
    button_primary_background_fill_hover="#FFFFFF",
    button_primary_text_color="#1C1F22",
    button_primary_border_color="#F2F1ED",
    button_secondary_background_fill="#33383D",
    button_secondary_background_fill_hover="#3E4449",
    button_secondary_text_color="#F2F1ED",
    button_secondary_border_color="rgba(255,255,255,0.14)",
    table_even_background_fill="#2A2E32",
    table_odd_background_fill="#2F3438",
    table_border_color="rgba(255,255,255,0.11)",
    link_text_color="#F2F1ED",
    checkbox_label_background_fill="#33383D",
)
THEME = gr.themes.Base(
    primary_hue="zinc",
    neutral_hue="zinc",
    font=[gr.themes.GoogleFont("Libre Franklin"), "Arial", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
).set(block_border_width="1px", **_GRAPHITE, **{f"{k}_dark": v for k, v in _GRAPHITE.items()})

# Gradio switches to its light palette when the browser is in light mode; keep it dark
# so the app always matches the slides.
FORCE_DARK = """<script>
(function () {
  const keep = () => { if (!document.body.classList.contains('dark')) document.body.classList.add('dark'); };
  document.addEventListener('DOMContentLoaded', () => {
    keep();
    new MutationObserver(keep).observe(document.body, {attributes: true, attributeFilter: ['class']});
  });
})();
</script>"""

CSS = """
:root, .dark {
  --lsc-ok: #43A86E; --lsc-ok-t: #6CCB8F;
  --lsc-wait: #E9C46A; --lsc-wait-t: #E9C46A;
  --lsc-bad: #E5484D; --lsc-bad-t: #F27378;
  --lsc-pan: #33383D; --lsc-pan2: #2F3438; --lsc-trk: #3E4449; --lsc-hero: #212528;
  --lsc-line: rgba(255,255,255,.11); --lsc-tx: #F2F1ED; --lsc-tx2: #BCC0BF; --lsc-mute: #8D9395;
}
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
button[role="tab"] { font-size: 15px !important; }
button[role="tab"][aria-selected="true"] { color: #FFFFFF !important; font-weight: 600 !important; }
.lsc-num { font-variant-numeric: lining-nums tabular-nums; }

/* header: like the cover slide */
.lsc-hero { background: var(--lsc-hero); border: 1px solid var(--lsc-line); border-radius: 6px; padding: 26px 30px 22px; margin-bottom: 6px; }
.lsc-hero, .lsc-hero * { color: #FFFFFF !important; }  /* Gradio's text colour would win otherwise */
.lsc-hero .lsc-logo { color: #1C1F22 !important; }
.lsc-hero .lsc-sub, .lsc-hero .lsc-lead, .lsc-hero .lsc-spec span { color: var(--lsc-tx2) !important; }
.lsc-hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }
.lsc-brand { display: flex; align-items: center; gap: 16px; }
.lsc-logo { width: 46px; height: 46px; border-radius: 4px; background: #F2F1ED; display: grid; place-items: center;
  font-weight: 700; letter-spacing: -0.5px; font-size: 17px; }
.lsc-title { font-size: 28px; font-weight: 600; line-height: 1.1; letter-spacing: -.02em; }
.lsc-sub { font-size: 13px; margin-top: 4px; letter-spacing: .02em; }
.lsc-band { display: flex; gap: 6px; margin-top: 16px; }
.lsc-band i { width: 56px; height: 4px; border-radius: 2px; }
.lsc-live { display: inline-flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 500; padding: 6px 12px;
  border: 1px solid var(--lsc-line); border-radius: 999px; }
.lsc-live i { width: 8px; height: 8px; border-radius: 50%; background: var(--lsc-ok); }
.lsc-lead { margin: 14px 0 16px; font-size: 15px; max-width: 780px; line-height: 1.5; }
.lsc-specs { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; }
.lsc-spec { background: #2D3236; border-top: 3px solid var(--lsc-tx); padding: 10px 12px; }
.lsc-spec span { display: block; font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; }
.lsc-spec b { font-size: 13.5px; font-weight: 600; word-break: break-word; }

.lsc-warn { background: rgba(233,196,106,.10); border: 1px solid rgba(233,196,106,.4); color: var(--lsc-wait-t); border-radius: 4px;
  padding: 10px 14px; font-size: 14px; }
.lsc-section { font-size: 13px; font-weight: 600; letter-spacing: .05em; text-transform: uppercase; color: var(--lsc-mute); margin: 8px 0 -4px; }
.lsc-panel { background: var(--block-background-fill); border: 1px solid var(--lsc-line) !important; border-radius: 6px !important;
  padding: 14px 14px 6px !important; }
.lsc-panel-title { display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 15px; color: var(--lsc-tx); }
.lsc-panel-title small { font-weight: 400; color: var(--lsc-mute); font-size: 12.5px; }
.lsc-empty { border: 1px dashed var(--lsc-line); border-radius: 6px; padding: 22px; text-align: center; color: var(--lsc-mute); font-size: 14px; }
.lsc-note { font-size: 13.5px; color: var(--lsc-tx2); }

/* outcome banner */
.lsc-decision { border-radius: 6px; padding: 18px 22px 14px; border: 1px solid var(--lsc-line); border-left-width: 6px; background: var(--lsc-pan2); }
.lsc-decision.approve { border-left-color: var(--lsc-ok); background: rgba(67,168,110,.08); }
.lsc-decision.decline { border-left-color: var(--lsc-bad); background: rgba(229,72,77,.08); }
.lsc-decision.review  { border-left-color: var(--lsc-wait); background: rgba(233,196,106,.08); }
.lsc-decision-top { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 18px; align-items: center; }
.lsc-eyebrow { font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--lsc-mute); }
.lsc-decision-title { font-size: 23px; font-weight: 600; color: #FFFFFF; margin: 2px 0 8px; letter-spacing: -.02em; }
.lsc-reasons { display: flex; flex-wrap: wrap; gap: 6px; }
.lsc-reason { font-size: 12.5px; padding: 4px 11px; border-radius: 999px; background: rgba(233,196,106,.16); color: var(--lsc-wait-t); font-weight: 600; }
.lsc-metrics { display: grid; grid-template-columns: repeat(4, minmax(110px, 1fr)); gap: 8px; }
.lsc-metric { background: var(--lsc-pan); padding: 10px 14px; border-radius: 4px; }
.lsc-metric b { display: block; font-size: 21px; font-weight: 600; letter-spacing: -.02em; color: var(--lsc-tx); font-variant-numeric: tabular-nums; }
.lsc-metric span { font-size: 12px; color: var(--lsc-tx2); }
.lsc-casebar { display: flex; flex-wrap: wrap; gap: 6px 18px; margin-top: 14px; padding-top: 10px; border-top: 1px solid var(--lsc-line);
  font-size: 12.5px; color: var(--lsc-mute); font-family: "IBM Plex Mono", monospace; }
.lsc-casebar b { color: var(--lsc-tx); font-weight: 500; }

/* cards */
.lsc-card { background: var(--block-background-fill); border: 1px solid var(--lsc-line); border-radius: 6px; padding: 18px 20px; height: 100%; box-sizing: border-box; }
.lsc-card-head { display: flex; align-items: center; gap: 10px; margin-bottom: 14px; font-weight: 600; font-size: 16px; color: #FFFFFF; }
.lsc-step { width: 28px; height: 28px; border-radius: 50%; background: #F2F1ED; color: #26292C; display: grid; place-items: center; font-size: 13px; font-weight: 700; }
.lsc-muted { margin-left: auto; font-weight: 400; font-size: 12px; color: var(--lsc-mute); font-family: "IBM Plex Mono", monospace; }
.lsc-pd { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.lsc-pd-value { font-size: 46px; font-weight: 600; letter-spacing: -.03em; line-height: 1; color: #FFFFFF; font-variant-numeric: tabular-nums; }
.lsc-pd-label { font-size: 14px; color: var(--lsc-tx2); }
.lsc-pill { font-size: 12px; font-weight: 600; padding: 4px 11px; border-radius: 999px; margin-left: auto; }
.lsc-pill.approve, .lsc-pill.ok { background: rgba(67,168,110,.18); color: var(--lsc-ok-t); }
.lsc-pill.review, .lsc-pill.wait { background: rgba(233,196,106,.18); color: var(--lsc-wait-t); }
.lsc-pill.decline, .lsc-pill.bad { background: rgba(229,72,77,.18); color: var(--lsc-bad-t); }

.lsc-scale { position: relative; height: 12px; display: flex; margin: 20px 0 6px; }
.lsc-zone { height: 100%; }
.lsc-zone.approve { background: var(--lsc-ok); }
.lsc-zone.review  { background: var(--lsc-wait); }
.lsc-zone.decline { background: var(--lsc-bad); }
.lsc-marker { position: absolute; top: -7px; width: 4px; height: 26px; background: #F2F1ED; transform: translateX(-2px);
  box-shadow: 0 0 0 2px var(--block-background-fill); }
.lsc-avg { position: absolute; top: 14px; font-size: 11px; color: var(--lsc-mute); transform: translateX(-50%); white-space: nowrap; }
.lsc-avg::before { content: ""; position: absolute; left: 50%; top: -14px; height: 12px; border-left: 1px dashed var(--lsc-mute); }
.lsc-scale-labels { position: relative; height: 16px; font-size: 12px; font-weight: 600; color: var(--lsc-tx); margin-top: 16px; font-family: "IBM Plex Mono", monospace; }
.lsc-scale-labels span { position: absolute; transform: translateX(-50%); }

.lsc-drivers-title { font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--lsc-mute); margin: 20px 0 8px; }
.lsc-driver { display: grid; grid-template-columns: 150px 1fr 76px; gap: 10px; align-items: center; padding: 8px 0;
  border-top: 1px solid var(--lsc-line); font-size: 14px; color: var(--lsc-tx); }
.lsc-driver small { display: block; color: var(--lsc-mute); font-size: 12px; }
.lsc-bar { height: 10px; background: var(--lsc-trk); overflow: hidden; }
.lsc-bar i { display: block; height: 100%; }
.lsc-bar i.up { background: var(--lsc-bad); }
.lsc-bar i.down { background: var(--lsc-ok); }
.lsc-bar i.neutral { background: #A9AFB3; }
.lsc-effect { text-align: right; font-weight: 600; font-family: "IBM Plex Mono", monospace; }
.lsc-effect.up { color: var(--lsc-bad-t); }
.lsc-effect.down { color: var(--lsc-ok-t); }
.lsc-foot { font-size: 12px; color: var(--lsc-mute); margin-top: 12px; line-height: 1.5; }
.lsc-memo { font-size: 15.5px; line-height: 1.65; color: var(--lsc-tx); border-left: 3px solid #F2F1ED; padding: 2px 0 2px 16px; }
.lsc-rec { margin-top: 16px; display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--lsc-tx2); }
.lsc-rec .lsc-pill { margin-left: 0; }

/* monitoring */
.lsc-status { border-radius: 6px; padding: 16px 20px; border: 1px solid var(--lsc-line); border-left-width: 6px; display: flex; gap: 16px;
  align-items: flex-start; flex-wrap: wrap; background: var(--lsc-pan2); }
.lsc-status.ok { border-left-color: var(--lsc-ok); }
.lsc-status.bad { border-left-color: var(--lsc-bad); background: rgba(229,72,77,.08); }
.lsc-status-icon { font-size: 26px; line-height: 1; }
.lsc-status-title { font-size: 19px; font-weight: 600; color: #FFFFFF; letter-spacing: -.01em; }
.lsc-status > div:last-child { flex: 1; min-width: 0; text-align: left; }
.lsc-checks { display: grid; gap: 6px; margin-top: 8px; font-size: 13.5px; color: var(--lsc-tx); justify-items: start; text-align: left; }
.lsc-checks div { display: flex; gap: 10px; align-items: center; justify-content: flex-start; }
.lsc-checks .lsc-pill { margin-left: 0; min-width: 64px; text-align: center; }
.lsc-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.lsc-kpi { background: var(--lsc-pan); padding: 16px 18px; border-radius: 4px; }
.lsc-kpi span { display: block; font-size: 11.5px; letter-spacing: .05em; text-transform: uppercase; color: var(--lsc-mute); font-weight: 600; }
.lsc-kpi b { display: block; font-size: 30px; font-weight: 600; letter-spacing: -.03em; color: #FFFFFF; margin: 6px 0 2px; font-variant-numeric: tabular-nums; }
.lsc-kpi small { font-size: 12px; color: var(--lsc-tx2); }
.lsc-stack { display: flex; height: 18px; overflow: hidden; background: var(--lsc-trk); margin: 6px 0 12px; }
.lsc-stack i { display: block; height: 100%; }
.lsc-legend { display: flex; flex-wrap: wrap; gap: 8px 18px; font-size: 13.5px; color: var(--lsc-tx); }
.lsc-legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; margin-right: 6px; background: var(--c); }
.lsc-row { display: grid; grid-template-columns: 210px 1fr 64px; gap: 12px; align-items: center; padding: 8px 0;
  border-top: 1px solid var(--lsc-line); font-size: 14px; color: var(--lsc-tx); }
.lsc-row:first-of-type { border-top: 0; }
.lsc-drift { display: grid; grid-template-columns: 200px 1fr 70px 70px 80px; gap: 12px; align-items: center; padding: 8px 0;
  border-top: 1px solid var(--lsc-line); font-size: 14px; color: var(--lsc-tx); }
.lsc-drift.head { font-size: 11.5px; letter-spacing: .05em; text-transform: uppercase; color: var(--lsc-mute); border-top: 0; font-weight: 600; }
.lsc-drift .lsc-pill { margin-left: 0; text-align: center; }
.lsc-num { text-align: right; font-family: "IBM Plex Mono", monospace; }
.lsc-threshold { position: relative; }
.lsc-threshold::after { content: ""; position: absolute; top: -4px; bottom: -4px; left: var(--t); border-left: 2px dashed var(--lsc-wait); }

.lsc-footer { text-align: center; font-size: 12.5px; color: var(--lsc-mute); padding: 12px 0 4px; border-top: 1px solid var(--lsc-line); margin-top: 8px; }
"""

HEADER = f"""
<div class="lsc-hero">
  <div class="lsc-hero-top">
    <div class="lsc-brand">
      <div class="lsc-logo">LS</div>
      <div><div class="lsc-title">{TITLE}</div><div class="lsc-sub">AI-assisted credit risk triage for consumer lending</div></div>
    </div>
    <div class="lsc-live"><i></i>Live · human in the loop</div>
  </div>
  <div class="lsc-band"><i style="background:var(--lsc-ok)"></i><i style="background:var(--lsc-wait)"></i><i style="background:var(--lsc-bad)"></i></div>
  <p class="lsc-lead">{DESCRIPTION}</p>
  <div class="lsc-specs">
    <div class="lsc-spec"><span>① Risk model</span><b>{html.escape(MODEL_VERSION)}</b></div>
    <div class="lsc-spec"><span>② Credit memo</span><b>Gemini · prompt {pipeline.PROMPT_VERSION}</b></div>
    <div class="lsc-spec"><span>③ Credit policy</span><b>Approve &lt; {pipeline.APPROVE_BELOW:.0%} · decline ≥ {pipeline.DECLINE_ABOVE:.0%}</b></div>
    <div class="lsc-spec"><span>④ Oversight</span><b>Grey zone and exceptions to an analyst</b></div>
  </div>
</div>
"""

FOOTER = (
    '<div class="lsc-footer">Decision support only: a credit analyst makes the final decision. '
    "Prototype trained on public Lending Club data (US, 2007 to 2018). No personal data is stored.</div>"
)


# --- App tab -----------------------------------------------------------------

FORM_FIELDS = ["loan_amnt", "term", "int_rate", "grade", "annual_inc", "dti", "emp_length", "home_ownership", "purpose"]


def to_line(*values) -> str:
    """The form's fields as the one-line application text that pipeline.run reads.

    Empty fields are left out, so the parser reports them as missing (and the case
    goes to a person) instead of the app guessing a value.
    """
    parts = []
    for name, value in zip(FORM_FIELDS, values):
        if value is None or str(value).strip() == "":
            continue
        if isinstance(value, (int, float)):
            value = f"{value:.10g}"  # 12000.0 -> 12000, never 1.2e+04
        parts.append(f"{name}={value}")
    return "; ".join(parts)


def empty(text: str) -> str:
    return f'<div class="lsc-empty">{text}</div>'


def affordability(app: dict) -> dict:
    """Plain arithmetic on the application (not the model): instalment and income ratios."""
    r, n, amount = app["int_rate"] / 1200, app["term"], app["loan_amnt"]
    instalment = amount * r / (1 - (1 + r) ** -n) if r > 0 else amount / n
    return {
        "instalment": instalment,
        "payment_to_income": instalment / (app["annual_inc"] / 12),
        "loan_to_income": amount / app["annual_inc"],
    }


def decision_html(record: dict) -> str:
    """The outcome banner: what happens to this case, why, the key numbers and the case details."""
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    reasons = b.get("review_reasons", [])
    if record["review"]:
        kind, title = "review", "Sent to an analyst for review"
        detail = "".join(f'<span class="lsc-reason">{html.escape(REVIEW_LABELS.get(r, r))}</span>' for r in reasons)
    else:
        kind = b.get("recommendation", a.get("band", "review"))
        title = f"{BAND_LABELS.get(kind, kind.title())}: no analyst review needed"
        detail = '<span class="lsc-note">Score, policy band and memo agree. Handled automatically, with a routine spot check.</span>'

    metrics = ""
    if "error" not in a:
        try:
            ratios = affordability(parse_application(record["input_summary"]))
            boxes = [
                (f"{a['probability_default']:.1%}", "Probability of default"),
                (f"${ratios['instalment']:,.0f}", "Est. monthly instalment"),
                (f"{ratios['payment_to_income']:.1%}", "Instalment / monthly income"),
                (f"{ratios['loan_to_income']:.2f}x", "Loan / annual income"),
            ]
            metrics = '<div class="lsc-metrics">' + "".join(
                f'<div class="lsc-metric"><b>{v}</b><span>{k}</span></div>' for v, k in boxes) + "</div>"
        except (ApplicationError, KeyError, ZeroDivisionError):
            metrics = ""

    try:
        when = datetime.fromisoformat(record["timestamp"]).strftime("%d %b %Y, %H:%M UTC")
    except (KeyError, ValueError):
        when = ""
    casebar = (
        f'<div class="lsc-casebar"><span>Case <b>{record["id"][:8].upper()}</b></span><span>{when}</span>'
        f'<span>Processed in <b>{record["latency_s"]:.1f} s</b></span><span><b>{record["tokens"]}</b> tokens</span>'
        f'<span>Cost <b>€{record["cost_eur"]:.4f}</b></span><span>Logged for monitoring</span></div>'
    )
    return (
        f'<div class="lsc-decision {kind}"><div class="lsc-decision-top"><div><div class="lsc-eyebrow">Outcome</div>'
        f'<div class="lsc-decision-title">{title}</div><div class="lsc-reasons">{detail}</div></div>{metrics}</div>'
        f'{casebar}</div>'
    )


def risk_card(a: dict) -> str:
    """Component A's output: probability, where it sits on the policy scale, and the top drivers."""
    head = '<div class="lsc-card-head"><span class="lsc-step">A</span>Risk model<span class="lsc-muted">Calibrated gradient boosting</span></div>'
    if "error" in a:
        return (f'<div class="lsc-card">{head}<div class="lsc-decision-title">Not scored</div>'
                f'<div class="lsc-note">Refused before scoring: {html.escape(a["error"])}.</div></div>')

    p, band = a["probability_default"], a["band"]
    approve, decline = pipeline.APPROVE_BELOW, pipeline.DECLINE_ABOVE

    def pos(x: float) -> float:
        return 100 * min(x, SCALE_MAX) / SCALE_MAX

    scale = (
        '<div class="lsc-scale">'
        f'<div class="lsc-zone approve" style="width:{pos(approve):.1f}%"></div>'
        f'<div class="lsc-zone review" style="width:{pos(decline) - pos(approve):.1f}%"></div>'
        f'<div class="lsc-zone decline" style="width:{100 - pos(decline):.1f}%"></div>'
        f'<div class="lsc-marker" style="left:{pos(p):.1f}%" title="This application: {p:.1%}"></div>'
        f'<div class="lsc-avg" style="left:{pos(PORTFOLIO_AVG):.1f}%">avg {PORTFOLIO_AVG:.0%}</div>'
        '</div>'
        '<div class="lsc-scale-labels">'
        f'<span style="left:0%;transform:none">0%</span>'
        f'<span style="left:{pos(approve):.1f}%">{approve:.0%}</span>'
        f'<span style="left:{pos(decline):.1f}%">{decline:.0%}</span>'
        f'<span style="left:100%;transform:translateX(-100%)">{SCALE_MAX:.0%}+</span>'
        '</div>'
    )

    biggest = max((abs(d["effect_pp"]) for d in a["drivers"]), default=1) or 1
    rows = []
    for d in a["drivers"]:
        value = f"{d['value']:g}" if isinstance(d["value"], float) else str(d["value"])
        direction = "up" if d["effect_pp"] > 0 else "down"
        verb = "raises risk" if d["effect_pp"] > 0 else "lowers risk"
        rows.append(
            f'<div class="lsc-driver"><div>{FEATURE_LABELS.get(d["feature"], d["feature"])}'
            f'<small>{html.escape(value)} · {verb}</small></div>'
            f'<div class="lsc-bar"><i class="{direction}" style="width:{100 * abs(d["effect_pp"]) / biggest:.0f}%"></i></div>'
            f'<div class="lsc-effect {direction}">{d["effect_pp"]:+.1f} pp</div></div>'
        )

    return (
        f'<div class="lsc-card">{head}'
        f'<div class="lsc-pd"><span class="lsc-pd-value">{p:.1%}</span>'
        f'<span class="lsc-pd-label">probability of default</span>'
        f'<span class="lsc-pill {band}">{BAND_LABELS.get(band, band)} band</span></div>'
        f'{scale}'
        f'<div class="lsc-drivers-title">What drives this score</div>{"".join(rows)}'
        '<div class="lsc-foot">Effect: change in the probability, in percentage points, compared with typical applicants. '
        f'Policy: approve below {approve:.0%}, decline at {decline:.0%} or above, analyst review in between.</div>'
        '</div>'
    )


def memo_card(record: dict) -> str:
    """Component B's output: the memo and its recommendation."""
    b = record["outputs"]["component_b"]
    version = record["versions"].get("component_b", "") if "error" not in record["outputs"]["component_a"] else "not called"
    head = f'<div class="lsc-card-head"><span class="lsc-step">B</span>Credit memo<span class="lsc-muted">{html.escape(version)}</span></div>'
    rec = b.get("recommendation", "review")
    return (
        f'<div class="lsc-card">{head}<div class="lsc-memo">{html.escape(b["reply"])}</div>'
        f'<div class="lsc-rec">Memo recommendation <span class="lsc-pill {rec}">{BAND_LABELS.get(rec, rec.title())}</span></div>'
        '</div>'
    )


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Fill in the application first.")
    record = serve(raw_input)
    a = record["outputs"]["component_a"]
    return a, memo_card(record), decision_html(record), record["id"], risk_card(a)


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Run a request first.")
        return
    logbook.log_feedback(request_id, value)
    gr.Info("Thanks for the feedback.")


# --- Monitoring tab ----------------------------------------------------------

def outcomes(logs: pd.DataFrame) -> pd.Series:
    """approve / decline for cases handled automatically, review for the rest."""
    rec = logs["recommendation"] if "recommendation" in logs else logs["outputs"].map(
        lambda o: (o or {}).get("component_b", {}).get("recommendation") if isinstance(o, dict) else None)
    return rec.where(~logs["review"].astype(bool), "review").fillna("review")


def status_html(logs: pd.DataFrame, reference: pd.DataFrame | None, fired: list[str]) -> str:
    n = len(logs)
    rated = logs["feedback"].dropna() if n else pd.Series(dtype=float)
    if reference is None:
        drift_line = ("wait", "Drift check off: run <code>main.py reference</code> and commit <code>monitoring/</code>")
    elif n < monitor.MIN_WINDOW:
        drift_line = ("wait", f"Input drift: starts after {monitor.MIN_WINDOW} applications ({n} so far)")
    else:
        drift_line = ("ok", f"Input drift: checked on the last {min(n, monitor.WINDOW)} applications against {len(reference)} reference applications")
    if len(rated) < monitor.MIN_WINDOW:
        fb_line = ("wait", f"Analyst feedback: alerts after {monitor.MIN_WINDOW} ratings ({len(rated)} so far)")
    else:
        fb_line = ("ok", f"Analyst feedback: {(rated.astype(float) < 0).mean():.0%} 👎 (alert above {monitor.THUMBS_DOWN_ALERT:.0%})")
    checks = "".join(f'<div><span class="lsc-pill {k}">{"Active" if k == "ok" else "Waiting"}</span>{t}</div>'
                     for k, t in (drift_line, fb_line))
    if fired:
        items = "".join(f'<div><span class="lsc-pill bad">Alert</span>{html.escape(m).replace("`", "")}</div>' for m in fired)
        return (f'<div class="lsc-status bad"><div class="lsc-status-icon">🚨</div><div>'
                f'<div class="lsc-status-title">{len(fired)} alert{"s" if len(fired) > 1 else ""}: investigate before trusting automatic decisions</div>'
                f'<div class="lsc-checks">{items}{checks}</div></div></div>')
    return (f'<div class="lsc-status ok"><div class="lsc-status-icon">✅</div><div>'
            f'<div class="lsc-status-title">All monitoring checks normal</div><div class="lsc-checks">{checks}</div></div></div>')


def kpis_html(logs: pd.DataFrame) -> str:
    if logs.empty:
        return empty("No applications screened yet. Run one in the App tab, then refresh.")
    n = len(logs)
    review = logs["review"].astype(bool)
    pd_col = logs["p_default"] if "p_default" in logs else logs.get("f_p_default", pd.Series(dtype=float))
    pd_mean = pd.to_numeric(pd_col, errors="coerce").mean()
    rated = logs["feedback"].dropna().astype(float)
    tiles = [
        ("Applications screened", f"{n:,}", f"since {logs['timestamp'].min():%d %b %Y}"),
        ("Decided automatically", f"{1 - review.mean():.0%}", f"{(~review).sum()} cases, spot-checked"),
        ("Sent to an analyst", f"{review.mean():.0%}", f"{review.sum()} cases"),
        ("Mean probability of default", "-" if pd.isna(pd_mean) else f"{pd_mean:.1%}", f"training portfolio {PORTFOLIO_AVG:.0%}"),
        ("Median latency", f"{logs['latency_s'].median():.1f} s", f"p95 {logs['latency_s'].quantile(.95):.1f} s"),
        ("Cost per application", f"€{logs['cost_eur'].mean():.4f}", f"total €{logs['cost_eur'].sum():.3f}"),
        ("Analyst feedback 👎", f"{(rated < 0).mean():.0%}" if len(rated) else "-", f"{len(rated)} ratings"),
    ]
    return '<div class="lsc-kpis">' + "".join(
        f'<div class="lsc-kpi"><span>{k}</span><b>{v}</b><small>{s}</small></div>' for k, v, s in tiles) + "</div>"


def mix_html(logs: pd.DataFrame) -> str:
    head = '<div class="lsc-card-head">Decision mix<span class="lsc-muted">all screened applications</span></div>'
    if logs.empty:
        return f'<div class="lsc-card">{head}<div class="lsc-note">No data yet.</div></div>'
    counts = outcomes(logs).value_counts()
    n = counts.sum()
    parts = [("approve", "Auto approve", "#43A86E"), ("review", "Analyst review", "#E9C46A"), ("decline", "Auto decline", "#E5484D")]
    bar = "".join(f'<i style="width:{100 * counts.get(k, 0) / n:.1f}%;background:{c}" title="{label}"></i>' for k, label, c in parts)
    legend = "".join(f'<span style="--c:{c}">{label} <b>{counts.get(k, 0)}</b> ({counts.get(k, 0) / n:.0%})</span>' for k, label, c in parts)
    return f'<div class="lsc-card">{head}<div class="lsc-stack">{bar}</div><div class="lsc-legend">{legend}</div></div>'


def reasons_html(logs: pd.DataFrame) -> str:
    head = '<div class="lsc-card-head">Why cases go to an analyst<span class="lsc-muted">share of all applications</span></div>'
    shares = monitor.review_reasons(logs) if not logs.empty else pd.Series(dtype=float)
    if shares.empty:
        return f'<div class="lsc-card">{head}<div class="lsc-note">No cases sent to review yet.</div></div>'
    top = max(shares.max(), 1e-9)
    rows = "".join(
        f'<div class="lsc-row"><div>{html.escape(REVIEW_LABELS.get(r, r))}</div>'
        f'<div class="lsc-bar"><i class="neutral" style="width:{100 * s / top:.0f}%"></i></div>'
        f'<div class="lsc-num">{s:.0%}</div></div>' for r, s in shares.items())
    return f'<div class="lsc-card">{head}{rows}</div>'


def drift_html(logs: pd.DataFrame, reference: pd.DataFrame | None) -> str:
    head = (f'<div class="lsc-card-head">Input drift<span class="lsc-muted">PSI of the last {monitor.WINDOW} applications '
            'against the reference set · the line marks the alert threshold</span></div>')
    if reference is None:
        return f'<div class="lsc-card">{head}<div class="lsc-note">No reference set yet.</div></div>'
    if len(logs) < monitor.MIN_WINDOW:
        watched = ", ".join(FEATURE_LABELS.get(c, c) for c in reference.columns)
        return (f'<div class="lsc-card">{head}<div class="lsc-note">The drift check starts after {monitor.MIN_WINDOW} applications '
                f'({len(logs)} so far), so that chance alone does not trigger it. Watched: {html.escape(watched)}.</div></div>')
    report = monitor.drift(reference, monitor.live_features(logs))
    rows = ['<div class="lsc-drift head"><div>Feature</div><div></div><div class="lsc-num">PSI</div>'
            '<div class="lsc-num">Limit</div><div>Status</div></div>']
    for r in report.itertuples():
        scale = max(r.threshold * 2, r.psi, 1e-9)  # the bar spans 0 to twice the threshold
        colour = "up" if r.alert else "down"
        rows.append(
            f'<div class="lsc-drift"><div>{html.escape(FEATURE_LABELS.get(r.feature, r.feature))}</div>'
            f'<div class="lsc-bar lsc-threshold" style="--t:{100 * r.threshold / scale:.0f}%;overflow:visible">'
            f'<i class="{colour}" style="width:{100 * min(r.psi, scale) / scale:.0f}%"></i></div>'
            f'<div class="lsc-num">{r.psi:.3f}</div><div class="lsc-num">{r.threshold:.2f}</div>'
            f'<div><span class="lsc-pill {"bad" if r.alert else "ok"}">{"Drift" if r.alert else "Stable"}</span></div></div>')
    return f'<div class="lsc-card">{head}{"".join(rows)}</div>'


def on_refresh():
    logs = logbook.load()
    reference = monitor.load_reference()
    fired = monitor.alerts(logs, reference) if not logs.empty else []
    return (status_html(logs, reference, fired), kpis_html(logs), mix_html(logs), reasons_html(logs),
            monitor.quality(logs), drift_html(logs, reference), monitor.summary(logs))


with gr.Blocks(title=TITLE) as demo:
    gr.HTML(HEADER)
    if missing := env.missing():
        gr.HTML(f'<div class="lsc-warn"><b>Missing environment variables:</b> {", ".join(missing)}. See SETUP.md.</div>')

    with gr.Tab("App"):
        request_id = gr.State("")
        gr.HTML('<div class="lsc-section">New application</div>')
        # No min/max on the number boxes on purpose: application.py validates the ranges,
        # so an out-of-range value is refused and sent to a person, as in production.
        with gr.Row(equal_height=True):
            with gr.Column(scale=3, elem_classes="lsc-panel"):
                gr.HTML('<div class="lsc-panel-title">💳 Loan details <small>what is being asked for</small></div>')
                with gr.Row():
                    f_amount = gr.Number(label="Loan amount (USD)", info="500 to 500,000")
                    f_term = gr.Dropdown([36, 60], value=None, label="Term (months)", info="36 or 60")
                    f_rate = gr.Number(label="Interest rate (%)", info="0.5 to 40")
                with gr.Row():
                    f_grade = gr.Dropdown(list("ABCDEFG"), value=None, label="Credit grade", info="A (best) to G")
                    f_purpose = gr.Dropdown(
                        ["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "small_business",
                         "car", "medical", "moving", "vacation", "house", "wedding", "renewable_energy", "educational",
                         "other"],
                        value=None, label="Purpose", info="what the loan is for",
                    )
            with gr.Column(scale=2, elem_classes="lsc-panel"):
                gr.HTML('<div class="lsc-panel-title">👤 Borrower profile <small>anonymised, no personal data</small></div>')
                with gr.Row():
                    f_income = gr.Number(label="Annual income (USD)", info="1,000 to 10,000,000")
                    f_dti = gr.Number(label="Debt-to-income (%)", info="0 to 100")
                with gr.Row():
                    f_emp = gr.Number(label="Years employed", info="0 to 10 (10 = ten or more)")
                    f_home = gr.Dropdown(["RENT", "OWN", "MORTGAGE", "OTHER"], value=None, label="Home ownership", info="current housing")
        form = [f_amount, f_term, f_rate, f_grade, f_income, f_dti, f_emp, f_home, f_purpose]
        gr.Examples(
            examples=[
                [8000, 36, 7.5, "A", 95000, 8.0, 8, "MORTGAGE", "credit_card"],
                [24000, 60, 12.3, "C", 150000, 15.1, 0, "RENT", "debt_consolidation"],
                [20000, 60, 24.9, "F", 32000, 32.0, 1, "RENT", "small_business"],
                [900000, 36, 9.0, "B", 120000, 10.0, 5, "OWN", "house"],
            ],
            example_labels=["Low risk · grade A", "Grey zone · grade C, 60 months", "High risk · grade F",
                            "Invalid · loan above 500,000"],
            inputs=form,
            label="Fictional examples",
        )
        run_button = gr.Button("Screen application", variant="primary", size="lg")
        with gr.Accordion("One-line format: the text sent to the model, or paste your own", open=False):
            raw_input = gr.Textbox(
                label="Loan application (one line)",
                info="Filled from the form when you screen. Any order, separated by semicolons.",
                placeholder="loan_amnt=12000; term=36; int_rate=13.5; grade=C; annual_inc=52000; dti=18.2; emp_length=3; home_ownership=RENT; purpose=debt_consolidation",
                lines=2,
            )
            gr.Examples(
                examples=[["what is the weather in Madrid tomorrow?"]],
                example_labels=["Out of scope · not an application"],
                inputs=raw_input,
                label="Fictional example",
            )
            line_button = gr.Button("Screen this line", variant="secondary", size="sm")

        gr.HTML('<div class="lsc-section">Result</div>')
        status = gr.HTML(empty("Screen an application to see the outcome, the risk score and the credit memo."))
        with gr.Row(equal_height=True):
            risk = gr.HTML(empty("A · Risk model"))
            out_b = gr.HTML(empty("B · Credit memo"))
        with gr.Row():
            gr.HTML('<div class="lsc-note" style="padding-top:8px">Was this memo useful for your decision?</div>')
            up = gr.Button("👍 Useful", size="sm", variant="secondary", scale=0, min_width=110)
            down = gr.Button("👎 Not useful", size="sm", variant="secondary", scale=0, min_width=130)
        with gr.Accordion("Technical details: raw model output (JSON)", open=False):
            out_a = gr.JSON(label="Component A: risk model")
        result = [out_a, out_b, status, request_id, risk]
        # The form writes the one-line text, then the same /run endpoint that check.py calls screens it.
        run_button.click(to_line, form, raw_input, api_name=False).then(on_run, raw_input, result, api_name="run")
        line_button.click(on_run, raw_input, result, api_name=False)
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        with gr.Row(equal_height=True):
            gr.HTML('<div class="lsc-section" style="margin-top:10px">System health · live from the request log</div>')
            refresh = gr.Button("↻ Refresh", size="sm", variant="secondary", scale=0, min_width=110)
        alert_box = gr.HTML()
        kpi_box = gr.HTML()
        with gr.Row(equal_height=True):
            mix_box = gr.HTML()
            reasons_box = gr.HTML()
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality signals over time (hourly)", height=300)
        drift_box = gr.HTML()
        with gr.Accordion("All metrics (table)", open=False):
            summary_table = gr.Dataframe(label="Summary", interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, kpi_box, mix_box, reasons_box, quality_plot, drift_box, summary_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)

    gr.HTML(FOOTER)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), theme=THEME, css=CSS, head=FORCE_DARK)
