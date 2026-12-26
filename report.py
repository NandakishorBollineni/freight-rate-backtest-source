# Copyright (c) 2026 Bollineni Nanda Kishor. All rights reserved.
# No permission is granted to copy, modify, distribute or use this file, in
# whole or in part, without prior written permission from the copyright holder.
# Contact: kishorboll2004@gmail.com

"""Render the reviewer report from the completed benchmark and scorer output."""
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

INK = "#173447"
TEAL = "#066B69"
MUTED = "#516878"
styles = {
    "tag": (10, 15, "Helvetica-Bold", TEAL),
    "title": (26, 31, "Helvetica-Bold", INK),
    "h": (14, 19, "Helvetica-Bold", INK),
    "p": (10.5, 15.5, "Helvetica", INK),
    "note": (9.5, 14, "Helvetica", MUTED),
}


def paragraph(text, role="p"):
    size, lead, font, color = styles[role]
    style = ParagraphStyle(role, fontName=font, fontSize=size, leading=lead,
                           textColor=colors.HexColor(color), spaceAfter=8)
    return Paragraph(escape(str(text)), style)


def table(rows, widths):
    item = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    item.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EDF5F4"), colors.white]),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return item


def footer(canvas, doc):
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.setFont("Helvetica", 9)
    canvas.drawString(48, 30, "Nanda Kishor Bollineni   /   Freight rate assessment")
    canvas.drawRightString(564, 30, str(doc.page))


def money(x):
    return f"${x:,.2f}"


def plural(count, noun, plural_noun=None):
    """Count with a noun that agrees with it: 0 loads, 1 load, 12 loads."""
    return f"{count:,} {noun if count == 1 else (plural_noun or noun + 's')}"


def month_correlation(frame, month):
    """Pearson correlation of quote signal against actual dollars per mile, for one month."""
    subset = frame[frame.date.str[:7] == month]
    if len(subset) < 3:
        return None
    value = subset.quote_signal.corr(subset.posted_rate / subset.distance)
    return float(value) if pd.notna(value) else None


def main():
    train = pd.read_csv("data/train_test.csv")
    test = pd.read_csv("data/validation.csv")
    dec = pd.read_csv("december-chart-inputs.csv")
    scores = pd.read_csv("results/metrics.csv")
    choice = pd.read_csv("results/selection.csv", index_col="task")
    held = pd.read_csv("results/holdout.csv")
    fam, view = choice.loc["validation", ["family", "view"]]
    chartfam = choice.loc["december", "family"]
    predicted = held.quote_baseline if fam == "Quote baseline" else held[f"{fam}_{view}"]
    err = predicted - held.posted_rate
    base_err = held.quote_baseline - held.posted_rate
    m = scores[scores.split == "Sep-Oct"]
    dev = scores[scores.split != "Sep-Oct"].copy()
    dev["total"] = dev.mae * dev.n
    ranking = dev.groupby(["family", "view"]).agg({"total": "sum", "n": "sum"})
    ranking["mae"] = ranking.total / ranking.n
    best = ranking.reset_index().sort_values("mae").drop_duplicates("family")
    lane = train[train.pickup.eq("Lexington") & train.delivery.eq("Fort Wayne")]
    vans = lane[lane.equipment.eq("Dry Van")]
    near = vans[vans.distance.between(324, 396) & vans.weight.between(28800, 35200)]
    pages = []
    p = lambda text, role="p": pages.append(paragraph(text, role))
    p("SPOTTER   /   MACHINE LEARNING ASSESSMENT", "tag")
    p("Pricing the next two months", "title")
    p(f"{fam} with the {view} feature set averaged {money(err.abs().mean())} absolute error "
      f"per load across {len(held):,} September-October loads. The distance-times-quote "
      f"baseline averaged {money(base_err.abs().mean())}.")
    p("How the model was selected", "h")
    p("The labeled file contains January through October 2025. Final predictions cover November "
      "and December. Two expanding windows mimic that horizon: train through April and predict "
      "May-June, then train through June and predict July-August. Rank candidates by pooled "
      "dollar MAE, weighting each load equally. Freeze the selection, refit through August and "
      "evaluate September-October. Refit on all 48,000 rows for submission.")
    pages.append(table([["Candidate", "Best feature set", "Development MAE"]] +
                       [[r.family, r["view"], money(r.mae)] for _, r in best.iterrows()],
                       [195, 155, 155]))
    p("What the models learned", "h")
    p("All fitted models estimate dollars per mile and multiply by shipment distance. Ridge "
      "combines distance, inverse distance, log distance and regularized category effects. "
      "Histogram gradient boosting learns nonlinear splits on numerical and encoded categorical "
      "features. CatBoost learns categorical effects and nonlinear interactions. Both tree "
      "models optimize absolute error per mile; selection uses dollars per shipment.")
    p("Full uses shipment fields, coordinates, market index and quote signal. No_quote removes "
      "only the quote. Chart uses the six available scenario fields. IDs never enter the models. "
      "All three views include weekday and week of month.", "note")
    chart_mae = m.loc[(m.family == chartfam) & (m["view"] == "chart"), "mae"].iloc[0]
    p("Reading the model ranking", "h")
    p(f"The six-input model reached {money(chart_mae)} MAE on the final backtest. "
      "The ranking changed between development and the later period. The submission keeps "
      "the preselected winners so September-October remains a test of the selection rule. "
      "The development table reports point estimates; the small gaps between candidates "
      "do not establish that one family will consistently win.")
    pages.append(PageBreak())
    p("VALIDATION   /   DIAGNOSTICS", "tag")
    p("Where the quote breaks", "title")
    march = month_correlation(train, "2025-03")
    april = month_correlation(train, "2025-04")
    if march is None or april is None:
        p("Quote signal and actual dollars per mile were compared month by month on the training "
          "data. The relationship was not stable across the initial training window, which "
          "motivated testing the same model with the signal removed.")
    else:
        reversal = "The sign reversed between the two months. " if march * april < 0 else ""
        p(f"In March, quote signal and actual dollars per mile had a Pearson correlation of "
          f"{march:+.2f}. In April the correlation was {april:+.2f}. {reversal}These months fell "
          "inside the initial training window, so the relationship is not stable enough to rely "
          "on across time. That instability motivated testing the same model with the signal removed.")
    pages.append(table([["Sep-Oct model", "Inputs", "MAE", "RMSE", "Bias*"]] +
                       [[r.family, r["view"], money(r.mae), money(r.rmse), money(r.bias)]
                        for _, r in m.iterrows()], [151, 82, 86, 93, 93]))
    p("*Bias is prediction minus posted rate. Positive values mean average overpricing. "
      "All metrics use original dollar targets, including extreme loads.", "note")
    comparison = m[m.family == (fam if fam != "Quote baseline" else "Ridge")].set_index("view")
    difference = comparison.loc["full", "mae"] - comparison.loc["no_quote", "mae"]
    direction = "raised" if difference > 0 else "lowered"
    p(f"With the model family held fixed, including quote_signal {direction} September-October "
      f"MAE by {money(abs(difference))} per load.")
    p("How much do misses vary?", "h")
    top_count = (len(err) + 99) // 100
    squared = err.pow(2)
    p(f"The {top_count} largest misses account for {squared.nlargest(top_count).sum()/squared.sum():.1%} "
      "of total squared error. This concentration explains why RMSE is much larger than MAE.")
    for month, group in held.groupby(held.date.str[:7]):
        idx = group.index
        p(f"{month}  |  {len(group):,} loads. Model MAE {money(err.loc[idx].abs().mean())}; "
          f"quote baseline MAE {money(base_err.loc[idx].abs().mean())}.")
    idx = (err.abs() - err.abs().quantile(.95)).abs().idxmin()
    row = held.loc[idx]
    p(f"A load near the 95th percentile of absolute error: {row.load_id}, {row.pickup} to "
      f"{row.delivery}, {row.equipment}, {row.distance:,.0f} miles. Posted {money(row.posted_rate)}, "
      f"model {money(predicted.loc[idx])}, quote baseline {money(row.quote_baseline)}.")
    p("Data quality and leakage controls", "h")
    p(f"Training contains {train.weight.isna().sum()} missing and {train.weight.le(0).sum()} "
      f"non-positive weights, plus {train.market_index.isna().sum()} missing market readings. "
      f"The 12,000 prediction rows contain {test.weight.isna().sum()} missing and "
      f"{test.weight.le(0).sum()} non-positive weights. Treat invalid weights as missing and "
      "add a missing-weight flag. Trees accept missing values; Ridge imputes training medians. "
      "Training caps target dollars per mile at the fold's 0.5th and 99.5th percentiles. "
      "No rows are dropped. Category mappings and scalers are fitted inside each training fold.")
    pages.append(PageBreak())
    p("FIXED-LANE FORECAST   /   DECEMBER 2025", "tag")
    p("Lexington to Fort Wayne", "title")
    p(f"The six-input {chartfam} model produces daily estimates from {money(dec.predicted_rate.min())} "
      f"to {money(dec.predicted_rate.max())}. Only calendar features change across these 31 runs.")
    path = Path("scorer_results/candidate_december.png")
    width, height = ImageReader(str(path)).getSize()
    pages.append(Image(str(path), width=7*inch, height=7*inch*height/width))
    p("How much history supports this lane?", "h")
    p(f"The labeled data contains {plural(len(lane), 'load')} on this directed lane, including "
      f"{plural(len(vans), 'Dry Van load')}. Only {plural(len(near), 'Dry Van load')} "
      f"{'falls' if len(near) == 1 else 'fall'} within 10% of both 360 miles and "
      "32,000 lb. Most of the evidence for calendar effects therefore comes from other loads. "
      "The data ends in October and supplies no previous December holiday observations.")
    chart_score = m[(m.family == chartfam) & (m["view"] == "chart")].iloc[0]
    p(f"On the broader September-October holdout the six-input model averaged "
      f"{money(chart_score.mae)} absolute error. This is an all-load diagnostic. It cannot "
      "establish accuracy for this individual lane or December dates.", "note")
    p("Delivery checks", "h")
    p("Predictions are joined to the submission template by load ID and rounded to cents. "
      "The supplied scorer checks 12,000 unique IDs, finite positive rates, and all 31 "
      "fixed-lane dates and inputs. Spotter retains the final labels.")
    doc = SimpleDocTemplate("freight_report.pdf", pagesize=letter, leftMargin=48,
                            rightMargin=48, topMargin=42, bottomMargin=48,
                            title="Freight rate prediction | Validation and December forecast",
                            author="Nanda Kishor Bollineni")
    doc.build(pages, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    main()
