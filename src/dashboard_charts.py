"""Charts shared by the Streamlit dashboard."""

import altair as alt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.dashboard_labels import OUTCOME_LABELS, SENTIMENT_LABELS, training_label


SENTIMENT_PALETTE = {"positive": "#50D8A0", "negative": "#FF8588", "neutral": "#A7AFBD"}
MATRIX_PALETTE = LinearSegmentedColormap.from_list("dashboard", ["#20242C", "#AFC3D7"])


def sentiment_color(*, legend=None):
    return alt.Color(
        "sentiment_label:N", title="Duygu",
        scale=alt.Scale(domain=[SENTIMENT_LABELS[label] for label in SENTIMENT_PALETTE],
                        range=list(SENTIMENT_PALETTE.values())),
        legend=legend,
    )


def sentiment_donut(counts):
    total = int(counts.sum())
    rows = counts.rename_axis("sentiment").reset_index(name="comments")
    rows["share"] = rows["comments"] / total
    rows["sentiment_label"] = rows["sentiment"].map(SENTIMENT_LABELS)
    arcs = alt.Chart(rows).mark_arc(innerRadius=68, outerRadius=94).encode(
        theta="comments:Q", color=sentiment_color(),
        tooltip=[
            alt.Tooltip("sentiment_label:N", title="Duygu"),
            alt.Tooltip("comments:Q", title="Yorum sayısı", format=",d"),
            alt.Tooltip("share:Q", title="Oran", format=".1%"),
        ],
    )
    center = alt.Chart(pd.DataFrame({"total": [f"{total:,}"]}))
    number = center.mark_text(fontSize=29, fontWeight="bold", dy=-7).encode(text="total:N")
    label = center.mark_text(fontSize=12, dy=16).encode(text=alt.value("yorum"))
    return (arcs + number + label).properties(height=215)


def stacked_sentiment(shares, heading):
    observed = shares.dropna(how="all")
    rows = observed.rename_axis("group").reset_index().melt(
        id_vars="group", var_name="sentiment", value_name="share",
    )
    rows["order"] = rows["sentiment"].map({label: i for i, label in enumerate(SENTIMENT_PALETTE)})
    rows["sentiment_label"] = rows["sentiment"].map(SENTIMENT_LABELS)
    return alt.Chart(rows).mark_bar(size=17).encode(
        y=alt.Y("group:N", title=None, sort=observed.index.tolist(), axis=alt.Axis(labelLimit=220)),
        x=alt.X("share:Q", title="Analiz edilen yorumlar içindeki oran", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1]), stack="zero"),
        color=sentiment_color(legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("order:Q"),
        tooltip=[
            alt.Tooltip("group:N", title=heading),
            alt.Tooltip("sentiment_label:N", title="Duygu"),
            alt.Tooltip("share:Q", title="Oran", format=".1%"),
        ],
    ).properties(height=max(76, len(observed) * 29))


def sentiment_trend(observed):
    rows = observed.melt(id_vars=["Date", "Match"], var_name="sentiment", value_name="share")
    rows["sentiment_label"] = rows["sentiment"].map(SENTIMENT_LABELS)
    return alt.Chart(rows).mark_line(point=True).encode(
        x=alt.X("Date:T", title="Maç tarihi", axis=alt.Axis(format="%d.%m", tickCount=6)),
        y=alt.Y("share:Q", title="Analiz edilen yorumlar içindeki oran", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1])),
        color=sentiment_color(legend=alt.Legend(orient="top", title=None)),
        tooltip=[
            alt.Tooltip("Match:N", title="Maç"),
            alt.Tooltip("sentiment_label:N", title="Duygu"),
            alt.Tooltip("share:Q", title="Oran", format=".1%"),
        ],
    ).properties(height=235)


def algorithm_scores(overall):
    display = overall.assign(configuration_label=overall["configuration"].map(training_label))
    configurations = [training_label(value) for value in sorted(overall["configuration"].unique())]
    return alt.Chart(display).mark_point(filled=True, size=95).encode(
        x=alt.X("macro_f1:Q", title="Doğrulama Makro F1", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("model:N", title=None, axis=alt.Axis(labelLimit=160)),
        yOffset=alt.YOffset("configuration_label:N", sort=configurations),
        color=alt.Color("configuration_label:N",
                        scale=alt.Scale(domain=configurations, range=["#F2F3F5", "#81A9D1"]),
                        legend=alt.Legend(orient="top", title=None, labelLimit=260)),
        tooltip=[
            alt.Tooltip("model:N", title="Sınıflandırıcı"),
            alt.Tooltip("configuration_label:N", title="Eğitim verisi"),
            alt.Tooltip("macro_f1:Q", title="Makro F1", format=".2%"),
        ],
    ).properties(height=max(110, overall["model"].nunique() * 46))


def error_outcomes(outcomes):
    colors = {
        OUTCOME_LABELS["Both correct"]: "#A7AFBD", OUTCOME_LABELS["Hybrid improved"]: "#50D8A0",
        OUTCOME_LABELS["Hybrid regressed"]: "#FF8588", OUTCOME_LABELS["Both wrong"]: "#626B79",
    }
    labels = [(OUTCOME_LABELS.get(outcome, outcome), count) for outcome, count in outcomes.items()]
    rows = pd.DataFrame(labels, columns=["outcome", "comments"])
    return alt.Chart(rows).mark_bar(size=17).encode(
        y=alt.Y("outcome:N", title=None, sort=list(colors)),
        x=alt.X("comments:Q", title="Yorum sayısı", axis=alt.Axis(format=",d")),
        color=alt.Color("outcome:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())), legend=None),
        tooltip=[alt.Tooltip("outcome:N", title="Sonuç"), alt.Tooltip("comments:Q", title="Yorum sayısı", format=",d")],
    ).properties(height=124)


def signed_features(rows, field, axis_title, directions):
    if rows.empty:
        return None
    rows = rows.sort_values(field, ascending=False).copy()
    rows["label"] = rows["feature_type"] + " · " + rows["feature"]
    rows["direction"] = rows[field].gt(0).map({True: directions[0], False: directions[1]})
    limit = float(rows[field].abs().max()) or 1
    bars = alt.Chart(rows).mark_bar(size=14).encode(
        x=alt.X(f"{field}:Q", title=axis_title, scale=alt.Scale(domain=[-limit, limit])),
        y=alt.Y("label:N", title=None, sort=rows["label"].tolist(), axis=alt.Axis(labelLimit=230)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=list(directions), range=["#88B8ED", "#F2B583"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[
            alt.Tooltip("feature:N", title="Özellik"), alt.Tooltip("feature_type:N", title="Tür"),
            alt.Tooltip(f"{field}:Q", title=axis_title, format=".6f"),
        ],
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#A7AFBD").encode(x="zero:Q")
    return (bars + zero).properties(height=max(85, len(rows) * 21))
