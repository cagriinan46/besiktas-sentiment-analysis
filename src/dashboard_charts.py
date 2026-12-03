"""Charts shared by the Streamlit dashboard."""

import altair as alt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


SENTIMENT_PALETTE = {"positive": "#50D8A0", "negative": "#FF8588", "neutral": "#A7AFBD"}
MATRIX_PALETTE = LinearSegmentedColormap.from_list("dashboard", ["#20242C", "#AFC3D7"])


def sentiment_color(*, legend=None):
    return alt.Color(
        "sentiment:N", title="Sentiment",
        scale=alt.Scale(domain=list(SENTIMENT_PALETTE), range=list(SENTIMENT_PALETTE.values())),
        legend=legend,
    )


def sentiment_donut(counts):
    total = int(counts.sum())
    rows = counts.rename_axis("sentiment").reset_index(name="comments")
    rows["share"] = rows["comments"] / total
    arcs = alt.Chart(rows).mark_arc(innerRadius=68, outerRadius=94).encode(
        theta="comments:Q", color=sentiment_color(),
        tooltip=[
            alt.Tooltip("sentiment:N", title="Sentiment"),
            alt.Tooltip("comments:Q", title="Comments", format=",d"),
            alt.Tooltip("share:Q", title="Share", format=".1%"),
        ],
    )
    center = alt.Chart(pd.DataFrame({"total": [f"{total:,}"]}))
    number = center.mark_text(fontSize=29, fontWeight="bold", dy=-7).encode(text="total:N")
    label = center.mark_text(fontSize=12, dy=16).encode(text=alt.value("comments"))
    return (arcs + number + label).properties(height=215)


def stacked_sentiment(shares, heading):
    observed = shares.dropna(how="all")
    rows = observed.rename_axis("group").reset_index().melt(
        id_vars="group", var_name="sentiment", value_name="share",
    )
    rows["order"] = rows["sentiment"].map({label: i for i, label in enumerate(SENTIMENT_PALETTE)})
    return alt.Chart(rows).mark_bar(size=17).encode(
        y=alt.Y("group:N", title=None, sort=observed.index.tolist(), axis=alt.Axis(labelLimit=220)),
        x=alt.X("share:Q", title="Share of analyzed comments", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1]), stack="zero"),
        color=sentiment_color(legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("order:Q"),
        tooltip=[
            alt.Tooltip("group:N", title=heading),
            alt.Tooltip("sentiment:N", title="Sentiment"),
            alt.Tooltip("share:Q", title="Share", format=".1%"),
        ],
    ).properties(height=max(76, len(observed) * 29))


def sentiment_trend(observed):
    rows = observed.melt(id_vars=["Date", "Match"], var_name="sentiment", value_name="share")
    return alt.Chart(rows).mark_line(point=True).encode(
        x=alt.X("Date:T", title="Match date", axis=alt.Axis(format="%d %b", tickCount=6)),
        y=alt.Y("share:Q", title="Share of analyzed comments", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1])),
        color=sentiment_color(legend=alt.Legend(orient="top", title=None)),
        tooltip=[
            alt.Tooltip("Match:N"),
            alt.Tooltip("sentiment:N", title="Sentiment"),
            alt.Tooltip("share:Q", title="Share", format=".1%"),
        ],
    ).properties(height=235)


def algorithm_scores(overall):
    return alt.Chart(overall).mark_point(filled=True, size=95).encode(
        x=alt.X("macro_f1:Q", title="Validation macro F1", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("model:N", title=None, axis=alt.Axis(labelLimit=160)),
        yOffset="configuration:N",
        color=alt.Color("configuration:N", scale=alt.Scale(range=["#F2F3F5", "#81A9D1"]),
                        legend=alt.Legend(orient="top", title=None, labelLimit=260)),
        tooltip=[
            alt.Tooltip("model:N", title="Classifier"),
            alt.Tooltip("configuration:N", title="Training data"),
            alt.Tooltip("macro_f1:Q", title="Macro F1", format=".2%"),
        ],
    ).properties(height=max(110, overall["model"].nunique() * 46))


def error_outcomes(outcomes):
    colors = {
        "Both correct": "#A7AFBD", "Hybrid improved": "#50D8A0",
        "Hybrid regressed": "#FF8588", "Both wrong": "#626B79",
    }
    rows = pd.DataFrame(outcomes.items(), columns=["outcome", "comments"])
    return alt.Chart(rows).mark_bar(size=17).encode(
        y=alt.Y("outcome:N", title=None, sort=list(colors)),
        x=alt.X("comments:Q", title="Comments", axis=alt.Axis(format=",d")),
        color=alt.Color("outcome:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())), legend=None),
        tooltip=[alt.Tooltip("outcome:N", title="Outcome"), alt.Tooltip("comments:Q", title="Comments", format=",d")],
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
            alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("feature_type:N", title="Type"),
            alt.Tooltip(f"{field}:Q", title=axis_title, format=".6f"),
        ],
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#A7AFBD").encode(x="zero:Q")
    return (bars + zero).properties(height=max(85, len(rows) * 21))
