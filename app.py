"""Streamlit dashboard for Turkish sentiment analysis."""

import json
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.preprocess import preprocess_text


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
MATCH_PATH = ROOT / "data" / "matches.csv"
COMMENTS_PATH = ROOT / "data" / "raw_comments.csv"
RESULTS_DIR = ROOT / "results"
COMMENT_COLUMNS = (
    "comment_id", "match_id", "match_date", "opponent", "match_result", "source", "text"
)
MATCH_COLUMNS = (
    "match_id", "match_date", "opponent", "venue", "goals_for", "goals_against", "score", "match_result"
)
RESULTS = ("win", "draw", "loss")
SENTIMENT_COLORS = {"positive": "green", "negative": "red", "neutral": "gray"}
METRICS = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_f1": "Macro F1",
}


@st.cache_resource(show_spinner=False)
def load_model(path):
    return joblib.load(path)


def read_comments(source, required_columns):
    comments = pd.read_csv(source, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = [column for column in required_columns if column not in comments]
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(missing)}.")
    return comments[list(required_columns)]


def predict_comments(model, comments):
    usable = comments.loc[comments["text"].map(preprocess_text).ne("")]
    if usable.empty:
        return usable.assign(sentiment=pd.Series(dtype=str))
    return usable.assign(sentiment=model.predict(usable["text"].tolist()))


def show_distribution(predictions):
    counts = predictions["sentiment"].value_counts().reindex(SENTIMENT_COLORS, fill_value=0)
    for column, (label, count) in zip(st.columns(3), counts.items()):
        color = SENTIMENT_COLORS[label]
        column.metric(f":{color}[{label.title()}]", f"{count:,}")
        column.caption(f"{count / len(predictions):.1%} of analyzed comments")


def single_comment(model):
    st.subheader("Single comment")
    with st.form("single_comment"):
        text = st.text_area("Turkish comment", placeholder="Enter one comment")
        submitted = st.form_submit_button("Analyze comment", type="primary")
    if submitted:
        st.session_state.pop("single_prediction", None)
        predictions = predict_comments(model, pd.DataFrame({"text": [text]}))
        if predictions.empty:
            st.warning("Enter a comment with text to analyze.")
        else:
            st.session_state["single_prediction"] = predictions["sentiment"].iloc[0]
    if label := st.session_state.get("single_prediction"):
        st.markdown(f"Predicted sentiment · :{SENTIMENT_COLORS[label]}[**{label.title()}**]")


def batch_comments(model):
    st.subheader("Batch analysis")
    method = st.radio("Input method", ("Paste comments", "Upload CSV"), horizontal=True)
    with st.form("batch_comments"):
        if method == "Paste comments":
            text = st.text_area("Comments", placeholder="Paste one comment per line")
        else:
            upload = st.file_uploader("Batch CSV", type="csv", help="Include a text column.")
        submitted = st.form_submit_button("Analyze batch", type="primary")

    if submitted:
        st.session_state.pop("batch_predictions", None)
        if method == "Upload CSV":
            if upload is None:
                st.warning("Upload a CSV with a text column.")
                return
            try:
                comments = read_comments(BytesIO(upload.getvalue()), ("text",))
            except (OSError, ValueError) as exc:
                st.warning(f"Could not read the batch CSV. {exc}")
                return
        else:
            comments = pd.DataFrame({"text": text.splitlines() or [""]})
        predictions = predict_comments(model, comments)
        if predictions.empty:
            st.warning("The batch contains no comments with text to analyze.")
            return
        st.session_state["batch_predictions"] = (method, predictions, len(comments) - len(predictions))

    saved = st.session_state.get("batch_predictions")
    if saved and saved[0] == method:
        _, predictions, skipped = saved
        show_distribution(predictions)
        if skipped:
            st.caption(f"Skipped {skipped:,} rows with no usable text after preprocessing.")
        st.dataframe(predictions, hide_index=True)
        st.download_button(
            "Download predictions CSV",
            predictions.to_csv(index=False).encode("utf-8-sig"),
            file_name="sentiment_predictions.csv",
            mime="text/csv",
            on_click="ignore",
        )


def read_matches():
    matches = read_comments(MATCH_PATH, MATCH_COLUMNS)
    matches["match_date"] = pd.to_datetime(matches["match_date"], format="%Y-%m-%d")
    for column in ("goals_for", "goals_against"):
        matches[column] = matches[column].astype(int)
    if matches["match_id"].eq("").any() or matches["match_date"].isna().any():
        raise ValueError("Each match needs a match ID and date.")
    if not matches["match_id"].is_unique:
        raise ValueError("Match IDs must be unique.")
    if not matches["match_result"].isin(RESULTS).all():
        raise ValueError("Match results must be win, draw, or loss.")
    return matches.set_index("match_id").sort_values("match_date", ascending=False)


def show_season(matches):
    st.subheader("Season overview")
    outcomes = matches["match_result"].value_counts()
    for column, (label, value) in zip(st.columns(4), (
        ("Completed matches", len(matches)), ("Wins", outcomes.get("win", 0)),
        ("Draws", outcomes.get("draw", 0)), ("Losses", outcomes.get("loss", 0)),
    )):
        column.metric(label, f"{value:,}")
    scored, conceded, win_rate = st.columns(3)
    scored.metric("Goals scored", f"{matches['goals_for'].sum():,}")
    conceded.metric("Goals conceded", f"{matches['goals_against'].sum():,}")
    win_rate.metric("Win rate", f"{outcomes.get('win', 0) / len(matches):.1%}")


def filter_matches(matches, labels):
    chosen = matches
    match_filter, opponent_filter, result_filter, venue_filter, date_filter = st.columns((2, 2, 1, 1, 2))
    match_ids = match_filter.multiselect("Matches", matches.index, format_func=labels.get)
    if match_ids:
        chosen = chosen.loc[chosen.index.isin(match_ids)]
    for widget, field, label in (
        (opponent_filter, "opponent", "Opponent"),
        (result_filter, "match_result", "Match result"),
        (venue_filter, "venue", "Venue"),
    ):
        values = widget.multiselect(label, sorted(matches[field].unique()), format_func=str.title)
        if values:
            chosen = chosen[chosen[field].isin(values)]
    start, end = matches["match_date"].min().date(), matches["match_date"].max().date()
    dates = date_filter.date_input("Date range", (start, end), min_value=start, max_value=end)
    if len(dates or ()) != 2:
        st.info("Select a start and end date to apply the date filter.")
        return None
    return chosen.loc[chosen["match_date"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]


def sentiment_shares(counts):
    # Keep the shares undefined when no comments were analyzed.
    totals = counts.sum(axis=1)
    return counts.div(totals.where(totals.ne(0)), axis=0)


def show_outcomes(matches, counts, shares):
    st.subheader("Sentiment by match outcome")
    outcome = matches["match_result"]
    pooled = counts.groupby(outcome).sum().reindex(RESULTS, fill_value=0)
    average = shares.groupby(outcome).mean().reindex(RESULTS)
    coverage = pd.DataFrame({
        "Matches": outcome.value_counts().reindex(RESULTS, fill_value=0),
        "Matches with predictions": counts.sum(axis=1).gt(0).groupby(outcome).sum().reindex(RESULTS, fill_value=0),
        "Analyzed comments": pooled.sum(axis=1),
    })
    st.dataframe(coverage.rename(index=str.title).rename_axis("Result"))
    st.caption(
        "The equal-weighted average counts each covered match once. Pooled shares count each analyzed "
        "comment once. Blank shares indicate missing sentiment data."
    )
    for column, title, values in zip(st.columns(2), (
        "Equal-weighted per match", "Pooled comments",
    ), (average, sentiment_shares(pooled))):
        column.markdown(f"**{title}**")
        table = values.rename(index=str.title, columns=str.title).rename_axis("Result")
        column.dataframe(table, column_config={
            label: st.column_config.NumberColumn(format="percent") for label in table
        })


def show_comment_explorer(predictions, matches, labels):
    st.subheader("Comment explorer")
    if predictions.empty:
        st.caption("Predictions will appear here when comments are analyzed.")
        return
    match_filter, sentiment_filter, search_filter = st.columns((2, 1, 2))
    match_ids = match_filter.multiselect("Comment match", matches.index, format_func=labels.get)
    sentiments = sentiment_filter.multiselect("Predicted sentiment", SENTIMENT_COLORS, format_func=str.title)
    query = search_filter.text_input("Search comment text").strip()
    filtered = predictions
    if match_ids:
        filtered = filtered[filtered["match_id"].isin(match_ids)]
    if sentiments:
        filtered = filtered[filtered["sentiment"].isin(sentiments)]
    if query:
        filtered = filtered[filtered["text"].str.contains(query, case=False, regex=False)]
    if filtered.empty:
        st.info("No predictions match the comment filters.")
        return
    table = filtered[["text", "sentiment", "match_id", "source", "comment_id"]].join(
        matches[["match_date", "opponent", "venue", "score", "match_result"]], on="match_id"
    )
    st.dataframe(table, hide_index=True, column_config={"match_date": st.column_config.DateColumn("Date")})
    st.download_button(
        "Download filtered predictions CSV",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name="match_predictions.csv",
        mime="text/csv",
        on_click="ignore",
    )


def match_dashboard(model, model_message):
    try:
        matches = read_matches()
    except FileNotFoundError:
        st.info("Match metadata is unavailable. Run `python -m src.prepare_matches` to create it.")
        return
    except (OSError, ValueError) as exc:
        st.warning(f"Could not read match metadata. {exc}")
        return
    if matches.empty:
        st.info("No completed matches are available in data/matches.csv.")
        return

    show_season(matches)
    labels = matches["match_date"].dt.strftime("%Y-%m-%d") + " · " + matches["opponent"]
    selected = filter_matches(matches, labels)
    if selected is None:
        return
    if selected.empty:
        st.info("No matches meet these filters.")
        return

    upload = st.file_uploader(
        "Match comments CSV", type="csv", help="Upload a CSV in the raw_comments.csv format."
    )
    comments = pd.DataFrame(columns=COMMENT_COLUMNS)
    comments_available = True
    try:
        source = BytesIO(upload.getvalue()) if upload is not None else COMMENTS_PATH
        comments = read_comments(source, COMMENT_COLUMNS)
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        st.warning(f"Could not read match comments. {exc}")
        comments_available = False

    unmatched = (~comments["match_id"].isin(matches.index)).sum()
    if unmatched:
        st.warning(f"Skipped {unmatched:,} comments whose match IDs are missing from matches.csv.")
    comments = comments[comments["match_id"].isin(selected.index)]
    predictions = (
        predict_comments(model, comments) if model is not None
        else comments.iloc[:0].assign(sentiment=pd.Series(dtype=str))
    )
    counts = pd.crosstab(predictions["match_id"], predictions["sentiment"]).reindex(
        index=selected.index, columns=SENTIMENT_COLORS, fill_value=0
    )
    shares = sentiment_shares(counts)
    received = comments["match_id"].value_counts().reindex(selected.index, fill_value=0)
    analyzed = counts.sum(axis=1)

    st.subheader("Match results and comment coverage")
    coverage = selected[["match_date", "opponent", "venue", "score", "match_result"]].assign(
        comments=received if comments_available else pd.NA,
        analyzed_comments=analyzed,
        sentiment_data="Available",
    )
    coverage.loc[analyzed.eq(0), "sentiment_data"] = "No usable comments" if model is not None else "Model unavailable"
    coverage.loc[received.eq(0), "sentiment_data"] = "No comments" if comments_available else "Comments unavailable"
    headings = {
        "match_date": "Date", "opponent": "Opponent", "venue": "Venue", "score": "Score",
        "match_result": "Result", "comments": "Comments", "analyzed_comments": "Analyzed",
        "sentiment_data": "Sentiment data",
    }
    st.caption(f"Showing {len(selected):,} of {len(matches):,} completed matches.")
    st.dataframe(
        coverage.rename(columns=headings), hide_index=True,
        column_config={"Date": st.column_config.DateColumn(format="YYYY-MM-DD")},
    )

    st.subheader("Match sentiment")
    st.metric("Analyzed comments", f"{len(predictions):,}")
    if predictions.empty:
        if not comments_available:
            st.info("Sentiment data is unavailable because the comments CSV could not be read.")
        elif comments.empty:
            st.info("No match comments are available for this selection. Upload a CSV or add local comments.")
        elif model is None:
            st.warning(model_message)
        else:
            st.info("The selected comments contain no usable text.")
    else:
        show_distribution(predictions)
        observed = shares.loc[analyzed.gt(0)].mul(100).rename(columns=str.title)
        observed["Date"] = selected["match_date"]
        observed = observed.sort_values("Date")
        observed["Match"] = labels
        sentiment_labels = [label.title() for label in SENTIMENT_COLORS]
        colors = list(SENTIMENT_COLORS.values())
        st.markdown("**Sentiment distribution by match**")
        st.bar_chart(
            observed, x="Match", y=sentiment_labels, color=colors, stack=True,
            sort=False, y_label="Share of analyzed comments (%)",
        )
        st.markdown("**Sentiment trend by match date**")
        if observed["Date"].nunique() > 1:
            st.line_chart(
                observed, x="Date", y=sentiment_labels, color=colors,
                x_label="Match date", y_label="Share of analyzed comments (%)",
            )
        else:
            st.caption("The trend needs analyzed comments from at least two match dates.")

    st.subheader("Match details")
    match_id = st.selectbox("Select a match", selected.index, format_func=labels.get)
    match = selected.loc[match_id]
    st.markdown(f"**{match['opponent']} · {match['score']}**")
    st.caption(f"{match['venue'].title()} · {match['match_result'].title()} · Beşiktaş score first")
    match_predictions = predictions[predictions["match_id"].eq(match_id)]
    if match_predictions.empty:
        st.info(f"Sentiment data unavailable · {coverage.loc[match_id, 'sentiment_data']}")
    else:
        st.caption(f"{len(match_predictions):,} analyzed comments")
        show_distribution(match_predictions)
    show_outcomes(selected, counts, shares)
    show_comment_explorer(predictions, selected, labels)


def show_result_table(filename, score_columns):
    try:
        table = pd.read_csv(RESULTS_DIR / filename)
    except (OSError, ValueError):
        st.caption(f"{filename} is unavailable.")
        return
    column_config = {
        column: st.column_config.NumberColumn(label, format="%.3f")
        for column, label in score_columns.items()
    }
    st.dataframe(table, hide_index=True, column_config=column_config)


def show_result_image(filename, caption):
    try:
        image = (RESULTS_DIR / filename).read_bytes()
        st.image(image, caption=caption, width="content")
    except (OSError, st.errors.StreamlitAPIException):
        st.caption(f"{filename} is unavailable.")


def model_performance():
    st.subheader("Academic evaluation")
    try:
        summary = json.loads((RESULTS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
        model = summary["model"]
        configuration = summary["configuration"]
        samples = int(summary["samples"])
        scores = [float(summary[key]) for key in METRICS]
    except (OSError, ValueError, KeyError, TypeError):
        st.info("Academic test metrics are unavailable. Run `python -m src.train` to generate them.")
    else:
        st.markdown(f"**Selected model · {model}**")
        st.caption(f"{configuration} training · {samples:,} academic test comments")
        for column, label, score in zip(st.columns(4), METRICS.values(), scores):
            column.metric(label, f"{score:.2%}")

    st.subheader("Model comparison")
    show_result_image("model_comparison.png", "Macro F1 on the academic validation set")
    show_result_table("metrics.csv", METRICS)

    report, confusion = st.columns(2)
    with report:
        st.subheader("Classification report")
        show_result_table("classification_report.csv", {
            "precision": "Precision", "recall": "Recall", "f1-score": "F1",
        })
    with confusion:
        st.subheader("Confusion matrix")
        show_result_image("confusion_matrix.png", "Academic test predictions by actual label")

    st.subheader("Football-specific evaluation")
    st.info("Football-specific evaluation metrics are unavailable. Match Dashboard shows predicted sentiments.")


def main():
    st.set_page_config(page_title="Beşiktaş Sentiment Analysis", layout="wide")
    st.title("Beşiktaş Sentiment Analysis")
    model_message = "The sentiment model is unavailable. Run `python -m src.train` to create it."
    try:
        model = load_model(MODEL_PATH)
    except FileNotFoundError:
        model = None
    except Exception:
        model = None
        model_message = "The saved model could not be loaded. Check the local environment and model file."

    analysis, matches, performance = st.tabs(
        ("Sentiment Analysis", "Match Dashboard", "Model Performance")
    )
    with analysis:
        if model is None:
            st.warning(model_message)
        else:
            single, batch = st.columns((1, 2), gap="large")
            with single:
                single_comment(model)
            with batch:
                batch_comments(model)
    with matches:
        match_dashboard(model, model_message)
    with performance:
        model_performance()


if __name__ == "__main__":
    main()
