"""Streamlit dashboard for Turkish sentiment analysis."""

import json
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

from src.artifact_integrity import BUNDLES, file_stamp, reports_match, sha256_file
from src.dashboard_charts import (
    MATRIX_PALETTE,
    SENTIMENT_PALETTE,
    algorithm_scores,
    error_outcomes,
    sentiment_donut,
    sentiment_trend,
    signed_features,
    stacked_sentiment,
)
from src.explainability import MODEL_FILES, LinearExplainer
from src.preprocess import preprocess_text


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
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
RESULT_COLORS = {"win": "green", "draw": "gray", "loss": "red"}
RESULT_PALETTE = {"Win": SENTIMENT_PALETTE["positive"], "Draw": SENTIMENT_PALETTE["neutral"],
                  "Loss": SENTIMENT_PALETTE["negative"]}
METRICS = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_f1": "Macro F1",
}
REPORT_SCORES = {
    *METRICS, "fsmtsad_macro_f1", "biltweetnews_macro_f1", "academic_macro_f1", "adapted_macro_f1",
    "precision", "recall", "f1-score", "baseline_error_rate", "hybrid_error_rate",
}
REPORT_COUNTS = {"rank", "samples", "feature_count", "support", "fold", "count", "token_count"}
REPORT_LABELS = {
    "model", "configuration", "feature", "source", "label", "evaluation_set",
    "true_sentiment", "predicted_sentiment", "baseline_prediction", "hybrid_prediction", "comparison_outcome",
}
NULLABLE_SCORES = {"fsmtsad_macro_f1", "biltweetnews_macro_f1", "baseline_error_rate", "hybrid_error_rate"}
REPORT_BUNDLES = {name: bundle for bundle, (_, reports) in BUNDLES.items() for name in reports}
REPORT_NAMES = {
    "baseline": "Academic baseline", "features": "Feature comparison", "errors": "Validation error analysis",
    "challenge": "Linguistic challenge", "domain": "Football domain adaptation",
}


@st.cache_resource(show_spinner=False)
def load_model(path, revision):
    model = joblib.load(path)
    if (not isinstance(model, Pipeline) or "classifier" not in model.named_steps
            or set(model.classes_) != set(SENTIMENT_COLORS)):
        raise ValueError("Expected a fitted sentiment pipeline with all three project labels.")
    return model


@st.cache_data(show_spinner=False)
def cached_digest(path, revision):
    return sha256_file(path)


def reports_current(bundle):
    return reports_match(bundle, MODEL_DIR, RESULTS_DIR, digest=lambda path: cached_digest(path, file_stamp(path)))


def result_path(filename):
    if not reports_current(REPORT_BUNDLES[filename]):
        raise ValueError("The saved report bundle could not be verified.")
    return RESULTS_DIR / filename


def warn_mismatched_reports(*bundles):
    for bundle in bundles:
        if not reports_current(bundle):
            st.warning(f"{REPORT_NAMES[bundle]} reports could not be verified. Restore the files from the same run.")


def read_comments(source, required_columns):
    comments = pd.read_csv(source, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not isinstance(comments.index, pd.RangeIndex):
        raise ValueError("CSV rows must match the header.")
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
        column.metric(f":{color}[{label.title()}]", f"{count:,}", border=True,
                      delta=f"{count / len(predictions):.1%}", delta_color="off", delta_arrow="off")
    return counts


def single_comment(model):
    st.subheader("Single comment")
    with st.form("single_comment", border=False):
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
        with st.container(border=True):
            st.caption("Predicted sentiment")
            st.subheader(f":{SENTIMENT_COLORS[label]}[{label.title()}]")


def batch_comments(model):
    st.subheader("Batch analysis")
    method = st.radio("Input method", ("Paste comments", "Upload CSV"), horizontal=True)
    with st.form("batch_comments", border=False):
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
        return saved[1:]
    return None


def show_batch_results(predictions, skipped):
    st.subheader("Batch results")
    chart, table = st.columns((1, 2), gap="medium")
    with chart:
        counts = show_distribution(predictions)
        st.altair_chart(sentiment_donut(counts), width="stretch")
    with table:
        if skipped:
            st.caption(f"Skipped {skipped:,} rows with no usable text after preprocessing.")
        st.dataframe(style_sentiments(predictions, "sentiment"), hide_index=True, column_config={
            "text": st.column_config.TextColumn("Comment", width="large"),
            "sentiment": st.column_config.TextColumn("Prediction", width="small"),
        })
        st.download_button(
            "Download predictions CSV",
            predictions.to_csv(index=False).encode("utf-8-sig"),
            file_name="sentiment_predictions.csv",
            mime="text/csv",
            on_click="ignore",
        )


def style_sentiments(table, *columns):
    return table.style.map(
        lambda label: f"color: {SENTIMENT_PALETTE[label]}" if label in SENTIMENT_PALETTE else "",
        subset=list(columns),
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
        column.metric(label, f"{value:,}", border=True)
    scored, conceded, win_rate = st.columns(3)
    scored.metric("Goals scored", f"{matches['goals_for'].sum():,}", border=True)
    conceded.metric("Goals conceded", f"{matches['goals_against'].sum():,}", border=True)
    win_rate.metric("Win rate", f"{outcomes.get('win', 0) / len(matches):.1%}", border=True)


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


def show_outcomes(matches, counts, shares, analysis_known):
    st.subheader("Sentiment by match outcome")
    outcome = matches["match_result"]
    pooled = counts.groupby(outcome).sum().reindex(RESULTS, fill_value=0)
    average = shares.groupby(outcome).mean().reindex(RESULTS)
    known = analysis_known.groupby(outcome).all().reindex(RESULTS, fill_value=True)
    covered = counts.sum(axis=1).gt(0).groupby(outcome).sum().reindex(RESULTS, fill_value=0)
    coverage = pd.DataFrame({
        "Matches": outcome.value_counts().reindex(RESULTS, fill_value=0),
        "Matches with predictions": covered.astype("Int64").where(known),
        "Analyzed comments": pooled.sum(axis=1).astype("Int64").where(known),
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
        if values.notna().any().any():
            column.altair_chart(stacked_sentiment(values.rename(index=str.title), "Result"), width="stretch")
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
    st.dataframe(style_sentiments(table, "sentiment"), hide_index=True, column_config={
        "text": st.column_config.TextColumn("Comment", width="large"),
        "sentiment": st.column_config.TextColumn("Prediction", width="small"),
        "match_date": st.column_config.DateColumn("Date"),
    })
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
        comments_available = False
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
    analysis_known = comments_available & (received.eq(0) | (model is not None))

    st.subheader("Match results and comment coverage")
    coverage = selected[["match_date", "opponent", "score", "match_result", "venue"]].assign(
        comments=received if comments_available else pd.NA,
        analyzed_comments=analyzed.astype("Int64").where(analysis_known),
        sentiment_data="Available",
    )
    coverage.loc[analyzed.eq(0), "sentiment_data"] = "No usable comments" if model is not None else "Model unavailable"
    coverage.loc[received.eq(0), "sentiment_data"] = "No comments" if comments_available else "Comments unavailable"
    headings = {
        "match_date": "Date", "opponent": "Opponent", "venue": "Venue", "score": "Score",
        "match_result": "Result", "comments": "Comments", "analyzed_comments": "Analyzed",
        "sentiment_data": "Sentiment data",
    }
    coverage_note = (
        f"{analyzed.gt(0).sum():,} of {len(selected):,} selected matches" if analysis_known.all() else "unavailable"
    )
    st.caption(f"Showing {len(selected):,} of {len(matches):,} completed matches. Sentiment coverage · {coverage_note}.")
    match_table = coverage.assign(
        match_result=coverage["match_result"].str.title(), venue=coverage["venue"].str.title(),
    ).rename(columns=headings)
    st.dataframe(
        match_table.style.map(lambda result: f"color: {RESULT_PALETTE[result]}", subset=["Result"]),
        hide_index=True,
        column_config={
            "Date": st.column_config.DateColumn(format="DD MMM YYYY"),
            "Score": st.column_config.TextColumn(width="small", alignment="center"),
        },
    )

    st.subheader("Match sentiment")
    if analysis_known.all():
        st.caption(f"Analyzed comments · {len(predictions):,} | Matches covered · {analyzed.gt(0).sum():,}")
    if predictions.empty:
        if not comments_available:
            st.info("Match comments are unavailable. Upload a CSV or add local comments.")
        elif comments.empty:
            st.info("No match comments are available for this selection. Upload a CSV or add local comments.")
        elif model is None:
            st.warning(model_message)
        else:
            st.info("The selected comments contain no usable text.")
    else:
        show_distribution(predictions)
        observed = shares.loc[analyzed.gt(0)].copy()
        observed["Date"] = selected["match_date"]
        observed = observed.sort_values("Date")
        observed["Match"] = labels
        st.markdown("**Sentiment distribution by match**")
        st.altair_chart(
            stacked_sentiment(observed.set_index("Match")[list(SENTIMENT_COLORS)], "Match"), width="stretch",
        )
        st.markdown("**Sentiment trend by match date**")
        if observed["Date"].nunique() > 1:
            st.altair_chart(sentiment_trend(observed), width="stretch")
        else:
            st.caption("The trend needs analyzed comments from at least two match dates.")

    st.subheader("Match details")
    match_id = st.selectbox("Select a match", selected.index, format_func=labels.get)
    match = selected.loc[match_id]
    with st.container(border=True):
        score, result = st.columns((3, 1), vertical_alignment="center")
        score.subheader(f"Beşiktaş {match['score']} {match['opponent']}")
        score.caption(f"{match['match_date']:%d %b %Y} · {match['venue'].title()} · Beşiktaş score first")
        outcome = match["match_result"]
        result.markdown(f":{RESULT_COLORS[outcome]}[**{outcome.title()}**]")
    match_predictions = predictions[predictions["match_id"].eq(match_id)]
    if match_predictions.empty:
        st.info(f"Sentiment data unavailable · {coverage.loc[match_id, 'sentiment_data']}")
    else:
        st.caption(f"{len(match_predictions):,} analyzed comments")
        show_distribution(match_predictions)
    show_outcomes(selected, counts, shares, analysis_known)
    show_comment_explorer(predictions, selected, labels)


def read_result_table(filename, columns, *, unique=(), **options):
    try:
        table = pd.read_csv(result_path(filename), **options)
    except (OSError, ValueError):
        return None
    if table.empty or not isinstance(table.index, pd.RangeIndex) or not set(columns).issubset(table.columns):
        return None
    for column in REPORT_LABELS.intersection(columns):
        if not table[column].map(report_label).all():
            return None
    if unique and table.duplicated(subset=list(unique)).any():
        return None
    for column in (REPORT_SCORES | REPORT_COUNTS | {"training_seconds", "macro_f1_gain_pp"}).intersection(columns):
        values = pd.to_numeric(table[column], errors="coerce")
        if pd.api.types.is_bool_dtype(values):
            return None
        missing = table[column].isna() | table[column].eq("")
        if (values.isna() & ~missing).any() or (missing.any() and column not in NULLABLE_SCORES):
            return None
        present = values.dropna()
        if present.abs().eq(float("inf")).any():
            return None
        if column in REPORT_SCORES and not present.between(0, 1).all():
            return None
        if column in REPORT_COUNTS and (present.lt(0).any() or present.mod(1).ne(0).any()):
            return None
        table[column] = values
    return table


def show_score_table(table, score_columns, **column_labels):
    column_config = column_labels | {
        column: st.column_config.NumberColumn(label, format="percent")
        for column, label in score_columns.items()
    }
    st.dataframe(table, hide_index=True, column_config=column_config)


def show_result_image(filename, caption):
    try:
        image = result_path(filename).read_bytes()
        st.image(image, caption=caption, width="content")
    except (OSError, ValueError, st.errors.StreamlitAPIException):
        st.caption(f"{filename} is unavailable.")


def read_result_summary(filename):
    try:
        summary = json.loads(result_path(filename).read_text(encoding="utf-8"))
        return summary if isinstance(summary, dict) else {}
    except (OSError, ValueError):
        return {}


def report_label(value):
    return isinstance(value, str) and bool(value.strip())


def report_count(value):
    return type(value) is int and value >= 0


def report_score(value):
    return type(value) in (int, float) and 0 <= value <= 1


def report_identity(summary):
    return isinstance(summary, dict) and all(report_label(summary.get(field)) for field in ("model", "configuration"))


def show_experiment_overview(summary, baseline, winner, deployed_model):
    st.subheader("Experiment overview")
    if deployed_model is None:
        st.caption("Deployed model unavailable · `models/best_model.joblib`")
    else:
        classifier = type(deployed_model.named_steps["classifier"]).__name__
        st.markdown(f"**Deployed model · {classifier}** from `models/best_model.joblib`")

    split_sizes = summary.get("academic_split_sizes")
    splits = ("train", "validation", "test")
    if isinstance(split_sizes, dict) and all(report_count(split_sizes.get(split)) for split in splits):
        sizes = [split_sizes[split] for split in splits]
        for column, label, size in zip(
            st.columns(4), ("Academic dataset", "Training", "Validation", "Test"), (sum(sizes), *sizes)
        ):
            column.metric(label, f"{size:,}", border=True)
    else:
        st.caption("Academic split sizes are unavailable.")

    baseline_column, feature_column, difference_column = st.columns((2, 2, 1))
    if baseline is not None:
        baseline_column.metric("Baseline validation macro F1", f"{baseline['validation_macro_f1']:.2%}", border=True)
        baseline_column.caption(f"{baseline['model']} · {baseline['configuration']}")
    else:
        baseline_column.caption("Baseline validation score unavailable.")
    if winner is not None:
        feature_column.metric("Feature winner validation macro F1", f"{winner['macro_f1']:.2%}", border=True)
        feature_column.caption(f"{winner['model']} · {winner['feature']}")
    else:
        feature_column.caption("Feature experiment scores unavailable.")
    if baseline is not None and winner is not None:
        improvement = (winner["macro_f1"] - baseline["validation_macro_f1"]) * 100
        difference_column.metric("Macro F1 improvement", f"{improvement:+.2f} pp", border=True)
    st.caption(
        "Augmented FSMTSAD can contain near-duplicate texts across splits even after exact normalized "
        "duplicates are removed. This potential leakage may inflate academic scores. "
        "[FSMTSAD dataset notes](https://github.com/kevserbusrazumberoglu/FSMTSAD)"
    )


def show_algorithm_comparison(algorithms):
    st.subheader("Algorithm comparison · validation")
    if algorithms is None:
        st.info("Saved algorithm validation scores are unavailable.")
    else:
        labels = {"configuration": "Training configuration", "model": "Classifier", "samples": "Comments"}
        overall = algorithms.loc[algorithms["source"].eq("overall")].drop(columns="source")
        if overall.empty:
            st.caption("Overall validation scores are unavailable.")
        else:
            st.altair_chart(algorithm_scores(overall), width="stretch")
            show_score_table(overall, METRICS, **labels)
        with st.expander("Per-source algorithm validation scores"):
            sources = algorithms.loc[algorithms["source"].ne("overall")]
            show_score_table(sources, METRICS, source="Validation source", **labels)
    with st.expander("Saved algorithm comparison chart"):
        show_result_image("model_comparison.png", "Macro F1 on the academic validation set")


def show_feature_comparison(features, winner):
    st.subheader("Feature extraction · validation")
    if features is None:
        st.info("Saved feature validation scores are unavailable.")
        return
    st.markdown(
        f"**Validation winner · {winner['feature']} + {winner['model']} · {winner['macro_f1']:.2%} macro F1**"
    )
    classifier_picker, metric_picker = st.columns((2, 1))
    classifiers = sorted(features["model"].unique())
    selected = classifier_picker.multiselect("Classifiers", classifiers, default=classifiers)
    metrics = list(METRICS)
    metric = metric_picker.selectbox(
        "Matrix metric", metrics, index=metrics.index("macro_f1"), format_func=METRICS.get
    )
    filtered = features.loc[features["model"].isin(selected)]
    if filtered.empty:
        st.info("Select a classifier to show its feature experiments.")
        return

    matrix = filtered.pivot(index="feature", columns="model", values=metric)
    matrix = matrix.reindex(filtered["feature"].unique()).rename_axis(index="Feature", columns=None)
    st.dataframe(matrix.style.format("{:.2%}", na_rep="—").background_gradient(cmap=MATRIX_PALETTE, axis=None))
    st.caption("Lighter cells indicate higher scores for the selected metric. Ranks use validation macro F1.")

    ranked = filtered[["rank", "feature", "model", "macro_f1", "feature_count", "training_seconds",
                       "convergence_warning"]].copy()
    ranked["convergence_warning"] = ranked["convergence_warning"].map({True: "Warning", False: "None"})
    show_score_table(
        ranked, {"macro_f1": METRICS["macro_f1"]},
        rank="Rank", feature="Feature", model="Classifier", feature_count="Features",
        training_seconds=st.column_config.NumberColumn("Training time", format="%.2f s"),
        convergence_warning="Convergence warning",
    )


def show_source_comparison(algorithms, baseline, winner):
    st.subheader("Source-specific performance · validation")
    rows = []
    if algorithms is not None and baseline is not None:
        selected = algorithms.loc[
            algorithms["model"].eq(baseline["model"]) & algorithms["configuration"].eq(baseline["configuration"])
        ]
        source_scores = selected.set_index("source")["macro_f1"]
        if "FSMTSAD" in source_scores or "BilTweetNews" in source_scores:
            rows.append((
                "Baseline", source_scores.get("FSMTSAD", float("nan")),
                source_scores.get("BilTweetNews", float("nan")),
            ))
    if winner is not None:
        rows.append(("Feature winner", winner["fsmtsad_macro_f1"], winner["biltweetnews_macro_f1"]))
    if not rows:
        st.info("Saved source-specific validation scores are unavailable.")
        return
    comparison = pd.DataFrame(rows, columns=["Experiment", "FSMTSAD", "BilTweetNews"])
    comparison["Gap (pp)"] = (comparison["FSMTSAD"] - comparison["BilTweetNews"]) * 100
    show_score_table(
        comparison, {source: f"{source} macro F1" for source in ("FSMTSAD", "BilTweetNews")},
        **{"Gap (pp)": st.column_config.NumberColumn("Gap (pp)", format="%.2f")},
    )
    st.caption("Gap is FSMTSAD macro F1 minus BilTweetNews macro F1, in percentage points.")


def show_academic_test(summary):
    st.subheader("Academic test evaluation · baseline")
    if (not report_identity(summary) or not report_count(summary.get("samples"))
            or not all(report_score(summary.get(key)) for key in METRICS)):
        st.info("Academic test metrics are unavailable. Run `python -m src.train` to generate them.")
    else:
        st.markdown(f"**Baseline test model · {summary['model']}**")
        st.caption(f"{summary['configuration']} training · {summary['samples']:,} academic test comments")
        for column, (key, label) in zip(st.columns(4), METRICS.items()):
            column.metric(label, f"{summary[key]:.2%}", border=True)

    report, confusion = st.columns(2)
    with report:
        st.subheader("Classification report")
        report_metrics = {"precision": "Precision", "recall": "Recall", "f1-score": "F1"}
        table = read_result_table("classification_report.csv", ("label", *report_metrics, "support"))
        if table is None:
            st.caption("The baseline test classification report is unavailable.")
        else:
            show_score_table(table, report_metrics, label="Label", support="Comments")
    with confusion:
        st.subheader("Confusion matrix")
        show_result_image("confusion_matrix.png", "Academic test predictions by actual label")


def show_domain_test_details(tests):
    identity = ("evaluation_set", "configuration", "feature", "model")
    with st.expander("Domain test classification reports and confusion matrices"):
        evaluation = st.selectbox("Domain test split", tests["evaluation_set"].unique())
        choices = list(tests.loc[tests["evaluation_set"].eq(evaluation), list(identity[1:])]
                       .itertuples(index=False, name=None))
        selected = st.selectbox("Domain test experiment", choices, format_func=lambda row: " · ".join(row))

        report = read_result_table(
            "domain_adaptation/test_classification_reports.csv",
            (*identity, "label", "precision", "recall", "f1-score", "support"),
            unique=(*identity, "label"),
        )
        matrices = read_result_table(
            "domain_adaptation/test_confusion_matrices.csv",
            (*identity, "true_sentiment", "predicted_sentiment", "count"),
            unique=(*identity, "true_sentiment", "predicted_sentiment"),
        )
        def selected_rows(table):
            if table is None:
                return pd.DataFrame()
            return table.loc[table[list(identity)].eq(dict(zip(identity, (evaluation, *selected)))).all(axis=1)]

        left, right = st.columns(2)
        with left:
            report = selected_rows(report)
            if report.empty:
                st.caption("Saved classification report unavailable.")
            else:
                show_score_table(
                    report[["label", "precision", "recall", "f1-score", "support"]],
                    {"precision": "Precision", "recall": "Recall", "f1-score": "F1"},
                    label="Label", support="Comments",
                )
        with right:
            matrices = selected_rows(matrices)
            if matrices.empty:
                st.caption("Saved confusion matrix unavailable.")
            else:
                matrix = matrices.pivot(
                    index="true_sentiment", columns="predicted_sentiment", values="count"
                )
                st.caption("Confusion matrix · rows are true labels, columns are predictions.")
                st.dataframe(matrix.rename_axis("True label").style.background_gradient(cmap=MATRIX_PALETTE, axis=None))


def show_domain_evaluation():
    st.subheader("Football-specific evaluation")
    directory = "domain_adaptation"
    summary = read_result_summary(f"{directory}/summary.json")
    winner = summary.get("winner")
    development, held_out = summary.get("football_development"), summary.get("football_test")
    if (
        not report_identity(winner) or not report_label(winner.get("feature"))
        or not report_score(summary.get("validation_macro_f1"))
        or not all(isinstance(split, dict) and all(report_count(split.get(field)) for field in ("samples", "matches"))
                   for split in (development, held_out))
    ):
        st.info("Football-specific evaluation metrics are unavailable. Run `python -m src.domain_adaptation` "
                "after preparing labeled football development and test splits.")
        return

    st.markdown(
        f"**Selected by football validation · {winner['model']} · {winner['feature']} · {winner['configuration']}**"
    )
    st.caption(f"Pooled out-of-fold macro F1 {summary['validation_macro_f1']:.2%} · "
               "Saved candidate `models/best_domain_model.joblib`")
    validation = read_result_table(f"{directory}/validation_metrics.csv", ("rank", "configuration", *METRICS))
    folds = read_result_table(f"{directory}/validation_folds.csv", ("fold", "held_out_match", *METRICS))
    tests = read_result_table(
        f"{directory}/test_metrics.csv", ("evaluation_set", "configuration", "feature", "model", *METRICS),
        unique=("evaluation_set", "configuration", "feature", "model"),
    )
    comparisons = read_result_table(
        f"{directory}/adaptation_comparison.csv",
        ("evaluation_set", "academic_macro_f1", "adapted_macro_f1", "macro_f1_gain_pp"),
    )
    labels = {
        "configuration": "Training data", "feature": "Feature extraction", "model": "Classifier",
        "samples": "Comments", "selected": "Selected by validation", "evaluation_set": "Evaluation split",
        "support_negative": "Negative support", "support_neutral": "Neutral support", "support_positive": "Positive support",
    }

    st.markdown("### Football development validation")
    st.caption(f"{development['samples']:,} comments across {development['matches']} matches. One match held out per fold.")
    if validation is None:
        st.caption("Saved football validation metrics are unavailable.")
    else:
        show_score_table(validation, METRICS, rank="Rank", **labels)
    if folds is not None:
        with st.expander("Per-match validation scores and class support"):
            show_score_table(folds, METRICS, held_out_match="Held-out match ID", **labels)

    st.markdown("### Independent test results")
    st.caption(f"Football test · {held_out['samples']:,} comments across {held_out['matches']} matches. "
               "The frozen academic test is reported for the selected configuration.")
    if tests is not None:
        show_score_table(tests, METRICS, **labels)
        show_domain_test_details(tests)
    else:
        st.caption("Saved domain test metrics are unavailable.")

    if comparisons is not None:
        st.markdown("**Matched adaptation comparisons**")
        st.caption("Macro F1 gain is the adapted score minus the academic-only score, in percentage points.")
        show_score_table(
            comparisons, {"academic_macro_f1": "Academic-only macro F1", "adapted_macro_f1": "Adapted macro F1"},
            macro_f1_gain_pp=st.column_config.NumberColumn("Gain (pp)", format="%.2f"), **labels,
        )


def model_performance(deployed_model):
    summary = read_result_summary("test_metrics.json")
    algorithms = read_result_table(
        "metrics.csv", ("configuration", "model", "source", "samples", *METRICS),
        unique=("configuration", "model", "source"),
    )
    features = read_result_table("feature_comparison.csv", (
        "rank", "feature", "model", "feature_count", "training_seconds", "convergence_warning",
        *METRICS, "fsmtsad_macro_f1", "biltweetnews_macro_f1",
    ), unique=("feature", "model"))
    baseline = (
        summary if report_identity(summary) and report_score(summary.get("validation_macro_f1")) else None
    )
    if baseline is None and algorithms is not None:
        overall = algorithms.loc[algorithms["source"].eq("overall")]
        if not overall.empty:
            baseline = overall.loc[overall["macro_f1"].idxmax()].rename({"macro_f1": "validation_macro_f1"})
    winner = None
    if features is not None:
        features = features.sort_values("rank")
        winner = features.loc[features["macro_f1"].idxmax()]

    show_experiment_overview(summary, baseline, winner, deployed_model)
    show_algorithm_comparison(algorithms)
    show_feature_comparison(features, winner)
    show_source_comparison(algorithms, baseline, winner)
    st.divider()
    show_academic_test(summary)
    st.divider()
    show_domain_evaluation()


def valid_error_summary(summary):
    models, outcomes = summary.get("models"), summary.get("outcomes")
    return (
        report_count(summary.get("samples"))
        and isinstance(models, dict) and bool(models)
        and all(
            report_label(name) and isinstance(values, dict) and report_label(values.get("artifact"))
            and all(report_score(values.get(metric)) for metric in METRICS)
            for name, values in models.items()
        )
        and isinstance(outcomes, dict) and bool(outcomes)
        and all(report_label(name) and report_count(count) for name, count in outcomes.items())
    )


def show_error_summary(summary):
    st.caption(f"{summary['samples']:,} labeled comments · both models evaluated on the same rows")
    model_scores = pd.DataFrame([
        {"Model": name.title(), **values} for name, values in summary["models"].items()
    ]).rename(columns={"artifact": "Saved pipeline"})
    show_score_table(model_scores, METRICS)
    for column, (outcome, count) in zip(st.columns(4), summary["outcomes"].items()):
        column.metric(outcome, f"{count:,}", border=True)
    st.altair_chart(error_outcomes(summary["outcomes"]), width="stretch")


def show_error_confusions():
    st.subheader("Confusion matrices")
    fields = ("model", "true_sentiment", "predicted_sentiment", "count")
    matrices = read_result_table("error_analysis/confusion_matrices.csv", fields, unique=fields[:-1])
    if matrices is None:
        st.caption("Saved confusion matrices are unavailable.")
    else:
        for column, (name, part) in zip(st.columns(2), matrices.groupby("model", sort=False)):
            matrix = part.pivot(index="true_sentiment", columns="predicted_sentiment", values="count")
            matrix = matrix.rename(index=str.title, columns=str.title).rename_axis("True label")
            column.markdown(f"**{name.title()}**")
            column.dataframe(matrix.style.background_gradient(cmap=MATRIX_PALETTE, axis=None,
                                                             vmin=0, vmax=matrices["count"].max()))
        st.caption("Rows are true labels. Columns are model predictions.")

    pairs = read_result_table("error_analysis/confusion_pairs.csv", fields)
    if pairs is not None:
        st.markdown("**Most frequent incorrect label pairs**")
        top = pairs.sort_values("count", ascending=False, kind="stable").groupby("model").head(3)
        st.dataframe(top.assign(model=top["model"].str.title()), hide_index=True, column_config={
            "model": "Model", "true_sentiment": "True label", "predicted_sentiment": "Predicted label",
            "count": "Errors",
        })


def show_error_breakdown(filename, group, label):
    rates = {"baseline_error_rate": "Baseline error rate", "hybrid_error_rate": "Hybrid error rate"}
    table = read_result_table(f"error_analysis/{filename}", (group, "samples", *rates))
    if table is None:
        st.caption(f"{label} results are unavailable.")
        return
    if group == "negation_heuristic":
        table[group] = table[group].map({True: "Listed marker detected", False: "No listed marker detected"})
    show_score_table(
        table, rates, **{group: label}, samples="Comments",
        baseline_errors="Baseline errors", hybrid_errors="Hybrid errors",
    )


def show_prediction_explorer():
    st.subheader("Prediction and error explorer")
    columns = (
        "text", "source", "true_sentiment", "baseline_prediction", "hybrid_prediction",
        "baseline_correct", "hybrid_correct", "token_count", "comparison_outcome", "negation_heuristic",
    )
    predictions = read_result_table(
        "error_analysis/predictions.csv", columns, keep_default_na=False, dtype={"text": str},
    )
    if predictions is None:
        st.caption("Saved predictions are unavailable.")
        return

    filtered = predictions
    source, sentiment, comparison, search = st.columns((1, 1, 2, 2))
    for picker, field, label in (
        (source, "source", "Validation source"),
        (sentiment, "true_sentiment", "True sentiment"),
        (comparison, "comparison_outcome", "Comparison outcome"),
    ):
        selected = picker.multiselect(label, sorted(predictions[field].unique()), key=f"error_filter_{field}")
        if selected:
            filtered = filtered[filtered[field].isin(selected)]
    query = search.text_input("Search validation text").strip()
    if query:
        filtered = filtered[filtered["text"].str.contains(query, case=False, regex=False)]
    if filtered.empty:
        st.info("No saved predictions match these filters.")
        return

    st.caption(f"{len(filtered):,} matching predictions")
    labels = {
        "text": st.column_config.TextColumn("Text", width="large"),
        "source": "Source", "true_sentiment": "True sentiment", "baseline_prediction": "Baseline",
        "hybrid_prediction": "Hybrid", "baseline_correct": "Baseline correct", "hybrid_correct": "Hybrid correct",
        "token_count": "Tokens", "comparison_outcome": "Outcome", "negation_heuristic": "Negation marker",
        "token_length_group": "Token length group",
    }
    sentiment_columns = ("true_sentiment", "baseline_prediction", "hybrid_prediction")
    st.dataframe(style_sentiments(filtered, *sentiment_columns), hide_index=True, column_config=labels)
    st.download_button(
        "Download filtered error report CSV", filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="validation_predictions.csv", mime="text/csv", on_click="ignore",
    )
    for outcome in ("Hybrid improved", "Hybrid regressed"):
        with st.expander(f"{outcome} examples"):
            selected = filtered.loc[filtered["comparison_outcome"].eq(outcome)].head(5)
            if selected.empty:
                st.caption("No examples match these filters.")
            else:
                st.dataframe(style_sentiments(selected[list(columns[:5])], *sentiment_columns),
                             hide_index=True, column_config=labels)


def error_analysis():
    st.subheader("Academic validation error analysis")
    summary = read_result_summary("error_analysis/summary.json")
    if not valid_error_summary(summary):
        st.info("Saved validation error reports are unavailable. Run `python -m src.error_analysis`.")
    else:
        show_error_summary(summary)
        show_error_confusions()
        st.subheader("Error rates by source and text length")
        source, length = st.columns(2)
        with source:
            show_error_breakdown("by_source.csv", "source", "Validation source")
        with length:
            show_error_breakdown("by_length.csv", "token_length_group", "Tokens")

        st.subheader("Turkish negation · heuristic subset")
        st.caption(
            "This grouping uses exact matches for listed Turkish tokens. "
            "Linguistic interpretation of individual errors requires manual review."
        )
        with st.expander("Negation markers used"):
            markers = summary.get("negation_markers")
            if isinstance(markers, list) and all(report_label(marker) for marker in markers):
                st.write(", ".join(markers))
            else:
                st.caption("Saved negation markers are unavailable.")
        show_error_breakdown("by_negation.csv", "negation_heuristic", "Heuristic group")
        show_prediction_explorer()

    st.subheader("Linguistic challenge · manually labeled")
    challenge = read_result_summary("error_analysis/challenge/summary.json")
    if valid_error_summary(challenge):
        show_error_summary(challenge)
        show_error_breakdown("challenge/by_category.csv", "category", "Challenge category")
    else:
        st.info(
            "No linguistic challenge results are available. To evaluate a labeled CSV locally, "
            "pass `--challenge /path/to/challenge.csv` to `python -m src.error_analysis`."
        )


@st.cache_resource(show_spinner=False)
def load_explainer(path, revision):
    return LinearExplainer(load_model(path, revision))


def feature_display(table):
    display = table.copy()
    character = display["feature_type"].eq("Character")
    display.loc[character, "feature"] = display.loc[character, "feature"].str.replace(" ", "␠")
    return display


def show_feature_weights(explainer, sentiment, feature_type, top_n):
    positive, negative = explainer.strongest_coefficients(sentiment, feature_type, top_n)
    st.caption("Class weights describe associations in the fitted model. ␠ marks a space in a character feature.")
    chart = signed_features(feature_display(pd.concat([positive, negative])), "coefficient",
                            f"Coefficient for {sentiment.title()}", ("Positive weight", "Negative weight"))
    if chart is not None:
        st.altair_chart(chart, width="stretch")
    with st.expander("Coefficient values"):
        for column, title, weights in zip(st.columns(2), (
            "Strongest positive weights", "Strongest negative weights",
        ), (positive, negative)):
            column.markdown(f"**{title}**")
            column.dataframe(
                feature_display(weights)[["feature", "feature_type", "coefficient"]], hide_index=True,
                column_config={"feature": "Feature", "feature_type": "Type",
                               "coefficient": st.column_config.NumberColumn("Coefficient", format="%.5f")},
            )


def select_explanation_text():
    fields = ("text", "source", "true_sentiment", "baseline_prediction", "hybrid_prediction", "comparison_outcome")
    report = read_result_table("error_analysis/predictions.csv", fields, keep_default_na=False, dtype={"text": str})
    if report is not None:
        errors = report.loc[report["comparison_outcome"].ne("Both correct")]
        if not errors.empty:
            source = st.radio("Comment source", ("Write a comment", "Validation error example"), horizontal=True)
            if source == "Validation error example":
                outcome = st.selectbox("Validation error outcome", sorted(errors["comparison_outcome"].unique()))
                examples = errors.loc[errors["comparison_outcome"].eq(outcome)]
                selected = st.selectbox(
                    "Validation comment", examples.index,
                    format_func=lambda index: f"{examples.at[index, 'source']} · "
                    + " ".join(examples.at[index, "text"].split())[:100],
                )
                example = examples.loc[selected]
                st.caption(
                    f"True label · {example['true_sentiment']} | Saved baseline · {example['baseline_prediction']} | "
                    f"Saved hybrid · {example['hybrid_prediction']}"
                )
                st.text(example["text"])
                return example["text"]
    else:
        st.caption("Saved validation examples are unavailable. Run `python -m src.error_analysis` to produce them.")
    return st.text_area("Comment to explain", placeholder="Enter a Turkish comment")


def show_local_explanation(result, feature_type):
    prediction = result.prediction
    st.markdown(
        f"**Prediction · :{SENTIMENT_COLORS[prediction]}[{prediction.title()}]** "
        f"· Runner-up · {result.runner_up.title()}"
    )
    st.caption("Raw LinearSVC decision scores are uncalibrated classifier values. "
               "The margin measures how far the predicted class scores above the runner-up.")
    scores = result.scores.rename_axis("Sentiment").reset_index()
    st.dataframe(scores, hide_index=True, column_config={
        "decision_score": st.column_config.NumberColumn("Raw decision score", format="%.8f"),
    })
    features, intercept, margin = st.columns(3)
    features.metric("All feature contributions", f"{result.feature_sum:.8f}", border=True)
    intercept.metric("Intercept difference", f"{result.intercept_difference:.8f}", border=True)
    margin.metric("Decision margin", f"{result.decision_margin:.8f}", border=True)
    error = abs(result.reconstructed_margin - result.decision_margin)
    st.caption(
        f"Reconstructed margin {result.reconstructed_margin:.8f} · absolute error {error:.2e}. "
        "Each feature contributes its TF-IDF value times its coefficient difference."
    )

    rows = result.contributions
    if feature_type != "All":
        rows = rows.loc[rows["feature_type"].eq(feature_type)]
    strongest = pd.concat([
        rows.loc[rows["contribution"].gt(0)].nlargest(8, "contribution"),
        rows.loc[rows["contribution"].lt(0)].nsmallest(8, "contribution"),
    ])
    chart = signed_features(feature_display(strongest), "contribution", "Contribution to decision margin",
                            ("Supports prediction", "Supports runner-up"))
    if chart is not None:
        st.altair_chart(chart, width="stretch")
    else:
        st.caption("No nonzero contributions in this feature view.")
    if not rows.empty:
        with st.expander("Active feature contributions"):
            st.dataframe(feature_display(rows)[[
                "feature", "feature_type", "feature_value", "coefficient_difference", "contribution",
            ]], hide_index=True, column_config={
                "feature": "Feature", "feature_type": "Type", "feature_value": "TF-IDF value",
                "coefficient_difference": "Coefficient difference", "contribution": "Contribution",
            })


def show_explanation_comparison(explanations):
    st.subheader("Same-comment model comparison")
    if len(explanations) < 2:
        st.caption("Both saved pipelines are needed for a side-by-side explanation.")
        return
    st.caption("Each model's contributions are relative to its own runner-up.")
    for column, (name, result) in zip(st.columns(2), explanations.items()):
        column.markdown(f"**{name} · {result.prediction.title()} vs {result.runner_up.title()}**")
        column.caption(f"Decision margin {result.decision_margin:.6f} · {len(result.contributions):,} active features")
        rows = result.contributions
        top = rows.loc[rows["contribution"].abs().nlargest(5).index]
        column.dataframe(feature_display(top)[["feature", "feature_type", "contribution"]], hide_index=True,
                         column_config={"feature": "Feature", "feature_type": "Type", "contribution": "Contribution"})


def model_explainability():
    explainers = {}
    for label, filename in MODEL_FILES.items():
        path = MODEL_DIR / filename
        try:
            explainers[label] = load_explainer(path, file_stamp(path))
        except FileNotFoundError:
            st.caption(f"{label} model unavailable · `models/{filename}`")
        except Exception as exc:
            st.warning(f"Could not inspect the {label.lower()} model. {exc}")
    if not explainers:
        st.info("Place the saved LinearSVC pipelines in the models directory to view explanations.")
        return

    st.subheader("Global feature weights")
    model_picker, class_picker, type_picker, count_picker = st.columns(4)
    selected = model_picker.selectbox("Explanation model", list(explainers))
    explainer = explainers[selected]
    types = ["All", *explainer.features["feature_type"].unique()]
    sentiment = class_picker.selectbox("Sentiment class", explainer.classes, format_func=str.title)
    feature_type = type_picker.selectbox("Global feature type", types)
    top_n = count_picker.slider("Top features per sign", min_value=1, max_value=30, value=10)
    show_feature_weights(explainer, sentiment, None if feature_type == "All" else feature_type, top_n)

    st.subheader("Local decision explanation")
    comment = select_explanation_text()
    if not comment.strip():
        return
    if not preprocess_text(comment):
        st.info("Enter a comment with text to explain after preprocessing.")
        return
    explanations = {}
    for name, candidate in explainers.items():
        try:
            explanations[name] = candidate.explain(comment)
        except ValueError as exc:
            st.warning(f"{name} explanation unavailable. {exc}")
    if selected in explanations:
        local_type = st.selectbox("Local feature type", types)
        show_local_explanation(explanations[selected], local_type)
    show_explanation_comparison(explanations)


def main():
    st.set_page_config(page_title="Beşiktaş Sentiment Analysis", layout="wide")
    model_message = "The sentiment model is unavailable. Run `python -m src.train` to create it."
    revision = None
    try:
        revision = file_stamp(MODEL_PATH)
        model = load_model(MODEL_PATH, revision)
    except FileNotFoundError:
        model = None
    except Exception:
        model = None
        model_message = "The saved model could not be loaded. Check the local environment and model file."
    if revision != st.session_state.get("prediction_model_revision"):
        for key in ("single_prediction", "batch_predictions"):
            st.session_state.pop(key, None)
        st.session_state["prediction_model_revision"] = revision

    title, status = st.columns((3, 1), gap="large", vertical_alignment="center")
    title.title("Beşiktaş Sentiment Analysis")
    title.caption("Turkish football comments, match trends, and model evaluation")
    with status.container(border=True):
        if model is None:
            st.caption("Prediction model")
            st.markdown("**Unavailable**")
        else:
            st.caption("Prediction model")
            st.markdown(f"**{type(model.named_steps['classifier']).__name__}**")
            st.caption(MODEL_PATH.name)

    analysis, matches, performance, errors, explainability = st.tabs(
        ("Sentiment Analysis", "Match Dashboard", "Model Performance", "Error Analysis", "Model Explainability")
    )
    with analysis:
        st.caption("Predict sentiment for a Turkish comment or analyze a batch of comments.")
        if model is None:
            st.warning(model_message)
        else:
            single, batch = st.columns(2, gap="medium")
            with single.container(border=True):
                single_comment(model)
            with batch.container(border=True):
                predictions = batch_comments(model)
            if predictions is not None:
                show_batch_results(*predictions)
    with matches:
        st.caption("Review completed matches and explore sentiment where comments are available.")
        match_dashboard(model, model_message)
    with performance:
        st.caption("Review validation experiments, the deployed pipeline, and held-out evaluations.")
        warn_mismatched_reports("baseline", "features", "domain")
        model_performance(model)
    with errors:
        st.caption("Compare baseline and hybrid predictions on the same validation comments.")
        warn_mismatched_reports("errors", "challenge")
        error_analysis()
    with explainability:
        st.caption("Inspect fitted feature weights and see which features moved a comment’s decision margin.")
        model_explainability()


if __name__ == "__main__":
    main()
