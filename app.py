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
MATCH_PATH = ROOT / "data" / "raw_comments.csv"
RESULTS_DIR = ROOT / "results"
MATCH_COLUMNS = (
    "comment_id", "match_id", "match_date", "opponent", "match_result", "source", "text"
)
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


def match_dashboard(model, model_message):
    upload = st.file_uploader(
        "Match comments CSV", type="csv", help=f"Required columns: {', '.join(MATCH_COLUMNS)}."
    )
    try:
        source = BytesIO(upload.getvalue()) if upload is not None else MATCH_PATH
        comments = read_comments(source, MATCH_COLUMNS)
    except FileNotFoundError:
        comments = pd.DataFrame()
    except (OSError, ValueError) as exc:
        st.warning(f"Could not read match comments. {exc}")
        return
    if comments.empty:
        st.info("No match comments are available. Upload a match CSV or add comments to data/raw_comments.csv.")
        return

    selected = comments
    filters = (("match_id", "Match ID"), ("opponent", "Opponent"), ("match_result", "Match result"))
    for column, (field, label) in zip(st.columns(3), filters):
        values = column.multiselect(label, sorted(set(comments[field]) - {""}))
        if values:
            selected = selected[selected[field].isin(values)]
    if selected.empty:
        st.info("No comments match these filters. Clear a filter to broaden the selection.")
        return
    if model is None:
        st.warning(model_message)
        return

    predictions = predict_comments(model, selected)
    if predictions.empty:
        st.info("The selected matches contain no comments with text to analyze.")
        return
    st.subheader("Sentiment distribution")
    show_distribution(predictions)
    if len(predictions) < len(selected):
        st.caption(f"Analyzed {len(predictions):,} of {len(selected):,} selected comments with usable text.")

    st.subheader("Match comparison")
    match_ids = predictions["match_id"].replace("", "Unknown match").rename("Match ID")
    counts = pd.crosstab(match_ids, predictions["sentiment"]).reindex(columns=SENTIMENT_COLORS, fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0).mul(100).rename(columns=str.title)
    st.bar_chart(
        shares, y=list(shares.columns), color=list(SENTIMENT_COLORS.values()),
        stack=True, y_label="Share of comments (%)", x_label="Match ID",
    )
    st.subheader("Comments")
    columns = ["text", "sentiment", *(field for field in MATCH_COLUMNS if field != "text")]
    st.dataframe(predictions[columns], hide_index=True)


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
