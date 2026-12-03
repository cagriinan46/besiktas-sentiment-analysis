"""Collect and manually label local Beşiktaş match comments."""

import csv
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from src.import_match_comments import import_texts
from src.label_comments import LABEL_KEYS, RAW_FIELDS, index_by_id, read_annotations, read_comments, save_annotation
from src.prepare_matches import MATCH_FIELDS


DATA_DIR = Path(__file__).resolve().parent / "data"
SENTIMENTS = tuple(LABEL_KEYS.values())


def show_progress(matches, raw, labeled, match_id):
    selected = [key for key, row in raw.items() if row["match_id"] == match_id]
    counts = Counter(labeled[key]["sentiment"] for key in selected if key in labeled)
    count = sum(counts.values())
    st.progress(count / len(selected) if selected else 0.0, text=f"{count} of {len(selected)} labeled for this match")
    for column, label in zip(st.columns(3), SENTIMENTS):
        column.metric(label.title(), counts[label])

    with st.expander("Per-match coverage"):
        collected = Counter(row["match_id"] for row in raw.values())
        annotated = Counter(raw[key]["match_id"] for key in labeled if key in raw)
        st.dataframe(pd.DataFrame([
            {
                "Match": f"{match['match_date']} · {match['opponent']}",
                "Collected": collected[key], "Labeled": annotated[key], "Target": 50,
            }
            for key, match in matches.items()
        ]), hide_index=True)


def collect_comments(match_id):
    with st.form("import_comments"):
        method = st.selectbox("Collection method", ("Manual collection", "Voluntary submission"))
        provenance = st.text_input("Source provenance", help="Use a source URL or an anonymous submission batch ID.")
        comments = st.text_area("Comments", placeholder="Paste one genuine Turkish comment per line")
        submitted = st.form_submit_button("Import comments")
    if not submitted:
        return
    if not provenance.strip() or not comments.strip():
        st.warning("Enter source provenance and at least one comment.")
        return
    added, duplicates = import_texts(
        match_id, f"{method} | {provenance.strip()}", comments.splitlines(), data_dir=DATA_DIR
    )
    st.session_state["notice"] = f"Imported {added} comments. Skipped {duplicates} duplicates."
    st.rerun()


def annotate_next(rows, labeled):
    skipped = st.session_state.setdefault("skipped", set())
    pending = [key for key in rows if key not in labeled]
    available = [key for key in pending if key not in skipped]
    if not available:
        if pending:
            st.info("The remaining comments were skipped this session.")
            if st.button("Revisit skipped comments"):
                skipped.difference_update(pending)
                st.rerun()
        else:
            st.info("All comments for this match are labeled. Import comments to add more.")
        return

    key = available[0]
    row = rows[key]
    st.text(row["text"])
    st.caption(row["source"])
    for column, label in zip(st.columns(4), (*SENTIMENTS, "skip")):
        if column.button(label.title(), key=f"annotate_{key}_{label}"):
            if label == "skip":
                skipped.add(key)
            elif save_annotation(DATA_DIR, row, label):
                st.session_state["notice"] = f"Saved {label}."
            else:
                st.session_state["notice"] = "This comment was already labeled. Use Review to make a correction."
            st.rerun()


def review_annotations(rows, labeled):
    reviewed = [key for key in rows if key in labeled]
    if not reviewed:
        st.info("Saved annotations for this match will appear here.")
        return
    key = st.selectbox(
        "Annotated comment", reviewed,
        format_func=lambda identifier: f"{' '.join(rows[identifier]['text'].split())[:85]} · {identifier[-8:]}",
    )
    row = rows[key]
    current = labeled[key]["sentiment"]
    st.text(row["text"])
    st.caption(f"Saved label · {current.title()}")
    with st.form(f"review_{key}_{current}"):
        updated = st.radio("Corrected sentiment", SENTIMENTS, index=SENTIMENTS.index(current), format_func=str.title)
        submitted = st.form_submit_button("Save correction")
    if submitted:
        if save_annotation(DATA_DIR, row, updated, expected_sentiment=current):
            st.session_state["notice"] = f"Saved {updated}."
        else:
            st.session_state["notice"] = "The label changed during this review. Check the current annotation."
        st.rerun()


def main():
    st.set_page_config(page_title="Beşiktaş Comment Annotation")
    st.title("Beşiktaş Comment Annotation")
    try:
        match_rows = read_comments(DATA_DIR / "matches.csv", MATCH_FIELDS)
        matches = {row["match_id"]: row for row in match_rows}
        if "" in matches or len(matches) != len(match_rows):
            raise ValueError("Match IDs must be present and unique.")
        path = DATA_DIR / "raw_comments.csv"
        raw = index_by_id(
            [row for row in read_comments(path, RAW_FIELDS) if row["text"].strip()] if path.exists() else [],
            path.name,
        )
        labeled = read_annotations(DATA_DIR)
    except FileNotFoundError:
        st.info("Run `python -m src.prepare_matches` to create match metadata.")
        return
    except (OSError, ValueError, csv.Error) as exc:
        st.error(f"Could not read the annotation data. {exc}")
        return
    if not matches:
        st.info("No completed matches are available for annotation.")
        return
    restored_notice = st.session_state.pop("notice", None)
    if restored_notice:
        st.info(restored_notice)
    match_id = st.selectbox(
        "Match", list(matches),
        format_func=lambda key: f"{matches[key]['match_date']} · {matches[key]['opponent']}",
    )
    selected = {key: row for key, row in raw.items() if row["match_id"] == match_id}
    show_progress(matches, raw, labeled, match_id)
    collection, labeling, review = st.tabs(("Import comments", "Annotate", "Review"))
    try:
        with collection:
            collect_comments(match_id)
        with labeling:
            annotate_next(selected, labeled)
        with review:
            review_annotations(selected, labeled)
    except (OSError, ValueError, csv.Error) as exc:
        st.error(f"Could not save changes. {exc}")


if __name__ == "__main__":
    main()
