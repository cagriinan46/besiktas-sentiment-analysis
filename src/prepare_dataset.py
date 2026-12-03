"""Prepare and merge the published FSMTSAD and BilTweetNews datasets."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import pandas as pd

if __package__:
    from .preprocess import preprocess_text
else:
    from preprocess import preprocess_text


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SENTIMENTS = {-1: "negative", 0: "neutral", 1: "positive"}
BILTWEET_LABELS = {
    label.title(): label for label in (*SENTIMENTS.values(), "sarcastic", "multi")
}


class Record(NamedTuple):
    text: str
    sentiment: str
    source: str


def load_fsmtsad(path):
    records = []
    with path.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file, strict=True)
        if reader.fieldnames != ["Sentence", "Label"]:
            raise ValueError("Expected the FSMTSAD CSV columns Sentence,Label.")

        for row in reader:
            text = row["Sentence"]
            if not (text or "").strip():
                continue

            try:
                # The published CSV uses 0/1/2 for the paper's -1/0/1 scale.
                sentiment = SENTIMENTS[int(row["Label"]) - 1]
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(
                    f"Unexpected FSMTSAD label at line {reader.line_num}: {row['Label']!r}"
                ) from exc

            records.append(Record(text, sentiment, "FSMTSAD"))
    return records


def load_biltweetnews(path):
    data = pd.read_csv(
        path, sep="\t", usecols=["Text", "Majority"], dtype=str, keep_default_na=False
    )
    records = []
    for text, label in data[["Text", "Majority"]].itertuples(index=False, name=None):
        if not text.strip():
            continue
        if label not in BILTWEET_LABELS:
            raise ValueError(f"Unexpected BilTweetNews label: {label!r}")
        records.append(Record(text, BILTWEET_LABELS[label], "BilTweetNews"))
    return records


def unique_texts(records, excluded=()):
    unique = {}
    for record in records:
        key = record.text.strip()
        if key not in excluded:
            unique.setdefault(key, record)
    return list(unique.values())


def conflicting_texts(records):
    labels_by_text = defaultdict(set)
    for record in records:
        labels_by_text[record.text.strip()].add(record.sentiment)
    return {text for text, labels in labels_by_text.items() if len(labels) > 1}


def read_prepared(filename, source=None):
    with (DATA_DIR / filename).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = {"text", "sentiment"} if source else set(Record._fields)
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError(f"{filename} is missing required dataset columns")
        records = []
        for row in reader:
            text = row["text"]
            if not (text or "").strip():
                continue
            if row["sentiment"] not in SENTIMENTS.values():
                raise ValueError(f"{filename} has an invalid sentiment at line {reader.line_num}")
            records.append(Record(text, row["sentiment"], source or row["source"]))
        return records


def merge_training(academic, football_train=(), football_test=()):
    if not football_train and not football_test:
        return unique_texts(academic, conflicting_texts(academic))
    academic_texts = {preprocess_text(row.text) for row in academic}
    test_texts = {preprocess_text(row.text) for row in football_test} - {""}
    if test_texts & academic_texts:
        raise ValueError("Football test overlaps the academic corpus. Reprepare the football splits.")
    blocked = academic_texts | test_texts | {""}
    candidates = [*academic, *(row for row in football_train if preprocess_text(row.text) not in blocked)]
    return unique_texts(candidates, conflicting_texts(candidates))


def write_dataset(filename, records):
    with (DATA_DIR / filename).open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(Record._fields)
        writer.writerows(records)


def print_distribution(title, records):
    counts = Counter(record.sentiment for record in records)
    breakdown = ", ".join(f"{label}={count}" for label, count in sorted(counts.items()))
    print(f"{title}: {len(records)} samples ({breakdown})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="Path to the published fsmtsa.csv")
    parser.add_argument("input_tsv", type=Path, help="Path to BilTweetNews_Sentiment.tsv")
    args = parser.parse_args()

    try:
        fsmtsad = load_fsmtsad(args.input_csv)
        biltweetnews = load_biltweetnews(args.input_tsv)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    primary_labels = set(SENTIMENTS.values())
    primary = [record for record in biltweetnews if record.sentiment in primary_labels]
    held_out = [record for record in biltweetnews if record.sentiment not in primary_labels]
    all_primary = fsmtsad + primary

    conflict_keys = conflicting_texts(all_primary)
    conflicts = [record for record in all_primary if record.text.strip() in conflict_keys]

    fsmtsad = unique_texts(fsmtsad, conflict_keys)
    biltweetnews = unique_texts(primary, conflict_keys)
    academic = fsmtsad + biltweetnews
    has_train = (DATA_DIR / "football_train.csv").exists()
    has_test = (DATA_DIR / "football_test.csv").exists()
    if has_train != has_test:
        parser.error("Run prepare_football_dataset.py to regenerate both football splits.")
    sources = ["FSMTSAD", "BilTweetNews"]
    try:
        if has_test:
            football_train = read_prepared("football_train.csv", source="Football")
            football_test = read_prepared("football_test.csv", source="Football")
            if not football_train or not football_test:
                raise ValueError("Both football splits must contain labeled comments.")
            training = merge_training(academic, football_train, football_test)
            sources.append("Football")
        else:
            training = merge_training(academic)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    write_dataset("fsmtsad.csv", fsmtsad)
    write_dataset("biltweetnews.csv", biltweetnews)
    write_dataset("biltweetnews_sarcastic_multi.csv", held_out)
    write_dataset("sentiment_conflicts.csv", conflicts)
    write_dataset("training_dataset.csv", training)

    print_distribution("FSMTSAD prepared", fsmtsad)
    print_distribution("BilTweetNews prepared", biltweetnews)
    print_distribution("BilTweetNews held out", held_out)
    print(f"Conflicts excluded: {len(conflict_keys)} texts ({len(conflicts)} rows)")
    cross_source_duplicates = len(academic) - len(unique_texts(academic))
    print(f"Same-label cross-source duplicates in academic sources: {cross_source_duplicates}")
    for source in sources:
        print_distribution(f"Training from {source}", [row for row in training if row.source == source])
    print_distribution("Training overall", training)


if __name__ == "__main__":
    main()
