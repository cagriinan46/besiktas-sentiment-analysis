"""Prepare and merge the published FSMTSAD and BilTweetNews datasets."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import pandas as pd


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

    labels_by_text = defaultdict(set)
    for record in all_primary:
        labels_by_text[record.text.strip()].add(record.sentiment)
    conflict_keys = {text for text, labels in labels_by_text.items() if len(labels) > 1}
    conflicts = [record for record in all_primary if record.text.strip() in conflict_keys]

    fsmtsad = unique_texts(fsmtsad, conflict_keys)
    biltweetnews = unique_texts(primary, conflict_keys)
    training = unique_texts(fsmtsad + biltweetnews)
    write_dataset("fsmtsad.csv", fsmtsad)
    write_dataset("biltweetnews.csv", biltweetnews)
    write_dataset("biltweetnews_sarcastic_multi.csv", held_out)
    write_dataset("sentiment_conflicts.csv", conflicts)
    write_dataset("training_dataset.csv", training)

    print_distribution("FSMTSAD prepared", fsmtsad)
    print_distribution("BilTweetNews prepared", biltweetnews)
    print_distribution("BilTweetNews held out", held_out)
    print(f"Conflicts excluded: {len(conflict_keys)} texts ({len(conflicts)} rows)")
    cross_source_duplicates = len(fsmtsad) + len(biltweetnews) - len(training)
    print(f"Same-label cross-source duplicates removed: {cross_source_duplicates}")
    for source in ("FSMTSAD", "BilTweetNews"):
        print_distribution(f"Training from {source}", [row for row in training if row.source == source])
    print_distribution("Training overall", training)


if __name__ == "__main__":
    main()
