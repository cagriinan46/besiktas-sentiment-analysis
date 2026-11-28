"""Split labeled football comments by match and build the training dataset."""

import csv
import random

from label_comments import DATA_DIR, LABELED_FIELDS, read_comments, write_comments
from prepare_dataset import (
    SENTIMENTS,
    Record,
    conflicting_texts,
    merge_training,
    print_distribution,
    read_prepared,
    write_dataset,
)


def split_comments(rows):
    comments = []
    for line, row in enumerate(rows, start=2):
        if not row["text"].strip():
            continue
        if row["sentiment"] not in SENTIMENTS.values():
            raise ValueError(f"Invalid sentiment for comment {row['comment_id']!r} (record {line}).")
        if not row["match_id"].strip():
            raise ValueError(f"Missing match_id for comment {row['comment_id']!r} (record {line}).")
        comments.append(row)

    ambiguous = conflicting_texts(football_records(comments))
    comments = [row for row in comments if row["text"].strip() not in ambiguous]
    matches = sorted({row["match_id"].strip() for row in comments})
    if len(matches) < 2:
        raise ValueError("At least two matches with usable labeled comments are required.")
    random.Random(42).shuffle(matches)
    test_matches = set(matches[:max(1, round(len(matches) / 3))])

    test = {}
    for row in comments:
        if row["match_id"].strip() in test_matches:
            test.setdefault(row["text"].strip(), row)
    train = {}
    for row in comments:
        text = row["text"].strip()
        if row["match_id"].strip() not in test_matches and text not in test:
            train.setdefault(text, row)
    if not train:
        raise ValueError("The selected training matches have no unique texts outside the test set.")
    return list(train.values()), list(test.values())


def football_records(rows):
    return [Record(row["text"], row["sentiment"], "Football") for row in rows]


def main():
    train, test = split_comments(read_comments(DATA_DIR / "labeled_comments.csv", LABELED_FIELDS))
    try:
        academic = read_prepared("fsmtsad.csv") + read_prepared("biltweetnews.csv")
    except FileNotFoundError as exc:
        raise ValueError("Run prepare_dataset.py to prepare FSMTSAD and BilTweetNews first.") from exc

    train_records = football_records(train)
    test_records = football_records(test)
    combined = merge_training(academic, train_records, test_records)

    write_comments(DATA_DIR / "football_train.csv", LABELED_FIELDS, train)
    write_comments(DATA_DIR / "football_test.csv", LABELED_FIELDS, test)
    write_dataset("training_dataset.csv", combined)
    print_distribution("Football train", train_records)
    print_distribution("Football test", test_records)
    print_distribution("Training overall", combined)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(str(exc)) from exc
