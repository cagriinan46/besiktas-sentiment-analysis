"""Split normalized football comments by match while preserving academic samples."""

import argparse
import csv
import random
import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.label_comments import DATA_DIR, LABELED_FIELDS, read_comments, write_comments
from src.prepare_dataset import (
    SENTIMENTS, Record, conflicting_texts, merge_training, print_distribution, read_prepared, write_dataset,
)
from src.preprocess import preprocess_text


OUTCOMES = ("win", "draw", "loss")


def test_match_choices(outcomes, requested):
    if requested is not None:
        test_ids = set(requested)
        missing = test_ids - outcomes.keys()
        if not test_ids or len(test_ids) != len(requested) or missing:
            raise ValueError(f"Use distinct test match IDs with usable labels. Unavailable IDs: {sorted(missing)}")
        yield test_ids
        return
    matches = sorted(outcomes)
    random.Random(42).shuffle(matches)
    pools = [[match for match in matches if outcomes[match] == outcome]
             for outcome in OUTCOMES if outcome in outcomes.values()]
    for size in range(min(len(pools), len(matches) - 1), 0, -1):
        for groups in combinations(pools, size):
            for choice in product(*groups):
                yield set(choice)


def partition_comments(comments, test_ids):
    test, development = {}, {}
    for key, row in comments:
        if row["match_id"].strip() in test_ids:
            test.setdefault(key, row)
    for key, row in comments:
        if row["match_id"].strip() not in test_ids and key not in test:
            development.setdefault(key, row)
    return development, test


def split_comments(rows, test_match_ids=None, academic_texts=()):
    candidates = []
    discarded = Counter()
    for row in rows:
        key = preprocess_text(row["text"])
        if not key:
            discarded["empty"] += 1
            continue
        if row["sentiment"] not in SENTIMENTS.values():
            raise ValueError(f"Invalid sentiment for comment {row['comment_id']!r}.")
        if not row["match_id"].strip() or row["match_result"] not in OUTCOMES:
            raise ValueError(f"Missing match ID or invalid result for comment {row['comment_id']!r}.")
        if key in academic_texts:
            discarded["academic overlaps"] += 1
            continue
        candidates.append((key, row))

    conflicting = conflicting_texts(Record(key, row["sentiment"], "Football") for key, row in candidates)
    comments = [(key, row) for key, row in candidates if key not in conflicting]
    discarded["conflicts"] = len(candidates) - len(comments)
    outcomes = {}
    for _, row in comments:
        match_id = row["match_id"].strip()
        if outcomes.setdefault(match_id, row["match_result"]) != row["match_result"]:
            raise ValueError(f"Conflicting results for match {match_id}.")
    if len(outcomes) < 2:
        raise ValueError("At least two matches with usable labeled comments are required.")

    for test_ids in test_match_choices(outcomes, test_match_ids):
        development, test = partition_comments(comments, test_ids)
        lost = test_ids - {row["match_id"].strip() for row in test.values()}
        if lost or not development:
            if test_match_ids is not None:
                reason = f"Test matches without unique texts: {sorted(lost)}." if lost else (
                    "No unique development texts remain outside the selected test matches."
                )
                raise ValueError(reason)
            continue
        discarded["duplicates"] = len(comments) - len(development) - len(test)
        print("Excluded comments: " + ", ".join(f"{count} {reason}" for reason, count in sorted(discarded.items())))
        return list(development.values()), list(test.values())
    raise ValueError("No match split leaves unique texts in both development and test.")


def football_records(rows):
    return [Record(row["text"], row["sentiment"], "Football") for row in rows]


def report_split(title, rows):
    by_match = {}
    for row in rows:
        by_match.setdefault(row["match_id"].strip(), []).append(row)
    outcomes = Counter(group[0]["match_result"] for group in by_match.values())
    print(f"{title}: {len(by_match)} matches ({', '.join(f'{key}={outcomes[key]}' for key in OUTCOMES)})")
    for match_id, group in sorted(by_match.items()):
        print_distribution(f"  {match_id} ({group[0]['match_result']})", football_records(group))
    print_distribution(f"{title} sentiment total", football_records(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-matches", nargs="+", metavar="MATCH_ID", help="Exact match IDs to hold out.")
    args = parser.parse_args()
    try:
        rows = read_comments(DATA_DIR / "labeled_comments.csv", LABELED_FIELDS)
        academic = read_prepared("fsmtsad.csv") + read_prepared("biltweetnews.csv")
        academic_texts = {preprocess_text(row.text) for row in academic}
        development, test = split_comments(rows, args.test_matches, academic_texts)
        combined = merge_training(academic, football_records(development), football_records(test))
        write_comments(DATA_DIR / "football_train.csv", LABELED_FIELDS, development)
        write_comments(DATA_DIR / "football_test.csv", LABELED_FIELDS, test)
        write_dataset("training_dataset.csv", combined)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    report_split("Football development", development)
    report_split("Football test", test)
    print_distribution("Combined dataset", combined)


if __name__ == "__main__":
    main()
