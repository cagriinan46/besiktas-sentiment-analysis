"""Label local football comments one at a time."""

import csv
import fcntl
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_FIELDS = (
    "comment_id", "match_id", "match_date", "opponent", "match_result", "source", "text"
)
LABELED_FIELDS = (*RAW_FIELDS, "sentiment")
LABEL_KEYS = {"1": "positive", "2": "negative", "3": "neutral"}


def read_comments(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(fields):
            raise ValueError(f"{path.name} must have columns {','.join(fields)}")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name} has an incomplete or extra field at line {reader.line_num}")
            rows.append(row)
        return rows


def write_comments(path, fields, rows):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def index_by_id(rows, filename):
    indexed = {}
    for row in rows:
        comment_id = row["comment_id"].strip()
        if not comment_id or comment_id in indexed:
            raise ValueError(f"{filename} has a missing or duplicate comment_id: {comment_id!r}")
        indexed[comment_id] = row
    return indexed


@contextmanager
def comment_lock(data_dir):
    with (data_dir / ".label_comments.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_annotations(data_dir):
    path = data_dir / "labeled_comments.csv"
    saved = index_by_id(read_comments(path, LABELED_FIELDS), path.name) if path.exists() else {}
    if any(row["sentiment"] not in LABEL_KEYS.values() for row in saved.values()):
        raise ValueError(f"{path.name} contains an invalid sentiment label")
    return saved


def save_annotation(data_dir, row, sentiment, expected_sentiment=None):
    if sentiment not in LABEL_KEYS.values():
        raise ValueError("Sentiment must be positive, negative, or neutral.")
    key = row["comment_id"].strip()
    with comment_lock(data_dir):
        saved = read_annotations(data_dir)
        current = saved.get(key, {}).get("sentiment")
        if current != expected_sentiment:
            return False
        if current != sentiment:
            saved[key] = {**row, "sentiment": sentiment}
            write_comments(data_dir / "labeled_comments.csv", LABELED_FIELDS, saved.values())
    return True


def label_comments():
    raw_path = DATA_DIR / "raw_comments.csv"
    labeled_path = DATA_DIR / "labeled_comments.csv"
    with comment_lock(DATA_DIR):
        for path, fields in ((raw_path, RAW_FIELDS), (labeled_path, LABELED_FIELDS)):
            if not path.exists():
                write_comments(path, fields, [])

    raw = index_by_id(
        [row for row in read_comments(raw_path, RAW_FIELDS) if row["text"].strip()],
        raw_path.name,
    )
    saved = read_annotations(DATA_DIR)
    counts = Counter(saved[key]["sentiment"] for key in raw if key in saved)
    print_progress(counts, len(raw))

    for key, row in raw.items():
        if key in saved:
            continue
        print(f"\nComment {key} | match {row['match_id']} | {row['opponent']}")
        print(row["text"])
        while True:
            try:
                choice = input("1 positive | 2 negative | 3 neutral | s skip | q quit: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if choice == "q":
                return
            if choice == "s":
                break
            if choice in LABEL_KEYS:
                if not save_annotation(DATA_DIR, row, LABEL_KEYS[choice]):
                    print("This comment has already been labeled.")
                saved = read_annotations(DATA_DIR)
                counts = Counter(saved[key]["sentiment"] for key in raw if key in saved)
                print_progress(counts, len(raw))
                break
            print("Enter 1, 2, 3, s, or q.")

    if not raw:
        print(f"Add comments to {raw_path} to start labeling.")


def print_progress(counts, total):
    distribution = ", ".join(f"{label}={counts[label]}" for label in LABEL_KEYS.values())
    print(f"Labeled {sum(counts.values())}/{total} | {distribution}")


if __name__ == "__main__":
    try:
        label_comments()
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(str(exc)) from exc
