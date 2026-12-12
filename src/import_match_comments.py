"""Import local text files with one unlabeled comment per line."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize

if __package__:
    from .label_comments import DATA_DIR, RAW_FIELDS, comment_lock, index_by_id, read_comments, write_comments
    from .prepare_matches import MATCH_FIELDS
    from .preprocess import preprocess_text
else:
    from label_comments import DATA_DIR, RAW_FIELDS, comment_lock, index_by_id, read_comments, write_comments
    from prepare_matches import MATCH_FIELDS
    from preprocess import preprocess_text


def text_key(text):
    return " ".join(normalize("NFC", text).split())


def import_comments(match_id, source, files):
    lines = [line for path in files for line in path.read_text(encoding="utf-8-sig").splitlines()]
    return import_texts(match_id, source, lines)


def import_texts(match_id, source, lines, *, data_dir=DATA_DIR, deduplicate_normalized=False):
    if not source.strip():
        raise ValueError("Comment source must contain text.")
    matches_path = data_dir / "matches.csv"
    if not matches_path.exists():
        raise ValueError("Run prepare_matches.py to create data/matches.csv first.")
    matches = [match for match in read_comments(matches_path, MATCH_FIELDS) if match["match_id"] == match_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one match for {match_id!r} in data/matches.csv.")
    metadata = {key: matches[0][key] for key in ("match_id", "match_date", "opponent", "match_result")}
    texts = [line.strip() for line in lines if line.strip()]

    raw_path = data_dir / "raw_comments.csv"
    with comment_lock(data_dir):
        rows = read_comments(raw_path, RAW_FIELDS) if raw_path.exists() else []
        known_ids = index_by_id(
            (row for row in rows if row["comment_id"].strip() or row["text"].strip()), raw_path.name
        )
        duplicate_key = preprocess_text if deduplicate_normalized else text_key
        seen = {
            duplicate_key(row["text"]) for row in rows
            if deduplicate_normalized or row["match_id"].strip() == match_id
        }

        added = 0
        for text in texts:
            normalized = duplicate_key(text)
            if not normalized or normalized in seen:
                continue
            key = text_key(text)
            digest = sha256(f"{match_id}\0{key}".encode("utf-8")).hexdigest()[:16]
            comment_id = f"{match_id}-{digest}"
            if comment_id in known_ids:
                raise ValueError(f"Comment ID {comment_id} is already in use for a different comment.")
            rows.append({"comment_id": comment_id, **metadata, "source": source, "text": text})
            known_ids[comment_id] = rows[-1]
            seen.add(normalized)
            added += 1
        if added:
            write_comments(raw_path, RAW_FIELDS, rows)
    return added, len(texts) - added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-id", required=True, help="Match ID from data/matches.csv.")
    parser.add_argument("--source", default="local", help="Comment source to record (default: local).")
    parser.add_argument("files", nargs="+", type=Path, help="Local UTF-8 text files.")
    args = parser.parse_args()
    if not args.source.strip():
        parser.error("--source must contain text.")
    try:
        added, duplicates = import_comments(args.match_id, args.source.strip(), args.files)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Imported {added} comments for {args.match_id}. Skipped {duplicates} duplicate comments.")


if __name__ == "__main__":
    main()
