"""Prepare the published FSMTSAD CSV for the sentiment project."""

import argparse
import csv
from collections import Counter
from pathlib import Path


OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "training_dataset.csv"
SENTIMENTS = {-1: "negative", 0: "neutral", 1: "positive"}
SOURCE = "FSMTSAD"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="Path to the published fsmtsa.csv")
    args = parser.parse_args()

    records = []
    seen_texts = set()
    with args.input_csv.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file, strict=True)
        if reader.fieldnames != ["Sentence", "Label"]:
            parser.error("Expected the FSMTSAD CSV columns Sentence,Label.")

        for row in reader:
            text = row["Sentence"]
            text_key = (text or "").strip()
            if not text_key or text_key in seen_texts:
                continue

            try:
                # The published CSV uses 0/1/2 for the paper's -1/0/1 scale.
                sentiment = SENTIMENTS[int(row["Label"]) - 1]
            except (TypeError, ValueError, KeyError):
                parser.error(f"Unexpected FSMTSAD label at line {reader.line_num}: {row['Label']!r}")

            records.append((text, sentiment, SOURCE))
            seen_texts.add(text_key)

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["text", "sentiment", "source"])
        writer.writerows(records)

    print(f"Total samples: {len(records)}")
    for column, title in [(2, "Source distribution"), (1, "Sentiment class distribution")]:
        print(f"{title}:")
        for value, count in sorted(Counter(record[column] for record in records).items()):
            print(f"  {value}: {count}")


if __name__ == "__main__":
    main()
