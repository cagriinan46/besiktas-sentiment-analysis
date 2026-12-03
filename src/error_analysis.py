"""Compare saved sentiment models on the academic validation split."""

import argparse
import json
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifact_integrity import write_report_manifest
from src.preprocess import preprocess_text, tokenize
from src.train import LABELS, MODEL_DIR, RESULTS_DIR, load_splits, scores


REPORT_DIR = RESULTS_DIR / "error_analysis"
MODEL_FILES = {"baseline": "best_model.joblib", "hybrid": "best_feature_model.joblib"}
OUTCOMES = {
    (True, True): "Both correct",
    (False, True): "Hybrid improved",
    (True, False): "Hybrid regressed",
    (False, False): "Both wrong",
}
NEGATION_MARKERS = frozenset({
    "değil", "değildi", "değildir", "değilim", "değiller", "değilmiş", "değiliz", "değilsin",
    "değilsiniz", "yok", "yoktu", "yoktur", "yokmuş", "hayır", "asla", "hiç", "hiçbir",
})


def read_challenge(path):
    samples = pd.read_csv(
        path, usecols=["text", "sentiment", "category"], dtype=str, keep_default_na=False
    )
    samples["sentiment"] = samples["sentiment"].str.strip().str.lower()
    samples["category"] = samples["category"].str.strip()
    if samples.empty or samples["category"].eq("").any():
        raise ValueError("The challenge CSV needs samples with nonempty categories.")
    if not samples["sentiment"].isin(LABELS).all():
        raise ValueError("Challenge sentiments must be positive, negative, or neutral.")
    if samples["text"].map(preprocess_text).eq("").any():
        raise ValueError("The challenge CSV contains text that is empty after preprocessing.")
    return samples


def predict_comparison(samples, models, group):
    report = samples[["text", group, "sentiment"]].rename(columns={"sentiment": "true_sentiment"}).copy()
    for name, model in models.items():
        report[f"{name}_prediction"] = model.predict(report["text"])
        report[f"{name}_correct"] = report[f"{name}_prediction"].eq(report["true_sentiment"])
    tokens = report["text"].map(preprocess_text).map(tokenize)
    report["token_count"] = tokens.map(len)
    report["comparison_outcome"] = [
        OUTCOMES[baseline, hybrid]
        for baseline, hybrid in zip(report["baseline_correct"], report["hybrid_correct"])
    ]
    return report, tokens


def error_rates(report, group):
    grouped = report.groupby(group, observed=False, sort=True).agg(
        samples=("true_sentiment", "size"),
        baseline_correct=("baseline_correct", "sum"),
        hybrid_correct=("hybrid_correct", "sum"),
    )
    denominator = grouped["samples"].where(grouped["samples"].ne(0))
    for name in MODEL_FILES:
        grouped[f"{name}_errors"] = grouped["samples"] - grouped.pop(f"{name}_correct")
        grouped[f"{name}_error_rate"] = grouped[f"{name}_errors"] / denominator
    return grouped.reset_index()


def confusion_reports(report):
    rows = []
    for name in MODEL_FILES:
        counts = confusion_matrix(report["true_sentiment"], report[f"{name}_prediction"], labels=LABELS)
        for true, row in zip(LABELS, counts):
            rows.extend((name, true, predicted, count) for predicted, count in zip(LABELS, row))
    matrices = pd.DataFrame(rows, columns=["model", "true_sentiment", "predicted_sentiment", "count"])
    mistakes = matrices.loc[
        matrices["true_sentiment"].ne(matrices["predicted_sentiment"]) & matrices["count"].gt(0)
    ]
    return matrices, mistakes.sort_values(["model", "count"], ascending=[True, False], kind="stable")


def write_report(directory, scope, predictions, tables, **metadata):
    outcomes = predictions["comparison_outcome"].value_counts()
    summary = {
        "scope": scope,
        "samples": len(predictions),
        "models": {
            name: {
                "artifact": filename,
                **scores(predictions["true_sentiment"], predictions[f"{name}_prediction"]),
            }
            for name, filename in MODEL_FILES.items()
        },
        "outcomes": {outcome: int(outcomes.get(outcome, 0)) for outcome in OUTCOMES.values()},
        **metadata,
    }
    directory.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(directory / "predictions.csv", index=False)
    for filename, table in tables.items():
        table.to_csv(directory / filename, index=False)
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenge", type=Path, help="Optional, manually labeled CSV with text, sentiment, category.")
    args = parser.parse_args()

    models, model_digests = {}, {}
    for name, filename in MODEL_FILES.items():
        try:
            contents = (MODEL_DIR / filename).read_bytes()
            models[name] = joblib.load(BytesIO(contents))
            model_digests[f"models/{filename}"] = sha256(contents).hexdigest()
        except Exception as exc:
            parser.error(f"Could not load models/{filename}: {exc}")
    try:
        _, validation, _, _ = load_splits(include_football=False)
        challenge = read_challenge(args.challenge) if args.challenge is not None else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    academic, tokens = predict_comparison(validation, models, "source")
    academic["token_length_group"] = pd.cut(
        academic["token_count"], bins=[0, 5, 15, 30, float("inf")],
        labels=["1–5", "6–15", "16–30", "31+"],
    )
    academic["negation_heuristic"] = tokens.map(lambda words: not NEGATION_MARKERS.isdisjoint(words))
    matrices, mistakes = confusion_reports(academic)
    write_report(REPORT_DIR, "academic_validation", academic, {
        "confusion_matrices.csv": matrices,
        "confusion_pairs.csv": mistakes,
        "by_source.csv": error_rates(academic, "source"),
        "by_length.csv": error_rates(academic, "token_length_group"),
        "by_negation.csv": error_rates(academic, "negation_heuristic"),
    }, negation_markers=sorted(NEGATION_MARKERS))
    write_report_manifest("errors", MODEL_DIR, RESULTS_DIR, model_digests=model_digests)

    if challenge is not None:
        predictions, _ = predict_comparison(challenge, models, "category")
        write_report(REPORT_DIR / "challenge", "manual_linguistic_challenge", predictions, {
            "by_category.csv": error_rates(predictions, "category"),
        })
        write_report_manifest("challenge", MODEL_DIR, RESULTS_DIR, model_digests=model_digests)


if __name__ == "__main__":
    main()
