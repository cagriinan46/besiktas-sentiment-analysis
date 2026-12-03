"""Compare Turkish sentiment pipelines and evaluate the validation winner."""

import argparse
import csv
import json
import sys
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import matplotlib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.artifact_integrity import write_report_manifest
# A stable module name lets joblib reload these functions from the project root.
from src.preprocess import preprocess_text, tokenize


DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42
LABELS = ["negative", "neutral", "positive"]
ACADEMIC_SPLITS = ("train", "validation", "test")
# Ordered manifest fingerprint from the original 11,491 / 2,462 / 2,463 partition.
ACADEMIC_MANIFEST_SHA256 = "7a839a35b210260619fed4af34a2f8e08a823c3899ed383a23be9a05c2b8fe8e"


def read_samples(filename, source, extra_columns=()):
    samples = pd.read_csv(
        DATA_DIR / filename, usecols=["text", "sentiment", *extra_columns], dtype=str, keep_default_na=False
    )
    unknown = sorted(set(samples["sentiment"]) - set(LABELS))
    if unknown:
        raise ValueError(f"{filename} contains invalid sentiments: {unknown}")
    return samples.assign(source=source)


def clean_samples(samples, held_out_texts, *, keep_variants=False):
    samples = samples.assign(normalized=samples["text"].map(preprocess_text))
    nonempty = samples[samples["normalized"] != ""]
    eligible = nonempty[~nonempty["normalized"].isin(held_out_texts)]
    label_counts = eligible.groupby("normalized")["sentiment"].transform("nunique")
    consistent = eligible[label_counts == 1]
    clean = consistent.drop_duplicates("normalized", keep="first")
    print(
        f"Removed {len(samples) - len(nonempty)} empty texts, "
        f"{len(nonempty) - len(eligible)} cross-dataset or holdout overlaps, "
        f"{len(eligible) - len(consistent)} conflicting rows, and "
        f"{len(consistent) - len(clean)} duplicate rows."
    )
    return consistent if keep_variants else clean


def split_academic(samples):
    strata = samples["source"] + "/" + samples["sentiment"]
    train, held_out = train_test_split(
        samples, test_size=0.30, stratify=strata, random_state=RANDOM_STATE
    )
    validation, test = train_test_split(
        held_out, test_size=0.50, stratify=strata.loc[held_out.index], random_state=RANDOM_STATE
    )
    return train, validation, test


def academic_sample_hash(source, sentiment, text):
    value = json.dumps((source, sentiment, text), ensure_ascii=False, separators=(",", ":"))
    return sha256(value.encode("utf-8")).hexdigest()


def frozen_academic_split(samples):
    path = DATA_DIR / "academic_split_manifest.csv"
    keyed = samples.assign(sample_hash=[
        academic_sample_hash(*row)
        for row in samples[["source", "sentiment", "text"]].itertuples(index=False, name=None)
    ])
    if path.exists():
        manifest = path.read_bytes()
    else:
        stream = StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("split", "sample_hash"))
        original = keyed.drop_duplicates("normalized", keep="first")
        for partition, rows in zip(ACADEMIC_SPLITS, split_academic(original)):
            writer.writerows((partition, sample_hash) for sample_hash in rows["sample_hash"])
        manifest = stream.getvalue().encode("utf-8")
    if sha256(manifest).hexdigest() != ACADEMIC_MANIFEST_SHA256:
        raise ValueError("The academic split differs from the original. Restore its manifest and dataset snapshots.")

    membership = pd.read_csv(BytesIO(manifest), dtype=str)
    indexed = keyed.drop_duplicates("sample_hash").set_index("sample_hash")
    if not membership["sample_hash"].isin(indexed.index).all():
        raise ValueError("Academic samples differ from the frozen split. Restore the original prepared datasets.")
    if set(indexed.loc[membership["sample_hash"], "normalized"]) != set(keyed["normalized"]):
        raise ValueError("Academic samples differ from the frozen split. Restore the original prepared datasets.")
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(manifest)
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    return tuple(
        indexed.loc[membership.loc[membership["split"].eq(partition), "sample_hash"]].reset_index(drop=True)
        for partition in ACADEMIC_SPLITS
    )


def load_splits(include_football):
    academic = pd.concat([
        read_samples("fsmtsad.csv", "FSMTSAD"),
        read_samples("biltweetnews.csv", "BilTweetNews"),
    ], ignore_index=True)
    clean = clean_samples(academic, set(), keep_variants=True)
    train, validation, test = frozen_academic_split(clean)
    if not include_football:
        return train, validation, test, clean.iloc[:0]

    from src.prepare_football_dataset import MIN_DEVELOPMENT_MATCHES, validate_test_match_outcomes

    football_test = DATA_DIR / "football_test.csv"
    if not football_test.exists():
        raise ValueError("Prepare football_test.csv before adding football training data.")
    held_out_rows = read_samples(football_test.name, "Football", ("match_id", "match_result"))
    development = read_samples("football_train.csv", "Football", ("match_id",))
    for rows in (held_out_rows, development):
        rows["match_id"] = rows["match_id"].str.strip()
        if rows["match_id"].eq("").any():
            raise ValueError("Football splits require nonempty match IDs.")
    outcomes = held_out_rows[["match_id", "match_result"]].drop_duplicates().set_index("match_id")["match_result"]
    if not outcomes.index.is_unique:
        raise ValueError("Football test contains inconsistent results for a match.")
    validate_test_match_outcomes(outcomes)
    if set(outcomes.index) & set(development["match_id"]):
        raise ValueError("Football development and test share match IDs.")

    normalized_test = held_out_rows["text"].map(preprocess_text)
    if normalized_test.eq("").any() or not normalized_test.is_unique or set(held_out_rows["sentiment"]) != set(LABELS):
        raise ValueError("Football test needs unique nonempty texts and all three sentiments. Reprepare the split.")
    held_out = set(normalized_test)
    academic_texts = set(academic["text"].map(preprocess_text))
    if held_out & academic_texts:
        raise ValueError("Football test overlaps the frozen academic corpus. Reprepare the football splits.")
    football = clean_samples(development, held_out | academic_texts)
    if football["match_id"].nunique() < MIN_DEVELOPMENT_MATCHES:
        raise ValueError("At least two football development matches need unique training texts.")
    return train, validation, test, football


def make_word_tfidf(ngram_range=(1, 2)):
    return TfidfVectorizer(
        preprocessor=preprocess_text,
        tokenizer=tokenize,
        lowercase=False,
        token_pattern=None,
        ngram_range=ngram_range,
        sublinear_tf=True,
    )


def make_classifiers():
    return [
        MultinomialNB(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        LinearSVC(random_state=RANDOM_STATE),
    ]


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", make_word_tfidf()),
        ("classifier", classifier),
    ])


def scores(actual, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def compare_models(train, validation, football):
    configurations = {
        "FSMTSAD": train[train["source"] == "FSMTSAD"],
        "FSMTSAD + BilTweetNews": train,
    }
    validation_sources = {
        source: validation["source"].eq(source) for source in sorted(validation["source"].unique())
    }
    rows = []
    best = None
    best_pipeline = None
    for config, samples in configurations.items():
        if not football.empty:
            config += " + Football"
            samples = pd.concat([samples, football])
        for classifier in make_classifiers():
            pipeline = make_pipeline(classifier)
            pipeline.fit(samples["text"], samples["sentiment"])
            predicted = pipeline.predict(validation["text"])
            model = type(classifier).__name__
            trial = {"configuration": config, "model": model, "training_samples": len(samples)}
            overall = {
                **trial,
                "source": "overall",
                "samples": len(validation),
                **scores(validation["sentiment"], predicted),
            }
            rows.append(overall)
            for source, mask in validation_sources.items():
                rows.append({
                    **trial,
                    "source": source,
                    "samples": int(mask.sum()),
                    **scores(validation.loc[mask, "sentiment"], predicted[mask.to_numpy()]),
                })
            print(f"{config} | {model} | validation macro F1 {overall['macro_f1']:.4f}", flush=True)
            if best is None or overall["macro_f1"] > best["macro_f1"]:
                best, best_pipeline = overall, pipeline
    return pd.DataFrame(rows), best, best_pipeline


def save_plots(metrics, actual, predicted):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=LABELS, cmap="Blues", colorbar=False
    )
    matrix.ax_.set_title("Test confusion matrix")
    matrix.figure_.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(matrix.figure_)

    comparison = metrics[metrics["source"] == "overall"].pivot(
        index="model", columns="configuration", values="macro_f1"
    )
    axis = comparison.plot.bar(figsize=(8, 4), rot=0, ylim=(0, 1))
    axis.set(xlabel="", ylabel="Macro F1", title="Validation model comparison")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    for bars in axis.containers:
        axis.bar_label(bars, fmt="%.3f", padding=3)
    axis.figure.savefig(RESULTS_DIR / "model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(axis.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--include-football", action="store_true", help="Add prepared football training rows.")
    options.add_argument("--verify-academic-split", action="store_true", help="Check the manifest without training.")
    args = parser.parse_args()
    started = perf_counter()
    try:
        train, validation, test, football = load_splits(args.include_football)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    sizes = {"train": len(train), "validation": len(validation), "test": len(test)}
    print(f"Academic split: {sizes} | Optional football training rows: {len(football)}", flush=True)
    if args.verify_academic_split:
        print("Verified the original partition in data/academic_split_manifest.csv.")
        return
    metrics, best, pipeline = compare_models(train, validation, football)

    actual = test["sentiment"]
    predicted = pipeline.predict(test["text"])
    test_summary = {
        "configuration": best["configuration"],
        "model": best["model"],
        "validation_macro_f1": best["macro_f1"],
        "training_samples": best["training_samples"],
        "samples": len(test),
        "academic_split_sizes": sizes,
        "football_training_samples": len(football),
        **scores(actual, predicted),
    }
    report = classification_report(actual, predicted, labels=LABELS, zero_division=0, output_dict=True)
    report = pd.DataFrame.from_dict(
        {label: values for label, values in report.items() if label != "accuracy"}, orient="index"
    )

    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    save_plots(metrics, actual, predicted)
    metrics.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    report.to_csv(RESULTS_DIR / "classification_report.csv", index_label="label")
    (RESULTS_DIR / "test_metrics.json").write_text(json.dumps(test_summary, indent=2) + "\n", encoding="utf-8")
    joblib.dump(pipeline, MODEL_DIR / "best_model.joblib")
    write_report_manifest("baseline", MODEL_DIR, RESULTS_DIR)
    print(json.dumps(test_summary, indent=2))
    print(f"Elapsed: {perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
