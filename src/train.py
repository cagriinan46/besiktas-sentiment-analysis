"""Compare Turkish sentiment pipelines and evaluate the validation winner."""

import argparse
import json
import sys
from pathlib import Path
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

# A stable module name lets joblib reload these functions from the project root.
from src.preprocess import preprocess_text, tokenize


DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42
LABELS = ["negative", "neutral", "positive"]


def read_samples(filename, source):
    samples = pd.read_csv(
        DATA_DIR / filename, usecols=["text", "sentiment"], dtype=str, keep_default_na=False
    )
    unknown = sorted(set(samples["sentiment"]) - set(LABELS))
    if unknown:
        raise ValueError(f"{filename} contains invalid sentiments: {unknown}")
    return samples.assign(source=source)


def clean_samples(samples, held_out_texts):
    samples = samples.assign(normalized=samples["text"].map(preprocess_text))
    nonempty = samples[samples["normalized"] != ""]
    eligible = nonempty[~nonempty["normalized"].isin(held_out_texts)]
    label_counts = eligible.groupby("normalized")["sentiment"].transform("nunique")
    consistent = eligible[label_counts == 1]
    clean = consistent.drop_duplicates("normalized", keep="first")
    print(
        f"Removed {len(samples) - len(nonempty)} empty texts, "
        f"{len(nonempty) - len(eligible)} football test overlaps, "
        f"{len(eligible) - len(consistent)} conflicting rows, and "
        f"{len(consistent) - len(clean)} duplicate rows."
    )
    return clean


def split_academic(samples):
    strata = samples["source"] + "/" + samples["sentiment"]
    train, held_out = train_test_split(
        samples, test_size=0.30, stratify=strata, random_state=RANDOM_STATE
    )
    validation, test = train_test_split(
        held_out, test_size=0.50, stratify=strata.loc[held_out.index], random_state=RANDOM_STATE
    )
    return train, validation, test


def load_splits(include_football):
    football_test = DATA_DIR / "football_test.csv"
    held_out_texts = set()
    if football_test.exists():
        texts = pd.read_csv(football_test, usecols=["text"], dtype=str, keep_default_na=False)
        held_out_texts = set(texts["text"].map(preprocess_text))

    datasets = [
        read_samples("fsmtsad.csv", "FSMTSAD"),
        read_samples("biltweetnews.csv", "BilTweetNews"),
    ]
    if include_football:
        if not held_out_texts - {""}:
            raise ValueError("Prepare a nonempty football_test.csv before adding football training data.")
        datasets.append(read_samples("football_train.csv", "Football"))

    # Academic rows come first so same-label football duplicates cannot move a holdout into training.
    clean = clean_samples(pd.concat(datasets, ignore_index=True), held_out_texts)
    football = clean[clean["source"] == "Football"]
    if include_football and football.empty:
        raise ValueError("No unique football training texts remained after cleaning.")
    academic = clean[clean["source"] != "Football"]
    return (*split_academic(academic), football)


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
    parser.add_argument("--include-football", action="store_true", help="Add prepared football training rows.")
    args = parser.parse_args()
    started = perf_counter()
    try:
        train, validation, test, football = load_splits(args.include_football)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    sizes = {"train": len(train), "validation": len(validation), "test": len(test)}
    print(f"Academic split: {sizes} | Optional football training rows: {len(football)}", flush=True)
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
    print(json.dumps(test_summary, indent=2))
    print(f"Elapsed: {perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
