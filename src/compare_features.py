"""Compare sparse Turkish text features on the existing academic validation split."""

import sys
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifact_integrity import write_report_manifest
from src.preprocess import preprocess_text, tokenize
from src.train import MODEL_DIR, RESULTS_DIR, load_splits, make_classifiers, make_word_tfidf, scores


def make_char_tfidf():
    return TfidfVectorizer(
        preprocessor=preprocess_text,
        lowercase=False,
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=60_000,
        sublinear_tf=True,
    )


def make_hybrid_tfidf():
    return FeatureUnion([
        ("word", make_word_tfidf()),
        ("char", make_char_tfidf()),
    ])


def feature_extractors():
    return {
        "Bag of Words (1,2)": CountVectorizer(
            preprocessor=preprocess_text,
            tokenizer=tokenize,
            lowercase=False,
            token_pattern=None,
            ngram_range=(1, 2),
        ),
        "Word TF-IDF (1,1)": make_word_tfidf((1, 1)),
        "Word TF-IDF (1,2)": make_word_tfidf(),
        "Character TF-IDF (3,5)": make_char_tfidf(),
        "Hybrid TF-IDF": make_hybrid_tfidf(),
    }


def compare_features(train, validation, extractors):
    validation_sources = {
        source: validation["source"].eq(source) for source in sorted(validation["source"].unique())
    }
    rows = []
    winner = None
    best_pipeline = None
    for feature, extractor in extractors.items():
        started = perf_counter()
        train_matrix = extractor.fit_transform(train["text"])
        feature_seconds = perf_counter() - started
        validation_matrix = extractor.transform(validation["text"])

        for classifier in make_classifiers():
            with warnings.catch_warnings(record=True) as fit_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                started = perf_counter()
                classifier.fit(train_matrix, train["sentiment"])
                classifier_seconds = perf_counter() - started
            convergence_warning = False
            for warning in fit_warnings:
                if issubclass(warning.category, ConvergenceWarning):
                    convergence_warning = True
                else:
                    warnings.warn_explicit(
                        warning.message, warning.category, warning.filename, warning.lineno
                    )
            predicted = classifier.predict(validation_matrix)
            row = {
                "feature": feature,
                "model": type(classifier).__name__,
                "feature_count": train_matrix.shape[1],
                "training_samples": len(train),
                "validation_samples": len(validation),
                "feature_fit_seconds": feature_seconds,
                "classifier_fit_seconds": classifier_seconds,
                "training_seconds": feature_seconds + classifier_seconds,
                "convergence_warning": convergence_warning,
                **scores(validation["sentiment"], predicted),
            }
            for source, mask in validation_sources.items():
                row[f"{source.lower()}_macro_f1"] = scores(
                    validation.loc[mask, "sentiment"], predicted[mask.to_numpy()]
                )["macro_f1"]

            rows.append(row)
            status = " | convergence warning" if convergence_warning else ""
            print(
                f"{feature} | {row['model']} | macro F1 {row['macro_f1']:.4f} | "
                f"{row['training_seconds']:.2f} s{status}",
                flush=True,
            )
            if winner is None or row["macro_f1"] > winner["macro_f1"]:
                winner = row
                best_pipeline = Pipeline([("features", extractor), ("classifier", classifier)])

    results = pd.DataFrame(rows).sort_values("macro_f1", ascending=False, kind="stable")
    results.insert(0, "rank", range(1, len(results) + 1))
    return results, best_pipeline


def save_chart(results, feature_order):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparison = results.pivot(index="feature", columns="model", values="macro_f1")
    axis = comparison.reindex(feature_order).plot.barh(
        figsize=(9, 6), xlim=(0, 1), width=0.75, color=["#155e75", "#9a3412", "#4338ca"]
    )
    axis.invert_yaxis()
    axis.set(xlabel="Macro F1", ylabel="", title="Feature comparison on the academic validation set")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False)
    for bars in axis.containers:
        axis.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    axis.figure.savefig(RESULTS_DIR / "feature_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(axis.figure)


def main():
    started = perf_counter()
    try:
        train, validation, _, _ = load_splits(include_football=False)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Academic training samples: {len(train):,} | Validation samples: {len(validation):,}")
    extractors = feature_extractors()
    results, best_pipeline = compare_features(train, validation, extractors)

    RESULTS_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "feature_comparison.csv", index=False)
    save_chart(results, extractors)
    joblib.dump(best_pipeline, MODEL_DIR / "best_feature_model.joblib")
    write_report_manifest("features", MODEL_DIR, RESULTS_DIR)
    winner = results.iloc[0]
    print(f"Winner: {winner['feature']} | {winner['model']} | macro F1 {winner['macro_f1']:.4f}")
    print(f"Elapsed: {perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
