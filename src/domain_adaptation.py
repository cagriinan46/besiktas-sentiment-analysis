"""Select a domain-adaptation model on football development matches, then evaluate holdouts."""

import csv
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifact_integrity import write_report_manifest
from src.compare_features import make_hybrid_tfidf
from src.label_comments import LABELED_FIELDS, read_comments
from src.prepare_football_dataset import MIN_DEVELOPMENT_MATCHES, OUTCOMES, validate_test_match_outcomes
from src.preprocess import preprocess_text
from src.train import DATA_DIR, LABELS, MODEL_DIR, RESULTS_DIR, load_splits, make_classifiers, make_word_tfidf, scores


FSMTSAD = "FSMTSAD"
ACADEMIC = "FSMTSAD + BilTweetNews"
ADAPTED = "FSMTSAD + BilTweetNews + Football"
WORD = "Word TF-IDF (1,2)"
HYBRID = "Hybrid TF-IDF"
FOOTBALL_VALIDATION = "Football validation (pooled OOF)"
FOOTBALL_TEST = "Football test"
ACADEMIC_TEST = "Academic test"
NO_FOOTBALL_DATA = (
    "Football domain adaptation needs labeled comments in both data/football_train.csv and "
    "data/football_test.csv. Collect and label genuine comments, then run "
    "python -m src.prepare_football_dataset."
)


@dataclass(frozen=True)
class Experiment:
    configuration: str
    feature: str
    model: str


def experiments():
    classifiers = [type(classifier).__name__ for classifier in make_classifiers()]
    return [
        Experiment(configuration, WORD, classifier)
        for configuration in (FSMTSAD, ACADEMIC, ADAPTED)
        for classifier in classifiers
    ] + [Experiment(configuration, HYBRID, "LinearSVC") for configuration in (ACADEMIC, ADAPTED)]


def support(samples, prefix="support"):
    counts = samples["sentiment"].value_counts()
    return {f"{prefix}_{label}": int(counts.get(label, 0)) for label in LABELS}


def validate_football(rows, name, min_matches):
    frame = pd.DataFrame(rows, columns=LABELED_FIELDS)
    frame["match_id"] = frame["match_id"].str.strip()
    if frame["match_id"].eq("").any() or frame["match_id"].nunique() < min_matches:
        raise ValueError(f"{name} needs at least {min_matches} distinct, nonempty match IDs.")
    if not frame["match_result"].isin(OUTCOMES).all():
        raise ValueError(f"{name} match results must be win, draw, or loss.")
    if frame.groupby("match_id")["match_result"].nunique().gt(1).any():
        raise ValueError(f"{name} contains inconsistent results for a match.")
    if set(frame["sentiment"]) != set(LABELS):
        raise ValueError(f"{name} must contain all three sentiments. Found: {support(frame)}.")
    frame["normalized"] = frame["text"].map(preprocess_text)
    if frame["normalized"].eq("").any() or not frame["normalized"].is_unique:
        raise ValueError(f"{name} contains blank or duplicate normalized texts. Reprepare the football splits.")
    return frame


def check_separation(development, football_test, academic_partitions):
    if set(development["match_id"]) & set(football_test["match_id"]):
        raise ValueError("Football development and test share match IDs.")
    if set(development["normalized"]) & set(football_test["normalized"]):
        raise ValueError("Football development and test share normalized texts.")
    academic_keys = set(pd.concat([partition["normalized"] for partition in academic_partitions]))
    for name, rows in (("Football development", development), ("Football test", football_test)):
        if academic_keys.intersection(rows["normalized"]):
            raise ValueError(f"{name} overlaps the frozen academic corpus. Reprepare the football splits.")


def fit_experiment(experiment, academic_train, football_train):
    samples = academic_train
    if experiment.configuration == FSMTSAD:
        samples = academic_train.loc[academic_train["source"].eq(FSMTSAD)]
    elif experiment.configuration == ADAPTED:
        samples = pd.concat([academic_train, football_train], ignore_index=True)
    extractor = make_hybrid_tfidf() if experiment.feature == HYBRID else make_word_tfidf()
    classifier = next(model for model in make_classifiers() if type(model).__name__ == experiment.model)
    return Pipeline([("features", extractor), ("classifier", classifier)]).fit(
        samples["text"], samples["sentiment"]
    )


def cross_validate(configs, academic_train, development):
    pooled, fold_scores, academic_models = [], [], {}
    folds = list(LeaveOneGroupOut().split(development, groups=development["match_id"]))
    for experiment in configs:
        adapted = experiment.configuration == ADAPTED
        if not adapted:
            academic_models[experiment] = fit_experiment(experiment, academic_train, development.iloc[:0])
        oof = pd.Series(index=development.index, dtype=object)
        for fold, (train_indices, validation_indices) in enumerate(folds, 1):
            football_train = development.iloc[train_indices] if adapted else development.iloc[:0]
            validation = development.iloc[validation_indices]
            pipeline = (
                fit_experiment(experiment, academic_train, football_train) if adapted else academic_models[experiment]
            )
            predicted = pipeline.predict(validation["text"])
            oof.iloc[validation_indices] = predicted
            fold_scores.append({
                **asdict(experiment), "fold": fold, "held_out_match": validation["match_id"].iloc[0],
                "samples": len(validation), "football_training_samples": len(football_train),
                **support(football_train, "football_train_support"),
                **support(validation), **scores(validation["sentiment"], predicted),
            })
        row = {
            **asdict(experiment), "samples": len(development), "folds": len(folds),
            **support(development), **scores(development["sentiment"], oof),
        }
        pooled.append(row)
        print(f"{experiment.configuration} | {experiment.feature} | {experiment.model} | "
              f"football OOF macro F1 {row['macro_f1']:.4f}", flush=True)
    ranking = pd.DataFrame(pooled).sort_values("macro_f1", ascending=False, kind="stable")
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    return ranking, pd.DataFrame(fold_scores), academic_models


def final_evaluations(pairs, winner, academic_models, academic_train, academic_test, development, football_test):
    selected_pipeline = fit_experiment(winner, academic_train, development)
    metrics, reports, matrices = [], [], []

    def evaluate(experiment, pipeline, name, samples):
        context = {
            **asdict(experiment), "evaluation_set": name, "selected": experiment == winner,
            "football_training_samples": len(development) if experiment.configuration == ADAPTED else 0,
        }
        actual = samples["sentiment"]
        predicted = pipeline.predict(samples["text"])
        metrics.append({**context, "samples": len(samples), **support(samples), **scores(actual, predicted)})
        report = classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0)
        reports.extend(
            {**context, "label": label, **values} for label, values in report.items() if isinstance(values, dict)
        )
        matrix = confusion_matrix(actual, predicted, labels=LABELS)
        matrices.extend(
            {**context, "true_sentiment": true, "predicted_sentiment": prediction, "count": count}
            for true, row in zip(LABELS, matrix)
            for prediction, count in zip(LABELS, row)
        )

    # The reference pairs are fixed before any test predictions are made.
    football_configs = dict.fromkeys([winner, *(experiment for pair in pairs for experiment in pair)])
    for experiment in football_configs:
        if experiment == winner:
            pipeline = selected_pipeline
        elif experiment.configuration == ADAPTED:
            pipeline = fit_experiment(experiment, academic_train, development)
        else:
            pipeline = academic_models[experiment]
        evaluate(experiment, pipeline, FOOTBALL_TEST, football_test)
    evaluate(winner, selected_pipeline, ACADEMIC_TEST, academic_test)
    return selected_pipeline, pd.DataFrame(metrics), pd.DataFrame(reports), pd.DataFrame(matrices)


def adaptation_comparison(pairs, validation, tests):
    rows = []
    for name, metrics in ((FOOTBALL_VALIDATION, validation), (FOOTBALL_TEST, tests)):
        f1 = metrics.set_index(["configuration", "feature", "model"])["macro_f1"]
        for reference, adapted in pairs:
            academic_f1 = f1.loc[(reference.configuration, reference.feature, reference.model)]
            adapted_f1 = f1.loc[(adapted.configuration, adapted.feature, adapted.model)]
            rows.append({
                "evaluation_set": name, "feature": reference.feature, "model": reference.model,
                "academic_macro_f1": academic_f1, "adapted_macro_f1": adapted_f1,
                "macro_f1_gain_pp": 100 * (adapted_f1 - academic_f1),
            })
    return pd.DataFrame(rows)


def coverage(samples):
    counts = samples.drop_duplicates("match_id")["match_result"].value_counts()
    outcomes = {result: int(count) for result, count in counts.items()}
    return {
        "samples": len(samples), "matches": int(samples["match_id"].nunique()),
        "outcomes": outcomes, **support(samples),
    }


def main():
    if any(not (DATA_DIR / name).exists() for name in ("football_train.csv", "football_test.csv")):
        print(NO_FOOTBALL_DATA)
        return
    try:
        development_rows = read_comments(DATA_DIR / "football_train.csv", LABELED_FIELDS)
        test_rows = read_comments(DATA_DIR / "football_test.csv", LABELED_FIELDS)
        if not development_rows or not test_rows:
            print(NO_FOOTBALL_DATA)
            return
        development = validate_football(development_rows, "Football development", min_matches=MIN_DEVELOPMENT_MATCHES)
        football_test = validate_football(test_rows, "Football test", min_matches=len(OUTCOMES))
        validate_test_match_outcomes(football_test.drop_duplicates("match_id")["match_result"])
        academic_train, academic_validation, academic_test, _ = load_splits(include_football=False)
        check_separation(development, football_test, (academic_train, academic_validation, academic_test))
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"Could not start domain adaptation. {exc}") from exc

    configs = experiments()
    pairs = [(reference, replace(reference, configuration=ADAPTED))
             for reference in configs if reference.configuration == ACADEMIC]
    ranking, folds, academic_models = cross_validate(configs, academic_train, development)
    top = ranking.iloc[0]
    winner = Experiment(top["configuration"], top["feature"], top["model"])
    pipeline, tests, reports, matrices = final_evaluations(
        pairs, winner, academic_models, academic_train, academic_test, development, football_test
    )
    comparison = adaptation_comparison(pairs, ranking, tests.loc[tests["evaluation_set"] == FOOTBALL_TEST])
    summary = {
        "selection_method": "Leave one football development match out; rank by pooled OOF macro F1",
        "winner": asdict(winner),
        "validation_macro_f1": float(top["macro_f1"]),
        "football_development": coverage(development),
        "football_test": coverage(football_test),
        "academic_split_sizes": {
            "train": len(academic_train), "validation": len(academic_validation), "test": len(academic_test),
        },
    }
    directory = RESULTS_DIR / "domain_adaptation"
    directory.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "validation_metrics.csv": ranking, "validation_folds.csv": folds,
        "test_metrics.csv": tests, "test_classification_reports.csv": reports,
        "test_confusion_matrices.csv": matrices, "adaptation_comparison.csv": comparison,
    }.items():
        table.to_csv(directory / name, index=False)
    joblib.dump(pipeline, MODEL_DIR / "best_domain_model.joblib")
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_report_manifest("domain", MODEL_DIR, RESULTS_DIR)
    print(f"Selected {winner.configuration} | {winner.feature} | {winner.model} "
          f"with football OOF macro F1 {top['macro_f1']:.4f}.")
    print("Saved validation and independent test reports to results/domain_adaptation/.")


if __name__ == "__main__":
    main()
