"""Explain the fitted word and hybrid LinearSVC pipelines."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted


ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.preprocess import preprocess_text


MODEL_FILES = {"Baseline": "best_model.joblib", "Hybrid": "best_feature_model.joblib"}
MARGIN_TOLERANCE = 1e-10


def fitted_feature_table(extractor):
    union = isinstance(extractor, FeatureUnion)
    branches = extractor.transformer_list if union else [("", extractor)]
    features = []
    for branch, vectorizer in branches:
        if not isinstance(vectorizer, TfidfVectorizer) or vectorizer.analyzer not in ("word", "char", "char_wb"):
            raise ValueError("Expected fitted word or character TF-IDF features.")
        names = vectorizer.get_feature_names_out()
        if any(vectorizer.vocabulary_.get(name) != index for index, name in enumerate(names)):
            raise ValueError("Feature names are out of fitted vocabulary order.")
        prefix = f"{branch}__" if union and extractor.verbose_feature_names_out else ""
        features.append(pd.DataFrame({
            "feature": names,
            "feature_type": "Word" if vectorizer.analyzer == "word" else "Character",
            "fitted_name": [f"{prefix}{name}" for name in names],
        }))
    table = pd.concat(features, ignore_index=True)
    if not np.array_equal(table["fitted_name"], extractor.get_feature_names_out()):
        raise ValueError("Feature names are out of fitted transformer order.")
    return table


@dataclass(frozen=True)
class LocalExplanation:
    prediction: str
    runner_up: str
    scores: pd.Series
    contributions: pd.DataFrame
    intercept_difference: float
    decision_margin: float
    feature_sum: float

    @property
    def reconstructed_margin(self):
        return self.feature_sum + self.intercept_difference


class LinearExplainer:
    def __init__(self, pipeline):
        if not isinstance(pipeline, Pipeline) or len(pipeline.steps) != 2:
            raise ValueError("Expected a feature extractor followed by a classifier.")
        self.extractor, self.classifier = (estimator for _, estimator in pipeline.steps)
        if not isinstance(self.classifier, LinearSVC):
            raise ValueError("The saved classifier must be a LinearSVC.")
        check_is_fitted(self.classifier, ("classes_", "coef_", "intercept_"))

        self.features = fitted_feature_table(self.extractor)
        self.classes = self.classifier.classes_
        self.class_rows = {label: index for index, label in enumerate(self.classes)}
        if self.classifier.coef_.shape != (len(self.classes), len(self.features)):
            raise ValueError("Expected one coefficient row per class and one column per fitted feature.")
        if self.classifier.intercept_.shape != (len(self.classes),):
            raise ValueError("Classifier intercepts do not align with its classes.")

    def strongest_coefficients(self, sentiment, feature_type=None, top_n=10):
        weights = self.classifier.coef_[self.class_rows[sentiment]]
        table = self.features.assign(coefficient=weights)
        if feature_type is not None:
            table = table.loc[table["feature_type"].eq(feature_type)]
        positive = table.loc[table["coefficient"].gt(0)].nlargest(top_n, "coefficient")
        negative = table.loc[table["coefficient"].lt(0)].nsmallest(top_n, "coefficient")
        return positive, negative

    def explain(self, text):
        if not preprocess_text(text):
            raise ValueError("Enter a comment with text to explain after preprocessing.")
        matrix = self.extractor.transform([text])
        if not issparse(matrix) or matrix.shape != (1, len(self.features)):
            raise ValueError("Expected a sparse row aligned with the fitted features.")
        row = matrix.tocsr(copy=True)
        row.sum_duplicates()
        row.eliminate_zeros()

        scores = self.classifier.decision_function(row)[0]
        prediction = self.classifier.predict(row)[0]
        predicted_index = self.class_rows[prediction]
        runner_index = max(
            (index for index in range(len(self.classes)) if index != predicted_index), key=scores.__getitem__
        )
        weights = self.classifier.coef_
        difference = weights[predicted_index, row.indices] - weights[runner_index, row.indices]
        contributions = row.data * difference
        intercepts = self.classifier.intercept_
        intercept_difference = float(intercepts[predicted_index] - intercepts[runner_index])
        decision_margin = float(scores[predicted_index] - scores[runner_index])
        feature_sum = float(contributions.sum())
        if not np.isclose(
            feature_sum + intercept_difference, decision_margin, rtol=0, atol=MARGIN_TOLERANCE
        ):
            raise ValueError("Feature contributions and intercept difference do not reconstruct the margin.")

        return LocalExplanation(
            prediction=prediction,
            runner_up=self.classes[runner_index],
            scores=pd.Series(scores, index=self.classes, name="decision_score"),
            contributions=self.features.iloc[row.indices].assign(
                feature_value=row.data, coefficient_difference=difference, contribution=contributions
            ),
            intercept_difference=intercept_difference,
            decision_margin=decision_margin,
            feature_sum=feature_sum,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comments", nargs="+", help="One or more quoted comments to verify.")
    args = parser.parse_args()
    for name, filename in MODEL_FILES.items():
        try:
            explainer = LinearExplainer(joblib.load(ROOT / "models" / filename))
        except Exception as exc:
            parser.error(f"Could not inspect models/{filename}: {exc}")
        for comment in args.comments:
            try:
                result = explainer.explain(comment)
            except ValueError as exc:
                parser.error(f"{name}: {exc}")
            print(
                f"{name} | {len(explainer.features):,} fitted features | "
                f"{result.prediction} vs {result.runner_up} | "
                f"{len(result.contributions)} active features | "
                f"margin {result.decision_margin:.8f} | "
                f"reconstruction error {abs(result.reconstructed_margin - result.decision_margin):.2e}"
            )


if __name__ == "__main__":
    main()
