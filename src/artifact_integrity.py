"""Bind local reports to the files and model artifacts that produced them."""

import json
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile


BUNDLES = {
    "baseline": (
        ("best_model.joblib",),
        ("metrics.csv", "test_metrics.json", "classification_report.csv", "confusion_matrix.png", "model_comparison.png"),
    ),
    "features": (
        ("best_feature_model.joblib",), ("feature_comparison.csv", "feature_comparison.png"),
    ),
    "errors": (
        ("best_model.joblib", "best_feature_model.joblib"),
        tuple(f"error_analysis/{name}" for name in (
            "summary.json", "predictions.csv", "confusion_matrices.csv", "confusion_pairs.csv",
            "by_source.csv", "by_length.csv", "by_negation.csv",
        )),
    ),
    "challenge": (
        ("best_model.joblib", "best_feature_model.joblib"),
        tuple(f"error_analysis/challenge/{name}" for name in ("summary.json", "predictions.csv", "by_category.csv")),
    ),
    "domain": (
        ("best_domain_model.joblib",),
        tuple(f"domain_adaptation/{name}" for name in (
            "summary.json", "validation_metrics.csv", "validation_folds.csv", "test_metrics.csv",
            "test_classification_reports.csv", "test_confusion_matrices.csv", "adaptation_comparison.csv",
        )),
    ),
}

# Fingerprints of the preserved snapshots, created before report manifests were written.
LEGACY_DIGESTS = {
    "models/best_model.joblib": "a39fd5421ce0c72f23d9cb8572f84905aa8821fa02c48a0fc0ea15e2be81f7a4",
    "models/best_feature_model.joblib": "2e6d6412ad4501acabba6e08e35684e8ef7a03d49572aefa538f5aed9b01d38f",
    "results/metrics.csv": "aa3f5ca5379fc5a9de1b9549a860c32f394ccfffa28a0ebe4d29d1e95be2e112",
    "results/test_metrics.json": "97b30f812ddaa371dc3d7ed6588e22444465795a24464985059a85a687954290",
    "results/classification_report.csv": "84594752ff1b5906d9d4f01929dc88e7a51b7dd15776e7018a8829b8463f5122",
    "results/confusion_matrix.png": "2063e85c884d8c6ce83b4cfedf047a16316582a754635722c81669ef052eb57b",
    "results/model_comparison.png": "0cea5faf390006f5f19b08600de86fadba7875d101c74a2c7a2492955e756bc6",
    "results/feature_comparison.csv": "451cf9b18baaa31a8dfe760d5961873fda76fe08cfca7cc1179b19916a854806",
    "results/feature_comparison.png": "c23a67ccda62acdcec342ab510c6a53d56451bb653d728f8bad61975f7cd48cf",
    "results/error_analysis/summary.json": "133c4f79673d9cdc1ec313b73f1223f15c1b54055f5451975c8970f1247a5a4f",
    "results/error_analysis/predictions.csv": "97947d1669495870a6987b9f48e463ac0c0fe709b9e705ef2b2d6e6b65940666",
    "results/error_analysis/confusion_matrices.csv": "ae8c46798a1210ebb18c7af4cdd73bf632ff5334a2c2694f9fe412345290c329",
    "results/error_analysis/confusion_pairs.csv": "30855c9850b3280226cde9992041c7aa89547756dad425c150c3895494fe6f35",
    "results/error_analysis/by_source.csv": "54958cffcafa500da7093859754b23f7edf0d4b25cf119a0a64d76543ba38fe1",
    "results/error_analysis/by_length.csv": "f4e0592a2fa77f401aab42178ef29a51c834094962febe4cd6c10dfce80ccac0",
    "results/error_analysis/by_negation.csv": "ac982b01849fef85df6a1695a474370218c9c74536d870c0250d8c3ec34ceaef",
}


def file_stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bundle_paths(bundle, model_dir, results_dir):
    models, reports = BUNDLES[bundle]
    return ({f"models/{name}": model_dir / name for name in models}
            | {f"results/{name}": results_dir / name for name in reports})


def write_report_manifest(bundle, model_dir, results_dir, *, model_digests=None):
    paths = bundle_paths(bundle, model_dir, results_dir)
    expected = {key: (model_digests or {}).get(key) or sha256_file(path) for key, path in paths.items()}
    manifest = results_dir / f"{bundle}_integrity.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=results_dir, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(expected, stream, indent=2)
            stream.write("\n")
            stream.close()
            temporary.replace(manifest)
        finally:
            temporary.unlink(missing_ok=True)


def reports_match(bundle, model_dir, results_dir, *, digest=sha256_file):
    paths = bundle_paths(bundle, model_dir, results_dir)
    if not any(path.exists() for key, path in paths.items() if key.startswith("results/")):
        return True
    try:
        manifest = results_dir / f"{bundle}_integrity.json"
        if manifest.exists():
            expected = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(expected, dict) or expected.keys() != paths.keys():
                return False
        else:
            expected = LEGACY_DIGESTS
        return all(digest(path) == expected.get(key) for key, path in paths.items() if path.exists())
    except (OSError, ValueError):
        return False
