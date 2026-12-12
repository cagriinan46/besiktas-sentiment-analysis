"""Turkish labels for values displayed by the dashboard."""

SENTIMENT_LABELS = {"positive": "Olumlu", "negative": "Olumsuz", "neutral": "Nötr"}
RESULT_LABELS = {"win": "Galibiyet", "draw": "Beraberlik", "loss": "Mağlubiyet"}
VENUE_LABELS = {"home": "İç saha", "away": "Deplasman", "neutral": "Tarafsız saha"}
FEATURE_TYPES = {"All": "Tümü", "Word": "Sözcük", "Character": "Karakter"}
FEATURE_LABELS = {
    "Bag of Words (1,2)": "Sözcük torbası (1,2)",
    "Word TF-IDF (1,1)": "Sözcük TF-IDF (1,1)",
    "Word TF-IDF (1,2)": "Sözcük TF-IDF (1,2)",
    "Character TF-IDF (3,5)": "Karakter TF-IDF (3,5)",
    "Hybrid TF-IDF": "Hibrit TF-IDF",
}
MODEL_LABELS = {"baseline": "Temel model", "hybrid": "Hibrit model"}
EVALUATION_LABELS = {
    "Football validation (pooled OOF)": "Futbol doğrulaması (birleştirilmiş kat dışı tahminler)",
    "Football test": "Futbol testi",
    "Academic test": "Akademik test",
}
OUTCOME_LABELS = {
    "Both correct": "İki model de doğru",
    "Hybrid improved": "Hibrit model düzeltti",
    "Hybrid regressed": "Hibrit model hata yaptı",
    "Both wrong": "İki model de yanlış",
}
CLASSIFICATION_LABELS = SENTIMENT_LABELS | {
    "accuracy": "Doğruluk", "macro avg": "Makro ortalama", "weighted avg": "Ağırlıklı ortalama",
}
COLLECTION_METHODS = {"Manual collection": "Elle toplama", "Voluntary submission": "Gönüllü gönderim"}
SOURCE_LABELS = {**COLLECTION_METHODS, "local": "Yerel"}


def training_label(value):
    return value.removesuffix(" + Football") + " + Futbol" if value.endswith(" + Football") else value


def source_label(value):
    method, separator, provenance = value.partition(" | ")
    return SOURCE_LABELS.get(method, method) + separator + provenance


def display_values(table, **labels):
    """Apply labels to a display copy, keeping filter and download values intact."""
    return table.replace({column: mapping for column, mapping in labels.items() if column in table})
