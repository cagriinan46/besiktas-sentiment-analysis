"""Streamlit dashboard for Turkish sentiment analysis."""

import json
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

from src.artifact_integrity import BUNDLES, file_stamp, reports_match, sha256_file
from src.dashboard_charts import (
    MATRIX_PALETTE,
    SENTIMENT_PALETTE,
    algorithm_scores,
    error_outcomes,
    sentiment_donut,
    sentiment_trend,
    signed_features,
    stacked_sentiment,
)
from src.dashboard_labels import (
    CLASSIFICATION_LABELS,
    EVALUATION_LABELS,
    FEATURE_LABELS,
    FEATURE_TYPES,
    MODEL_LABELS,
    OUTCOME_LABELS,
    RESULT_LABELS,
    SENTIMENT_LABELS,
    VENUE_LABELS,
    display_values,
    source_label,
    training_label,
)
from src.explainability import MODEL_FILES, LinearExplainer
from src.localized_report_images import localize_report_image
from src.preprocess import preprocess_text


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
MATCH_PATH = ROOT / "data" / "matches.csv"
COMMENTS_PATH = ROOT / "data" / "raw_comments.csv"
RESULTS_DIR = ROOT / "results"
COMMENT_COLUMNS = (
    "comment_id", "match_id", "match_date", "opponent", "match_result", "source", "text"
)
MATCH_COLUMNS = (
    "match_id", "match_date", "opponent", "venue", "goals_for", "goals_against", "score", "match_result"
)
RESULTS = ("win", "draw", "loss")
SENTIMENT_COLORS = {"positive": "green", "negative": "red", "neutral": "gray"}
RESULT_COLORS = {"win": "green", "draw": "gray", "loss": "red"}
RESULT_PALETTE = {RESULT_LABELS["win"]: SENTIMENT_PALETTE["positive"],
                  RESULT_LABELS["draw"]: SENTIMENT_PALETTE["neutral"],
                  RESULT_LABELS["loss"]: SENTIMENT_PALETTE["negative"]}
METRICS = {
    "accuracy": "Doğruluk",
    "macro_precision": "Makro kesinlik",
    "macro_recall": "Makro duyarlılık",
    "macro_f1": "Makro F1",
}
REPORT_SCORES = {
    *METRICS, "fsmtsad_macro_f1", "biltweetnews_macro_f1", "academic_macro_f1", "adapted_macro_f1",
    "precision", "recall", "f1-score", "baseline_error_rate", "hybrid_error_rate",
}
REPORT_COUNTS = {"rank", "samples", "feature_count", "support", "fold", "count", "token_count"}
REPORT_LABELS = {
    "model", "configuration", "feature", "source", "label", "evaluation_set",
    "true_sentiment", "predicted_sentiment", "baseline_prediction", "hybrid_prediction", "comparison_outcome",
}
NULLABLE_SCORES = {"fsmtsad_macro_f1", "biltweetnews_macro_f1", "baseline_error_rate", "hybrid_error_rate"}
REPORT_BUNDLES = {name: bundle for bundle, (_, reports) in BUNDLES.items() for name in reports}
REPORT_NAMES = {
    "baseline": "Akademik temel model", "features": "Özellik karşılaştırması", "errors": "Doğrulama hata analizi",
    "challenge": "Dilsel zorluk değerlendirmesi", "domain": "Futbol alanına uyarlama",
}
MATCH_COLUMN_LABELS = {
    "match_id": "Maç kimliği", "comment_id": "Yorum kimliği", "match_date": "Tarih",
    "opponent": "Rakip", "venue": "Saha", "score": "Skor", "match_result": "Maç sonucu",
    "competition": "Turnuva", "source": "Kaynak", "comments": "Yorumlar", "analyzed_comments": "Analiz edilen",
    "sentiment_data": "Duygu verisi",
}
SCORE_COLUMN_LABELS = {
    "model": "Model", "configuration": "Eğitim yapılandırması", "feature": "Özellik",
    "samples": "Yorum sayısı", "training_samples": "Eğitim örneği sayısı",
    "football_training_samples": "Futbol eğitimi örneği sayısı", "fold": "Kat", "folds": "Kat sayısı",
    "football_train_support_negative": "Eğitimde olumsuz örnek sayısı (futbol)",
    "football_train_support_neutral": "Eğitimde nötr örnek sayısı (futbol)",
    "football_train_support_positive": "Eğitimde olumlu örnek sayısı (futbol)",
}
EXPLAINER_ERRORS = {
    "Expected a feature extractor followed by a classifier.":
        "Bir özellik çıkarıcısı ve ardından bir sınıflandırıcı bulunmalıdır.",
    "The saved classifier must be a LinearSVC.": "Kayıtlı sınıflandırıcı LinearSVC olmalıdır.",
    "Expected fitted word or character TF-IDF features.": "Eğitilmiş sözcük veya karakter TF-IDF özellikleri gerekiyor.",
    "Feature names are out of fitted vocabulary order.": "Özellik adları, eğitilmiş sözlüğün sırasıyla uyuşmuyor.",
    "Feature names are out of fitted transformer order.": "Özellik adları, eğitilmiş dönüştürücünün sırasıyla uyuşmuyor.",
    "Expected one coefficient row per class and one column per fitted feature.":
        "Katsayı tablosu her sınıf için bir satır ve her eğitilmiş özellik için bir sütun içermelidir.",
    "Classifier intercepts do not align with its classes.": "Sınıflandırıcının sabit terimleri sınıflarla uyuşmuyor.",
    "Enter a comment with text to explain after preprocessing.":
        "Ön işlemeden sonra açıklanabilecek metin içeren bir yorum yazın.",
    "Expected a sparse row aligned with the fitted features.":
        "Eğitilmiş özelliklerle uyumlu seyrek bir satır gerekiyor.",
    "Feature contributions and intercept difference do not reconstruct the margin.":
        "Özellik katkıları ve sabit terim farkı, karar farkını yeniden oluşturamadı.",
}


class InputDisplayError(ValueError):
    """An input validation error whose message is ready for display."""


def input_error_detail(exc):
    if isinstance(exc, InputDisplayError):
        return str(exc)
    if isinstance(exc, UnicodeDecodeError):
        return "Dosyayı UTF-8 kodlamasıyla kaydedin."
    if isinstance(exc, pd.errors.EmptyDataError):
        return "Dosyada sütun başlığı bulunamadı."
    if isinstance(exc, OSError):
        return "Dosyanın konumunu ve okuma izinlerini kontrol edin."
    return "Dosya biçimini ve sütun değerlerini kontrol edin."


@st.cache_resource(show_spinner=False)
def load_model(path, revision):
    model = joblib.load(path)
    if (not isinstance(model, Pipeline) or "classifier" not in model.named_steps
            or set(model.classes_) != set(SENTIMENT_COLORS)):
        raise ValueError("Üç duygu etiketini de içeren eğitilmiş bir model işlem hattı gerekiyor.")
    return model


@st.cache_data(show_spinner=False)
def cached_digest(path, revision):
    return sha256_file(path)


def reports_current(bundle):
    return reports_match(bundle, MODEL_DIR, RESULTS_DIR, digest=lambda path: cached_digest(path, file_stamp(path)))


def show_missed_football_classes():
    report = read_result_table(
        "domain_adaptation/test_classification_reports.csv",
        ("evaluation_set", "selected", "label", "support", "recall"),
    )
    if report is None:
        return
    missed = report.loc[
        report["evaluation_set"].eq("Football test") & report["selected"].eq(True)
        & report["support"].gt(0) & report["recall"].eq(0) & report["label"].isin(SENTIMENT_LABELS)
    ]
    for row in missed.itertuples():
        st.caption(f"Bağımsız futbol testinde {SENTIMENT_LABELS[row.label].lower()} sınıfındaki "
                   f"{int(row.support)} yorumun hiçbiri doğru sınıflandırılamadı.")


def match_prediction_model(baseline):
    """The local pin contains the SHA-256 of the explicitly validated model, never set by training."""
    pin = MODEL_DIR / "football_model.sha256"
    path = MODEL_DIR / "best_domain_model.joblib"
    if pin.is_file():
        try:
            revision = file_stamp(path)
            if cached_digest(path, revision) != pin.read_text(encoding="ascii").strip():
                raise ValueError("Futbol modeli değişti.")
            summary = read_result_summary("domain_adaptation/summary.json")
            winner = summary["winner"]
            model = load_model(path, revision)
            classifier = type(model.named_steps["classifier"]).__name__
            if classifier != winner["model"]:
                raise ValueError("Model ve rapor uyuşmuyor.")
            feature = FEATURE_LABELS.get(winner["feature"], winner["feature"])
        except Exception:
            st.warning("Maç panosu için seçilen futbol modeli veya raporu doğrulanamadı.")
        else:
            st.caption(f"Maç tahminleri · {feature} · {classifier} · `{path.name}`")
            show_missed_football_classes()
            return model
    if baseline is not None:
        st.caption(f"Maç tahminleri · Temel model · `{MODEL_PATH.name}`")
    return baseline


def result_path(filename):
    if not reports_current(REPORT_BUNDLES[filename]):
        raise ValueError("Kayıtlı rapor paketi doğrulanamadı.")
    return RESULTS_DIR / filename


def warn_mismatched_reports(*bundles):
    for bundle in bundles:
        if not reports_current(bundle):
            st.warning(f"{REPORT_NAMES[bundle]} raporları doğrulanamadı. Aynı çalıştırmaya ait dosyaları geri yükleyin.")


def read_comments(source, required_columns, *, optional_columns=()):
    comments = pd.read_csv(source, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not isinstance(comments.index, pd.RangeIndex):
        raise InputDisplayError("CSV satırları dosya başlığıyla uyumlu olmalıdır.")
    missing = [column for column in required_columns if column not in comments]
    if missing:
        raise InputDisplayError(f"Eksik CSV sütunları · {', '.join(missing)}")
    columns = [*required_columns, *(column for column in optional_columns if column in comments)]
    return comments[columns]


def predict_comments(model, comments):
    usable = comments.loc[comments["text"].map(preprocess_text).ne("")]
    if usable.empty:
        return usable.assign(sentiment=pd.Series(dtype=str))
    return usable.assign(sentiment=model.predict(usable["text"].tolist()))


def show_distribution(predictions):
    counts = predictions["sentiment"].value_counts().reindex(SENTIMENT_COLORS, fill_value=0)
    for column, (label, count) in zip(st.columns(3), counts.items()):
        color = SENTIMENT_COLORS[label]
        column.metric(f":{color}[{SENTIMENT_LABELS[label]}]", f"{count:,}", border=True,
                      delta=f"{count / len(predictions):.1%}", delta_color="off", delta_arrow="off")
    return counts


def single_comment(model):
    st.subheader("Tek yorum")
    with st.form("single_comment", border=False):
        text = st.text_area("Türkçe yorum", placeholder="Bir yorum yazın")
        submitted = st.form_submit_button("Yorumu Analiz Et", type="primary")
    if submitted:
        st.session_state.pop("single_prediction", None)
        predictions = predict_comments(model, pd.DataFrame({"text": [text]}))
        if predictions.empty:
            st.warning("Analiz etmek için bir yorum yazın.")
        else:
            st.session_state["single_prediction"] = predictions["sentiment"].iloc[0]
    if label := st.session_state.get("single_prediction"):
        with st.container(border=True):
            st.caption("Tahmin edilen duygu")
            st.subheader(f":{SENTIMENT_COLORS[label]}[{SENTIMENT_LABELS[label]}]")


def batch_comments(model):
    st.subheader("Toplu analiz")
    methods = {"Paste comments": "Yorum yapıştır", "Upload CSV": "CSV yükle"}
    method = st.radio("Girdi yöntemi", tuple(methods), format_func=methods.get, horizontal=True)
    with st.form("batch_comments", border=False):
        if method == "Paste comments":
            text = st.text_area("Yorumlar", placeholder="Her satıra bir yorum yapıştırın")
        else:
            upload = st.file_uploader("Toplu yorum CSV dosyası", type="csv", help="Dosyada text adlı bir sütun olmalıdır.")
        submitted = st.form_submit_button("Yorumları Analiz Et", type="primary")

    if submitted:
        st.session_state.pop("batch_predictions", None)
        if method == "Upload CSV":
            if upload is None:
                st.warning("text sütunu içeren bir CSV dosyası yükleyin.")
                return
            try:
                comments = read_comments(BytesIO(upload.getvalue()), ("text",))
            except (OSError, ValueError) as exc:
                st.warning(f"Toplu yorum dosyası okunamadı. {input_error_detail(exc)}")
                return
        else:
            comments = pd.DataFrame({"text": text.splitlines() or [""]})
        predictions = predict_comments(model, comments)
        if predictions.empty:
            st.warning("Bu grupta analiz edilebilecek yorum bulunamadı.")
            return
        st.session_state["batch_predictions"] = (method, predictions, len(comments) - len(predictions))

    saved = st.session_state.get("batch_predictions")
    if saved and saved[0] == method:
        return saved[1:]
    return None


def show_batch_results(predictions, skipped):
    st.subheader("Toplu analiz sonuçları")
    chart, table = st.columns((1, 2), gap="medium")
    with chart:
        counts = show_distribution(predictions)
        st.altair_chart(sentiment_donut(counts), width="stretch")
    with table:
        if skipped:
            st.caption(f"Ön işlemeden sonra kullanılabilir metin kalmayan {skipped:,} satır atlandı.")
        st.dataframe(style_sentiments(predictions, "sentiment"), hide_index=True, column_config={
            "text": st.column_config.TextColumn("Yorum", width="large"),
            "sentiment": st.column_config.TextColumn("Tahmin", width="small"),
        })
        st.download_button(
            "Tahminleri CSV Olarak İndir",
            predictions.to_csv(index=False).encode("utf-8-sig"),
            file_name="sentiment_predictions.csv",
            mime="text/csv",
            on_click="ignore",
        )


def style_sentiments(table, *columns):
    palette = {SENTIMENT_LABELS[key]: color for key, color in SENTIMENT_PALETTE.items()}
    display = display_values(table, **dict.fromkeys(columns, SENTIMENT_LABELS))
    return display.style.map(
        lambda label: f"color: {palette[label]}" if label in palette else "",
        subset=list(columns),
    )


def read_matches():
    matches = read_comments(MATCH_PATH, MATCH_COLUMNS, optional_columns=("competition",))
    if "competition" not in matches:
        matches["competition"] = "Belirtilmemiş"
    matches["competition"] = matches["competition"].str.strip().replace("", "Belirtilmemiş")
    matches["match_date"] = pd.to_datetime(matches["match_date"], format="%Y-%m-%d")
    for column in ("goals_for", "goals_against"):
        matches[column] = matches[column].astype(int)
    if matches["match_id"].eq("").any() or matches["match_date"].isna().any():
        raise InputDisplayError("Her maçın bir kimliği ve tarihi olmalıdır.")
    if not matches["match_id"].is_unique:
        raise InputDisplayError("Maç kimlikleri benzersiz olmalıdır.")
    if not matches["match_result"].isin(RESULTS).all():
        raise InputDisplayError("Maç sonucu galibiyet, beraberlik veya mağlubiyet olmalıdır (win, draw, loss).")
    return matches.set_index("match_id").sort_values("match_date", ascending=False)


def show_season(matches):
    st.subheader("Sezon özeti")
    outcomes = matches["match_result"].value_counts()
    for column, (label, value) in zip(st.columns(4), (
        ("Tamamlanan maçlar", len(matches)), ("Galibiyet", outcomes.get("win", 0)),
        ("Beraberlik", outcomes.get("draw", 0)), ("Mağlubiyet", outcomes.get("loss", 0)),
    )):
        column.metric(label, f"{value:,}", border=True)
    scored, conceded, win_rate = st.columns(3)
    scored.metric("Atılan goller", f"{matches['goals_for'].sum():,}", border=True)
    conceded.metric("Yenilen goller", f"{matches['goals_against'].sum():,}", border=True)
    win_rate.metric("Galibiyet oranı", f"{outcomes.get('win', 0) / len(matches):.1%}", border=True)


def filter_matches(matches, labels):
    chosen = matches
    match_filter, opponent_filter, result_filter, venue_filter, competition_filter, date_filter = st.columns(
        (2, 2, 1, 1, 2, 2)
    )
    match_ids = match_filter.multiselect("Maçlar", matches.index, format_func=labels.get, placeholder="Maç seçin")
    if match_ids:
        chosen = chosen.loc[chosen.index.isin(match_ids)]
    for widget, field, label in (
        (opponent_filter, "opponent", "Rakip"),
        (result_filter, "match_result", "Maç sonucu"),
        (venue_filter, "venue", "Saha"),
        (competition_filter, "competition", "Turnuva"),
    ):
        display_labels = {"match_result": RESULT_LABELS, "venue": VENUE_LABELS}.get(field, {})
        values = widget.multiselect(label, sorted(matches[field].unique()),
                                    format_func=lambda value, labels=display_labels: labels.get(value, value),
                                    placeholder="Seçenekleri belirleyin")
        if values:
            chosen = chosen[chosen[field].isin(values)]
    start, end = matches["match_date"].min().date(), matches["match_date"].max().date()
    dates = date_filter.date_input("Tarih aralığı", (start, end), min_value=start, max_value=end, format="DD.MM.YYYY")
    if len(dates or ()) != 2:
        st.info("Tarih filtresini uygulamak için başlangıç ve bitiş tarihlerini seçin.")
        return None
    return chosen.loc[chosen["match_date"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]


def sentiment_shares(counts):
    # Keep the shares undefined when no comments were analyzed.
    totals = counts.sum(axis=1)
    return counts.div(totals.where(totals.ne(0)), axis=0)


def show_outcomes(matches, counts, shares, analysis_known):
    st.subheader("Maç sonucuna göre duygu dağılımı")
    outcome = matches["match_result"]
    pooled = counts.groupby(outcome).sum().reindex(RESULTS, fill_value=0)
    average = shares.groupby(outcome).mean().reindex(RESULTS)
    known = analysis_known.groupby(outcome).all().reindex(RESULTS, fill_value=True)
    covered = counts.sum(axis=1).gt(0).groupby(outcome).sum().reindex(RESULTS, fill_value=0)
    coverage = pd.DataFrame({
        "Maçlar": outcome.value_counts().reindex(RESULTS, fill_value=0),
        "Tahmin bulunan maçlar": covered.astype("Int64").where(known),
        "Analiz edilen yorumlar": pooled.sum(axis=1).astype("Int64").where(known),
    })
    st.dataframe(coverage.rename(index=RESULT_LABELS).rename_axis("Maç sonucu"))
    st.caption(
        "Eşit ağırlıklı ortalamada analiz edilen her maç aynı ağırlığa sahiptir. "
        "Yorumlar bir arada hesaplandığında her yorum aynı ağırlığa sahiptir. "
        "Boş oranlar, duygu verisinin bulunmadığını gösterir."
    )
    for column, title, values in zip(st.columns(2), (
        "Maç başına eşit ağırlıklı ortalama", "Tüm yorumlar bir arada",
    ), (average, sentiment_shares(pooled))):
        column.markdown(f"**{title}**")
        if values.notna().any().any():
            column.altair_chart(stacked_sentiment(values.rename(index=RESULT_LABELS), "Maç sonucu"), width="stretch")
        table = values.rename(index=RESULT_LABELS, columns=SENTIMENT_LABELS).rename_axis("Maç sonucu")
        column.dataframe(table, column_config={
            label: st.column_config.NumberColumn(format="percent") for label in table
        })


def show_comment_explorer(predictions, matches, labels):
    st.subheader("Yorum inceleme")
    if predictions.empty:
        st.caption("Yorumlar analiz edildiğinde tahminler burada gösterilir.")
        return
    match_filter, sentiment_filter, search_filter = st.columns((2, 1, 2))
    match_ids = match_filter.multiselect("Yorumun ait olduğu maç", matches.index, format_func=labels.get,
                                        placeholder="Maç seçin")
    sentiments = sentiment_filter.multiselect("Tahmin edilen duygu", SENTIMENT_COLORS, format_func=SENTIMENT_LABELS.get,
                                              placeholder="Duygu seçin")
    query = search_filter.text_input("Yorum metninde ara").strip()
    filtered = predictions
    if match_ids:
        filtered = filtered[filtered["match_id"].isin(match_ids)]
    if sentiments:
        filtered = filtered[filtered["sentiment"].isin(sentiments)]
    if query:
        filtered = filtered[filtered["text"].str.contains(query, case=False, regex=False)]
    if filtered.empty:
        st.info("Yorum filtrelerine uyan tahmin bulunamadı.")
        return
    table = filtered[["text", "sentiment", "match_id", "source", "comment_id"]].join(
        matches[["match_date", "opponent", "venue", "score", "match_result"]], on="match_id"
    )
    display = display_values(table, match_result=RESULT_LABELS, venue=VENUE_LABELS)
    display = display.assign(source=display["source"].map(source_label))
    st.dataframe(style_sentiments(display, "sentiment"), hide_index=True, column_config=MATCH_COLUMN_LABELS | {
        "text": st.column_config.TextColumn("Yorum", width="large"),
        "sentiment": st.column_config.TextColumn("Tahmin", width="small"),
        "match_date": st.column_config.DateColumn("Tarih"),
    })
    st.download_button(
        "Filtrelenen Tahminleri CSV Olarak İndir",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name="match_predictions.csv",
        mime="text/csv",
        on_click="ignore",
    )


def match_dashboard(model, model_message):
    try:
        matches = read_matches()
    except FileNotFoundError:
        st.info("Maç bilgileri bulunamadı. Oluşturmak için `python -m src.prepare_matches` komutunu çalıştırın.")
        return
    except (OSError, ValueError) as exc:
        st.warning(f"Maç bilgileri okunamadı. {input_error_detail(exc)}")
        return
    if matches.empty:
        st.info("`data/matches.csv` dosyasında tamamlanmış maç bulunamadı.")
        return

    show_season(matches)
    labels = matches["match_date"].dt.strftime("%Y-%m-%d") + " · " + matches["opponent"]
    selected = filter_matches(matches, labels)
    if selected is None:
        return
    if selected.empty:
        st.info("Filtrelere uyan maç bulunamadı.")
        return

    upload = st.file_uploader(
        "Maç yorumları CSV dosyası", type="csv", help="raw_comments.csv biçiminde bir dosya yükleyin."
    )
    comments = pd.DataFrame(columns=COMMENT_COLUMNS)
    comments_available = True
    try:
        source = BytesIO(upload.getvalue()) if upload is not None else COMMENTS_PATH
        comments = read_comments(source, COMMENT_COLUMNS)
    except FileNotFoundError:
        comments_available = False
    except (OSError, ValueError) as exc:
        st.warning(f"Maç yorumları okunamadı. {input_error_detail(exc)}")
        comments_available = False

    unmatched = (~comments["match_id"].isin(matches.index)).sum()
    if unmatched:
        st.warning(f"Maç kimliği `matches.csv` dosyasında bulunmayan {unmatched:,} yorum atlandı.")
    comments = comments[comments["match_id"].isin(selected.index)]
    predictions = (
        predict_comments(model, comments) if model is not None
        else comments.iloc[:0].assign(sentiment=pd.Series(dtype=str))
    )
    counts = pd.crosstab(predictions["match_id"], predictions["sentiment"]).reindex(
        index=selected.index, columns=SENTIMENT_COLORS, fill_value=0
    )
    shares = sentiment_shares(counts)
    received = comments["match_id"].value_counts().reindex(selected.index, fill_value=0)
    analyzed = counts.sum(axis=1)
    analysis_known = comments_available & (received.eq(0) | (model is not None))

    st.subheader("Maç sonuçları ve yorum kapsamı")
    coverage = selected[["match_date", "opponent", "score", "match_result", "venue", "competition"]].assign(
        comments=received if comments_available else pd.NA,
        analyzed_comments=analyzed.astype("Int64").where(analysis_known),
        sentiment_data="Var",
    )
    coverage.loc[analyzed.eq(0), "sentiment_data"] = "Analiz edilebilir yorum yok" if model is not None else "Model kullanılamıyor"
    coverage.loc[received.eq(0), "sentiment_data"] = "Yorum yok" if comments_available else "Yorumlara erişilemiyor"
    coverage_note = (
        f"{len(selected):,} maçın {analyzed.gt(0).sum():,} tanesinde analiz var"
        if analysis_known.all() else "veri yok"
    )
    st.caption(f"Tamamlanan {len(matches):,} maçtan {len(selected):,} tanesi gösteriliyor. "
               f"Duygu analizi kapsamı · {coverage_note}.")
    match_table = display_values(coverage, match_result=RESULT_LABELS, venue=VENUE_LABELS)
    st.dataframe(
        match_table.style.map(lambda result: f"color: {RESULT_PALETTE[result]}", subset=["match_result"]),
        hide_index=True,
        column_config=MATCH_COLUMN_LABELS | {
            "match_date": st.column_config.DateColumn("Tarih", format="DD.MM.YYYY"),
            "score": st.column_config.TextColumn("Skor", width="small", alignment="center"),
        },
    )

    st.subheader("Maç yorumlarının duygu analizi")
    if analysis_known.all():
        st.caption(f"Analiz edilen yorumlar · {len(predictions):,} | Analiz bulunan maçlar · {analyzed.gt(0).sum():,}")
    if predictions.empty:
        if not comments_available:
            st.info("Maç yorumlarına erişilemiyor. Bir CSV dosyası yükleyin veya yerel yorum ekleyin.")
        elif comments.empty:
            st.info("Bu seçim için maç yorumu yok. Bir CSV dosyası yükleyin veya yerel yorum ekleyin.")
        elif model is None:
            st.warning(model_message)
        else:
            st.info("Seçilen yorumlarda analiz edilebilir metin yok.")
    else:
        show_distribution(predictions)
        observed = shares.loc[analyzed.gt(0)].copy()
        observed["Date"] = selected["match_date"]
        observed = observed.sort_values("Date")
        observed["Match"] = labels
        st.markdown("**Maça göre duygu dağılımı**")
        st.altair_chart(
            stacked_sentiment(observed.set_index("Match")[list(SENTIMENT_COLORS)], "Maç"), width="stretch",
        )
        st.markdown("**Maç tarihine göre duygu eğilimi**")
        if observed["Date"].nunique() > 1:
            st.altair_chart(sentiment_trend(observed), width="stretch")
        else:
            st.caption("Eğilimi göstermek için en az iki farklı maç tarihinde analiz edilmiş yorum gerekir.")

    st.subheader("Maç ayrıntıları")
    match_id = st.selectbox("Bir maç seçin", selected.index, format_func=labels.get)
    match = selected.loc[match_id]
    with st.container(border=True):
        score, result = st.columns((3, 1), vertical_alignment="center")
        score.subheader(f"Beşiktaş {match['score']} {match['opponent']}")
        venue = VENUE_LABELS.get(match["venue"], match["venue"])
        score.caption(f"{match['match_date']:%d.%m.%Y} · {match['competition']} · {venue} · "
                      "İlk sayı Beşiktaş'ın gol sayısıdır")
        outcome = match["match_result"]
        result.markdown(f":{RESULT_COLORS[outcome]}[**{RESULT_LABELS[outcome]}**]")
    match_predictions = predictions[predictions["match_id"].eq(match_id)]
    if match_predictions.empty:
        st.info(f"Duygu verisi bulunamadı · {coverage.loc[match_id, 'sentiment_data']}")
    else:
        st.caption(f"{len(match_predictions):,} yorum analiz edildi")
        show_distribution(match_predictions)
    show_outcomes(selected, counts, shares, analysis_known)
    show_comment_explorer(predictions, selected, labels)


def read_result_table(filename, columns, *, unique=(), **options):
    try:
        table = pd.read_csv(result_path(filename), **options)
    except (OSError, ValueError):
        return None
    if table.empty or not isinstance(table.index, pd.RangeIndex) or not set(columns).issubset(table.columns):
        return None
    for column in REPORT_LABELS.intersection(columns):
        if not table[column].map(report_label).all():
            return None
    if unique and table.duplicated(subset=list(unique)).any():
        return None
    for column in (REPORT_SCORES | REPORT_COUNTS | {"training_seconds", "macro_f1_gain_pp"}).intersection(columns):
        values = pd.to_numeric(table[column], errors="coerce")
        if pd.api.types.is_bool_dtype(values):
            return None
        missing = table[column].isna() | table[column].eq("")
        if (values.isna() & ~missing).any() or (missing.any() and column not in NULLABLE_SCORES):
            return None
        present = values.dropna()
        if present.abs().eq(float("inf")).any():
            return None
        if column in REPORT_SCORES and not present.between(0, 1).all():
            return None
        if column in REPORT_COUNTS and (present.lt(0).any() or present.mod(1).ne(0).any()):
            return None
        table[column] = values
    return table


def show_score_table(table, score_columns, **column_labels):
    column_config = SCORE_COLUMN_LABELS | column_labels | {
        column: st.column_config.NumberColumn(label, format="percent")
        for column, label in score_columns.items()
    }
    display = display_values(table, feature=FEATURE_LABELS, evaluation_set=EVALUATION_LABELS,
                             label=CLASSIFICATION_LABELS, model=MODEL_LABELS)
    if "configuration" in display:
        display = display.assign(configuration=display["configuration"].map(training_label))
    st.dataframe(display, hide_index=True, column_config=column_config)


def show_result_image(filename, caption, **options):
    try:
        image = localize_report_image(filename, result_path(filename).read_bytes(), **options)
        st.image(image, caption=caption, width="content")
    except (OSError, ValueError, st.errors.StreamlitAPIException):
        st.caption(f"`{filename}` dosyasına erişilemiyor.")


def read_result_summary(filename):
    try:
        summary = json.loads(result_path(filename).read_text(encoding="utf-8"))
        return summary if isinstance(summary, dict) else {}
    except (OSError, ValueError):
        return {}


def report_label(value):
    return isinstance(value, str) and bool(value.strip())


def report_count(value):
    return type(value) is int and value >= 0


def report_score(value):
    return type(value) in (int, float) and 0 <= value <= 1


def report_identity(summary):
    return isinstance(summary, dict) and all(report_label(summary.get(field)) for field in ("model", "configuration"))


def show_experiment_overview(summary, baseline, winner, deployed_model):
    st.subheader("Deneylere genel bakış")
    if deployed_model is None:
        st.caption("Duygu Analizi modeline erişilemiyor · `models/best_model.joblib`")
    else:
        classifier = type(deployed_model.named_steps["classifier"]).__name__
        st.markdown(f"**Duygu Analizi modeli · {classifier}** · `models/best_model.joblib`")

    split_sizes = summary.get("academic_split_sizes")
    splits = ("train", "validation", "test")
    if isinstance(split_sizes, dict) and all(report_count(split_sizes.get(split)) for split in splits):
        sizes = [split_sizes[split] for split in splits]
        for column, label, size in zip(
            st.columns(4), ("Akademik veri kümesi", "Eğitim", "Doğrulama", "Test"), (sum(sizes), *sizes)
        ):
            column.metric(label, f"{size:,}", border=True)
    else:
        st.caption("Akademik veri bölümlerinin büyüklükleri bulunamadı.")

    baseline_column, feature_column, difference_column = st.columns((2, 2, 1))
    if baseline is not None:
        baseline_column.metric("Temel modelin doğrulama Makro F1 değeri", f"{baseline['validation_macro_f1']:.2%}", border=True)
        baseline_column.caption(f"{baseline['model']} · {training_label(baseline['configuration'])}")
    else:
        baseline_column.caption("Temel modelin doğrulama skoru bulunamadı.")
    if winner is not None:
        feature_column.metric("En iyi özellik deneyinin doğrulama Makro F1 değeri", f"{winner['macro_f1']:.2%}", border=True)
        feature_column.caption(f"{winner['model']} · {FEATURE_LABELS.get(winner['feature'], winner['feature'])}")
    else:
        feature_column.caption("Özellik deneyi skorları bulunamadı.")
    if baseline is not None and winner is not None:
        improvement = (winner["macro_f1"] - baseline["validation_macro_f1"]) * 100
        difference_column.metric("Makro F1 farkı", f"{improvement:+.2f} yüzde puan", border=True)
    st.caption(
        "Normalleştirme sonrasında birebir tekrarlar elense de genişletilmiş FSMTSAD veri kümesinde "
        "birbirine çok benzeyen metinler farklı bölümlere düşebilir. Bu olası veri sızıntısı "
        "akademik skorları olduğundan yüksek gösterebilir. "
        "[FSMTSAD veri kümesi notları](https://github.com/kevserbusrazumberoglu/FSMTSAD)"
    )


def show_algorithm_comparison(algorithms):
    st.subheader("Doğrulamada algoritma karşılaştırması")
    if algorithms is None:
        st.info("Kayıtlı algoritma doğrulama skorları bulunamadı.")
    else:
        labels = {"configuration": "Eğitim yapılandırması", "model": "Sınıflandırıcı", "samples": "Yorumlar"}
        overall = algorithms.loc[algorithms["source"].eq("overall")].drop(columns="source")
        if overall.empty:
            st.caption("Genel doğrulama skorları bulunamadı.")
        else:
            st.altair_chart(algorithm_scores(overall), width="stretch")
            show_score_table(overall, METRICS, **labels)
        with st.expander("Kaynağa göre algoritma doğrulama skorları"):
            sources = algorithms.loc[algorithms["source"].ne("overall")]
            show_score_table(sources, METRICS, source="Doğrulama kaynağı", **labels)
    with st.expander("Kayıtlı algoritma karşılaştırma grafiği"):
        configurations = () if algorithms is None else algorithms.loc[algorithms["source"].eq("overall"), "configuration"]
        show_result_image("model_comparison.png", "Akademik doğrulama kümesindeki Makro F1",
                          configurations=configurations)


def show_feature_comparison(features, winner):
    st.subheader("Doğrulamada özellik çıkarımı")
    if features is None:
        st.info("Kayıtlı özellik deneyi doğrulama skorları bulunamadı.")
        return
    st.markdown(
        f"**Doğrulamada en iyi deney · {FEATURE_LABELS.get(winner['feature'], winner['feature'])} + "
        f"{winner['model']} · {winner['macro_f1']:.2%} Makro F1**"
    )
    classifier_picker, metric_picker = st.columns((2, 1))
    classifiers = sorted(features["model"].unique())
    selected = classifier_picker.multiselect("Sınıflandırıcılar", classifiers, default=classifiers,
                                             placeholder="Sınıflandırıcı seçin")
    metrics = list(METRICS)
    metric = metric_picker.selectbox(
        "Matriste gösterilecek ölçüt", metrics, index=metrics.index("macro_f1"), format_func=METRICS.get
    )
    filtered = features.loc[features["model"].isin(selected)]
    if filtered.empty:
        st.info("Özellik deneylerini görmek için bir sınıflandırıcı seçin.")
        return

    matrix = filtered.pivot(index="feature", columns="model", values=metric)
    matrix = matrix.reindex(filtered["feature"].unique()).rename(index=FEATURE_LABELS)
    matrix = matrix.rename_axis(index="Özellik", columns=None)
    st.dataframe(matrix.style.format("{:.2%}", na_rep="—").background_gradient(cmap=MATRIX_PALETTE, axis=None))
    st.caption("Açık renkli hücreler seçilen ölçütte daha yüksek skorları gösterir. Sıralama doğrulama Makro F1 değerine dayanır.")

    ranked = filtered[["rank", "feature", "model", "macro_f1", "feature_count", "training_seconds",
                       "convergence_warning"]].copy()
    ranked["convergence_warning"] = ranked["convergence_warning"].map({True: "Var", False: "Yok"})
    show_score_table(
        ranked, {"macro_f1": METRICS["macro_f1"]},
        rank="Sıra", feature="Özellik", model="Sınıflandırıcı", feature_count="Özellik sayısı",
        training_seconds=st.column_config.NumberColumn("Eğitim süresi", format="%.2f s"),
        convergence_warning="Yakınsama uyarısı",
    )


def show_source_comparison(algorithms, baseline, winner):
    st.subheader("Kaynağa göre doğrulama performansı")
    rows = []
    if algorithms is not None and baseline is not None:
        selected = algorithms.loc[
            algorithms["model"].eq(baseline["model"]) & algorithms["configuration"].eq(baseline["configuration"])
        ]
        source_scores = selected.set_index("source")["macro_f1"]
        if "FSMTSAD" in source_scores or "BilTweetNews" in source_scores:
            rows.append((
                "Temel model", source_scores.get("FSMTSAD", float("nan")),
                source_scores.get("BilTweetNews", float("nan")),
            ))
    if winner is not None:
        rows.append(("En iyi özellik deneyi", winner["fsmtsad_macro_f1"], winner["biltweetnews_macro_f1"]))
    if not rows:
        st.info("Kaynağa göre kayıtlı doğrulama skorları bulunamadı.")
        return
    comparison = pd.DataFrame(rows, columns=["Experiment", "FSMTSAD", "BilTweetNews"])
    comparison["Gap (pp)"] = (comparison["FSMTSAD"] - comparison["BilTweetNews"]) * 100
    show_score_table(
        comparison, {source: f"{source} Makro F1" for source in ("FSMTSAD", "BilTweetNews")},
        **{"Experiment": "Deney", "Gap (pp)": st.column_config.NumberColumn("Fark (yüzde puan)", format="%.2f")},
    )
    st.caption("Fark, FSMTSAD Makro F1 değerinden BilTweetNews Makro F1 değeri çıkarılarak yüzde puan cinsinden hesaplanır.")


def show_academic_test(summary):
    st.subheader("Temel modelin akademik test değerlendirmesi")
    if (not report_identity(summary) or not report_count(summary.get("samples"))
            or not all(report_score(summary.get(key)) for key in METRICS)):
        st.info("Akademik test ölçütleri bulunamadı. Oluşturmak için `python -m src.train` komutunu çalıştırın.")
    else:
        st.markdown(f"**Test edilen temel model · {summary['model']}**")
        st.caption(f"Eğitim verisi · {training_label(summary['configuration'])} | "
                   f"Akademik test yorumu · {summary['samples']:,}")
        for column, (key, label) in zip(st.columns(4), METRICS.items()):
            column.metric(label, f"{summary[key]:.2%}", border=True)

    report, confusion = st.columns(2)
    with report:
        st.subheader("Sınıflandırma raporu")
        report_metrics = {"precision": "Kesinlik", "recall": "Duyarlılık", "f1-score": "F1"}
        table = read_result_table("classification_report.csv", ("label", *report_metrics, "support"))
        if table is None:
            st.caption("Temel modelin test sınıflandırma raporu bulunamadı.")
        else:
            show_score_table(table, report_metrics, label="Etiket", support="Yorumlar")
    with confusion:
        st.subheader("Karışıklık matrisi")
        show_result_image("confusion_matrix.png", "Gerçek etikete göre akademik test tahminleri")


def show_domain_test_details(tests):
    identity = ("evaluation_set", "configuration", "feature", "model")
    with st.expander("Alan uyarlaması test raporları ve karışıklık matrisleri"):
        evaluation = st.selectbox("Alan uyarlaması test kümesi", tests["evaluation_set"].unique(),
                                  format_func=lambda value: EVALUATION_LABELS.get(value, value))
        choices = list(tests.loc[tests["evaluation_set"].eq(evaluation), list(identity[1:])]
                       .itertuples(index=False, name=None))
        selected = st.selectbox("Alan uyarlaması test deneyi", choices, format_func=lambda row: " · ".join(
            (training_label(row[0]), FEATURE_LABELS.get(row[1], row[1]), row[2])
        ))

        report = read_result_table(
            "domain_adaptation/test_classification_reports.csv",
            (*identity, "label", "precision", "recall", "f1-score", "support"),
            unique=(*identity, "label"),
        )
        matrices = read_result_table(
            "domain_adaptation/test_confusion_matrices.csv",
            (*identity, "true_sentiment", "predicted_sentiment", "count"),
            unique=(*identity, "true_sentiment", "predicted_sentiment"),
        )
        def selected_rows(table):
            if table is None:
                return pd.DataFrame()
            return table.loc[table[list(identity)].eq(dict(zip(identity, (evaluation, *selected)))).all(axis=1)]

        left, right = st.columns(2)
        with left:
            report = selected_rows(report)
            if report.empty:
                st.caption("Kayıtlı sınıflandırma raporu bulunamadı.")
            else:
                show_score_table(
                    report[["label", "precision", "recall", "f1-score", "support"]],
                    {"precision": "Kesinlik", "recall": "Duyarlılık", "f1-score": "F1"},
                    label="Etiket", support="Yorumlar",
                )
        with right:
            matrices = selected_rows(matrices)
            if matrices.empty:
                st.caption("Kayıtlı karışıklık matrisi bulunamadı.")
            else:
                matrix = matrices.pivot(
                    index="true_sentiment", columns="predicted_sentiment", values="count"
                )
                st.caption("Karışıklık matrisinde satırlar gerçek etiketleri, sütunlar tahminleri gösterir.")
                matrix = matrix.rename(index=SENTIMENT_LABELS, columns=SENTIMENT_LABELS).rename_axis("Gerçek etiket")
                st.dataframe(matrix.style.background_gradient(cmap=MATRIX_PALETTE, axis=None))


def show_domain_evaluation():
    st.subheader("Futbola özel değerlendirme")
    directory = "domain_adaptation"
    summary = read_result_summary(f"{directory}/summary.json")
    winner = summary.get("winner")
    development, held_out = summary.get("football_development"), summary.get("football_test")
    if (
        not report_identity(winner) or not report_label(winner.get("feature"))
        or not report_score(summary.get("validation_macro_f1"))
        or not all(isinstance(split, dict) and all(report_count(split.get(field)) for field in ("samples", "matches"))
                   for split in (development, held_out))
    ):
        st.info("Futbola özel değerlendirme ölçütleri bulunamadı. Etiketli futbol geliştirme ve test kümelerini "
                "hazırladıktan sonra `python -m src.domain_adaptation` komutunu çalıştırın.")
        return

    st.markdown(
        f"**Futbol doğrulamasında seçilen model · {winner['model']} · "
        f"{FEATURE_LABELS.get(winner['feature'], winner['feature'])} · {training_label(winner['configuration'])}**"
    )
    st.caption(f"Birleştirilmiş kat dışı tahminlerin Makro F1 değeri {summary['validation_macro_f1']:.2%} · "
               "Seçilen model `models/best_domain_model.joblib`")
    validation = read_result_table(f"{directory}/validation_metrics.csv", ("rank", "configuration", *METRICS))
    folds = read_result_table(f"{directory}/validation_folds.csv", ("fold", "held_out_match", *METRICS))
    tests = read_result_table(
        f"{directory}/test_metrics.csv", ("evaluation_set", "configuration", "feature", "model", *METRICS),
        unique=("evaluation_set", "configuration", "feature", "model"),
    )
    comparisons = read_result_table(
        f"{directory}/adaptation_comparison.csv",
        ("evaluation_set", "academic_macro_f1", "adapted_macro_f1", "macro_f1_gain_pp"),
    )
    labels = {
        "configuration": "Eğitim verisi", "feature": "Özellik çıkarımı", "model": "Sınıflandırıcı",
        "samples": "Yorumlar", "selected": "Doğrulamada seçildi", "evaluation_set": "Değerlendirme kümesi",
        "support_negative": "Olumsuz örnek sayısı", "support_neutral": "Nötr örnek sayısı", "support_positive": "Olumlu örnek sayısı",
    }

    st.markdown("### Futbol geliştirme kümesinde doğrulama")
    st.caption(f"{development['matches']} maçtan {development['samples']:,} yorum. "
               "Her katta bir maç doğrulama için ayrılır.")
    if validation is None:
        st.caption("Kayıtlı futbol doğrulama ölçütleri bulunamadı.")
    else:
        show_score_table(validation, METRICS, rank="Sıra", **labels)
    if folds is not None:
        with st.expander("Maça göre doğrulama skorları ve sınıf örnek sayıları"):
            show_score_table(folds, METRICS, held_out_match="Ayrılan maçın kimliği", **labels)

    st.markdown("### Bağımsız test sonuçları")
    st.caption(f"Futbol testi · {held_out['matches']} maçtan {held_out['samples']:,} yorum. "
               "Seçilen yapılandırmanın sabit akademik test kümesindeki sonucu da raporlanır.")
    if tests is not None:
        show_score_table(tests, METRICS, **labels)
        show_domain_test_details(tests)
    else:
        st.caption("Kayıtlı alan uyarlaması test ölçütleri bulunamadı.")

    if comparisons is not None:
        st.markdown("**Eşleştirilmiş uyarlama karşılaştırmaları**")
        st.caption("Makro F1 kazanımı, uyarlanmış modelin skorundan yalnızca akademik verilerle eğitilen modelin skoru çıkarılarak yüzde puan cinsinden hesaplanır.")
        show_score_table(
            comparisons, {"academic_macro_f1": "Yalnızca akademik veri ile Makro F1", "adapted_macro_f1": "Uyarlama sonrası Makro F1"},
            macro_f1_gain_pp=st.column_config.NumberColumn("Kazanım (yüzde puan)", format="%.2f"), **labels,
        )


def model_performance(deployed_model):
    summary = read_result_summary("test_metrics.json")
    algorithms = read_result_table(
        "metrics.csv", ("configuration", "model", "source", "samples", *METRICS),
        unique=("configuration", "model", "source"),
    )
    features = read_result_table("feature_comparison.csv", (
        "rank", "feature", "model", "feature_count", "training_seconds", "convergence_warning",
        *METRICS, "fsmtsad_macro_f1", "biltweetnews_macro_f1",
    ), unique=("feature", "model"))
    baseline = (
        summary if report_identity(summary) and report_score(summary.get("validation_macro_f1")) else None
    )
    if baseline is None and algorithms is not None:
        overall = algorithms.loc[algorithms["source"].eq("overall")]
        if not overall.empty:
            baseline = overall.loc[overall["macro_f1"].idxmax()].rename({"macro_f1": "validation_macro_f1"})
    winner = None
    if features is not None:
        features = features.sort_values("rank")
        winner = features.loc[features["macro_f1"].idxmax()]

    show_experiment_overview(summary, baseline, winner, deployed_model)
    show_algorithm_comparison(algorithms)
    show_feature_comparison(features, winner)
    show_source_comparison(algorithms, baseline, winner)
    st.divider()
    show_academic_test(summary)
    st.divider()
    show_domain_evaluation()


def valid_error_summary(summary):
    models, outcomes = summary.get("models"), summary.get("outcomes")
    return (
        report_count(summary.get("samples"))
        and isinstance(models, dict) and bool(models)
        and all(
            report_label(name) and isinstance(values, dict) and report_label(values.get("artifact"))
            and all(report_score(values.get(metric)) for metric in METRICS)
            for name, values in models.items()
        )
        and isinstance(outcomes, dict) and bool(outcomes)
        and all(report_label(name) and report_count(count) for name, count in outcomes.items())
    )


def show_error_summary(summary):
    st.caption(f"İki model de aynı {summary['samples']:,} etiketli yorum üzerinde değerlendirildi.")
    model_scores = pd.DataFrame([
        {"model": name, **values} for name, values in summary["models"].items()
    ]).rename(columns={"artifact": "Kayıtlı işlem hattı"})
    show_score_table(model_scores, METRICS)
    for column, (outcome, count) in zip(st.columns(4), summary["outcomes"].items()):
        column.metric(OUTCOME_LABELS.get(outcome, outcome), f"{count:,}", border=True)
    st.altair_chart(error_outcomes(summary["outcomes"]), width="stretch")


def show_error_confusions():
    st.subheader("Karışıklık matrisleri")
    fields = ("model", "true_sentiment", "predicted_sentiment", "count")
    matrices = read_result_table("error_analysis/confusion_matrices.csv", fields, unique=fields[:-1])
    if matrices is None:
        st.caption("Kayıtlı karışıklık matrisleri bulunamadı.")
    else:
        for column, (name, part) in zip(st.columns(2), matrices.groupby("model", sort=False)):
            matrix = part.pivot(index="true_sentiment", columns="predicted_sentiment", values="count")
            matrix = matrix.rename(index=SENTIMENT_LABELS, columns=SENTIMENT_LABELS).rename_axis("Gerçek etiket")
            column.markdown(f"**{MODEL_LABELS.get(name, name)}**")
            column.dataframe(matrix.style.background_gradient(cmap=MATRIX_PALETTE, axis=None,
                                                             vmin=0, vmax=matrices["count"].max()))
        st.caption("Satırlar gerçek etiketleri, sütunlar model tahminlerini gösterir.")

    pairs = read_result_table("error_analysis/confusion_pairs.csv", fields)
    if pairs is not None:
        st.markdown("**En sık karıştırılan etiket çiftleri**")
        top = pairs.sort_values("count", ascending=False, kind="stable").groupby("model").head(3)
        display = display_values(top, model=MODEL_LABELS, true_sentiment=SENTIMENT_LABELS,
                                predicted_sentiment=SENTIMENT_LABELS)
        st.dataframe(display, hide_index=True, column_config={
            "model": "Model", "true_sentiment": "Gerçek etiket", "predicted_sentiment": "Tahmin edilen etiket",
            "count": "Hata sayısı",
        })


def show_error_breakdown(filename, group, label):
    rates = {"baseline_error_rate": "Temel modelin hata oranı", "hybrid_error_rate": "Hibrit modelin hata oranı"}
    table = read_result_table(f"error_analysis/{filename}", (group, "samples", *rates))
    if table is None:
        st.caption(f"Sonuç bulunamadı · {label}")
        return
    if group == "negation_heuristic":
        table[group] = table[group].map({True: "Listedeki belirteçlerden biri bulundu", False: "Listedeki belirteçlerden hiçbiri bulunmadı"})
    show_score_table(
        table, rates, **{group: label}, samples="Yorumlar",
        baseline_errors="Temel modelin hata sayısı", hybrid_errors="Hibrit modelin hata sayısı",
    )


def show_prediction_explorer():
    st.subheader("Tahmin ve hata inceleme")
    columns = (
        "text", "source", "true_sentiment", "baseline_prediction", "hybrid_prediction",
        "baseline_correct", "hybrid_correct", "token_count", "comparison_outcome", "negation_heuristic",
    )
    predictions = read_result_table(
        "error_analysis/predictions.csv", columns, keep_default_na=False, dtype={"text": str},
    )
    if predictions is None:
        st.caption("Kayıtlı tahminler bulunamadı.")
        return

    filtered = predictions
    source, sentiment, comparison, search = st.columns((1, 1, 2, 2))
    for picker, field, label, formatter in (
        (source, "source", "Doğrulama kaynağı", source_label),
        (sentiment, "true_sentiment", "Gerçek duygu", lambda value: SENTIMENT_LABELS.get(value, value)),
        (comparison, "comparison_outcome", "Karşılaştırma sonucu", lambda value: OUTCOME_LABELS.get(value, value)),
    ):
        selected = picker.multiselect(label, sorted(predictions[field].unique()), format_func=formatter,
                                      key=f"error_filter_{field}", placeholder="Seçenekleri belirleyin")
        if selected:
            filtered = filtered[filtered[field].isin(selected)]
    query = search.text_input("Doğrulama metninde ara").strip()
    if query:
        filtered = filtered[filtered["text"].str.contains(query, case=False, regex=False)]
    if filtered.empty:
        st.info("Filtrelere uyan kayıtlı tahmin bulunamadı.")
        return

    st.caption(f"Filtrelere uyan {len(filtered):,} tahmin")
    labels = {
        "text": st.column_config.TextColumn("Metin", width="large"),
        "source": "Kaynak", "true_sentiment": "Gerçek duygu", "baseline_prediction": "Temel model",
        "hybrid_prediction": "Hibrit model", "baseline_correct": "Temel model doğru", "hybrid_correct": "Hibrit model doğru",
        "token_count": "Metin birimi sayısı", "comparison_outcome": "Sonuç", "negation_heuristic": "Olumsuzluk belirteci",
        "token_length_group": "Metin uzunluğu grubu",
    }
    sentiment_columns = ("true_sentiment", "baseline_prediction", "hybrid_prediction")
    display = display_values(filtered, comparison_outcome=OUTCOME_LABELS)
    st.dataframe(style_sentiments(display, *sentiment_columns), hide_index=True, column_config=labels)
    st.download_button(
        "Filtrelenen Hata Raporunu CSV Olarak İndir", filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="validation_predictions.csv", mime="text/csv", on_click="ignore",
    )
    for outcome, title in (
        ("Hybrid improved", "Hibrit modelin düzelttiği örnekler"),
        ("Hybrid regressed", "Hibrit modelin hata yaptığı örnekler"),
    ):
        with st.expander(title):
            selected = filtered.loc[filtered["comparison_outcome"].eq(outcome)].head(5)
            if selected.empty:
                st.caption("Filtrelere uyan örnek bulunamadı.")
            else:
                st.dataframe(style_sentiments(selected[list(columns[:5])], *sentiment_columns),
                             hide_index=True, column_config=labels)


def error_analysis():
    st.subheader("Akademik doğrulama hata analizi")
    summary = read_result_summary("error_analysis/summary.json")
    if not valid_error_summary(summary):
        st.info("Kayıtlı doğrulama hata raporları bulunamadı. `python -m src.error_analysis` komutunu çalıştırın.")
    else:
        show_error_summary(summary)
        show_error_confusions()
        st.subheader("Kaynağa ve metin uzunluğuna göre hata oranları")
        source, length = st.columns(2)
        with source:
            show_error_breakdown("by_source.csv", "source", "Doğrulama kaynağı")
        with length:
            show_error_breakdown("by_length.csv", "token_length_group", "Metin birimi sayısı")

        st.subheader("Türkçede olumsuzluk · sezgisel alt küme")
        st.caption(
            "Bu gruplama, listedeki Türkçe metin birimleriyle birebir eşleşmeye dayanır. "
            "Tek tek hataları dilbilimsel açıdan yorumlamak için elle inceleme gerekir."
        )
        with st.expander("Kullanılan olumsuzluk belirteçleri"):
            markers = summary.get("negation_markers")
            if isinstance(markers, list) and all(report_label(marker) for marker in markers):
                st.write(", ".join(markers))
            else:
                st.caption("Kayıtlı olumsuzluk belirteçleri bulunamadı.")
        show_error_breakdown("by_negation.csv", "negation_heuristic", "Sezgisel grup")
        show_prediction_explorer()

    st.subheader("Elle etiketlenmiş dilsel zorluk örnekleri")
    challenge = read_result_summary("error_analysis/challenge/summary.json")
    if valid_error_summary(challenge):
        show_error_summary(challenge)
        show_error_breakdown("challenge/by_category.csv", "category", "Zorluk kategorisi")
    else:
        st.info(
            "Dilsel zorluk değerlendirmesine ait sonuç bulunamadı. Etiketli bir CSV dosyasını yerelde "
            "değerlendirmek için `python -m src.error_analysis --challenge /path/to/challenge.csv` komutunu kullanın."
        )


@st.cache_resource(show_spinner=False)
def load_explainer(path, revision):
    return LinearExplainer(load_model(path, revision))


def feature_display(table):
    display = table.copy()
    character = display["feature_type"].eq("Character")
    display.loc[character, "feature"] = display.loc[character, "feature"].str.replace(" ", "␠")
    return display_values(display, feature_type=FEATURE_TYPES)


def show_feature_weights(explainer, sentiment, feature_type, top_n):
    positive, negative = explainer.strongest_coefficients(sentiment, feature_type, top_n)
    st.caption("Sınıf ağırlıkları, eğitilmiş modeldeki ilişkileri gösterir. ␠ işareti karakter özelliklerindeki boşluğu belirtir.")
    chart = signed_features(feature_display(pd.concat([positive, negative])), "coefficient",
                            f"{SENTIMENT_LABELS[sentiment]} sınıfının katsayısı", ("Pozitif ağırlık", "Negatif ağırlık"))
    if chart is not None:
        st.altair_chart(chart, width="stretch")
    with st.expander("Katsayı değerleri"):
        for column, title, weights in zip(st.columns(2), (
            "En yüksek pozitif ağırlıklar", "En düşük negatif ağırlıklar",
        ), (positive, negative)):
            column.markdown(f"**{title}**")
            column.dataframe(
                feature_display(weights)[["feature", "feature_type", "coefficient"]], hide_index=True,
                column_config={"feature": "Özellik", "feature_type": "Tür",
                               "coefficient": st.column_config.NumberColumn("Katsayı", format="%.5f")},
            )


def select_explanation_text():
    fields = ("text", "source", "true_sentiment", "baseline_prediction", "hybrid_prediction", "comparison_outcome")
    report = read_result_table("error_analysis/predictions.csv", fields, keep_default_na=False, dtype={"text": str})
    if report is not None:
        errors = report.loc[report["comparison_outcome"].ne("Both correct")]
        if not errors.empty:
            sources = {"Write a comment": "Yorum yaz", "Validation error example": "Doğrulama hata örneği"}
            source = st.radio("Yorum kaynağı", tuple(sources), format_func=sources.get, horizontal=True)
            if source == "Validation error example":
                outcome = st.selectbox("Doğrulamadaki hata sonucu", sorted(errors["comparison_outcome"].unique()),
                                       format_func=lambda value: OUTCOME_LABELS.get(value, value))
                examples = errors.loc[errors["comparison_outcome"].eq(outcome)]
                selected = st.selectbox(
                    "Doğrulama yorumu", examples.index,
                    format_func=lambda index: f"{examples.at[index, 'source']} · "
                    + " ".join(examples.at[index, "text"].split())[:100],
                )
                example = examples.loc[selected]
                true_label, baseline_label, hybrid_label = [
                    SENTIMENT_LABELS.get(example[column], example[column])
                    for column in ("true_sentiment", "baseline_prediction", "hybrid_prediction")
                ]
                st.caption(
                    f"Gerçek etiket · {true_label} | Temel modelin kayıtlı tahmini · {baseline_label} | "
                    f"Hibrit modelin kayıtlı tahmini · {hybrid_label}"
                )
                st.text(example["text"])
                return example["text"]
    else:
        st.caption("Kayıtlı doğrulama örnekleri bulunamadı. Oluşturmak için `python -m src.error_analysis` komutunu çalıştırın.")
    return st.text_area("Açıklanacak yorum", placeholder="Türkçe bir yorum yazın")


def show_local_explanation(result, feature_type):
    prediction = result.prediction
    st.markdown(
        f"**Tahmin · :{SENTIMENT_COLORS[prediction]}[{SENTIMENT_LABELS[prediction]}]** "
        f"· İkinci sıradaki sınıf · {SENTIMENT_LABELS[result.runner_up]}"
    )
    st.caption("LinearSVC'nin ham karar skorları olasılık olarak kalibre edilmemiştir. "
               "Karar farkı, tahmin edilen sınıfın skorundan ikinci sıradaki sınıfın skoru çıkarılarak bulunur.")
    scores = result.scores.rename(index=SENTIMENT_LABELS).rename_axis("Duygu").reset_index()
    st.dataframe(scores, hide_index=True, column_config={
        "decision_score": st.column_config.NumberColumn("Ham karar skoru", format="%.8f"),
    })
    features, intercept, margin = st.columns(3)
    features.metric("Özellik katkılarının toplamı", f"{result.feature_sum:.8f}", border=True)
    intercept.metric("Sabit terim farkı", f"{result.intercept_difference:.8f}", border=True)
    margin.metric("Karar farkı", f"{result.decision_margin:.8f}", border=True)
    error = abs(result.reconstructed_margin - result.decision_margin)
    st.caption(
        f"Yeniden hesaplanan karar farkı {result.reconstructed_margin:.8f} · Mutlak hata {error:.2e}. "
        "Her özelliğin katkısı, TF-IDF değeri ile katsayı farkının çarpımıdır."
    )

    rows = result.contributions
    if feature_type != "All":
        rows = rows.loc[rows["feature_type"].eq(feature_type)]
    strongest = pd.concat([
        rows.loc[rows["contribution"].gt(0)].nlargest(8, "contribution"),
        rows.loc[rows["contribution"].lt(0)].nsmallest(8, "contribution"),
    ])
    chart = signed_features(feature_display(strongest), "contribution", "Karar farkına katkı",
                            ("Tahmini destekler", "İkinci sıradaki sınıfı destekler"))
    if chart is not None:
        st.altair_chart(chart, width="stretch")
    else:
        st.caption("Seçilen özellik türünde sıfırdan farklı katkı yok.")
    if not rows.empty:
        with st.expander("Etkin özelliklerin katkıları"):
            st.dataframe(feature_display(rows)[[
                "feature", "feature_type", "feature_value", "coefficient_difference", "contribution",
            ]], hide_index=True, column_config={
                "feature": "Özellik", "feature_type": "Tür", "feature_value": "TF-IDF değeri",
                "coefficient_difference": "Katsayı farkı", "contribution": "Katkı",
            })


def show_explanation_comparison(explanations):
    st.subheader("Aynı yorum için model karşılaştırması")
    if len(explanations) < 2:
        st.caption("Yan yana açıklama için iki kayıtlı model de gereklidir.")
        return
    st.caption("Katkılar her modelin kendi ikinci sıradaki sınıfına göre hesaplanır.")
    for column, (name, result) in zip(st.columns(2), explanations.items()):
        column.markdown(f"**{MODEL_LABELS[name.lower()]} · "
                        f"{SENTIMENT_LABELS[result.prediction]} ile {SENTIMENT_LABELS[result.runner_up]}**")
        column.caption(f"Karar farkı {result.decision_margin:.6f} · {len(result.contributions):,} etkin özellik")
        rows = result.contributions
        top = rows.loc[rows["contribution"].abs().nlargest(5).index]
        column.dataframe(feature_display(top)[["feature", "feature_type", "contribution"]], hide_index=True,
                         column_config={"feature": "Özellik", "feature_type": "Tür", "contribution": "Katkı"})


def model_explainability():
    explainers = {}
    for label, filename in MODEL_FILES.items():
        path = MODEL_DIR / filename
        try:
            explainers[label] = load_explainer(path, file_stamp(path))
        except FileNotFoundError:
            st.caption(f"{MODEL_LABELS[label.lower()]} bulunamadı · `models/{filename}`")
        except Exception as exc:
            detail = EXPLAINER_ERRORS.get(str(exc), "Model dosyasını ve yerel ortamı kontrol edin.")
            st.warning(f"Model incelenemedi · {MODEL_LABELS[label.lower()]}. {detail}")
    if not explainers:
        st.info("Açıklamaları görmek için kayıtlı LinearSVC işlem hatlarını `models/` klasörüne ekleyin.")
        return

    st.subheader("Genel özellik ağırlıkları")
    model_picker, class_picker, type_picker, count_picker = st.columns(4)
    selected = model_picker.selectbox("Açıklanacak model", list(explainers),
                                      format_func=lambda name: MODEL_LABELS[name.lower()])
    explainer = explainers[selected]
    types = ["All", *explainer.features["feature_type"].unique()]
    sentiment = class_picker.selectbox("Duygu sınıfı", explainer.classes, format_func=SENTIMENT_LABELS.get)
    feature_type = type_picker.selectbox("Genel özellik türü", types, format_func=FEATURE_TYPES.get)
    top_n = count_picker.slider("Pozitif ve negatif özellik sayısı (her biri)", min_value=1, max_value=30, value=10)
    show_feature_weights(explainer, sentiment, None if feature_type == "All" else feature_type, top_n)

    st.subheader("Yoruma özel karar açıklaması")
    comment = select_explanation_text()
    if not comment.strip():
        return
    if not preprocess_text(comment):
        st.info("Ön işlemeden sonra analiz edilebilir metin içeren bir yorum yazın.")
        return
    explanations = {}
    for name, candidate in explainers.items():
        try:
            explanations[name] = candidate.explain(comment)
        except ValueError as exc:
            detail = EXPLAINER_ERRORS.get(str(exc), "Modelin karar açıklaması hesaplanamadı.")
            st.warning(f"Açıklama oluşturulamadı · {MODEL_LABELS[name.lower()]}. {detail}")
    if selected in explanations:
        local_type = st.selectbox("Yoruma özel özellik türü", types, format_func=FEATURE_TYPES.get)
        show_local_explanation(explanations[selected], local_type)
    show_explanation_comparison(explanations)


def main():
    st.set_page_config(page_title="Beşiktaş Duygu Analizi", layout="wide")
    model_message = "Duygu analizi modeli bulunamadı. Oluşturmak için `python -m src.train` komutunu çalıştırın."
    revision = None
    try:
        revision = file_stamp(MODEL_PATH)
        model = load_model(MODEL_PATH, revision)
    except FileNotFoundError:
        model = None
    except Exception:
        model = None
        model_message = "Kayıtlı model yüklenemedi. Yerel ortamı ve model dosyasını kontrol edin."
    if revision != st.session_state.get("prediction_model_revision"):
        for key in ("single_prediction", "batch_predictions"):
            st.session_state.pop(key, None)
        st.session_state["prediction_model_revision"] = revision

    title, status = st.columns((3, 1), gap="large", vertical_alignment="center")
    title.title("Beşiktaş Duygu Analizi")
    title.caption("Türkçe futbol yorumları, maç eğilimleri ve model değerlendirmesi")
    with status.container(border=True):
        st.caption("Duygu Analizi modeli")
        if model is None:
            st.markdown("**Kullanılamıyor**")
        else:
            st.markdown(f"**{type(model.named_steps['classifier']).__name__}**")
            st.caption(MODEL_PATH.name)

    analysis, matches, performance, errors, explainability = st.tabs(
        ("Duygu Analizi", "Maç Panosu", "Model Performansı", "Hata Analizi", "Model Açıklanabilirliği")
    )
    with analysis:
        st.caption("Tek bir Türkçe yorumun duygusunu tahmin edin veya yorumları toplu olarak analiz edin.")
        if model is None:
            st.warning(model_message)
        else:
            single, batch = st.columns(2, gap="medium")
            with single.container(border=True):
                single_comment(model)
            with batch.container(border=True):
                predictions = batch_comments(model)
            if predictions is not None:
                show_batch_results(*predictions)
    with matches:
        st.caption("Tamamlanan maçları ve yorum bulunan maçlardaki duygu dağılımını inceleyin.")
        match_dashboard(match_prediction_model(model), model_message)
    with performance:
        st.caption("Doğrulama deneylerini, kullanımdaki modeli ve bağımsız test sonuçlarını inceleyin.")
        warn_mismatched_reports("baseline", "features", "domain")
        model_performance(model)
    with errors:
        st.caption("Temel modelin ve hibrit modelin aynı doğrulama yorumlarına verdiği tahminleri karşılaştırın.")
        warn_mismatched_reports("errors", "challenge")
        error_analysis()
    with explainability:
        st.caption("Eğitilmiş modelin özellik ağırlıklarını ve bir yorumun karar farkını hangi özelliklerin etkilediğini inceleyin.")
        model_explainability()


if __name__ == "__main__":
    main()
