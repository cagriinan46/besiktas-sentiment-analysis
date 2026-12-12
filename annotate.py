"""Collect and manually label local Beşiktaş match comments."""

import csv
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from src.import_match_comments import import_texts
from src.label_comments import LABEL_KEYS, RAW_FIELDS, index_by_id, read_annotations, read_comments, save_annotation
from src.prepare_matches import MATCH_FIELDS


DATA_DIR = Path(__file__).resolve().parent / "data"
PAGE_TITLE = "Beşiktaş Yorum Etiketleme"
SENTIMENTS = tuple(LABEL_KEYS.values())
SENTIMENT_LABELS = {"positive": "Olumlu", "negative": "Olumsuz", "neutral": "Nötr"}
COLLECTION_METHODS = {"Manual collection": "Elle toplama", "Voluntary submission": "Gönüllü gönderim"}
SOURCE_LABELS = {**COLLECTION_METHODS, "local": "Yerel"}
DATA_ERROR_MESSAGES = (
    (
        r"Match IDs must be present and unique\.",
        "Her maçın benzersiz bir kimliği olmalı.",
    ),
    (r"(.+\.csv) must have columns (.+)", "{0} dosyasındaki sütunlar {1} olmalı."),
    (
        r"(.+\.csv) has an incomplete or extra field at line (\d+)",
        "{0} dosyasının {1}. satırında eksik veya fazla alan var.",
    ),
    (
        r"(.+\.csv) has a missing or duplicate comment_id: (.+)",
        "{0} dosyasında eksik veya yinelenen bir yorum kimliği (comment_id) var ({1}).",
    ),
    (r"(.+\.csv) contains an invalid sentiment label", "{0} dosyasında geçersiz bir duygu etiketi var."),
    (r"Sentiment must be positive, negative, or neutral\.", "Duygu etiketi Olumlu, Olumsuz veya Nötr olmalı."),
    (r"Comment source must contain text\.", "Kaynak bilgisi boş bırakılamaz."),
    (
        r"Run prepare_matches\.py to create data/matches\.csv first\.",
        "Önce `python -m src.prepare_matches` komutuyla `data/matches.csv` dosyasını oluşturun.",
    ),
    (
        r"Expected one match for (.+) in data/matches\.csv\.",
        "`data/matches.csv` dosyasında {0} kimliğine sahip tek bir maç bulunmalı.",
    ),
    (
        r"Comment ID (.+) is already in use for a different comment\.",
        "{0} yorum kimliği farklı bir yorum için zaten kullanılıyor.",
    ),
)


def data_error_message(error):
    if isinstance(error, OSError):
        return f"Dosya erişiminde hata oluştu ({error.filename})." if error.filename else "Dosya erişiminde hata oluştu."
    if isinstance(error, UnicodeError):
        return "Veriler UTF-8 kodlamasıyla işlenemedi."
    if isinstance(error, csv.Error):
        return "Veri dosyasındaki CSV biçimi geçersiz."
    for pattern, message in DATA_ERROR_MESSAGES:
        matched = re.fullmatch(pattern, str(error))
        if matched:
            return message.format(*matched.groups())
    return "Etiketleme verilerinde geçersiz bir değer var."


def show_progress(matches, raw, labeled, match_id):
    selected = [key for key, row in raw.items() if row["match_id"] == match_id]
    counts = Counter(labeled[key]["sentiment"] for key in selected if key in labeled)
    count = sum(counts.values())
    st.progress(
        count / len(selected) if selected else 0.0,
        text=f"Bu maçta {len(selected)} yorumdan {count} tanesi etiketlendi.",
    )
    for column, label in zip(st.columns(3), SENTIMENTS):
        column.metric(SENTIMENT_LABELS[label], counts[label])

    with st.expander("Maç bazında ilerleme"):
        collected = Counter(row["match_id"] for row in raw.values())
        annotated = Counter(raw[key]["match_id"] for key in labeled if key in raw)
        st.dataframe(pd.DataFrame([
            {
                "Maç": f"{match['match_date']} · {match['opponent']}",
                "Toplanan": collected[key], "Etiketlenen": annotated[key], "Hedef": 50,
            }
            for key, match in matches.items()
        ]), hide_index=True)


def collect_comments(match_id):
    with st.form("import_comments"):
        method = st.selectbox("Toplama yöntemi", tuple(COLLECTION_METHODS), format_func=COLLECTION_METHODS.get)
        provenance = st.text_input("Kaynak bilgisi", help="Kaynak URL’sini veya anonim gönderim grubu kimliğini girin.")
        comments = st.text_area("Yorumlar", placeholder="Her satıra gerçek bir Türkçe yorum yapıştırın")
        submitted = st.form_submit_button("Yorumları İçe Aktar")
    if not submitted:
        return
    if not provenance.strip() or not comments.strip():
        st.warning("Kaynak bilgisini ve en az bir yorum girin.")
        return
    added, duplicates = import_texts(
        match_id, f"{method} | {provenance.strip()}", comments.splitlines(), data_dir=DATA_DIR
    )
    st.session_state["notice"] = f"{added} yorum içe aktarıldı. {duplicates} yinelenen yorum atlandı."
    st.rerun()


def annotate_next(rows, labeled):
    skipped = st.session_state.setdefault("skipped", set())
    pending = [key for key in rows if key not in labeled]
    available = [key for key in pending if key not in skipped]
    if not available:
        if pending:
            st.info("Kalan yorumlar bu oturumda atlandı.")
            if st.button("Atlanan Yorumlara Dön"):
                skipped.difference_update(pending)
                st.rerun()
        else:
            st.info("Bu maç için etiketlenecek yorum kalmadı. Daha fazla yorum için içe aktarma sekmesini kullanın.")
        return

    key = available[0]
    row = rows[key]
    st.text(row["text"])
    method, separator, provenance = row["source"].partition(" | ")
    st.caption(f"{SOURCE_LABELS.get(method, method)}{separator}{provenance}")
    for column, label in zip(st.columns(4), (*SENTIMENTS, "skip")):
        if column.button(SENTIMENT_LABELS.get(label, "Atla"), key=f"annotate_{key}_{label}"):
            if label == "skip":
                skipped.add(key)
            elif save_annotation(DATA_DIR, row, label):
                st.session_state["notice"] = f"{SENTIMENT_LABELS[label]} etiketi kaydedildi."
            else:
                st.session_state["notice"] = "Bu yorum zaten etiketlendi. Etiketi Gözden Geçir sekmesinden düzeltebilirsiniz."
            st.rerun()


def review_annotations(rows, labeled):
    reviewed = [key for key in rows if key in labeled]
    if not reviewed:
        st.info("Bu maçın kaydedilen etiketleri burada görünecek.")
        return
    key = st.selectbox(
        "Etiketlenmiş yorum", reviewed,
        format_func=lambda identifier: f"{' '.join(rows[identifier]['text'].split())[:85]} · {identifier[-8:]}",
    )
    row = rows[key]
    current = labeled[key]["sentiment"]
    st.text(row["text"])
    st.caption(f"Kaydedilen etiket · {SENTIMENT_LABELS[current]}")
    with st.form(f"review_{key}_{current}"):
        updated = st.radio("Düzeltilmiş duygu etiketi", SENTIMENTS, index=SENTIMENTS.index(current),
                           format_func=SENTIMENT_LABELS.get)
        submitted = st.form_submit_button("Düzeltmeyi Kaydet")
    if submitted:
        if save_annotation(DATA_DIR, row, updated, expected_sentiment=current):
            st.session_state["notice"] = f"{SENTIMENT_LABELS[updated]} etiketi kaydedildi."
        else:
            st.session_state["notice"] = "Siz yorumu incelerken etiket değişti. Güncel etiketi kontrol edin."
        st.rerun()


def main():
    st.set_page_config(page_title=PAGE_TITLE)
    st.title(PAGE_TITLE)
    try:
        match_rows = read_comments(DATA_DIR / "matches.csv", MATCH_FIELDS)
        matches = {row["match_id"]: row for row in match_rows}
        if "" in matches or len(matches) != len(match_rows):
            raise ValueError("Match IDs must be present and unique.")
        path = DATA_DIR / "raw_comments.csv"
        raw = index_by_id(
            [row for row in read_comments(path, RAW_FIELDS) if row["text"].strip()] if path.exists() else [],
            path.name,
        )
        labeled = read_annotations(DATA_DIR)
    except FileNotFoundError:
        st.info("Maç bilgilerini oluşturmak için `python -m src.prepare_matches` komutunu çalıştırın.")
        return
    except (OSError, ValueError, csv.Error) as exc:
        st.error(f"Etiketleme verileri okunamadı. {data_error_message(exc)}")
        return
    if not matches:
        st.info("Etiketleme için tamamlanmış maç bulunamadı.")
        return
    restored_notice = st.session_state.pop("notice", None)
    if restored_notice:
        st.info(restored_notice)
    match_id = st.selectbox(
        "Maç", list(matches),
        format_func=lambda key: f"{matches[key]['match_date']} · {matches[key]['opponent']}",
    )
    selected = {key: row for key, row in raw.items() if row["match_id"] == match_id}
    show_progress(matches, raw, labeled, match_id)
    collection, labeling, review = st.tabs(
        ("Yorumları İçe Aktar", "Etiketle", "Gözden Geçir"),
        key="annotation_tab",
        on_change="rerun",
    )
    try:
        with collection:
            collect_comments(match_id)
        with labeling:
            annotate_next(selected, labeled)
        with review:
            review_annotations(selected, labeled)
    except (OSError, ValueError, csv.Error) as exc:
        st.error(f"Değişiklikler kaydedilemedi. {data_error_message(exc)}")


if __name__ == "__main__":
    main()
