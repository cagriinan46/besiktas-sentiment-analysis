"""Prepare and import comments from public match videos and local exports."""

import argparse
import csv
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from functools import partial
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urljoin, urlsplit

from src.import_match_comments import import_texts
from src.label_comments import DATA_DIR, RAW_FIELDS, comment_lock, read_comments, write_comments
from src.prepare_matches import MATCH_FIELDS
from src.preprocess import preprocess_text


VIDEO_FIELDS = (
    "match_id", "video_id", "video_url", "title", "channel", "kind", "verification_url", "permission_reference",
)
REVIEW_FIELDS = ("match_id", "video_id", "comment_id", "text", "decision", "reason")
RUN_FIELDS = ("match_id", "video_id", "status", "new_comments")
COUNT_FIELDS = ("raw", "duplicate", "empty", "excluded", "pending", "eligible", "imported")
DECISIONS = {"bekliyor": "pending", "kabul": "eligible", "hariç": "excluded"}
WATCH_URL = "https://www.youtube.com/watch?v={}"
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
COMMENT_ID = re.compile(r"[A-Za-z0-9_.-]{1,200}")
PLAYABILITY = re.compile(r'"playabilityStatus"\s*:\s*\{\s*"status"\s*:\s*"([A-Z_]+)"')
IDENTIFIERS = re.compile(
    r"\b[\w.+-]+@[\w.-]+\.\w{2,}\b|(?<![\w@])@[\w.-]*\w"
    r"|(?:https?://|www\.)[^\s<>()]*[^\s<>().,!?;:]"
    r"|(?<!\w)(?:\+?90[ .-]?)?\(?0?5\d{2}\)?[ .-]?\d{3}[ .-]?\d{2}[ .-]?\d{2}(?!\w)",
    re.IGNORECASE,
)


def open_store(directory):
    database = directory / "comments.sqlite3"
    database.touch(mode=0o600, exist_ok=True)
    store = sqlite3.connect(database)
    store.row_factory = sqlite3.Row
    store.execute("""CREATE TABLE IF NOT EXISTS comments (
        comment_id TEXT PRIMARY KEY, match_id TEXT NOT NULL, video_id TEXT NOT NULL, text TEXT NOT NULL
    )""")
    return store


def load_sources(path, matches):
    sources = {}
    for row in read_comments(path, VIDEO_FIELDS):
        video = row["video_id"]
        if (not VIDEO_ID.fullmatch(video) or row["video_url"] != WATCH_URL.format(video)
                or row["match_id"] not in matches or not row["title"].strip()
                or not row["channel"].strip() or not row["verification_url"].startswith("https://")):
            raise ValueError(f"Video eşleştirmesi geçersiz · {video}")
        if video in sources:
            raise ValueError(f"Yinelenen video kimliği · {video}")
        sources[video] = row
    return sources


class CollectionUnavailable(RuntimeError):
    """The public comment route failed or was restricted for this video."""


class PauseCollection(CollectionUnavailable):
    """The server asked the client to stop sending requests."""


def validate_response(response, *args, **kwargs):
    status = response.status_code
    if status == 429 or status == 503 and response.headers.get("Retry-After"):
        raise PauseCollection(f"HTTP {status} · sunucu isteklerin durdurulmasını istedi")
    if 300 <= status < 400:
        location = urlsplit(urljoin(response.url, response.headers.get("Location", "")))
        if location.path.startswith("/sorry/") or location.hostname == "sorry.google.com":
            raise PauseCollection(f"HTTP {status} · YouTube trafik doğrulaması istedi")
        raise CollectionUnavailable(f"HTTP {status} · yönlendirme ({location.hostname}{location.path})")
    if status >= 400:
        raise CollectionUnavailable(f"HTTP {status}")
    if response.request.method == "GET":
        if 'id="captcha-form"' in response.text or 'id="challenge-form"' in response.text:
            raise PauseCollection("YouTube trafik doğrulaması istedi")
        playability = PLAYABILITY.search(response.text)
        if playability and playability[1] in {"LOGIN_REQUIRED", "AGE_CHECK_REQUIRED", "UNPLAYABLE", "ERROR"}:
            raise CollectionUnavailable(f"video erişim durumu · {playability[1]}")
    return response


def guarded_comments(video_url):
    from requests.exceptions import ConnectionError, SSLError, Timeout
    from youtube_comment_downloader import SORT_BY_RECENT, YoutubeCommentDownloader

    downloader = YoutubeCommentDownloader()
    with downloader.session as session:
        session.cookies.clear()
        request = session.request
        last_request = None

        def request_without_redirects(method, url, **kwargs):
            nonlocal last_request
            parsed = urlsplit(url)
            if parsed.scheme != "https" or parsed.netloc != "www.youtube.com":
                raise CollectionUnavailable("YouTube dışı bir erişim adresi döndürüldü")
            if last_request is not None:
                sleep(max(0, 1 - (monotonic() - last_request)))
            last_request = monotonic()
            kwargs.setdefault("timeout", 20)
            try:
                return request(method, url, **(kwargs | {"allow_redirects": False}))
            except SSLError as exc:
                raise CollectionUnavailable("TLS doğrulaması başarısız") from exc
            except Timeout as exc:
                raise CollectionUnavailable("YouTube isteği zaman aşımına uğradı") from exc
            except ConnectionError as exc:
                raise CollectionUnavailable("YouTube bağlantısı kurulamadı") from exc

        session.request = request_without_redirects
        session.hooks["response"].append(validate_response)
        downloader.ajax_request = partial(downloader.ajax_request, retries=1, sleep=0, timeout=20)
        yield from downloader.get_comments_from_url(video_url, sort_by=SORT_BY_RECENT)


def comment_pair(row, id_field):
    comment_id, text = row.get(id_field), row.get("text")
    if not isinstance(comment_id, str) or not COMMENT_ID.fullmatch(comment_id) or not isinstance(text, str):
        raise ValueError("Yorum kaydında geçersiz kimlik veya metin var.")
    return comment_id, text


def save_comment(store, source, item):
    comment_id, text = item
    count = store.execute(
        "INSERT OR IGNORE INTO comments VALUES (?, ?, ?, ?)",
        (comment_id, source["match_id"], source["video_id"], text),
    ).rowcount
    store.commit()
    return count


def take_video(store, source, quota):
    added, received, pause = 0, 0, None
    status = "yorum listesi dönmedi"
    try:
        with closing(guarded_comments(source["video_url"])) as comments:
            for comment in comments:
                received += 1
                added += save_comment(store, source, comment_pair(comment, "cid"))
                if added >= quota:
                    break
        if added:
            status = "toplandı"
        elif received:
            status = "yeni yorum bulunamadı"
    except PauseCollection as exc:
        pause = str(exc)
        status = f"toplama durduruldu · {pause}"
    except CollectionUnavailable as exc:
        status = f"toplanamadı · {exc}"
    except json.JSONDecodeError:
        status = "toplanamadı · YouTube yanıtında beklenen JSON bulunamadı"
    except RuntimeError as exc:
        status = f"toplanamadı · {str(exc)[:200]}"
    except (KeyError, TypeError, ValueError) as exc:
        status = f"toplanamadı · beklenmeyen yorum biçimi ({type(exc).__name__})"
    return added, status, pause


def collect(store, sources, matches, target, directory):
    by_match = defaultdict(list)
    for source in sources.values():
        by_match[source["match_id"]].append(source)
    report = []
    pause = None
    for match_id in matches:
        if not by_match[match_id]:
            report.append(dict(match_id=match_id, video_id="", status="doğrulanmış video yok", new_comments=0))
            continue
        remaining = target - store.execute(
            "SELECT COUNT(*) FROM comments WHERE match_id = ?", (match_id,),
        ).fetchone()[0]
        videos = by_match[match_id]
        saturated = []
        for index, source in enumerate(videos):
            video = source["video_id"]
            added = 0
            if remaining <= 0:
                status = "ham yorum hedefine ulaşıldı"
            elif pause:
                status = f"istek gönderilmedi · {pause}"
            else:
                videos_left = len(videos) - index
                quota = (remaining + videos_left - 1) // videos_left
                added, status, pause = take_video(store, source, quota)
                if added == quota and status == "toplandı":
                    saturated.append((source, len(report)))
                remaining -= added
            report.append(dict(match_id=match_id, video_id=video, status=status, new_comments=added))
            print(f"{match_id} · {video} · {status} · +{added}", flush=True)
        for source, report_index in saturated:
            if remaining <= 0 or pause:
                break
            added, status, pause = take_video(store, source, remaining)
            report[report_index]["new_comments"] += added
            report[report_index]["status"] += f" | kalan hedef: {status}"
            remaining -= added
            print(f"{match_id} · {source['video_id']} · kalan hedef: {status} · +{added}", flush=True)
    write_comments(directory / "collection_status.csv", RUN_FIELDS, report)


def stage_local(store, sources, args):
    if args.video_id not in sources:
        raise ValueError("Yerel kaydın videosu doğrulanmış eşleştirmede bulunamadı.")
    with args.downloader.open(encoding="utf-8-sig") as stream:
        primary = [comment_pair(json.loads(line), "cid") for line in stream if line.strip()]
    mirror = json.loads(args.yt_dlp.read_text(encoding="utf-8-sig"))
    primary_ids = {identity for identity, _ in primary}
    mirror_ids = {comment_pair(row, "id")[0] for row in mirror["comments"]}
    if mirror["id"] != args.video_id or not primary_ids or primary_ids != mirror_ids:
        raise ValueError("Yerel dışa aktarımların video kimliği veya yorum kimlikleri eşleşmiyor.")
    added = sum(save_comment(store, sources[args.video_id], item) for item in primary)
    print(f"{len(primary)} kayıt, {len(primary_ids)} ortak kimlik, {added} yeni yerel yorum.")


def review_rows(store, path):
    decisions = {}
    if path.exists():
        for row in read_comments(path, REVIEW_FIELDS):
            if row["decision"] not in DECISIONS or (row["decision"] == "hariç" and not row["reason"].strip()):
                raise ValueError(f"Geçersiz inceleme kararı · {row['comment_id']}")
            decisions[row["comment_id"]] = row

    rows, counts, seen = [], defaultdict(Counter), set()
    for item in store.execute("SELECT * FROM comments ORDER BY rowid"):
        row = dict(item)
        result = counts[row["match_id"]]
        result["raw"] += 1
        text = IDENTIFIERS.sub("", row["text"]).strip()
        key = preprocess_text(text)
        if not key:
            result["empty"] += 1
        elif key in seen:
            result["duplicate"] += 1
        else:
            seen.add(key)
            saved = decisions.get(row["comment_id"], {})
            decision = saved.get("decision", "bekliyor")
            rows.append({**row, "text": text, "decision": decision, "reason": saved.get("reason", "")})
            result[DECISIONS[decision]] += 1
    return rows, counts


def import_eligible(rows, data_dir):
    batches = defaultdict(list)
    for row in rows:
        if row["decision"] == "kabul":
            batches[row["match_id"], row["video_id"]].append(row["text"])
    for (match_id, video), texts in batches.items():
        added, _ = import_texts(
            match_id, f"YouTube | {WATCH_URL.format(video)}", texts, data_dir=data_dir, deduplicate_normalized=True,
        )
        print(f"{match_id} · raw_comments.csv dosyasına {added} yeni yorum.")


def report_counts(counts, matches, data_dir, directory):
    raw = data_dir / "raw_comments.csv"
    if raw.exists():
        for row in read_comments(raw, RAW_FIELDS):
            if row["source"].startswith("YouTube | "):
                counts[row["match_id"]]["imported"] += 1
    totals = Counter()
    table = []
    for match_id in matches:
        record = {key: counts[match_id][key] for key in COUNT_FIELDS}
        table.append({"match_id": match_id, **record})
        totals.update(record)
    write_comments(directory / "match_counts.csv", ("match_id", *COUNT_FIELDS), table)
    print("Toplam · " + " · ".join(f"{key}={totals[key]}" for key in COUNT_FIELDS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("collect", help="Eşleştirilmiş herkese açık videolardan yorum toplamayı dene.")
    download.add_argument("--target", type=int, default=300, help="Maç başına ham yorum hedefi.")
    local = commands.add_parser("stage-local", help="Eşleşen iki yerel dışa aktarımı ağ erişimi olmadan içe al.")
    local.add_argument("video_id")
    local.add_argument("--downloader", required=True, type=Path)
    local.add_argument("--yt-dlp", required=True, type=Path)
    commands.add_parser("review", help="Yorumları elle incelemek için yerel CSV dosyası oluştur.")
    commands.add_parser("import-eligible", help="Kabul edilen yorumları ham yorum dosyasına aktar.")
    commands.add_parser("report", help="Maç başına ve toplam yorum sayılarını yaz.")
    args = parser.parse_args()
    data_dir = DATA_DIR
    directory = data_dir / "youtube_collection"
    directory.mkdir(mode=0o700, exist_ok=True)
    try:
        matches = {row["match_id"] for row in read_comments(data_dir / "matches.csv", MATCH_FIELDS)}
        with comment_lock(directory), closing(open_store(directory)) as store:
            if args.command in {"collect", "stage-local"}:
                sources = load_sources(data_dir / "youtube_sources.csv", matches)
                if args.command == "collect":
                    if args.target < 1:
                        raise ValueError("Ham yorum hedefi pozitif bir sayı olmalıdır.")
                    collect(store, sources, sorted(matches), args.target, directory)
                else:
                    stage_local(store, sources, args)
            review = directory / "review.csv"
            rows, counts = review_rows(store, review)
            if args.command == "review":
                write_comments(review, REVIEW_FIELDS, rows)
            elif args.command == "import-eligible":
                import_eligible(rows, data_dir)
            report_counts(counts, sorted(matches), data_dir, directory)
    except (OSError, ValueError, KeyError, csv.Error, sqlite3.Error) as exc:
        parser.exit(1, f"Yorum işleme durdu · {exc}\n")


if __name__ == "__main__":
    main()
