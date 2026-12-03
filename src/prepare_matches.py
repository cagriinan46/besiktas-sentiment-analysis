"""Prepare completed Beşiktaş Süper Lig matches for the 2026/27 season."""

import argparse
import csv
import re
import unicodedata
from collections import Counter
from datetime import date, datetime
from io import StringIO
from pathlib import Path
from urllib.request import urlopen

if __package__:
    from .label_comments import DATA_DIR, write_comments
else:
    from label_comments import DATA_DIR, write_comments


RESULTS_URL = "https://football-data.co.uk/mmz4281/2627/T1.csv"
MATCH_FIELDS = (
    "match_id", "match_date", "opponent", "venue", "goals_for", "goals_against",
    "score", "match_result", "competition",
)
SOURCE_FIELDS = {"Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}


def team_slug(team):
    ascii_name = unicodedata.normalize("NFKD", team.casefold().replace("ı", "i"))
    ascii_name = ascii_name.encode("ascii", errors="ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name).strip("-")


def season_results(raw):
    reader = csv.DictReader(StringIO(raw, newline=""), strict=True)
    if not SOURCE_FIELDS.issubset(reader.fieldnames or ()):
        raise ValueError("Expected a Football-Data T1.csv with date, teams and full-time results.")

    matches = {}
    for row in reader:
        if any(row[field] is None for field in SOURCE_FIELDS):
            raise ValueError(f"Missing required field at CSV line {reader.line_num}.")
        if row["Div"] and row["Div"] != "T1":
            raise ValueError(f"Expected Süper Lig division T1 at CSV line {reader.line_num}.")
        if row["Div"] != "T1":
            continue
        home, away = row["HomeTeam"], row["AwayTeam"]
        at_home = team_slug(home or "") == "besiktas"
        if not at_home and team_slug(away or "") != "besiktas":
            continue
        if not row["FTHG"] or not row["FTAG"] or row["FTR"] not in {"H", "D", "A"}:
            continue

        match_date = row["Date"].strip()
        date_format = "%d/%m/%y" if len(match_date.rsplit("/", 1)[-1]) == 2 else "%d/%m/%Y"
        played_on = datetime.strptime(match_date, date_format).date()
        if not date(2026, 7, 1) <= played_on < date(2027, 7, 1):
            raise ValueError(f"Match date {match_date} is outside the 2026/27 season.")

        home_goals, away_goals = int(row["FTHG"]), int(row["FTAG"])
        result = "H" if home_goals > away_goals else "A" if away_goals > home_goals else "D"
        if min(home_goals, away_goals) < 0 or row["FTR"] != result:
            raise ValueError(f"Inconsistent full-time result at CSV line {reader.line_num}.")
        opponent = ((away if at_home else home) or "").strip()
        slug = team_slug(opponent)
        if not slug or slug == "besiktas":
            raise ValueError(f"Invalid opponent at CSV line {reader.line_num}.")
        venue = "home" if at_home else "away"
        goals_for, goals_against = (home_goals, away_goals) if at_home else (away_goals, home_goals)
        match_result = "win" if goals_for > goals_against else "loss" if goals_for < goals_against else "draw"
        match_id = f"sl-2627-{venue}-{slug}"
        match = dict(
            match_id=match_id, match_date=played_on.isoformat(), opponent=opponent, venue=venue,
            goals_for=goals_for, goals_against=goals_against, score=f"{goals_for}-{goals_against}",
            match_result=match_result, competition="Süper Lig",
        )
        if match_id in matches and matches[match_id] != match:
            raise ValueError(f"Conflicting results for {match_id}.")
        matches[match_id] = match
    return sorted(matches.values(), key=lambda match: match["match_date"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Read a previously downloaded 2026/27 T1.csv.")
    args = parser.parse_args()
    try:
        if args.input is None:
            with urlopen(RESULTS_URL, timeout=20) as response:
                raw = response.read().decode("utf-8-sig")
        else:
            raw = args.input.read_text(encoding="utf-8-sig")
        matches = season_results(raw)
        write_comments(DATA_DIR / "matches.csv", MATCH_FIELDS, matches)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(f"Could not prepare matches from {args.input or RESULTS_URL}: {exc}")

    print(f"Saved {len(matches)} completed matches to data/matches.csv.")
    counts = Counter(match["match_result"] for match in matches)
    for result in ("win", "draw", "loss"):
        print(f"{result.title()} ({counts[result]})")
        latest = [match for match in matches if match["match_result"] == result][:3]
        for match in latest:
            print(f"  {match['match_date']} | {match['opponent']} | {match['venue']} | "
                  f"{match['score']} | {match['match_id']}")


if __name__ == "__main__":
    main()
