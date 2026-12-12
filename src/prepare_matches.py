"""Prepare completed Beşiktaş Süper Lig and Europa League matches for 2026/27."""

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
VERIFIED_SOURCE = DATA_DIR / "match_sources_2627.csv"
COMPETITIONS = ("Süper Lig", "UEFA Avrupa Ligi")
MATCH_FIELDS = (
    "match_id", "match_date", "opponent", "venue", "goals_for", "goals_against",
    "score", "match_result", "competition",
)
SOURCE_FIELDS = {"Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
VERIFIED_FIELDS = (
    "match_id", "match_date", "opponent", "venue", "goals_for", "goals_against",
    "competition", "stadium", "source_url",
)


def match_result(goals_for, goals_against):
    return "win" if goals_for > goals_against else "loss" if goals_for < goals_against else "draw"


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
        match_id = f"sl-2627-{venue}-{slug}"
        match = dict(
            match_id=match_id, match_date=played_on.isoformat(), opponent=opponent, venue=venue,
            goals_for=goals_for, goals_against=goals_against, score=f"{goals_for}-{goals_against}",
            match_result=match_result(goals_for, goals_against), competition=COMPETITIONS[0],
        )
        if match_id in matches and matches[match_id] != match:
            raise ValueError(f"Conflicting results for {match_id}.")
        matches[match_id] = match
    return sorted(matches.values(), key=lambda match: match["match_date"], reverse=True)


def verified_results(path):
    """Validate a local, source-linked list of completed league and league-phase matches."""
    matches = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if tuple(reader.fieldnames or ()) != VERIFIED_FIELDS:
            raise ValueError("Expected verified match CSV fields " + ", ".join(VERIFIED_FIELDS))
        for row in reader:
            if None in row or any(not (row[field] or "").strip() for field in VERIFIED_FIELDS):
                raise ValueError(f"Incomplete verified match at CSV line {reader.line_num}.")
            match_id = row["match_id"]
            played_on = date.fromisoformat(row["match_date"])
            competition = row["competition"]
            venue = row["venue"]
            goals_for, goals_against = int(row["goals_for"]), int(row["goals_against"])
            if (
                match_id in matches
                or not date(2026, 7, 1) <= played_on < date(2027, 7, 1)
                or competition not in COMPETITIONS
                or venue not in {"home", "away", "neutral"}
                or min(goals_for, goals_against) < 0
                or not row["source_url"].startswith("https://")
            ):
                raise ValueError(f"Invalid or duplicate verified match at CSV line {reader.line_num}.")
            matches[match_id] = dict(
                match_id=match_id, match_date=played_on.isoformat(), opponent=row["opponent"], venue=venue,
                goals_for=goals_for, goals_against=goals_against, score=f"{goals_for}-{goals_against}",
                match_result=match_result(goals_for, goals_against), competition=competition,
            )
    return sorted(matches.values(), key=lambda match: match["match_date"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, help="Read a previously downloaded 2026/27 T1.csv.")
    inputs.add_argument("--verified", type=Path, help="Read a local verified league and Europa League match list.")
    parser.add_argument("--through", type=date.fromisoformat, help="Include completed matches through this date (YYYY-MM-DD).")
    args = parser.parse_args()
    verified = args.verified
    if verified is None and args.input is None and VERIFIED_SOURCE.is_file():
        verified = VERIFIED_SOURCE
    try:
        if verified is not None:
            matches = verified_results(verified)
        elif args.input is None:
            with urlopen(RESULTS_URL, timeout=20) as response:
                matches = season_results(response.read().decode("utf-8-sig"))
        else:
            matches = season_results(args.input.read_text(encoding="utf-8-sig"))
        if args.through is not None:
            matches = [match for match in matches if date.fromisoformat(match["match_date"]) <= args.through]
        if not matches:
            raise ValueError("No completed matches in the requested period.")
        write_comments(DATA_DIR / "matches.csv", MATCH_FIELDS, matches)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(f"Could not prepare matches from {verified or args.input or RESULTS_URL}: {exc}")

    print(f"Saved {len(matches)} completed matches to data/matches.csv.")
    competitions = Counter(match["competition"] for match in matches)
    for competition, count in competitions.items():
        print(f"  {competition}: {count}")
    counts = Counter(match["match_result"] for match in matches)
    for result in ("win", "draw", "loss"):
        print(f"{result.title()} ({counts[result]})")
        latest = [match for match in matches if match["match_result"] == result][:3]
        for match in latest:
            print(f"  {match['match_date']} | {match['opponent']} | {match['venue']} | "
                  f"{match['score']} | {match['match_id']}")


if __name__ == "__main__":
    main()
