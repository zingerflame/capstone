"""Prepare match-specific, video-aligned context from ESPN tennis scoreboards."""
import argparse
from bisect import bisect_right
from datetime import datetime
import json
import math
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen
from urllib.error import URLError

from .io import read_json, write_json


def normalized(name):
    letters = unicodedata.normalize("NFKD", name.casefold())
    return "".join(c for c in letters if c.isalnum())


def lookup(board, spec):
    wanted = {normalized(name) for name in spec.get("players", [])}
    supplied_code = spec.get("espn_code")
    if not wanted and supplied_code is None:
        raise ValueError("Supply an ESPN competition ID or both player names")
    matches = {}
    for event in board["events"]:
        for group in [event, *event.get("groupings", [])]:
            for match in group.get("competitions", []):
                sides = match.get("competitors", [])
                names = [s.get("athlete", {}).get("displayName", "") for s in sides]
                code = str(match["id"])
                if (len(names) != 2 or not all(names)
                        or (wanted and {normalized(n) for n in names} != wanted)
                        or (supplied_code is not None and str(supplied_code) != code)):
                    continue
                matches[code] = (str(event["id"]), code, match)
    if len(matches) != 1:
        raise ValueError(f"Expected one ESPN match for {supplied_code or sorted(wanted)}, found {len(matches)}")
    return next(iter(matches.values()))


def prepare(spec, board, plays=()):
    event, code, match = lookup(board, spec)
    sides = match["competitors"]
    names = [s["athlete"]["displayName"] for s in sides]
    times = spec.get("set_available_seconds", [])
    if any(not math.isfinite(t) or t < 0 for t in times) or times != sorted(set(times)):
        raise ValueError("Set availability times must be strictly increasing video seconds")
    updates = []
    scores = [{int(row.get("period", i)): row.get("value")
               for i, row in enumerate(side.get("linescores", []), 1)} for side in sides]
    final = match.get("status", {}).get("type", {}).get("completed") is True
    for number, seconds in enumerate(times if final else [], 1):
        values = [s.get(number) for s in scores]
        if all(isinstance(v, (float, int)) and v >= 0 and int(v) == v for v in values):
            left, right = map(int, values)
            updates.append([seconds, f"Set {number} finished {left}–{right} in that player order."])
    aligned = spec.get("play_available_seconds", {})
    seen = set()
    for play in plays:
        key = str(play["id"])
        if key not in aligned or not play.get("text"):
            continue
        seconds = aligned[key]
        if not math.isfinite(seconds) or seconds < 0 or key in seen:
            raise ValueError(f"Invalid aligned play {key}")
        seen.add(key)
        # Historical descriptions can contain several sentences. Take only
        # the first clause and leave the scoreboard transcription to the VLM.
        body = re.sub(r"\b([A-Z])\.(?=\s)", r"\1", " ".join(play["text"].split()))
        description = re.split(r"[.!?]", body, maxsplit=1)[0]
        if description:
            updates.append([seconds, description + "."])
    if set(aligned) - seen:
        raise ValueError("ESPN plays missing for one or more aligned IDs")
    updates.sort(key=lambda row: row[0])
    # Some archived scoreboards contain only the draw. Never expose the match
    # winner, totals, status, or an unfinished set from a retrospective snapshot.
    return {"event_id": event, "espn_code": code, "players": names, "updates": updates}


def context_at(match, seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid original-video anchor")
    names = match["players"]
    text = f"{names[0]} faces {names[1]}."
    updates = match["updates"]
    times = [row[0] for row in updates]
    if times != sorted(times) or any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("Invalid or unordered ESPN timeline")
    index = bisect_right(times, seconds)
    if index:
        text += " " + updates[index - 1][1]
    return text


def fetch(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def match_plays(spec, board, snapshots):
    if not spec.get("play_available_seconds"):
        return []
    event, code, _ = lookup(board, spec)
    league = spec["league"]
    base = f"https://sports.core.api.espn.com/v2/sports/tennis/leagues/{league}/events/{event}/competitions/{code}/plays"
    plays = []
    page = 1
    while True:
        data = (read_json(snapshots / f"{league}-{event}-{code}-plays-{page}.json")
                if snapshots else fetch(f"{base}?limit=100&page={page}"))
        plays.extend(data["items"])
        if page >= data["pageCount"]:
            return plays
        page += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--snapshots", type=Path, help="Read cached {league}-{YYYYMMDD}.json files")
    args = parser.parse_args()
    result = {}
    for video, spec in read_json(args.matches).items():
        league, day = spec["league"], spec["date"]
        if league not in {"atp", "wta"} or not re.fullmatch(r"\d{8}", day):
            raise ValueError(f"Invalid league or date for {video}")
        datetime.strptime(day, "%Y%m%d")
        url = f"https://site.api.espn.com/apis/site/v2/sports/tennis/{league}/scoreboard?dates={day}&limit=1000"
        if args.snapshots:
            board = read_json(args.snapshots / f"{league}-{day}.json")
        else:
            try:
                board = fetch(url)
            except URLError as exc:
                parser.exit(1, f'{video}: ESPN scoreboard unavailable: {exc.reason}\n')
        result[video] = {**prepare(spec, board, match_plays(spec, board, args.snapshots)), "source": url}
    write_json(args.output, result)


if __name__ == "__main__":
    main()
