"""Shared ESPN timestamp and prompt helpers, importable without UI or API credentials.

Extracted from LiveMainESPN so the UI and DL timestamp bridge use the same logic.
"""
import logging
import re
import sys
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from dateutil import parser as dateparser

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here / "espn_matchinfo_api"))
sys.path.insert(0, str(_here / "espn_multisport"))
import espn_multisport as espn
import minute_tracker
log = logging.getLogger(__name__)

SPORT_NOUNS = {
    "football": "American football", "hockey": "ice hockey", "rugby-league": "rugby league",
    "australian-football": "Australian rules football", "mma": "MMA", "racing": "motor racing",
}


AWAY_FIRST = {"basketball", "football", "baseball", "hockey", "lacrosse"}


HIGH_SCORING = {"basketball", "australian-football"}


SOCCER_STAT_LABELS = {
    "possession_pct": "Possession %", "shots": "Shots", "shots_on_target": "On target",
    "corners": "Corners", "fouls": "Fouls", "offsides": "Offsides", "yellow_cards": "Yellow cards",
    "red_cards": "Red cards", "saves": "Saves", "passes": "Passes",
    "accurate_passes": "Accurate passes", "tackles": "Tackles", "interceptions": "Interceptions",
}


CONSTANTLY_CHANGING = ("%", "pass", "possession")


FRAME_NOTE = (
    "The attached image is the current broadcast frame. The facts above are the truth; "
    "the image may show a later moment, so use it only for atmosphere (crowd, weather, "
    "celebrations, players' reactions) and never to contradict or add to the facts. "
    "If the image doesn't fit, ignore it. Never say 'the image shows'.\n"
)


def _int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def sport_noun(snap):
    return SPORT_NOUNS.get(snap["sport"], snap["sport"].replace("-", " "))


def play_key(p):
    """Identity of a play across polls (a few soccer lines have no id)."""
    return p["id"] or (p["period"], p["clock"], p["text"])


def team_sides(snap):
    """{team display name: 0 for home, 1 for away}, to credit goals in play_score."""
    return {snap["teams"]["home"]["name"]: 0, snap["teams"]["away"]["name"]: 1}


def play_score(p, score, sides=None):
    """(home, away) after this play; unchanged if the play doesn't say.
    sides (team_sides()) lets a bare "Goal" play by a team count, for soccer
    leagues where ESPN only has key events ("Mourad Batna (Al Fateh) Goal at 70'")."""
    h, a = _int(p["home_score"]), _int(p["away_score"])
    if h is not None and a is not None:
        return h, a
    # Soccer plays carry no running score; it's in the commentary text (home first):
    # "Goal! Liverpool 0, Arsenal 1." / "VAR Decision: No Goal Liverpool 0-1 Arsenal."
    m = minute_tracker.GOAL_SCORE_RE.search(p["text"].strip())
    if m:
        return int(m.group(2)), int(m.group(4))
    m = minute_tracker.VAR_SCORE_RE.search(p["text"].strip())
    if m:
        return int(m.group(1)), int(m.group(2))
    # Own goals are skipped: which team ESPN lists for them isn't consistent
    kind = (p.get("type") or "").lower()
    side = (sides or {}).get(p.get("team"))
    if side is not None and ((kind.startswith("goal") and not any(w in kind for w in ("kick", "disallowed")))
                             or kind == "penalty - scored"):
        new = list(score)
        new[side] += 1
        return tuple(new)
    return score


def when_text(sport, p):
    """Where in the game a play happened: "35'", "3rd Quarter 5:12", "7th Inning", "Q2 4:10"."""
    if sport == "soccer" and p["clock"]:
        return p["clock"]
    period = p["period_label"]
    n = p["period"]
    if not period and n:
        if sport == "soccer":
            period = {1: "1st half", 2: "2nd half"}.get(n, "extra time")
        elif sport == "football":
            period = f"Q{n}" if n <= 4 else "OT"
        else:
            period = f"Period {n}"
    return f"{period or ''} {p['clock']}".strip()


def score_text(snap, score):
    h, a = snap["teams"]["home"]["abbr"], snap["teams"]["away"]["abbr"]
    hs, as_ = score
    if snap["sport"] in AWAY_FIRST:
        return f"{a} {as_} @ {h} {hs}"
    return f"{h} {hs}-{as_} {a}"


def live_score(snap):
    t = snap["teams"]
    return _int(t["home"]["score"]) or 0, _int(t["away"]["score"]) or 0


def headline_stats(snap):
    """{label: {team abbr: value}} for the sport's headline team stats.
    Soccer uses minute_tracker's fuller set (adds passes, tackles, interceptions, offsides)."""
    if snap["sport"] == "soccer":
        wanted = {espn_name: SOCCER_STAT_LABELS.get(ours, ours)
                  for ours, espn_name in minute_tracker.BOXSCORE_STATS.items() if espn_name}
    else:
        wanted = espn.CONTEXT_STATS.get(snap["sport"], {})
    stats = snap["team_stats"]
    out = {label: {team: vals.get(name) for team, vals in stats.items()}
           for name, label in wanted.items() if any(name in v for v in stats.values())}
    h, a = snap["teams"]["home"], snap["teams"]["away"]
    if "hits" in h:  # baseball R-H-E line
        out["Hits"] = {a["abbr"]: a.get("hits"), h["abbr"]: h.get("hits")}
        out["Errors"] = {a["abbr"]: a.get("errors"), h["abbr"]: h.get("errors")}
    return out


def stat_changes(old, new):
    return [f"{label} {team}: {old.get(label, {}).get(team)} -> {v}"
            for label, vals in new.items()
            if not any(word in label.lower() for word in CONSTANTLY_CHANGING)
            for team, v in vals.items()
            if v is not None and old.get(label, {}).get(team) not in (None, v)]


def soccer_key_event_stats(snap):
    """Running card and substitution counts from ESPN's key events, for leagues
    without full commentary. Key events only hold goals, cards and subs, so
    shots, corners and fouls can't be rebuilt from them. Same shape as
    soccer_replay_stats(); {} if there are no key events."""
    abbr = {snap["teams"][s]["name"]: snap["teams"][s]["abbr"] for s in ("home", "away")}
    totals = {a: {"Yellow cards": 0, "Red cards": 0, "Substitutions": 0} for a in abbr.values()}
    out = {}
    for p in snap["key_events"]:
        kind, team = (p["type"] or "").lower(), abbr.get(p["team"])
        stat = ("Red cards" if "red card" in kind or "second yellow" in kind
                else "Yellow cards" if "yellow card" in kind
                else "Substitutions" if "substitution" in kind else None)
        if stat and team:
            totals[team][stat] += 1
        label = minute_tracker._minute_label(p["period"], p["clock"]) if p["period"] else None
        if label:
            out[(p["period"], label)] = {s: {t: totals[t][s] for t in totals} for s in totals[next(iter(totals))]}
    return out


def soccer_replay_stats(raw, snap=None):
    """Finished soccer game: running stats after every minute, rebuilt from ESPN's
    commentary by minute_tracker (shots, on target, corners, fouls, offsides, cards).
    Leagues with key events only fall back to soccer_key_event_stats(snap).
    Returns {(period, minute label): {label: {team abbr: value}}}, or {} if it can't."""
    try:
        minutes = minute_tracker.rebuild_minutes(raw, minute_tracker.match_info(raw))
    except Exception as e:
        log.warning(f"Soccer running stats unavailable: {e}")
        return soccer_key_event_stats(snap) if snap else {}
    out = {}
    for m in minutes:
        teams = m["stats"]
        names = [n for n in next(iter(teams.values()), {}) if n != "goals"]
        out[(m["period"], m["minute"])] = {
            SOCCER_STAT_LABELS.get(n, n): {t: s.get(n) for t, s in teams.items()} for n in names
        }
    # Leagues where ESPN only has key events ("X Yellow Card at 12'") don't use the
    # commentary phrasing minute_tracker counts, so every total stays 0: count the
    # key events instead (cards and subs only)
    if not any(v for stats in out.values() for vals in stats.values() for v in vals.values()):
        log.info("Soccer running stats: no full commentary for this match, counting key events instead")
        return soccer_key_event_stats(snap) if snap else {}
    return out


def soccer_stats_at(running, plays, current):
    """Running stats as of the last play in `plays` that has a match minute."""
    for p in reversed(plays):
        label = minute_tracker._minute_label(p["period"], p["clock"]) if p["period"] else None
        if (p["period"], label) in running:
            return running[(p["period"], label)]
    return current


def replay_plays(snap, key_only):
    """Plays to replay for a finished team game (empty if ESPN has no play-by-play)."""
    plays = snap["key_events"] if key_only else snap["plays"]
    return [p for p in plays if p["text"].strip()]


def group_plays(plays, per_update, split_on_score=True, sides=None):
    """Split a finished game's plays into replay updates of up to per_update plays.
    An update never spans two periods and, with split_on_score, ends early after
    a score (off for key-plays-only replays, where most plays are scores).
    Returns [(plays, (home, away) score after them)]."""
    updates, batch, score = [], [], (0, 0)
    for p in plays:
        if batch and p["period"] and batch[-1]["period"] and p["period"] != batch[-1]["period"]:
            updates.append((batch, score))
            batch = []
        new_score = play_score(p, score, sides)
        batch.append(p)
        scored, score = new_score != score, new_score
        if (scored and split_on_score) or len(batch) >= per_update:
            updates.append((batch, score))
            batch = []
    if batch:
        updates.append((batch, score))
    return updates


def finish_prompt(snap, body, task, recent_commentaries, with_frame, role="play-by-play commentator"):
    context = (
        f"Your previous commentary (for continuity only — do NOT repeat it): "
        f"\"{' '.join(recent_commentaries)}\"\n\n"
    ) if recent_commentaries else ""
    return (
        f"You are a live {sport_noun(snap)} {role} on ESPN. Energetic, precise, immersive.\n\n"
        + "\n".join(body) + "\n\n"
        + context
        + task + " Use only the facts above; never invent players, events or scores.\n"
        + (FRAME_NOTE if with_frame else "")
    )


def build_team_prompt(snap, plays, score, recent_commentaries, with_frame, live, changes=(),
                      stats=None):
    """Team sports: score, headline stats, and the new plays.
    Live: stats come from the snapshot's box score. Replay: the snapshot's stats
    are the final ones, so only `stats` passed in (soccer's rebuilt running
    stats) are shown."""
    sport = snap["sport"]
    h, a = snap["teams"]["home"], snap["teams"]["away"]
    st, g = snap["status"], snap["game"]
    where = (st["detail"] or st["description"]) if live else (when_text(sport, plays[-1]) if plays else "")
    body = [
        f"GAME: {a['name']} ({a['abbr']}) at {h['name']} ({h['abbr']})",
        f"SCORE: {score_text(snap, score)}" + "".join(f" | {x}" for x in (where, g.get("league")) if x),
    ]
    if live:
        stats = headline_stats(snap)
    if stats:
        body.append("TEAM STATS:" if live else "TEAM STATS (so far):")
        body += [f"  {label}: " + " | ".join(f"{t} {'-' if v is None else v}" for t, v in vals.items())
                 for label, vals in stats.items()]
    if plays:
        body.append("NEW PLAYS:")
        for p in plays:
            when = when_text(sport, p)
            body.append(f"  - {'[' + when + '] ' if when else ''}{p['text'].strip()}")
    if changes:
        body.append("ALSO CHANGED SINCE YOUR LAST UPDATE:")
        body += [f"  - {c}" for c in changes]

    if plays:
        task = ("Output ONLY your commentary on the NEW PLAYS — 1-3 short sentences. "
                "If anyone scored, call it and give the new score.")
    elif changes:
        task = "Output ONLY your commentary on what CHANGED — 1-2 short sentences."
    else:
        task = "You're joining this game now: set the scene in 1-2 short sentences."
    return finish_prompt(snap, body, task, recent_commentaries, with_frame)


_TZ = {"America/New_York": ("ET", "EST", "EDT"), "America/Chicago": ("CT", "CST", "CDT"),
       "America/Denver": ("MT", "MST", "MDT"), "America/Los_Angeles": ("PT", "PST", "PDT"),
       "Europe/London": ("BST",), "UTC": ("UTC", "GMT", "Z")}


TZINFOS = {abbr: ZoneInfo(zone) for zone, abbrs in _TZ.items() for abbr in abbrs}


WALL_TIME_RE = re.compile(
    r"\b(?:[ap]\.?m\.?)\b|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d|"
    r"\b(?:" + "|".join(a.lower() for a in TZINFOS) + r")\b|^\s*\d{1,2}:\d{2}(?::\d{2})?\s*$",
    re.I)


HAS_DATE_RE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}|"
                         r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d", re.I)


INF = float("inf")


SOCCER_PERIOD_STARTS = [("second half begins", 2), ("first half extra time begins", 3),
                        ("second half extra time begins", 4)]


def _clock_secs(clock):
    """'5:12' -> 312, '38.9' -> 38.9, '' -> None."""
    m = re.fullmatch(r"(\d+):(\d{2}(?:\.\d+)?)", clock or "")
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    return float(clock) if re.fullmatch(r"\d+(?:\.\d+)?", clock or "") else None


def _clock_counts_down(plays):
    """Basketball/football clocks count down, ESPN's hockey clock counts up; read it from the data."""
    by_period = {}
    for p in plays:
        s = _clock_secs(p["clock"])
        if p["period"] and s is not None:
            by_period.setdefault(p["period"], []).append(s)
    votes = sum((s[0] > s[-1]) - (s[0] < s[-1]) for s in by_period.values() if len(s) > 1)
    return votes >= 0


def _game_positions(sport, plays, counts_down):
    """A comparable (period, progress, extra) for every play; plays with no time
    (lineups, 'Match ends') take the previous play's."""
    out, last, half, period = [], (0, -INF, -INF), 0, None
    for p in plays:
        pos = None
        if sport == "soccer":
            # Some lines ("Second Half begins") have no period: carry the current one
            text = p["text"].strip().lower()
            period = p["period"] or next((n for phrase, n in SOCCER_PERIOD_STARTS if text.startswith(phrase)),
                                         period)
            label = minute_tracker._minute_label(period, p["clock"]) if period else None
            if label:
                m = re.match(r"(\d+)'(?:\+(\d+)')?", label)
                pos = (period, int(m.group(1)), int(m.group(2) or 0))
        elif sport == "baseball":  # no clock: (inning, top 0 / bottom 1)
            text = p["text"].strip().lower()
            if text.startswith("top of the"):
                half = 0
            elif text.startswith("bottom of the"):
                half = 1
            if p["period"]:
                pos = (p["period"], half, 0)
        else:
            s = _clock_secs(p["clock"])
            if p["period"] and s is not None:
                pos = (p["period"], -s if counts_down else s, 0)
        last = pos or last
        out.append(last)
    return out


def _parse_game_clock(text, sport, sport_key, counts_down):
    """Game-clock timestamp -> position comparable with _game_positions().
    soccer: 67 / 67' / 45+2 / 67:30   baseball: top 7 / bottom 7th / 7th inning / T7
    others: Q3 5:12 / 3rd 5:12 / P2 14:05 / 2OT 1:30 / Q4 (end of Q4)   all: HT, FT"""
    t = text.strip().lower()
    if t in ("ft", "full time", "fulltime", "final", "end", "end of game"):
        return (INF, INF, INF)
    if t in ("ht", "half time", "halftime", "half"):
        if sport == "soccer" or sport_key == "ncaam":
            return (1, INF, INF)
        if sport in ("basketball", "football"):
            return (2, INF, INF)
        raise ValueError(f"'{text}' isn't a time in {sport}.")
    if sport == "soccer":
        m = re.fullmatch(r"(\d{1,3})\s*['’]?\s*(?:\+\s*(\d{1,2})\s*['’]?)?", t)
        m2 = re.fullmatch(r"(\d{1,3}):(\d{2})", t)
        if m:
            base, added = int(m.group(1)), int(m.group(2) or 0)
        elif m2:  # 66:30 on a match clock is the 67th minute
            base, added = int(m2.group(1)) + 1, 0
        else:
            raise ValueError(f"Couldn't read '{text}' as a soccer minute. Try 67, 67' or 45+2.")
        period = next((p for p, end in ((1, 45), (2, 90), (3, 105)) if base <= end), 4)
        return (period, base, added)
    if sport == "baseball":
        m = re.search(r"(top|bottom|bot|middle|mid|end|t|b)?\.?\s*(?:of\s+(?:the\s+)?)?(\d{1,2})(?:st|nd|rd|th)?", t)
        if not m:
            raise ValueError(f"Couldn't read '{text}' as an inning. Try 'top 7', 'bottom 7th' or '7th inning'.")
        half = 0 if m.group(1) in ("top", "t", "middle", "mid") else 1
        return (int(m.group(2)), half, INF)

    clock = None
    m = re.search(r"(\d{1,2}:\d{2}(?:\.\d+)?|\b\d{1,2}\.\d\b)", t)
    if m:
        clock = _clock_secs(m.group(1))
        t = t[:m.start()] + " " + t[m.end():]
    regulation = 2 if sport_key == "ncaam" else {"hockey": 3}.get(sport, 4)
    m_ot = re.search(r"(\d*)\s*(?:ot|overtime)\b", t)
    m_p = re.search(r"(?:\b|^)(?:q|p|h|qtr|quarter|period|half)\s*(\d)\b|\b(\d)\s*(?:st|nd|rd|th)?\s*"
                    r"(?:q|qtr|quarter|period|per|half|h|p)?\b", t)
    if m_ot:
        period = regulation + int(m_ot.group(1) or 1)
    elif m_p:
        period = int(m_p.group(1) or m_p.group(2))
    else:
        raise ValueError(f"Couldn't read '{text}' as a game time. Include the period, e.g. "
                         "'Q3 5:12', '2nd 14:05' or 'OT 1:30'.")
    if clock is None:
        return (period, INF, INF)  # just "Q3": the end of that period
    return (period, -clock if counts_down else clock, INF)


def _parse_wall_time(text, plays):
    """Real-world timestamp -> UTC epoch seconds. No time zone = this computer's.
    No date = the game's date (the next day if that falls inside a game that ran past midnight)."""
    walls = [dateparser.isoparse(p["wallclock"]) for p in plays if p["wallclock"]]
    if not walls:
        raise ValueError("ESPN has no real-world times for this game's plays; use the game clock instead.")
    day = walls[0].astimezone().replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    dt = dateparser.parse(text, default=day, tzinfos=TZINFOS)
    dt = dt.astimezone() if dt.tzinfo is None else dt
    if not HAS_DATE_RE.search(text) and dt < walls[0] and dt + timedelta(days=1) <= walls[-1] + timedelta(hours=1):
        dt += timedelta(days=1)
    return dt.timestamp()


def plays_up_to(snap, plays, sport_key, text):
    """The plays that had happened by timestamp `text`, and how it was read."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Enter a timestamp, e.g. 67', Q3 5:12, top 7, or 9:42 PM.")
    if WALL_TIME_RE.search(text):
        target = (_parse_wall_time(text, plays),)
        positions, last = [], (-INF,)
        for p in plays:
            if p["wallclock"]:
                last = (dateparser.isoparse(p["wallclock"]).timestamp(),)
            positions.append(last)
        read_as = "real time " + datetime.fromtimestamp(target[0]).strftime("%a %b %d, %I:%M %p")
    else:
        counts_down = _clock_counts_down(plays)
        target = _parse_game_clock(text, snap["sport"], sport_key, counts_down)
        positions = _game_positions(snap["sport"], plays, counts_down)
        read_as = "game clock"
    upto = max((i for i, pos in enumerate(positions) if pos <= target), default=None)
    return ([] if upto is None else plays[:upto + 1]), read_as
