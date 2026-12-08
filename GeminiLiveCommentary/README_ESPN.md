# Grounded Live Sports Commentary from ESPN Data (`LiveMainESPN.py`)

`LiveMainESPN.py` generates live play-by-play commentary with Gemini. Its original mode guesses what is happening from video frames. This version adds a second mode: it reads the game's real data from ESPN (score, team stats, play-by-play) and asks Gemini to comment only when something new has happened. It covers 69 leagues across soccer, basketball, American football, baseball, hockey, rugby, golf, tennis, MMA and motor racing.

This document describes the whole pipeline: the data, the methods, what was tested and found, the trade-offs, and how the code is put together.

> **Diagrams** are written in [Mermaid](https://mermaid.js.org/). They render on GitHub. In VS Code, install the "Markdown Preview Mermaid Support" extension to see them in the preview.

**Contents**

1. [Overview](#1-overview)
2. [Data](#2-data)
3. [Methods](#3-methods)
4. [Results](#4-results)
5. [Discussion](#5-discussion)
6. [Implementation](#6-implementation)

---

## 1. Overview

### 1.1 The problem

The original app (`LiveMain.py`) sends a video frame to Gemini every 5 seconds and asks for commentary. That has three weaknesses:

- **Facts are guessed.** Player names, the score and what just happened are read from a single 360p picture, so Gemini can be wrong or make things up.
- **Gemini is called on a timer,** whether or not anything happened.
- **It needs video** of the game.

### 1.2 The approach

Instead of pictures, use the structured data that ESPN publishes for every game: who scored, every play as a line of text, and team stats. Gemini then only has to turn verified facts into lively commentary, and is only called when the data shows something new.

### 1.3 Key features

- **Many sports, one app.** 69 leagues in a dropdown (Premier League, NBA, NFL, MLB, NHL, PGA, ATP, UFC, F1, ...), or any ESPN `sport/league` typed in, such as `soccer/tur.1`.
- **Facts from ESPN, not guessed from video.** Gemini is told never to invent players, events or scores.
- **Event-driven.** A live game is polled every *N* seconds, and Gemini is only called when there's a new play, a score change, a new period or a stat change. Quiet polls cost nothing.
- **Live team stats in every prompt,** chosen per sport.
- **Soccer extras.** Live matches get a fuller stat set (passes, tackles, interceptions). Replays get **running stats rebuilt from the commentary text**, because ESPN only publishes the final totals (see [3.6](#36-rebuilding-stats-that-espn-doesnt-publish)).
- **Replays of finished games,** in batches of plays, with adjustable speed and batch size and a key-plays-only option.
- **Golf, tennis, MMA and racing:** commentary on what changed on the leaderboard, scoreboard or results.
- **Find a game by name and date** (`Warriors vs Rockets`, Jan 25 2025) instead of looking up an ESPN id.
- **Commentary at a timestamp:** type a game-clock time (`Q3 5:12`, `67'`) or a real-world time (`9:42 PM ET`) and get one comment on what had just happened. Works for finished games and for live games, up to the current moment.
- **The original frame-sampling mode is kept,** selectable at the top of the page.

### 1.4 System at a glance

```mermaid
flowchart LR
    U["Gradio page<br/>sport, game, timestamp, settings"] -->|"Start / Find / At timestamp"| R["Pick the game<br/>id, name search or first live"]
    R --> E[("ESPN site API<br/>scoreboard + summary JSON")]
    E --> P["Parse into one shape<br/>espn_multisport"]
    P --> S["Snapshot<br/>teams, score, stats,<br/>plays, key events"]
    S --> D["Decide what is new<br/>live diff, replay batch<br/>or timestamp cut"]
    M["minute_tracker<br/>soccer only"] --> X
    D --> X["Rebuild score and stats<br/>at that moment"]
    X --> B["Build a grounded prompt"]
    B --> G["Gemini<br/>gemini-3.5-flash-lite"]
    G -->|"streamed text"| C["Commentary buffer"]
    C -->|"UI timer, every 0.1s"| U
```

### 1.5 The two modes compared

| | Frame sampling (original) | ESPN match data (this work) |
|---|---|---|
| Input | Uploaded video (required) | Sport + game (id, name search or live); video optional |
| When Gemini is called | Every 5 s, whatever is happening | Only when ESPN shows something new |
| What Gemini receives | One 360p frame | Score, stats and new plays as text (plus a frame, if enabled) |
| Facts (names, score) | Guessed from the picture | Taken from ESPN |
| Repetition control | Hides a reply ≥ 85% similar to the last one (text similarity) | Tracks each play's ESPN id, so a play is only ever sent once |
| Past moments | Not possible | Replays and any timestamp |

The two modes avoid repeats in different ways. Frame mode can't tell whether two frames show the same event, so it compares Gemini's *replies* and hides near-duplicates (Python's `difflib`, threshold 0.85). ESPN mode doesn't need that: every play has an id, so it knows exactly which plays are new.

---

## 2. Data

### 2.1 Source

ESPN's public site API. It's free and needs no key, but it is **unofficial and undocumented** (see [5.3](#53-limitations)). Two endpoints are used:

| Endpoint | Gives | Used for |
|---|---|---|
| `.../sports/{sport}/{league}/scoreboard?dates=YYYYMMDD` | Every game on a date: teams, score, status, start time | Listing and searching games; all data for golf, tennis, MMA and racing |
| `.../sports/{sport}/{league}/summary?event={id}` | One game in full: box score, play-by-play, key events, status | Everything else for team sports |

Two local modules fetch and parse it:

- **`espn_multisport/espn_multisport.py`** covers every sport. It turns ESPN's different per-sport shapes into one common *snapshot* dictionary.
- **`espn_matchinfo_api/minute_tracker.py`** is the older soccer-only tracker. It's used for soccer's fuller stat set and to rebuild running stats from commentary.

### 2.2 Coverage

| Kind | Leagues | What ESPN provides | How the app uses it |
|---|---|---|---|
| Team sports with play-by-play | Soccer (18 leagues), NBA, WNBA, NCAA basketball, NFL, NCAA football, CFL, MLB, NHL, AFL, ... | Every play as text, team box score, key/scoring events | Live diff, replays, timestamps |
| Team sports without play-by-play | Rugby, lacrosse, volleyball, field hockey, water polo | Score by period, box score | Live: score and period changes; finished: one recap |
| Golf (7), tennis (2), MMA (2), racing (5) | | Scoreboard only: leaderboard, draw, fight card, results | Diff of a text summary between polls |

There are 69 leagues in total: 53 team-sport leagues and 16 individual-sport ones.

### 2.3 The data model: a snapshot

Every fetch becomes one snapshot. A team-sport snapshot looks like this; individual sports have `event` plus a `leaderboard`, `matches`, `bouts` or `sessions` list instead of `teams` and `plays`.

```mermaid
classDiagram
    class Snapshot {
        sport, sport_key, kind
        event_id
        status: state, detail, clock, period
        game: league, venue, start_utc
        teams: home, away
        team_stats: per team, stat name to value
        plays: list of Play
        key_events: list of Play
    }
    class Team {
        name, abbr, score
        score_by_period
        hits, errors - baseball only
    }
    class Play {
        id
        period, period_label, clock
        type, team, text
        scoring
        home_score, away_score
        wallclock
    }
    Snapshot "1" --> "2" Team : teams
    Snapshot "1" --> "*" Play : plays / key_events
```

A real play (NBA, Nuggets at Pacers):

```json
{"id": "40190993811", "period": 1, "period_label": "1st Quarter", "clock": "11:24",
 "type": "Running Pullup Jump Shot", "team": "Indiana Pacers", "scoring": true,
 "home_score": 3, "away_score": 0, "wallclock": "2026-11-07T22:15:44Z",
 "text": "Pascal Siakam makes 24-foot running pullup jump shot"}
```

### 2.4 Key fields and why each is used

| Field | Used for | Why it matters |
|---|---|---|
| `status.state` (`pre` / `in` / `post`) | Choosing live, replay or wait ([3.1](#31-pipeline-and-decisions)) | Decides the whole path |
| `plays[].id` | Knowing which plays are new between polls | Exact de-duplication, so no similarity guessing is needed |
| `plays[].text` | The facts Gemini comments on | ESPN's own wording is precise ("makes 24-foot running pullup jump shot") |
| `plays[].period` + `clock` | Batching replays, timestamp lookup, labels like `Q3 5:12` | Game-clock position of every play |
| `plays[].wallclock` | Real-world timestamp lookup | When the play actually happened (UTC) |
| `plays[].home_score` / `away_score` | Score at any moment | Running score without counting ourselves (not available for soccer) |
| `plays[].type` + `team` | Counting goals and cards where the text doesn't give a score | Fallback for smaller soccer leagues |
| `key_events` | Key-plays-only replays; stats in key-events-only leagues | Short list of goals, cards, subs, touchdowns, runs |
| `team_stats` (box score) | Live stats in prompts; checking rebuilt stats | Correct, but only for **now** |
| `teams[].name`, `abbr`, scoreboard names | Name search | Full names, nicknames, cities and abbreviations |

### 2.5 Is it suitable?

**Strengths**

- **Accurate.** Names, scores and events are the official record.
- **Granular.** NBA and NFL have every play, MLB every pitch, and soccer about 130 commentary lines a match.
- **Timestamped** two ways: game clock and real-world time.
- **Broad.** One API covers dozens of leagues.
- **Free.**

**Weaknesses**

- **Unofficial:** it can change or be blocked at any time.
- **Lags real time** by ESPN's publishing delay, probably tens of seconds.
- **Box score is current only.** Stats at an earlier moment must be rebuilt (see [3.6](#36-rebuilding-stats-that-espn-doesnt-publish)).
- **Uneven depth:**
  - Smaller soccer leagues only get key events.
  - Rugby, lacrosse and volleyball have no play-by-play.
  - Golf, tennis, MMA and racing only have a scoreboard.

### 2.6 Cleaning and processing

ESPN's data is inconsistent across sports and leagues. Each issue found, and how it is handled:

| Issue (with a real example) | Handling |
|---|---|
| **Empty plays.** MLB has 516 plays, 70 with no text (e.g. "End Batter/Pitcher") | Plays with no text are dropped: 516 becomes 446 |
| **Missing ids.** 6 of 127 soccer lines (e.g. "Lineups are announced") | Identity falls back to (period, clock, text) |
| **No running score in soccer plays.** `home_score` is always empty | Read from the text: "Goal! Liverpool 0, Arsenal 1." and "VAR Decision: No Goal ... 0-1" |
| **Key-events-only leagues word goals differently:** "Mourad Batna (Al Fateh) Goal at 70'" | Count by play `type` (`Goal`, `Penalty - Scored`) and team |
| **Own goals** are listed under an inconsistent team | Not counted from plays; at the latest play ESPN's own score is used, so it's always right there |
| **Missing periods.** "Second Half begins" has period `None` | Carry the current period forward; recognise period-start phrases |
| **Clocks run differently.** NBA and NFL count down (12:00 → 0:00), ESPN's NHL clock counts up (0:00 → 20:00), MLB has none | Direction detected from the data ([3.8](#38-commentary-at-a-timestamp)); baseball uses inning + top/bottom |
| **Soccer minutes:** "45'" in the 2nd half means minute 46; stoppage time is "45'+2'" | Normalised to a minute label (`minute_tracker._minute_label`) |
| **Period labels missing in the NFL** | Built from the period number (`Q1`–`Q4`, `OT`) |
| **Abbreviations differ.** ESPN says "GS", people type "GSW" | Abbreviation prefix match ([3.2](#32-finding-the-game)) |
| **Dates:** ESPN files games under the US Eastern date; a 10:30 PM Pacific game is the next day in UTC | Search the picked day, then the day either side |
| **Bad input is raised as `SystemExit`** (the module doubles as a CLI), which `except Exception` misses | Wrapped by `espn_call` into a normal error shown in the Status box |
| **Player names** like "Tomić" broke the Windows log file encoding | Log file written as UTF-8 |

---

## 3. Methods

### 3.1 Pipeline and decisions

After a game is loaded, its state and kind decide what happens:

```mermaid
flowchart TD
    A["Snapshot loaded"] --> B{"Game state?"}
    B -->|"pre: not started"| W["Wait N seconds, re-fetch"] --> B
    B -->|"in: live"| K{"Kind of sport?"}
    K -->|"team sport"| T["team_update:<br/>new plays, score, period, stats"]
    K -->|"golf / tennis / MMA / racing"| V["event_update:<br/>summary lines that changed"]
    T --> Q{"Anything new?"}
    V --> Q
    Q -->|"no"| N["Skip Gemini"] --> Z["Wait N seconds, re-fetch"] --> B
    Q -->|"yes"| C["One Gemini call"] --> Z
    B -->|"post: finished"| F{"Play-by-play?"}
    F -->|"yes"| R["Replay in batches (3.4)"]
    F -->|"no"| RC["One recap call"]
```

A game that finishes while being followed live gets a final comment and a `[Final]` marker.

### 3.2 Finding the game

A game can be chosen three ways, in this order: the **event id** box if filled, else the **name search**, else the **first live game** (for golf, tennis, MMA and racing, the current event).

The name search (`search_events`) works like this:

```mermaid
flowchart LR
    Q["'Warriors vs Rockets'<br/>+ date + optional time"] --> SP["Split on vs, v, at, @, -, comma<br/>into parts"]
    SP --> F["Fetch scoreboard<br/>for that date"]
    F --> M{"Every part matches a team?<br/>two parts = two different teams"}
    M -->|"yes"| O["Order by closeness<br/>to the start time"]
    M -->|"none"| D["Try the day before and after"]
    D -->|"still none"| L["Report no match<br/>and list that day's games"]
    O --> ID["Best match fills the event id"]
```

Each team is known by every name ESPN gives it: full name, short name, nickname, city and abbreviation. A query part matches a team if:

1. it equals one of those names, or
2. it starts a word in a name, if it's 3+ characters: `warr` matches Warriors, but `nets` doesn't match Hornets, or
3. it's an abbreviation within one letter of ESPN's (2–4 characters): `GSW` matches `GS`, `NYK` matches `NY`, or
4. it's a near-miss spelling, if it's 4+ characters: `warriers` matches Warriors (similarity ≥ 0.85).

### 3.3 Live change detection

Each poll re-fetches the game and compares it with the previous poll. Gemini is called only if one of these is true:

| Trigger | Detected by |
|---|---|
| First poll after joining | Always; covers only the latest 5 plays, not the whole game so far |
| New plays | Play ids not seen in the previous poll |
| Score changed | Compare with the previous score |
| Period changed | e.g. end of a quarter, halftime |
| A headline stat changed | e.g. a shot, corner or card. Stats that move on almost every poll (possession %, passes, percentages) are left out as triggers but still shown to Gemini |

A real trace, NFL Patriots at Lions, followed live on 15 Nov 2026 (poll every 15 s):

```mermaid
sequenceDiagram
    participant App
    participant ESPN
    participant Gemini
    App->>ESPN: fetch (start)
    ESPN-->>App: Q2 0:08, 5 latest plays incl. interception
    App->>Gemini: comment on 5 plays + live stats
    App->>ESPN: poll 1
    ESPN-->>App: nothing new
    Note over App: skip Gemini
    App->>ESPN: poll 2
    ESPN-->>App: nothing new
    Note over App: skip Gemini
    App->>ESPN: poll 3
    ESPN-->>App: 1 new play (kneel), yards 70 to 69
    App->>Gemini: comment on 1 play + stat change
    App->>ESPN: poll 4
    ESPN-->>App: Halftime, END QUARTER 2
    App->>Gemini: comment on period change
```

That's 5 fetches and 3 Gemini calls, compared with a call every 5 seconds in frame mode.

**Golf, tennis, MMA and racing** have no plays to diff. Instead, ESPN's data is turned into a short text summary each poll (leaderboard rows, match results, fight results, session results), and the lines that weren't in the previous poll's summary are sent as "CHANGED SINCE YOUR LAST UPDATE". No changed lines means no call.

### 3.4 Replaying finished games in batches

A finished game's plays are replayed as a series of updates, one Gemini call each. The batching rule (`group_plays`):

- An update holds up to **plays per update** plays (default 4).
- An update never spans two periods.
- In low-scoring sports, an update **ends right after a score**, so every goal, touchdown or run gets its own comment. Basketball and Aussie rules score too often for that (an NBA game has about 106 scoring plays), so they're cut by size only.
- The last update uses ESPN's final score.

```
plays:   p1  p2  p3  p4 | p5  GOAL | p6  p7  p8  p9 | p10 ‖ p11 p12 ...
         └── update 1 ──┘ └ upd 2 ─┘ └── update 3 ──┘ └ 4 ┘  (new period)
```

The **key plays only** option replays ESPN's `key_events` (goals, cards and subs in soccer; scoring plays elsewhere) instead of every play. Those are mostly scores already, so it doesn't split on scores either.

### 3.5 Reconstructing the score at any moment

ESPN's current score is easy to get. The score at an *earlier* moment has to be rebuilt by walking through the plays. For each play, the first rule that applies wins:

```mermaid
flowchart TD
    P["Next play"] --> A{"Has home_score and away_score?<br/>NBA, NFL, MLB, NHL"}
    A -->|"yes"| U["Use them"]
    A -->|"no"| B{"Text gives the score?<br/>'Goal! Liverpool 0, Arsenal 1.'<br/>'VAR Decision: No Goal ... 0-1'"}
    B -->|"yes"| U
    B -->|"no"| C{"Type is Goal / Penalty - Scored<br/>and team known?"}
    C -->|"yes"| I["Add 1 to that team"]
    C -->|"no"| K["Keep the previous score"]
    U --> E{"Is this ESPN's latest play?"}
    I --> E
    K --> E
    E -->|"yes"| F["Use ESPN's own score<br/>(always correct)"]
    E -->|"no"| R["Score at this moment"]
```

Reading the score from the text, not counting goals, means a goal overturned by VAR drops back out. Own goals are the one known gap (see [2.6](#26-cleaning-and-processing)); the last rule makes sure the current or final score is still right.

### 3.6 Rebuilding stats that ESPN doesn't publish

**The problem.** ESPN's box score only holds the **current** totals. There's no history, so for a replay or a timestamp nobody can say how many shots a team had *at the 25th minute*. The stats have to be rebuilt from the play-by-play.

The app uses three tiers:

```mermaid
flowchart TD
    Q{"Which moment?"} -->|"now (live)"| T1["Tier 1: ESPN box score<br/>full set: shots, corners, fouls, possession,<br/>passes, tackles, interceptions, saves ..."]
    Q -->|"earlier (replay or timestamp)"| S{"Sport?"}
    S -->|"not soccer"| NO["Score only<br/>ESPN has no stat history"]
    S -->|"soccer"| T2["Tier 2: rebuild from commentary text<br/>minute_tracker, minute by minute"]
    T2 --> Z{"All totals still 0?"}
    Z -->|"no"| OK["Shots, on target, corners, fouls,<br/>offsides, yellow and red cards"]
    Z -->|"yes: league has key events only"| T3["Tier 3: count key events by type<br/>yellow cards, red cards, substitutions"]
```

**Tier 2: rebuilding from commentary (soccer).** ESPN's soccer commentary uses fixed wording ("Attempt saved.", "Corner, Arsenal.", "Foul by ..."). The old soccer tracker (`minute_tracker.rebuild_minutes`) uses that wording:

1. **Bucket by minute.** Each commentary line goes into a (period, minute) bucket, after normalising the minute (stoppage time `45'+2'`; `45'` in the second half becomes `46'`).
2. **Build a timeline** of every minute of the match, plus any stoppage minutes that occurred.
3. **Match each line against a rule** and add to the acting team's totals:

   | Commentary starts with / contains | Adds to |
   |---|---|
   | `Goal!` | shots, shots on target |
   | `Attempt saved` / `Penalty saved` | shots, shots on target |
   | `Attempt missed` / `Attempt blocked` / `hits the post/bar` / `Penalty missed` | shots |
   | `Corner,` | corners |
   | `Foul by` / `Handball by` / `Dangerous play by` / `Penalty conceded by` | fouls |
   | `Offside,` | offsides |
   | `is shown the yellow card` | yellow cards |
   | `is shown the red card` / `Second yellow card to` | red cards |

4. **Goals come from the running score,** not from counting, so VAR-overturned goals drop out.
5. **Save the running totals after every minute.**

The app then looks up the totals at the minute of the latest play in each replay update (`soccer_stats_at`), and shows them as "TEAM STATS (so far)".

A worked example from Liverpool vs Arsenal (1 Nov 2026):

```
15'  "Attempt missed. Declan Rice (Arsenal) right footed shot ..."   -> ARS shots +1
16'  "Goal! Liverpool 0, Arsenal 1. Kai Havertz (Arsenal) ..."       -> ARS shots +1, on target +1, score 0-1
...
25'  totals so far: Shots LIV 0 | ARS 4, On target LIV 0 | ARS 2, Corners LIV 2 | ARS 1,
                    Fouls LIV 3 | ARS 3, Offsides LIV 0 | ARS 1
...
FT   totals:        Shots LIV 17 | ARS 10, On target 0 | 3, Corners 7 | 4, Fouls 18 | 10   (= ESPN box score)
```

Possession, passes and tackles aren't mentioned in the commentary, so they can only be shown live (Tier 1).

**Tier 3: key-events-only leagues.** Some leagues (e.g. the Saudi Pro League) don't get full commentary on ESPN, only key events worded differently ("Kennedy Boateng (Al Fateh) Yellow Card at 12'"). Tier 2's rules match nothing there, so every total stays at 0. The app detects that (all zeros) and instead counts the key events by their `type`: yellow cards, red cards and substitutions. Shots, corners and fouls aren't key events, so they can't be rebuilt for those leagues.

### 3.7 Building the prompt

Every Gemini call gets a prompt with the same structure:

```
You are a live {sport} play-by-play commentator on ESPN. Energetic, precise, immersive.

GAME: {away} at {home}
SCORE: {score at this moment} | {when} | {league}
TEAM STATS:            <- live box score, or "TEAM STATS (so far)" when rebuilt
  ...
NEW PLAYS:
  - [{when}] {ESPN text}
ALSO CHANGED SINCE YOUR LAST UPDATE:   <- score, period or stat changes (live)
  - ...

Your previous commentary (for continuity only — do NOT repeat it): "..."   <- last 4 replies

Output ONLY your commentary on the NEW PLAYS — 1-3 short sentences.
If anyone scored, call it and give the new score.
Use only the facts above; never invent players, events or scores.
```

- **Grounding.** Gemini is told to use only the facts given, so names and scores come from ESPN.
- **Continuity.** The last 4 replies are included so commentary flows, with an instruction not to repeat them.
- **Per-sport wording.** "American football", "ice hockey", and so on. Score order follows convention: away first for US sports (`DEN 114 @ IND 102`), home first for soccer (`LIV 0-1 ARS`).
- **Optional frame.** If a video frame is attached, the prompt says ESPN's data is the truth and the picture is for atmosphere only (crowd, celebrations), because the broadcast and the data are out of sync.

Gemini runs with minimal thinking (`thinking_level="MINIMAL"`) for speed, and its reply streams into the page as it arrives.

### 3.8 Commentary at a timestamp

The user types a moment. The app works out which kind of time it is, finds every play up to that moment, and comments on the update a replay would have produced then.

```mermaid
flowchart TD
    T["Timestamp text"] --> D{"Has AM/PM, a date, a time zone,<br/>or is a bare h:mm?"}
    D -->|"yes"| W["Real-world time<br/>parse in local zone or given zone<br/>use the game's date if none given"]
    D -->|"no"| G["Game clock<br/>parse per sport"]
    W --> PW["Each play's position = its wallclock"]
    G --> PG["Each play's position = (period, progress)"]
    PW --> CUT["Keep plays at or before the target"]
    PG --> CUT
    CUT --> E{"Any plays?"}
    E -->|"no"| N["'Nothing had happened yet'"]
    E -->|"yes"| GR["Batch as in a replay (3.4),<br/>take the last update"]
    GR --> SC["Score (3.5) and stats (3.6) at that moment"]
    SC --> GM["One Gemini call"]
```

**Positions per sport**, so that any play can be compared with the target:

| Sport | Position of a play | Timestamp examples |
|---|---|---|
| Soccer | (period, minute, stoppage minute) | `67`, `67'`, `45+2`, `HT`, `FT` |
| Basketball, football, hockey | (period, elapsed time in period) | `Q3 5:12`, `3rd 5:12`, `P2 14:05`, `OT 1:30`, `Q2` (end of Q2) |
| Baseball | (inning, top = 0 / bottom = 1) | `top 7`, `bottom 7th`, `7th inning`, `T7` |
| Any (real-world time) | the play's UTC wallclock | `9:42 PM`, `9:42 PM ET`, `2025-01-25 21:42` |

Clocks don't all run the same way, so the direction is **read from the data**. Within each period the first and last clock values are compared, and the majority decides. NBA and NFL count down; ESPN's NHL clock counts up. "Elapsed time" is then `-clock` for count-down clocks and `clock` for count-up ones.

For **live games**, each lookup fetches the latest data. A time that has passed gives the plays up to then. A time that hasn't happened yet gives the latest play, and the Status box says so.

### 3.9 Alternatives considered

| Decision | Options considered | Chosen | Why |
|---|---|---|---|
| Where the facts come from | Video frames; ESPN data; both | ESPN data, frame optional | Frames make Gemini guess names and scores; data is exact |
| Data source | Soccer-only tracker; multi-sport API; both | Multi-sport API, plus the soccer tracker for soccer | One API for all sports; the tracker adds soccer stats the API lacks |
| When to call Gemini (live) | Every poll; on new plays; on any box-score change | New plays, score, period, or meaningful stat changes | Every poll wastes calls; possession and passes change every poll and would trigger nearly every time |
| Avoiding repeats | Reply similarity (as in frame mode); play ids | Play ids | Exact, and stops repeats before Gemini is called, not after |
| Replay batching | One update per match minute (old soccer tracker); fixed plays per update; end at every score | Fixed size, end at scores except in high-scoring sports | Per-minute doesn't exist in other sports; ending at every NBA basket made 172 updates ([4.3](#43-replay-length-and-gemini-call-budget)) |
| Stats at past moments | Final box score; rebuild from commentary; count key events; save box scores while polling | Rebuild from commentary, with key-event counting as fallback | Final box score would leak the future; saving box scores only covers time the app was running (future work) |
| Score at past moments | Count scoring plays; per-play scores; parse text | Per-play scores, then text, then play type, then ESPN's score at the end | Each league exposes it differently; the chain covers all of them |
| Timestamp kind | Game clock; real-world time; both | Both, auto-detected | Game clock matches a broadcast; real-world time matches a recording |
| Individual sports | Skip them; per-sport rules; diff a text summary | Diff a text summary | One generic method works for golf, tennis, MMA and racing |

---

## 4. Results

All results below come from real ESPN data, with the Gemini call replaced by a stub that captured the prompt. That way every check is about the data pipeline, not Gemini's wording.

### 4.1 Rebuilt soccer stats match ESPN's box score exactly

The rebuilt running totals at full time (Tier 2, [3.6](#36-rebuilding-stats-that-espn-doesnt-publish)) were compared with ESPN's official final box score:

| Match | Team | Shots | On target | Corners | Fouls | Offsides | Yellow | Red |
|---|---|---|---|---|---|---|---|---|
| Liverpool 0–1 Arsenal | LIV | 17 / 17 | 0 / 0 | 7 / 7 | 18 / 18 | 2 / 2 | 4 / 4 | 0 / 0 |
| | ARS | 10 / 10 | 3 / 3 | 4 / 4 | 10 / 10 | 3 / 3 | 4 / 4 | 0 / 0 |
| Man United 4–4 Aston Villa | MAN | 26 / 26 | 9 / 9 | 8 / 8 | 18 / 18 | 2 / 2 | 1 / 1 | 0 / 0 |
| | AVL | 12 / 12 | 6 / 6 | 1 / 1 | 9 / 9 | 0 / 0 | 1 / 1 | 0 / 0 |

*(rebuilt / ESPN box score)*. **28 of 28 values match.** The rebuild turned 127 and 129 commentary lines into 99 and 100 minute-by-minute stat snapshots respectively.

For the key-events-only fallback (Tier 3), a live Saudi Pro League match (Al Riyadh at Al Fateh, 26 Nov 2026) gave yellow cards of Al Fateh 4, Al Riyadh 2 at the latest play, matching ESPN's live box score. Counts at earlier timestamps rose step by step: 1–0 at 13', 2–2 at 40', 4–2 at 69'.

### 4.2 Running scores end on the right final score

| Game | Score source | Running score at the end | ESPN final |
|---|---|---|---|
| Liverpool vs Arsenal (EPL) | Commentary text | LIV 0–1 ARS | LIV 0–1 ARS |
| Man United vs Aston Villa (EPL) | Commentary text | MAN 4–4 AVL | MAN 4–4 AVL |
| Nuggets at Pacers (NBA) | Per-play scores | DEN 114 @ IND 102 | DEN 114 @ IND 102 |
| Jaguars at Ravens (NFL) | Per-play scores | JAX 33 @ BAL 10 | JAX 33 @ BAL 10 |
| Brewers at Rays (MLB) | Per-play scores | MIL 4 @ TB 1 | MIL 4 @ TB 1 |
| Panthers at Capitals (NHL) | Per-play scores | FLA 3 @ WSH 4 | FLA 3 @ WSH 4 |
| Al Riyadh at Al Fateh (Saudi, live) | Play type (`Goal`) | 0–0 until 70', then FAT 1–0 | FAT 1–0 |

Before the play-type rule was added, the Saudi match read 0–0 after its 70th-minute goal. That was how the problem was found.

### 4.3 Replay length and Gemini call budget

Number of updates (= Gemini calls) to replay a whole game:

| Game | Plays | Key plays | 4 per update (default) | 15 per update | Key plays only |
|---|---|---|---|---|---|
| Soccer (EPL) | 127 | 24 | 32 | 9 | 7 |
| NFL | 166 | 9 | 48 | 20 | 4 |
| NHL | 333 | 7 | 87 | 28 | 3 |
| MLB | 446 (of 516) | 5 | 122 | 44 | 4 |
| NBA | 463 | 106 | 117 | 33 | 28 |

```mermaid
xychart-beta
    title "Replay updates at the default 4 plays per update"
    x-axis ["Soccer", "NFL", "NHL", "MLB", "NBA"]
    y-axis "Gemini calls" 0 --> 130
    bar [32, 48, 87, 122, 117]
```

**Basketball needed its own rule.** Ending an update at every score works for soccer, hockey, football and baseball, where scores are rare. In basketball almost every possession scores, so nearly every update became a single basket, and raising the batch size barely helped. Cutting basketball by size only fixed that:

```mermaid
xychart-beta
    title "NBA replay updates by batching rule"
    x-axis ["End at every score, 4", "Size only, 4", "Size only, 15", "Key plays only"]
    y-axis "Gemini calls" 0 --> 180
    bar [172, 117, 33, 28]
```

Each call takes about 5 s (see [4.7](#47-latency)), so 117 updates is roughly 10 minutes and 33 updates about 3.

### 4.4 Live behaviour

| Game (date) | Fetches | Gemini calls | What happened |
|---|---|---|---|
| NFL Patriots at Lions (15 Nov 2026) | 5 | 3 | Joined at Q2 0:08 (interception), 2 quiet polls skipped, kneel-down, halftime ([trace](#33-live-change-detection)) |
| A-League Victory at Adelaide (8 Nov 2026) | 4 | 2 | Joined at 45'+3'. To test detection, the test hid the last 3 plays on the first fetch; they (incl. the 45'+3' goal) were picked up as new on the next poll. 2 quiet polls skipped |
| PGA Tour event (8 Nov 2026) | — | 1 | Opening overview of the leaderboard; no leaderboard change during the test, so no further calls |

Frame mode would have made a call every 5 seconds over the same time, whether or not anything happened.

### 4.5 Finding games by name

| Query | Date | Result |
|---|---|---|
| `Warriors vs Rockets` | 2025-01-25 | **No match**, correctly. Lists the day's 14 games (that night: Lakers at Warriors, Rockets at Cavaliers) |
| `Lakers vs Warriors` | 2025-01-25 | Lakers 118 at Warriors 108 |
| `GSW @ LAL` | 2025-01-25 | Same game (abbreviation `GS` vs `GSW`) |
| `warriers` | 2025-01-25 | Same game (typo) |
| `nets` | 2025-01-25 | Heat at Nets only (initially also matched Hornets; fixed with word-start matching) |
| `LA` | 2025-01-25 | Lakers game and Clippers game, both listed |
| `united` + `7 AM` | 2026-11-08 | 3 matches; the one starting closest to 7 AM picked first |
| `Arsenal v Liverpool` | 2026-11-01 | Arsenal at Liverpool |
| `Patriots vs Lions` | 2026-11-15 | Patriots at Lions |

### 4.6 Timestamp lookups

| Game | Timestamp | Read as | Latest play found |
|---|---|---|---|
| Liverpool vs Arsenal | `16` | game clock | 16' Havertz goal, score LIV 0–1 ARS |
| Liverpool vs Arsenal | `HT` | game clock | 45'+3' "First Half ends" |
| Liverpool vs Arsenal | `2026-11-01 17:05Z` | real-world | 34' (kickoff 16:30 UTC) |
| Nuggets at Pacers | `Q3 5:12` | game clock | 3rd Quarter 5:20 three-pointer, DEN 79 @ IND 64 |
| Lakers at Warriors | `10:15 PM ET` | real-world | 3rd Quarter 2:41, LAL 84 @ GS 73 |
| Lakers at Warriors | `7:00 PM ET` | real-world | "Nothing had happened yet" (before tip-off) |
| Jaguars at Ravens | `Q1 11:20` | game clock | Q1 11:20 kickoff right after the Jaguars' touchdown, JAX 7 @ BAL 0 |
| Brewers at Rays | `bottom 2nd` | game clock | "End of the 2nd inning" |
| Panthers at Capitals | `P3 19:00` | game clock | 3rd 18:57 (count-up clock detected) |
| Saudi match (live, 77') | `89` | game clock | Latest play at 77', flagged as "later than ESPN's latest play" |
| Any | `banana` | — | Clear error with example formats |

### 4.7 Latency

Measured on 24 Oct 2026 with `gemini-3.5-flash-lite` and minimal thinking:

- **Each Gemini call took about 5 s** to the first word, ranging from 0.8 s to 7 s, with occasional 503 errors.
- **Text-only calls were no faster** than calls with a frame (both averaged about 5 s).
- **Frame mode runs about 5–10 s behind the video:** up to 5 s waiting for the next frame plus about 5 s for Gemini.
- **ESPN mode runs behind the real action** by ESPN's publishing delay, plus up to one poll interval, plus about 5 s for Gemini.

### 4.8 Example: a real replay prompt

Liverpool vs Arsenal, the update at 25'. This is what Gemini actually receives, with running stats rebuilt from the commentary:

```
You are a live soccer play-by-play commentator on ESPN. Energetic, precise, immersive.

GAME: Arsenal (ARS) at Liverpool (LIV)
SCORE: LIV 0-1 ARS | 25' | English Premier League
TEAM STATS (so far):
  Shots: LIV 0 | ARS 4
  On target: LIV 0 | ARS 2
  Corners: LIV 2 | ARS 1
  Fouls: LIV 3 | ARS 3
  Offsides: LIV 0 | ARS 1
  Yellow cards: LIV 0 | ARS 0
  Red cards: LIV 0 | ARS 0
NEW PLAYS:
  - [24'] Attempt missed. Bruno Guimarães (Arsenal) right footed shot from the right side of the box misses to the left. Assisted by Noni Madueke.
  - [25'] Attempt saved. Declan Rice (Arsenal) right footed shot from the right side of the box is saved in the bottom right corner by Alisson Becker (Liverpool). Assisted by Martin Ødegaard.
  - [25'] Cody Gakpo (Liverpool) wins a free kick in the attacking half.
  - [25'] Foul by Riccardo Calafiori (Arsenal).

Your previous commentary (for continuity only — do NOT repeat it): "..."

Output ONLY your commentary on the NEW PLAYS — 1-3 short sentences. If anyone scored, call it and give the new score. Use only the facts above; never invent players, events or scores.
```

---

## 5. Discussion

### 5.1 What worked

- **Grounding removes guesswork.** Names, scores and events come straight from ESPN, so Gemini's job shrinks to style. In frame mode it also had to work out the facts from a picture.
- **Event-driven calls.** Quiet stretches cost nothing; in the live tests, about half the polls needed no call.
- **One method across sports.** The same snapshot shape, batching rule and prompt cover 69 leagues. Only a few sport-specific details are needed: clock direction, baseball innings, soccer minutes and basketball's scoring rate.
- **Rebuilding history from text.** ESPN only publishes current stats, yet soccer's stats can be shown correctly at any minute (28/28 values matched).
- **Fails gracefully.** When data is thinner (key-events-only leagues, no play-by-play, individual sports) the app falls back step by step instead of showing wrong numbers.

### 5.2 Trade-offs

- **Accuracy over latency.** ESPN mode is accurate but not faster: it sits behind ESPN's feed delay plus Gemini's ~5 s.
- **Batch size vs detail.** Bigger batches mean fewer calls and shorter replays, but each comment covers more plays and gets less specific.
- **Triggers vs noise.** Leaving possession and passes out of the live triggers saves many calls but means a long spell of possession alone never prompts a comment.

### 5.3 Limitations

- **ESPN's API is unofficial:** no key, no guarantees, no terms covering products built on it. A product would need a licensed provider (e.g. Sportradar, Stats Perform, Genius Sports).
- **Stats at past moments only for soccer.** Other sports' replays and timestamps show the score but no stats, because ESPN has no stat history and their play text isn't rebuilt yet. Key-events-only soccer leagues only get cards and substitutions.
- **Own goals** aren't counted from plays in key-events-only leagues, so the running score can be one goal off until the latest play.
- **No play-by-play** for rugby, lacrosse, volleyball, field hockey and water polo; golf, tennis, MMA and racing only react to changed results, not shot by shot or punch by punch.
- **Tennis searches find tournaments, not individual matches.**
- **Video must be uploaded;** live broadcasts are copy-protected and covered by ESPN's terms.
- **The "thinking..." indicator never shows in frame mode,** a bug inherited from `LiveMain.py` (`is_thinking` is set without `global` in `run_commentary_loop`).

### 5.4 Future work

1. **Save the box score at every live poll.** Timestamps during a live session would then get the full stat set at that moment, in every sport and league.
2. **Rebuild stats for other sports from their play text,** the way soccer's are. For example, basketball's "makes 24-foot three point jumper" could count three-point makes.
3. **Gemini's Live API,** one streaming connection, to cut latency.
4. **Move the search and timestamp code into `espn_multisport.py`,** with `find` and `at` command-line commands, so other scripts can reuse it.
5. **Match-level search for tennis and MMA.**

---

## 6. Implementation

### 6.1 Files

```
GeminiLiveCommentary/
├── LiveMain.py               original frame-sampling app (unchanged)
├── LiveMainESPN.py           both modes, chosen in the UI (this work)
├── README_ESPN.md            this file
├── espn_multisport/
│   └── espn_multisport.py    every sport: event lists, game snapshots, play-by-play
└── espn_matchinfo_api/       older soccer-only feed
    ├── espn_feed.py          soccer match list and summary (used by minute_tracker.py)
    ├── minute_tracker.py     soccer: fuller live stat set, running stats from commentary
    └── README.md             details of the soccer data
```

`LiveMainESPN.py` adds both folders to Python's import path and imports `espn_multisport` and `minute_tracker` by name.

### 6.2 Function map

```mermaid
flowchart TD
    UI["Gradio buttons"] --> SL["start_live"]
    UI --> FG["find_game"]
    UI --> CA["commentary_at_time"]
    SL --> RE["resolve_event_id"]
    CA --> RE
    FG --> SE["search_events"]
    RE --> SE
    SL --> RL["run_espn_loop (thread)"]
    RL --> FL["follow_live"]
    RL --> RT["replay_team_game"]
    FL --> TU["team_update"]
    FL --> EU["event_update"]
    RT --> GP["group_plays"]
    CA --> PU["plays_up_to"]
    CA --> GP
    GP --> PS["play_score"]
    RT --> SS["soccer_replay_stats<br/>soccer_stats_at"]
    CA --> SS
    SS --> MT["minute_tracker.rebuild_minutes"]
    SS --> KE["soccer_key_event_stats"]
    TU --> BTP["build_team_prompt"]
    RT --> BTP
    CA --> BTP
    EU --> BSP["build_summary_prompt"]
    BTP --> STR["stream_espn_commentary"]
    BSP --> STR
    STR --> GEM["Gemini"]
```

| Function | What it does |
|---|---|
| `start_live` | Start button: validates input, loads the game, starts the background thread |
| `resolve_event_id` | Chooses the game: id box, then name search, then first live game |
| `search_events`, `find_game` | Name and date search ([3.2](#32-finding-the-game)) |
| `run_espn_loop` | Main ESPN thread: live, replay or recap ([3.1](#31-pipeline-and-decisions)) |
| `follow_live`, `team_update`, `event_update` | Live polling and change detection ([3.3](#33-live-change-detection)) |
| `replay_team_game`, `group_plays` | Replay batching ([3.4](#34-replaying-finished-games-in-batches)) |
| `play_score`, `live_score` | Score at any moment ([3.5](#35-reconstructing-the-score-at-any-moment)) |
| `soccer_replay_stats`, `soccer_stats_at`, `soccer_key_event_stats`, `headline_stats` | Stats tiers ([3.6](#36-rebuilding-stats-that-espn-doesnt-publish)) |
| `build_team_prompt`, `build_summary_prompt`, `finish_prompt` | Prompts ([3.7](#37-building-the-prompt)) |
| `commentary_at_time`, `plays_up_to`, `_parse_game_clock`, `_parse_wall_time`, `_game_positions` | Timestamp lookup ([3.8](#38-commentary-at-a-timestamp)) |
| `stream_espn_commentary` | **The one Gemini call:** streams the reply into the page |
| `espn_call` | Turns `espn_multisport`'s `SystemExit` errors into normal errors |
| `run_commentary_loop`, `call_gemini`, `writer_loop` | Original frame-sampling mode |

### 6.3 Threads

```mermaid
flowchart LR
    subgraph Gradio["Gradio (main)"]
        B["Button handlers"]
        TM["Timers every 0.1 s:<br/>read buffer, frame, thinking flag"]
    end
    B -->|"start"| ESPN["ESPN loop thread<br/>poll, diff, call Gemini"]
    B -->|"start, if video"| CAP["Video capture thread"]
    B -->|"at timestamp"| ONE["One-off Gemini thread"]
    ESPN -->|"commentary_lock"| BUF[("commentary_buffer")]
    ONE -->|"commentary_lock"| BUF
    CAP -->|"frame_lock"| FR[("latest_frame")]
    BUF --> TM
    FR --> TM
```

Work runs in background threads so the page stays responsive. Gemini's reply is appended to a shared buffer under a lock, and Gradio timers read it every 0.1 s, which makes the text appear as it streams. **Stop** sets `is_running = False`; every loop checks it and exits.

### 6.4 Settings and constants

| Setting (UI) / constant (code) | Default | Effect |
|---|---|---|
| Live: seconds between ESPN polls / `ESPN_POLL_INTERVAL` | 15 | How often a live game is checked. ESPN only updates so often, so below ~10 gains little |
| Replay: seconds per update / `REPLAY_SECONDS_PER_UPDATE` | 4 | Replay pace; includes Gemini's ~5 s reply, so lower values make no difference |
| Replay: plays per update / `REPLAY_PLAYS_PER_UPDATE` | 4 | Plays per Gemini call ([4.3](#43-replay-length-and-gemini-call-budget)) |
| Replay key/scoring plays only | off | Replays key events only |
| Attach current video frame | off | Sends a frame for atmosphere only |
| `ESPN_CONTEXT_ENTRIES` | 4 | Previous replies included for continuity |
| `ESPN_FIRST_POLL_PLAYS` | 5 | Plays commented on when joining a live game |
| `HIGH_SCORING` | basketball, Aussie rules | Sports whose replay updates don't end at scores |
| `MODEL` | `gemini-3.5-flash-lite` | Gemini model, minimal thinking |
| `COMMENTARY_INTERVAL`, `SIMILARITY_THRESHOLD` | 5 s, 0.85 | Frame mode only |

### 6.5 Running it

From this folder, with `GEMINI_API_KEY` in `.env` (see the main [README](README.md)):

```bash
pip install -r requirements.txt
python LiveMainESPN.py
```

Then open http://127.0.0.1:7860. Logs go to `logs/run_<timestamp>.log`.

1. Choose **ESPN match data**.
2. Pick a **Sport / league**, e.g. `NBA (nba)`. For one that isn't listed, type `sport/league`, e.g. `soccer/tur.1`.
3. Choose the game:
   - **By name:** type it in **Find a game by name** (`Warriors vs Rockets`), pick the **Date**, click **Find game**.
   - **By id:** click **List events on date** and paste an id into **ESPN event id**.
   - **Live:** leave everything blank for the first live game.
4. Click **Start Commentary**, or type a **Timestamp** and click **Commentary at timestamp**.

If both an id and a name are filled in, the id wins. Run any session's **Stop** before a timestamp lookup.

**Timestamp formats**

| Kind | Examples |
|---|---|
| Game clock: soccer | `67`, `67'`, `45+2`, `HT`, `FT` |
| Game clock: basketball, football, hockey | `Q3 5:12`, `3rd 5:12`, `P2 14:05`, `OT 1:30`, `Q2` (end of Q2), `HT`, `FT` |
| Game clock: baseball | `top 7`, `bottom 7th`, `7th inning` (end of the 7th), `T7` |
| Real-world time | `9:42 PM`, `9:42 PM ET`, `21:42`, `2025-01-25 21:42`, `2026-11-01 17:05Z` |

A real-world time with no time zone is read in this computer's zone; with no date, it's the game's date. A bare `h:mm` such as `5:12` counts as real-world time, so add the period (`Q3 5:12`) for the game clock.

### 6.6 Reproducing the results

These finished games were used for the results above and work as test cases:

| Sport key | Event id | Game |
|---|---|---|
| `epl` | 401879246 | Liverpool 0–1 Arsenal (1 Nov 2026) |
| `epl` | 401879240 | Man United 4–4 Aston Villa (8 Nov 2026) |
| `nba` | 401909938 | Nuggets 114 at Pacers 102 |
| `nba` | 401705210 | Lakers 118 at Warriors 108 (25 Jan 2025; or search "Lakers vs Warriors") |
| `nfl` | 401873037 | Jaguars 33 at Ravens 10 |
| `mlb` | 401908046 | Brewers 4 at Rays 1 |
| `nhl` | 401892662 | Panthers 3 at Capitals 4 |

The data side can also be checked without Gemini, using the modules' command-line tools:

```bash
cd espn_multisport
python espn_multisport.py plays --sport epl --event 401879246          # every play
python espn_multisport.py snapshot --sport epl --event 401879246 --raw # snapshot + ESPN's raw JSON

cd ../espn_matchinfo_api
python minute_tracker.py --event 401879246    # soccer stats rebuilt minute by minute, saved to data/
```

Comparing the last minute of `minute_tracker.py`'s output with the box score in the snapshot reproduces the table in [4.1](#41-rebuilt-soccer-stats-match-espns-box-score-exactly).
