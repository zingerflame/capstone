# ESPN context for selector proposals

From sports-event-selector, prepare the match timelines once:

```sh
python -m sports_events.espn_tennis --matches experiments/tennis-v2/espn-matches.json --output data/espn-context.json
python -m sports_events.selector_vlm build --espn data/espn-context.json --output data/proposals_espn
```

For an existing proposal dataset, pass the same `--espn data/espn-context.json` to `selector_vlm evaluate` or `selector_vlm render`. A dataset built with ESPN already carries its prepared summaries. The ordinary prompt path retains player references, three chronological frames, the score-first contract, and any separately configured broadcast tracking context.

The resolver accepts the ESPN competition ID as `espn_code` in a video's manifest entry, alongside league and match date. If the ID is missing it requires a unique pair of singles players in the dated scoreboard. If both are supplied it verifies both. The output includes the tournament event ID and the individual match ID. Supply `--snapshots DIRECTORY` to use archived ESPN responses named `{league}-{YYYYMMDD}.json`. An inaccessible or ambiguous match stops preparation without writing a partial manifest.

The five pilot entries correspond to the London 2012 broadcasts. Set availability is the frame **after** each TenniSet Set interval ends in the original 25 fps upload. Only interval boundaries were used. ESPN supplies the set figures and player order. Trimmed or re-edited uploads require their own timeline. Prior to the first completed set, the historical scoreboard can support the matchup alone.

For point-level coverage, add `play_available_seconds` to the match entry. This maps each reviewed ESPN play ID to the earliest original-video second when its outcome is established. The resolver fetches the competition's paginated plays only for such entries. For offline use, supply `{league}-{event_id}-{espn_code}-plays-{page}.json` in the snapshots directory. The historical five-match manifest includes set boundaries only. The VLM sees the matchup plus at most one sentence from the latest eligible play or set. Later key frames cannot advance the ESPN cutoff beyond the predicted center.
