# Scout Sheet — Methodology

Cloud9 x JetBrains hackathon, Category 1: VALORANT tactical scouting

## The problem

Scouting an opponent usually means hours of manual VOD review: watching rounds one by one to note where utility goes, who carries the Operator and what repeats. Scout Sheet answers those questions from official GRID match data and shows the round counts behind every claim.

It is rule-based and runs locally; no external AI service is used. The project has 82 automated tests.

## GRID data used

All inputs come from the local GRID starter repository:

- `val/series.csv` and `meta/games.csv`: series, events, teams, maps and which sessions are valid.
- `val/events_<series>_grid.jsonl.zst`: the event feed (round starts, round wins, `round-ended-freezetime`, ability use, spike plants, kills, damage).
- `val-ability-supplements/<series>.jsonl.zst`: the caster's position and view direction for each ability cast.
- `meta/players.csv`: only to replace missing or generic player names.

## How the cache is built

`build_cache.py` streams each feed and writes seven Parquet tables to the git-ignored `cache/` folder: `rounds`, `casts`, `kills`, `damage`, `buys`, `spawn_positions` and `plants`. The app analyses only this cache, never the raw feeds.

- **Which series.** By default, Cloud9 and Cloud9 GC series plus same-event series featuring their opponents (97). `--all` processes all 857 VALORANT series, which gives 160 teams across 10 circuits.
- **Cleaning.** Invalid sessions and rolled-back games are excluded.
- **Clock.** Cast, kill and damage times count from `round-ended-freezetime`. Negative times are buy phase.
- **Buys.** At the end of freeze time, each player's inventory (Operator or not) and position are saved.
- **Map silhouette.** No Riot map artwork. Each map's shape is a 240 × 240 grid of observed cast and kill positions from every cached team.
- **Sites.** Spike plant positions are grouped around each map's A/B/C callout; their average becomes the site centre. Site names are approximate. Summit has no verified centres, so site letters are hidden there.
- **Spawn anchors.** The median freeze-end position per map and side.

## Utility hot zones

The question: in what share of rounds does this team put this ability here?

1. **Denominator.** Every distinct round (series, game, round number) the team played on the selected map and side.
2. **Casts.** Only casts matching those rounds are kept.
3. **4 m cells.** The map is cut into 4 m squares. For each square and ability we count the distinct rounds with at least one cast there, so three casts in one round count once.
4. **Percentage.** Rounds used divided by denominator rounds.
5. **Merging.** Cells within 6 m that share an ability and site label are merged into one zone. Their rounds are unioned, so a round is never counted twice.
6. **Ranking.** Zones are ordered by rounds used, then cast count. The top five are shown.

Filters (player, agent, category, time window, buy phase) narrow the casts but never the denominator. Remote abilities such as Omen Dark Cover are excluded by default, because the caster's position is not where the utility appears. Fewer than 20 rounds triggers a small-sample warning.

## Estimated landing points

GRID records where the caster stood and aimed, not where the utility landed. The cache build estimates it:

- From the caster, step along the horizontal aim direction until the path leaves the "walkable" area (where players were observed on the silhouette) or reaches a range limit.
- Range limits: 5 m for short placements (Killjoy Alarmbot, Turret and Nanoswarm; Chamber Trademark; Deadlock Sonic Sensor; Vyse Shear), 8 m for Cypher Trapwire, and for thrown abilities a per-ability range that shrinks as the player aims upward.
- If more than 40% of an ability's throws reach their range limit without meeting a wall, the build lowers that ability's maximum range to about 80%, once.
- Self-targeted, movement and remote abilities, and casts without a usable view direction, stay at the caster position and are not marked as estimated.

Hot zones use whichever view is selected: Caster or Estimated landing.

**Limits.** These are estimates, not projectile simulations: no arcs, bounces or height. "Walls" are inferred from where players were seen, not from verified map geometry. Nanoswarm is always treated as a short placement because the feed does not identify long throws.

## Operator Profiler

- **Buy rate.** Rounds where at least one player holds an Operator at the end of freeze time, divided by rounds with a recorded buy snapshot. Rounds without a snapshot are never treated as "no Operator"; coverage is shown separately. Rates are shown overall and per side.
- **Possession.** Each player's and agent's share of the team's Operator rounds on the selected side. A strip shows the holder round by round for the 15 most recent games. The handoff rate is how often the holder changes between successive Operator rounds within a game. Later pickups and drops are not tracked.
- **Timing.** On defense, we collect Operator kills and damage by the player who held it at freeze end. Damage and a resulting kill on the same victim within 1.5 seconds count as one engagement. Engagements are grouped into 0–20 s, 20–40 s and 40 s+.
- **Aggressive vs passive angles.** Score = distance to the defender spawn anchor, divided by that distance plus the distance to the attacker spawn anchor. Above 0.55 is aggressive, below 0.40 is passive, otherwise standard. Anchors come from the full cache (the team's own medians if a map has none). It is a rough proxy.
- **Guardrails.** Timing and angle claims need at least 10 engagements for that player.

## Counter Plan cards

Cards are filled-in templates built from the same cached tables:

- **Utility card** (selected map and side): a qualifying zone, with its most common time window.
- **Operator holder card** (all maps, selected side): the top holder's share of Operator rounds. With at least 10 engagements, the advice becomes "early, aggressive" at 50%+ in the first 20 s or 50%+ aggressive positions, and "passive, late" at 60%+ after 20 s or 50%+ passive positions.
- **Side economy card** (all maps): attack and defense buy rates differ by 10+ points, with at least 20 snapshots on each side.

Each card shows the tendency, raw counts, confidence and a suggested response.

| Confidence | Sample | Prevalence |
|---|---|---|
| High | 40+ rounds | 50%+ |
| Medium | 20+ rounds | 35%+ |
| Low (Watch list) | 20+ rounds | 25% to under 35% |

Both conditions must hold; anything weaker is not shown. For utility cards the sample is the team's rounds on that map and side; for the holder card it is Operator rounds. The side economy card is High when the smaller side has 40+ snapshots and Medium at 20+. Strong cards are sorted by confidence, then frequency, and at most eight are shown.

Utility cards use the Utility Map's merged zones and the same position setting (estimated landing by default).

## Self-scout mode

When the selected team is Cloud9 or Cloud9 GC, the same analysis and thresholds apply, but the wording flips to Cloud9's point of view. The tab becomes "Self-scout: predictable habits", cards read "Opponents can expect…", and responses suggest varying timing, position or Operator holder.
