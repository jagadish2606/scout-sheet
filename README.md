# Scout Sheet

Scout Sheet is a VALORANT opponent-scouting tool for coaches, built for the Cloud9 x JetBrains Sky's The Limit 2026 hackathon (Category 1: VALORANT tactical scouting).

It reads official GRID match data and answers three questions a coach would otherwise answer by reviewing VODs: where a team puts its utility, who carries the Operator and how, and which habits are predictable enough to plan around. Every claim shows the round counts behind it. The analysis is rule-based and runs locally; no external AI service is used.

## At a glance

- **Coverage:** all 857 VALORANT series in the GRID data are processed, and 817 of them produced round data. That gives 160 teams across 10 circuits: VCT Americas, Masters and eight Game Changers circuits.
- **Tests:** 92 automated tests.
- **Data license:** no GRID data and no cache files are in this repository. See [Data and license](#data-and-license).

## Documentation

- [Methodology](docs/METHODOLOGY.md): how each number is calculated, in plain language, and where the estimates stop.
- [AI workflow story](docs/AI_WORKFLOW_STORY.md): how the project was built with coding agents, and four problems that review caught.
- [JetBrains tools](docs/JETBRAINS_TOOLS.md): which JetBrains tools were used and how.

## Features

- **Utility Map:** explore placeable utility hot zones, round-based evidence, sites, and estimated landing positions.
- **Operator Profiler:** review buy rates, holders, handoffs, engagements, timing, and approximate aggression.
- **Counter Plan:** browse evidence-backed, rule-generated tendencies and suggested responses.
- **Self-scout:** when the selected team is Cloud9 or Cloud9 GC, the Counter Plan tab becomes "Self-scout: predictable habits" and is worded from Cloud9's point of view.
- **Printable report:** download a self-contained, A4-formatted HTML report with aggregate-only evidence and an embedded static map image from any tab.

## Run it yourself

Steps 3 to 6 were run in order in a fresh clone on macOS 15 (Apple M4 Pro). The timings and sizes below come from that run.

### Before you start

- **Git.** A new Mac offers to install it (Xcode Command Line Tools) the first time you run `git`; you can also run `xcode-select --install`.
- **About 4 GB of free disk space.** The GRID starter clone takes 2.6 GB (a 1.3 GB download), the Python packages 0.4 GB, the Chrome runtime 0.3 GB, and the cache 24 MB to 380 MB.
- **Access to the GRID starter repository.** Its data is licensed for this hackathon only; read its `LICENSE.md`.
- You do not need to install Python. `uv` downloads Python 3.14 for the project.

### Steps

1. Install `uv`:

   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Then open a new terminal window so that the `uv` command is found.

2. Clone Scout Sheet and the GRID starter into sibling directories:

   ```sh
   git clone https://github.com/jagadish2606/scout-sheet.git scout-sheet
   cd scout-sheet
   git clone https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git ../stl-hackathon-2026-grid-starter
   ```

   If your GRID starter checkout is elsewhere, set `STL_DATA_DIR` to its directory before building or launching. Run every later command from the `scout-sheet` folder.

3. Install the project dependencies, then download the Chrome runtime that draws the map image in the printable report:

   ```sh
   uv sync
   uv run plotly_get_chrome -y
   ```

   Chrome is stored in `~/Library/Application Support/choreographer`, outside the repository. Without it, the report shows a placeholder message where the map image would be.

4. Build the local cache. Start with the quick build:

   ```sh
   uv run python build_cache.py
   ```

   Then add the remaining series with the full build:

   ```sh
   uv run python build_cache.py --all
   ```

   | Build | Series | Teams you can select | Time | Cache size |
   |---|---|---|---|---|
   | Quick | 97: Cloud9 and Cloud9 GC series, plus their opponents' series from the same events | 22 teams in 2 circuits | about 2.5 minutes | 24 MB |
   | Full (`--all`) | all 857 | 160 teams in 10 circuits | about 8 more minutes | 380 MB |

   The app works after the quick build. The numbers in this README and in `docs/` refer to the full build. The full build skips series that are already cached, so you can stop it and run it again.

   Optional flags:

   - `--all --limit 20` processes only 20 more series, then prints a time and disk estimate for the rest.
   - `--workers 4` sets the number of parallel workers for `--all` (default: up to 4).
   - `--limit 3` gives a small smoke build, and `--series-ids ID ...` builds specific series.

5. Launch Scout Sheet:

   ```sh
   uv run streamlit run app.py
   ```

   Your browser opens `http://localhost:8501`. If Streamlit asks for an email address on first launch, press Enter to skip. Press Ctrl+C in the terminal to stop the app. If the GRID data folder or the cache is missing, the app shows a short setup guide instead of an error.

6. Optionally, run the tests:

   ```sh
   uv run python -m unittest discover -s tests
   ```

   All 92 tests run once a cache exists. Before that, one test that compares both tabs on real cached data is skipped.

### First look

- The app opens on VCT Americas → Cloud9. Because Cloud9 is selected, the third tab reads "Self-scout: predictable habits". Choose any other team to see "Counter Plan".
- Choose a circuit, then a team. Teams are ordered by series count, and each label shows the number of cached series, not a GRID ID.
- Choose a map and a side. When you change teams, a map with fewer than 20 rounds for the new team is replaced by that team's most-played map.
- On a Counter Plan card, "Show on map" opens the evidence behind the card.
- "Download scouting report" is available on every tab.

## How it works

[docs/METHODOLOGY.md](docs/METHODOLOGY.md) explains the calculations step by step. This section lists the details and limits.

### Cache

- `build_cache.py` streams the local GRID feeds and writes derived tables only to the git-ignored `cache/` directory: `rounds.parquet`, `casts.parquet`, `kills.parquet`, `damage.parquet`, `buys.parquet`, `spawn_positions.parquet` and `plants.parquet`, plus map silhouettes, site centres and spawn estimates.
- The app reads those cached tables only. It never needs to copy GRID data into this repository.
- Invalid sessions and rolled-back games are excluded.
- Cast, kill and damage timing starts when the buy phase ends, so negative times are during the buy phase.
- Missing or generic player names are replaced only when `meta/players.csv` provides a more informative name.
- `--all` runs several worker processes and saves each series separately in `cache/series_shards/`, so an interrupted build resumes. It prints progress and an ETA, and merges the series with bounded memory.

### Utility Map

- Percentages use distinct team/map/side rounds as the denominator. Cast filters do not change that denominator.
- 4 m cells within 6 m of each other are merged when ability and site label match, and their rounds are unioned before ranking.
- Map silhouettes use observed positions, not Riot map artwork. Site names and aim-based landing estimates are approximate, not verified geometry or exact projectile simulations.
- The placeable category includes Cypher Trapwire/Spycam, Killjoy Alarmbot/Turret/Nanoswarm, Chamber Trademark, Vyse Arc Rose/Shear, and Deadlock Sonic Sensor.
- Short placements use a 5 m estimate and Trapwire an 8 m estimate. Nanoswarm is treated as a short placement because the feed does not identify long-throw casts. Thrown abilities use per-ability range limits that shrink as the player aims upward; the limits are set in `analysis/landing.py`.
- Landing arrows appear only for the selected hot zone or a deterministic sample of at most 80 casts. The heat layer is clipped to the observed walkable mask.
- Summit currently has no verified plant-derived site centres, so site letters are hidden there rather than guessed.

### Operator Profiler

- It reports how often an Operator was held at the end of the buy phase, Operator-round shares and handoffs, plus defense kill/damage encounters by the player who held it then.
- Select a single map for the engagement chart. `All maps` provides aggregate timing evidence without mixing coordinates.
- The possession strip shows the 15 most recent games first (expand to show all), with date, opponent, map and game number. Possession does not track later pickups or drops.
- Timing and angle claims require at least 10 player engagements.
- Aggressiveness uses estimated spawn positions from all matches when available. For a map without an estimate, it falls back to the selected team's median positions at the end of the buy phase.

### Counter Plan

- Cards are created locally by rules from the same cached analyses.
- Utility cards stay scoped to the selected map. They use the Utility Map's merged zones and position setting, so the same habit shows the same rounds and percentage on both tabs.
- Utility used in at least 90% of rounds, with at least 95% of casts made before the round starts, is shown once as a small Standard setup line, not as a top card.
- Operator-holder, buy-rate, timing and position evidence is aggregated across maps for the selected side.
- Confidence is High at 40+ rounds and 50%+ prevalence, and Medium at 20+ rounds and 35%+ prevalence. The Watch list shows Low-confidence tendencies at 25% to under 35% with at least 20 rounds.
- Cloud9 and Cloud9 GC see self-scout wording and recommendations from their own point of view.

### Printable report

- The report contains rendered aggregates and a generated chart, not raw event envelopes.
- Its map shows one map at a time. When the map filter is `All maps`, spatial utility uses the team's most-played map and names it in the report.

### Circuits

- Game Changers events are recognized by their GRID event abbreviations (`NA`, `BR`, `LATAM`, `EMEA`, `JPN`, `KR`, `SEA`, and Pacific/Oceania) and grouped into the regional choices in the sidebar.

## Data and license

- The GRID data is proprietary and licensed for this hackathon only. It is not in this repository, and neither is the cache built from it.
- Scout Sheet reads the data from the sibling starter folder (or `STL_DATA_DIR`) and writes derived tables only to `cache/`. `.gitignore` excludes `cache/`, the starter folder, and `*.zst`, `*.jsonl`, `*.parquet`, `*.sqlite` and `*.duckdb` files.
- To check, run this in the repository. It prints nothing, because no cache path or data file is tracked:

  ```sh
  git ls-files | grep -iE '^cache/|\.(zst|jsonl|parquet|csv|npz|sqlite|duckdb)$'
  ```

- The screenshots below and the figures quoted in `docs/` are aggregate outputs of the app, not data files.
- Scout Sheet's own code is released under the MIT License; see [LICENSE](LICENSE).

## Screenshots

Regenerate these images with `uv run python scripts/take_screenshots.py`.

![Utility Map](docs/images/utility-map.png)

![Operator Profiler](docs/images/operator-profiler.png)

![Counter Plan for G2 Esports](docs/images/counter-plan.png)

![Printable scouting report](docs/images/scouting-report.png)
