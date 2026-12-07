# Scout Sheet — JetBrains Tools

Scout Sheet was built in PyCharm Professional with two JetBrains coding agents. Junie wrote the application code. Air agent sessions wrote the documentation and fixed the problems that the documentation work uncovered. This page says what each tool did and where the git history shows it.

## The tools

| Tool | What it did | When |
| --- | --- | --- |
| PyCharm Professional | The IDE for the whole project: code review, running the app, the terminal and the tests. | Throughout |
| Junie in PyCharm | Wrote the application code across 15 tasks, recorded as 14 commits. | 25–26 November 2026 |
| Air agent sessions in PyCharm | Wrote the documentation, reviewed the README from a fresh clone and made two fixes, in 4 commits. | 7 December 2026 |

## PyCharm Professional

- The PyCharm project files in `.idea` were committed with the first commit, `71a3974`. `.idea/misc.xml` points the interpreter at the project's own `.venv`, and `.idea/vcs.xml` maps the project to Git.
- The local `.idea/workspace.xml`, which is git-ignored, records PyCharm Professional build `PY-263.7307.351`.
- I ran the app (`uv run streamlit run app.py`) and the tests (`uv run python -m unittest discover -s tests`) from PyCharm, and checked each agent result in the running app before giving the next task.

## Junie: the application code

I gave Junie one focused task at a time. The commits group into these areas:

| Area | Commits |
| --- | --- |
| Project setup and data pipeline | `71a3974`, `f5f8206` |
| Utility Map | `583d5ce`, `de2642c` |
| Operator Profiler | `1ba2541`, `c1ce24f` |
| Counter Plan | `7e0e30e`, `e68f37d` |
| Estimated landing positions | `78d1b17`, `2276322` |
| Printable report | `3828ff1` |
| Full 857-series cache and circuits | `dece1b3` |
| Team selectors, zone merging, final polish | `0e93e5c`, `469ccd4` |

At the end of this phase (`469ccd4`) the project had 80 automated tests.

## Air agent sessions: documentation and fixes

| Commit | Work |
| --- | --- |
| `b8ca7c7` | Wrote `docs/METHODOLOGY.md` and made zones consistent across tabs. |
| `3fde578` | Wrote `docs/AI_WORKFLOW_STORY.md`. |
| `860c0c6` | Reviewed the README from a fresh clone, retook three screenshots and made the numbers consistent. |
| `6828c7d` | Replaced player IDs with player names in the Utility Map. |

## Four real problems the agents found or fixed

**1. Advice that contradicted its own evidence (`e68f37d`, Junie).** The first Counter Plan (`7e0e30e`) gave "first 20 s" advice against any Operator player with enough engagements, including a late, passive one. Thirteen minutes later, `e68f37d` tied the advice to the timing and aggression data, with a test for the late, passive case.

**2. Two tabs that calculated the same habit differently (`b8ca7c7`, Air).** While writing the methodology, the agent noticed that Counter Plan counted single 4 m cells at the caster position, while the Utility Map used merged zones and estimated landing points. The fix moved the zone logic into one shared function in `analysis/zones.py`. Two new tests check that the top Counter Plan utility card and the top Utility Map zone report the same rounds and percentage. The test count went from 80 to 82.

**3. Screenshots older than the code (`860c0c6`, Air).** The fresh-clone review ran steps 3 to 6 of "Run it yourself" in order and confirmed with `git ls-files` that no GRID data or cache is tracked. It also found that three README screenshots were out of date: they showed the team selector as `Name [team_id]`, which `0e93e5c` had already removed, had no Circuit selector, and showed a percentage from before the zone fix. All three were retaken.

**4. Player IDs in the dropdown (`6828c7d`, Air).** The Utility Map player list showed each player as `name [player_id]`. It now shows names only. The same change made a player whose name is spelled two ways appear once instead of twice, and tells players who share a name apart by team instead of by ID. Three new tests cover this, taking the count from 82 to 85.

## Final numbers

- 857 VALORANT series processed.
- 160 teams across 10 circuits.
- 89 automated tests.

## What is evidence and what is my account

- **From git:** every commit hash, subject, date, diff and test count on this page.
- **From `.idea`:** that this is a PyCharm Professional project.
- **My account:** which agent did which work, and the count of 15 Junie tasks. Git records one author for every commit, and only the subjects of `b8ca7c7` and `3fde578` name Air.
