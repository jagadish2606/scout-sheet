# Scout Sheet — AI Workflow Story

## The challenge

Scout Sheet is my entry for the Cloud9 x JetBrains Sky's The Limit 2026 hackathon: a VALORANT opponent-scouting tool that turns GRID match feeds into a Utility Map, an Operator Profiler and a Counter Plan a coach can read before a match.

Producing code was not the hard part. The hard part was making sure every percentage and every line of advice on screen was true to the data underneath it.

## How I worked

I acted as product owner and reviewer; coding agents in JetBrains Air and PyCharm wrote the code. I gave the agent one focused task at a time, then opened the running app and checked the result before giving it the next one.

The git history shows that rhythm: 15 commits with specific subjects such as "Utility Map screen", "Counter Plan tab" and "Estimated landing positions", and fixes that follow a feature by minutes.

## Four moments where review caught a real problem

**1. Advice that contradicted its own evidence.** The first Counter Plan (`7e0e30e`) told coaches "Don't dry-peek … in the first 20 s" whenever an Operator player had 10 or more timed engagements at a known site, whatever the timing said. A late, passive Operator got early-round advice printed beside numbers showing the opposite. Thirteen minutes later, `e68f37d` ("Counter Plan advice matches evidence") tied the advice to the data. "First 20 s" now appears only when at least half of the engagements are early or aggressive; a late, passive profile is told to expect "a passive Op holding deep". The test `test_operator_late_passive_profile_never_gets_first_twenty_advice` keeps it that way.

**2. Landing ranges that all hit the cap.** `78d1b17` added estimated landing points: the app projects the aim direction until it meets a wall or a maximum range. On the map, thrown abilities were landing at the range limit instead of at walls. Under 40 minutes later, `2276322` lowered every thrown-range cap (Recon Bolt's from 76 m to 62 m), limited short placements to 5 m and Trapwire to 8 m, and added a calibration step that cuts a cap by 20% when more than 40% of rays reach it. The cache build now prints a sanity report that flags any ability whose median distance equals its limit.

**3. Team IDs shown to users.** The team selector read `Name [team_id]`, exposing a GRID identifier that means nothing to a coach. `0e93e5c` changed the labels to `Name · N series`, and a test asserts the ID is absent.

**4. The agent caught its own inconsistency.** While writing `docs/METHODOLOGY.md`, the agent noticed that Counter Plan counted single 4 m cells at the caster position, while the Utility Map used merged zones and estimated landing points. The same habit showed two numbers: Cloud9's Toxic Screen at Lotus B site on defense was 70/134 rounds (52%) on one tab and 71/134 (53%) on the other. I asked for one shared function. `b8ca7c7` moved the zone logic into `analysis/zones.py` for both tabs, and a regression test checks that the top Counter Plan utility card and the top Utility Map zone report identical rounds and percentage for Cloud9 / Lotus / defense.

## Results

- All 857 VALORANT series in the GRID data are processed; 817 of them produced round data.
- 160 teams are selectable across 10 circuits: VCT Americas, Masters and eight Game Changers circuits.
- 82 automated tests pass.
- Three analysis tabs, a self-scout mode and a printable report.

## What I learned

- **Small tasks make review possible.** One task per request meant I could tell which change caused what I saw on screen.
- **Review in the running app.** I found three of the four problems by reading the screen the way a coach would.
- **Turn every caught problem into a test.** Each fix above landed with a test, so the problem cannot return unnoticed.
- **Ask the agent to explain its work.** Writing the methodology in plain language made the agent re-read its own code, and that is where the fourth problem surfaced.
- **Keep the judgement.** The agent brought speed. Deciding what a coach can trust stayed with me.
