"""Shared wording helpers for analysis summaries."""

from collections import Counter, defaultdict

import pandas as pd


def team_possessive(team_name):
    name = str(team_name).strip()
    return f"{name}'" if name.casefold().endswith("s") else f"{name}'s"


def location_phrase(label):
    location = str(label or "").strip()
    normalized = location.casefold()
    if normalized in {"", "site unknown", "unlabeled area"}:
        return "in an unlabeled area"
    if normalized == "mid":
        return "in mid"
    if normalized.startswith("near "):
        return f"near {location[5:]}"
    if " site" in normalized:
        return f"at {location}"
    return f"in {location}"


def time_window_phrase(bucket):
    return {
        "buy phase": "set up before the round starts — expect it waiting when you arrive",
        "0–20 s": "in the first 20 s",
        "20–40 s": "later in the round",
        "40 s+": "later in the round",
    }.get(str(bucket), "at an unknown time")


def standard_setup_line(items):
    if not items:
        return None
    return f"Standard setup: {'; '.join(str(item) for item in items)}."


def player_labels(players, team_name=None):
    """Return readable, ID-keyed player labels, disambiguating shared names by team."""
    records = defaultdict(list)
    for _, row in players.iterrows():
        player_id = row.get("player_id")
        if pd.isna(player_id):
            continue
        player_id = str(player_id).strip()
        if not player_id:
            continue
        records[player_id].append(row)

    player_names = {}
    player_teams = {}
    for player_id, rows in records.items():
        names = [
            str(row.get("player_name")).strip()
            for row in rows
            if pd.notna(row.get("player_name")) and str(row.get("player_name")).strip()
        ]
        name_counts = Counter(names)
        player_names[player_id] = (
            min(name_counts, key=lambda name: (-name_counts[name], name.casefold(), name))
            if name_counts else "Unknown player"
        )

        teams = [
            str(row.get("team_name")).strip()
            for row in rows
            if pd.notna(row.get("team_name")) and str(row.get("team_name")).strip()
        ]
        team_counts = Counter(teams)
        player_teams[player_id] = (
            min(team_counts, key=lambda team: (-team_counts[team], team.casefold(), team))
            if team_counts else str(team_name or "").strip()
        )

    name_counts = Counter(name.casefold() for name in player_names.values())
    labels = {}
    for player_id, name in player_names.items():
        if name_counts[name.casefold()] == 1:
            labels[player_id] = name
            continue
        team = player_teams[player_id]
        labels[player_id] = f"{name} ({team})" if team else name

    collisions = defaultdict(list)
    for player_id, label in labels.items():
        collisions[label.casefold()].append(player_id)
    for player_ids in collisions.values():
        if len(player_ids) < 2:
            continue
        for index, player_id in enumerate(sorted(player_ids), start=1):
            labels[player_id] = f"{labels[player_id]} #{index}"
    return labels