"""Shared wording helpers for analysis summaries."""

from collections import Counter, defaultdict

import pandas as pd


def team_possessive(team_name):
    name = str(team_name).strip()
    return f"{name}'" if name.casefold().endswith("s") else f"{name}'s"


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