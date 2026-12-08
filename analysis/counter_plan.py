"""Deterministic, evidence-gated scouting tendencies for Counter Plan."""

import math

import pandas as pd

from analysis.abilities import ability_blocks_vision
from analysis.operator import (
    aggressiveness_label,
    aggressiveness_score,
    calculate_buy_rates,
    estimate_spawn_anchors,
    operator_engagements,
)
from analysis.sites import site_label
from analysis.text import location_phrase, team_possessive, time_window_phrase
from analysis.zones import (
    CELL_SIZE,
    casts_for_position,
    default_position_mode,
    eligible_rounds,
    filter_casts,
    match_casts_to_rounds,
    utility_zones,
)


ROUND_KEYS = ["series_id", "game_id", "round_number"]
CONFIDENCE_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def confidence_level(rounds, percentage):
    """Return confidence only when both the sample and prevalence qualify."""
    rounds = int(rounds)
    percentage = float(percentage)
    if rounds >= 40 and percentage >= 50:
        return "High"
    if rounds >= 20 and percentage >= 35:
        return "Medium"
    return None


def _time_window(seconds):
    seconds = pd.to_numeric(seconds, errors="coerce")
    if pd.isna(seconds):
        return "unknown"
    if seconds < 0:
        return "buy phase"
    if seconds < 20:
        return "0–20 s"
    if seconds < 40:
        return "20–40 s"
    return "40 s+"


def _dominant_cast_window(casts):
    buckets = casts["seconds_into_round"].map(_time_window)
    counts = buckets.value_counts()
    if counts.empty:
        return "an unknown time", 0, 0
    return str(counts.index[0]), int(counts.iloc[0]), int(len(buckets))


def _card_confidence(rounds, percentage):
    confidence = confidence_level(rounds, percentage)
    if confidence:
        return confidence
    if int(rounds) >= 20 and 25 <= float(percentage) < 35:
        return "Low"
    return None


def _site_zone_variant(zone_label):
    label = str(zone_label).casefold()
    is_near = label.startswith("near ")
    site_label = label[5:] if is_near else label
    site_label = site_label.split(" (", 1)[0]
    if site_label.endswith(" site"):
        site_letter = site_label[:-5]
        if len(site_letter) == 1 and site_letter.isalpha():
            return site_letter.upper(), is_near
    return None


def _side_gap_confidence(attack, defense):
    sample_size = min(int(attack.get("observed_rounds", 0)), int(defense.get("observed_rounds", 0)))
    if sample_size >= 40:
        return "High"
    if sample_size >= 20:
        return "Medium"
    return None


def _buy_snapshot_fact(side, summary):
    observed = int(summary.get("observed_rounds", 0))
    if not observed:
        return f"No {side} buy-phase observations recorded (0 observed)."
    return (
        f"{int(summary.get('held_rounds', 0)):,}/{observed:,} {side} buy-phase observations "
        f"({summary.get('rate', 0):.0f}%)."
    )


def _utility_cards(
    rounds, casts, team_id, team_name, map_name, side, site_centres, self_scout, position_mode=None,
):
    display_side = "defense" if side == "defender" else "attack"
    if casts.empty:
        return [], []
    denominator = eligible_rounds(rounds, team_id, map_name, side)
    if denominator.empty:
        return [], []
    matched, _ = match_casts_to_rounds(casts, denominator)
    selected = filter_casts(
        matched, seconds_range=(0, 100), include_remote=False, include_buy_phase=True,
    )
    position_mode = position_mode or default_position_mode(selected)
    selected = casts_for_position(selected, position_mode)
    selected["x"] = pd.to_numeric(selected["x"], errors="coerce")
    selected["y"] = pd.to_numeric(selected["y"], errors="coerce")
    selected = selected.dropna(subset=["x", "y"])
    if selected.empty:
        return [], []
    selected["cell_x"] = (selected["x"] / CELL_SIZE).map(math.floor)
    selected["cell_y"] = (selected["y"] / CELL_SIZE).map(math.floor)
    zones = utility_zones(selected, denominator, map_name, site_centres)
    zone_entries = []
    for zone in zones.itertuples(index=False):
        zone_cells = set(zone.cells)
        cell_matches = pd.Series(
            [(cell_x, cell_y) in zone_cells for cell_x, cell_y in zip(selected["cell_x"], selected["cell_y"])],
            index=selected.index,
        )
        ability_matches = selected["ability"].fillna("Unknown").astype(str).eq(str(zone.ability))
        group = selected[ability_matches & cell_matches]
        zone_entries.append({"zone": zone, "group": group, "zone_label": str(zone.site_label)})

    paired_zones = {}
    site_variants = {}
    for index, entry in enumerate(zone_entries):
        variant = _site_zone_variant(entry["zone_label"])
        if variant is None:
            continue
        site_letter, is_near = variant
        key = (str(entry["zone"].ability), site_letter)
        site_variants.setdefault(key, {}).setdefault(is_near, []).append(index)
    paired_indices = set()
    for (_ability, site_letter), variants in site_variants.items():
        if False not in variants or True not in variants:
            continue
        indices = sorted(variants[False] + variants[True])
        paired_indices.update(indices)
        combined_group = pd.concat([zone_entries[index]["group"] for index in indices])
        combined_round_keys = {
            round_key
            for index in indices
            for round_key in zone_entries[index]["zone"].round_keys
        }
        first_zone = zone_entries[indices[0]]["zone"]
        dominant_agent = combined_group["agent"].fillna("Unknown").astype(str).value_counts().index[0]
        paired_zones[indices[0]] = {
            "zone": first_zone._replace(agent=dominant_agent),
            "group": combined_group,
            "zone_label": f"{site_letter} site",
            "location": f"at or near {site_letter} site",
            "rounds_used": len(combined_round_keys),
            "total_rounds": int(first_zone.total_rounds),
            "series_count": len({round_key[0] for round_key in combined_round_keys}),
        }

    cards = []
    standard_setup = []
    for index, entry in enumerate(zone_entries):
        if index in paired_indices and index not in paired_zones:
            continue
        entry = paired_zones.get(index, entry)
        zone = entry["zone"]
        group = entry["group"]
        rounds_used = int(entry.get("rounds_used", zone.rounds_used))
        total_rounds = int(entry.get("total_rounds", zone.total_rounds))
        percentage = 100 * rounds_used / total_rounds if total_rounds else 0
        confidence = _card_confidence(total_rounds, percentage)
        if confidence is None:
            continue
        location = entry.get("location", location_phrase(entry["zone_label"]))
        ability_name = str(zone.ability_name)
        window, window_count, cast_count = _dominant_cast_window(group)
        window_phrase = time_window_phrase(window)
        series_count = int(entry.get("series_count", zone.series_count))
        cast_times = pd.to_numeric(group["seconds_into_round"], errors="coerce")
        buy_phase_share = cast_times.lt(0).sum() / len(cast_times) if not cast_times.empty else 0
        if percentage >= 90 and buy_phase_share >= 0.95:
            standard_setup.append(
                f"{ability_name} {location}: {window_phrase}; used in {rounds_used:,} of "
                f"{total_rounds:,} {display_side} rounds ({percentage:.0f}%)"
            )
            continue
        if self_scout:
            if window == "buy phase":
                tendency = (
                    f"Opponents can expect {ability_name} {location} in {percentage:.0f}% of your "
                    f"{display_side} rounds ({rounds_used:,}/{total_rounds:,}) — {window_phrase}."
                )
            else:
                tendency = (
                    f"Opponents can expect {ability_name} {location} in {percentage:.0f}% of your "
                    f"{display_side} rounds ({rounds_used:,}/{total_rounds:,}), mostly {window_phrase}."
                )
            title = f"Your {ability_name} {location}"
            response = "Consider varying timing or position."
        else:
            timing = window_phrase if window == "buy phase" else f"most casts happen {window_phrase}"
            tendency = (
                f"Expect {ability_name} {location} in {percentage:.0f}% of {display_side} rounds — "
                f"{timing}."
            )
            title = f"{ability_name} {location}"
            category = str(group.iloc[0]["category"])
            if category == "placeable":
                response = "Clear it before you commit."
            elif category in {"smoke", "stall/wall"} and ability_blocks_vision(zone.ability, zone.agent):
                frequency = "every round" if percentage >= 90 else "in most rounds" if percentage >= 50 else "in some rounds"
                response = f"Expect this vision block {frequency}; plan your entry around it."
            elif category == "damage":
                if window == "buy phase":
                    response = f"Don't stack on this spot {location}; expect it waiting when you arrive."
                else:
                    response = f"Don't stack on this spot {location} {window_phrase}."
            elif category == "recon":
                response = "Expect them to know you're there; play cover or shoot the device."
            elif category == "flash":
                response = "Turn away or swing off-angle."
            else:
                response = "Vary your timing or position."
        cards.append({
            "type": "Utility",
            "title": title,
            "tendency": tendency,
            "evidence": f"{rounds_used:,}/{total_rounds:,} rounds ({percentage:.0f}%), {series_count:,} series.",
            "facts": [
                f"{rounds_used:,}/{total_rounds:,} {display_side} rounds ({percentage:.0f}%).",
                (
                    f"{window_count:,}/{cast_count:,} casts: {window_phrase}. {series_count:,} series."
                    if window == "buy phase"
                    else f"{window_count:,}/{cast_count:,} casts {window_phrase}; {series_count:,} series."
                ),
            ],
            "confidence": confidence,
            "confidence_order": CONFIDENCE_ORDER[confidence],
            "frequency": percentage,
            "response": response,
            "rounds": rounds_used,
            "total_rounds": total_rounds,
            "series_count": series_count,
            "category": group.iloc[0]["category"],
            "agent": str(zone.agent),
            "ability": str(zone.ability),
            "map": map_name,
            "side": side,
            "position_mode": position_mode,
            "navigation_tab": "Utility Map",
        })
    return cards, standard_setup


def _operator_cards(
    rounds, buys, kills, damage, spawn_positions, team_id, team_name, map_name, side,
    site_centres, self_scout, spawn_estimates=None,
):
    all_rates = calculate_buy_rates(rounds, buys, team_id, "All maps")
    side_key = side
    display_side = "defense" if side == "defender" else "attack"
    side_rates = calculate_buy_rates(rounds, buys, team_id, "All maps", side=side_key)
    cards = []
    team_rounds = rounds[
        rounds["team_id"].astype(str).eq(str(team_id))
        & rounds["side"].astype(str).str.casefold().eq(str(side_key).casefold())
    ]
    series_count = int(team_rounds["series_id"].nunique())

    if not side_rates["players"].empty:
        primary = side_rates["players"].iloc[0]
        op_rounds = side_rates["overall"]["held_rounds"]
        share = float(primary["share"])
        confidence = _card_confidence(op_rounds, share)
        if confidence:
            player_id = str(primary["player_id"])
            engagements = pd.DataFrame()
            if side_key == "defender":
                engagements = operator_engagements(kills, damage, buys, team_id, "All maps", "defender")
            if not engagements.empty:
                engagements = engagements[engagements["player_id"].astype(str).eq(player_id)].copy()
            times = pd.to_numeric(engagements.get("seconds_into_round", pd.Series(dtype=float)), errors="coerce")
            live_timed = times.notna() & times.ge(0)
            live_times = times[live_timed]
            timing_count = int(len(live_times))
            early_count = int(live_times.between(0, 20, inclusive="left").sum())
            late_count = int(live_times.ge(20).sum())

            anchors = estimate_spawn_anchors(spawn_positions)
            full_anchors = spawn_estimates or {}
            labels = []
            locations = []
            for event in engagements.itertuples(index=False):
                map_key = str(event.map).casefold()
                map_anchors = full_anchors.get(map_key, anchors.get(map_key, {}))
                defender_spawn = map_anchors.get("defender")
                attacker_spawn = map_anchors.get("attacker")
                score = (
                    aggressiveness_score((event.x, event.y), defender_spawn, attacker_spawn)
                    if defender_spawn is not None and attacker_spawn is not None else None
                )
                labels.append(aggressiveness_label(score))
                zone = site_label(event.map, event.x, event.y, site_centres)
                if zone != "Site unknown":
                    locations.append((str(event.map), zone))
            aggression = pd.Series(labels).value_counts()
            aggression_count = int(aggression.sum() - aggression.get("unknown", 0))
            aggressive_count = int(aggression.get("aggressive", 0))
            passive_count = int(aggression.get("passive", 0))
            location = None
            if locations:
                location_frame = pd.DataFrame(locations, columns=["map", "site"])
                if str(map_name).casefold() != "all maps":
                    location_frame = location_frame[
                        location_frame["map"].str.casefold().eq(str(map_name).casefold())
                    ]
                if not location_frame.empty:
                    most_engaged_map = str(location_frame["map"].value_counts().index[0])
                    most_common_site = str(
                        location_frame.loc[
                            location_frame["map"].eq(most_engaged_map), "site",
                        ].value_counts().index[0]
                    )
                    location = f"on {most_engaged_map.title()}, {location_phrase(most_common_site)}"

            early_signal = timing_count >= 10 and early_count / timing_count >= 0.5
            late_signal = timing_count >= 10 and late_count / timing_count >= 0.6
            aggressive_signal = aggression_count >= 10 and aggressive_count / aggression_count >= 0.5
            passive_signal = aggression_count >= 10 and passive_count / aggression_count >= 0.5
            expects_early = early_signal or aggressive_signal
            expects_late = late_signal or passive_signal
            if expects_early and expects_late:
                pattern = "mixed"
            elif expects_early:
                pattern = "early"
            elif expects_late:
                pattern = "late"
            else:
                pattern = "mixed"

            buy_rates = all_rates["by_side"]
            attack = buy_rates.get("attacker", {})
            defense = buy_rates.get("defender", {})
            if self_scout:
                tendency = (
                    f"Opponents can expect {primary['player_name']} to hold your Operator in {share:.0f}% "
                    f"of your {display_side} Operator rounds ({int(primary['rounds']):,}/{op_rounds:,}) across all maps."
                )
                advice = "Consider varying the Operator holder, timing, or angle across maps."
            else:
                tendency = (
                    f"{primary['player_name']} holds {team_possessive(team_name)} Operator in {share:.0f}% of their "
                    f"{display_side} Operator rounds ({int(primary['rounds']):,}/{op_rounds:,}) across all maps."
                )
                if timing_count < 10 and aggression_count < 10:
                    advice = "Use flashes or smokes to clear likely Operator angles rather than dry-peeking."
                elif pattern == "early":
                    zone_detail = f" {location}" if location else " across the map pool"
                    advice = (
                        f"Expect an early, aggressive Op{zone_detail}: don't dry-peek in the first 20 s; "
                        "flash or smoke the angle, or bait with a second player."
                    )
                elif pattern == "late":
                    zone_detail = f" {location}" if location else " across the map pool"
                    advice = (
                        f"Expect a passive Op holding deep{zone_detail} later in the round: avoid wide swings late, "
                        "clear deep angles with utility, and force rotations early."
                    )
                else:
                    zone_detail = f" {location}" if location else " across the map pool"
                    advice = (
                        f"Expect both early pressure and late deep holds{zone_detail}: avoid isolated dry-peeks, "
                        "clear angles with utility, and vary your timing."
                    )

            facts = [
                f"Operator holder share: {int(primary['rounds']):,}/{op_rounds:,} rounds ({share:.0f}%).",
                (
                    f"{_buy_snapshot_fact('defense', defense)} {_buy_snapshot_fact('attack', attack)}"
                ),
            ]
            if timing_count:
                facts.append(
                    f"Timing: {early_count:,}/{timing_count:,} engagements in the first 20 s; "
                    f"{late_count:,}/{timing_count:,} after 20 s."
                )
            if aggression_count:
                facts.append(
                    f"Angles: {aggressive_count:,}/{aggression_count:,} aggressive; "
                    f"{passive_count:,}/{aggression_count:,} passive."
                )
            if not timing_count and not aggression_count:
                facts.append(f"Defense engagement sample: {len(engagements):,} events; angle profile unavailable.")
            cards.append({
                "type": "Operator",
                "title": f"{primary['player_name']} — {display_side} Operator holder · All maps",
                "tendency": tendency,
                "evidence": (
                    f"{int(primary['rounds']):,}/{op_rounds:,} Operator rounds ({share:.0f}% holder share); "
                    f"buy-phase observations: defense {int(defense.get('held_rounds', 0)):,}/{int(defense.get('observed_rounds', 0)):,}, "
                    f"attack {int(attack.get('held_rounds', 0)):,}/{int(attack.get('observed_rounds', 0)):,}; "
                    f"{series_count:,} series."
                ),
                "facts": facts[:4],
                "confidence": confidence,
                "confidence_order": CONFIDENCE_ORDER[confidence],
                "frequency": share,
                "response": advice,
                "rounds": int(primary["rounds"]),
                "total_rounds": int(op_rounds),
                "series_count": series_count,
                "map": "All maps",
                "side": display_side,
                "navigation_tab": "Operator Profiler",
            })

    attack = all_rates["by_side"].get("attacker", {})
    defense = all_rates["by_side"].get("defender", {})
    if attack.get("observed_rounds", 0) >= 20 and defense.get("observed_rounds", 0) >= 20:
        difference = abs(float(attack["rate"]) - float(defense["rate"]))
        if difference >= 10:
            higher_side, higher = ("attack", attack) if attack["rate"] > defense["rate"] else ("defense", defense)
            lower_side, lower = ("defense", defense) if higher_side == "attack" else ("attack", attack)
            confidence = _side_gap_confidence(attack, defense)
            if confidence:
                if self_scout:
                    tendency = (
                        f"Opponents can expect your Operator in {higher['rate']:.0f}% of your {higher_side} rounds "
                        f"versus {lower['rate']:.0f}% on {lower_side} across all maps."
                    )
                    advice = "Consider varying Operator purchase timing between sides."
                else:
                    tendency = (
                        f"{team_name} buy the Operator in {higher['rate']:.0f}% of {higher_side} rounds "
                        f"versus {lower['rate']:.0f}% on {lower_side} (a {difference:.0f}-point gap)."
                    )
                    advice = (
                        f"Expect the Operator more on their {higher_side}; use flashes or smokes to clear angles "
                        "rather than dry-peeking."
                    )
                cards.append({
                    "type": "Side economy",
                    "title": "Operator buy-rate split · All maps",
                    "tendency": tendency,
                    "evidence": (
                        f"{int(higher['held_rounds']):,}/{int(higher['observed_rounds']):,} {higher_side} snapshots "
                        f"({higher['rate']:.0f}%), {int(lower['held_rounds']):,}/{int(lower['observed_rounds']):,} "
                        f"{lower_side} snapshots ({lower['rate']:.0f}%), {difference:.0f} points; "
                        f"{series_count:,} series."
                    ),
                    "facts": [
                        f"{int(higher['held_rounds']):,}/{int(higher['observed_rounds']):,} {higher_side} buy-phase observations ({higher['rate']:.0f}%).",
                        f"{int(lower['held_rounds']):,}/{int(lower['observed_rounds']):,} {lower_side} buy-phase observations ({lower['rate']:.0f}%).",
                        f"{difference:.0f}-point gap across {series_count:,} series.",
                    ],
                    "confidence": confidence,
                    "confidence_order": CONFIDENCE_ORDER[confidence],
                    "frequency": float(higher["rate"]),
                    "response": advice,
                    "rounds": int(higher["observed_rounds"]),
                    "total_rounds": int(higher["eligible_rounds"]),
                    "series_count": series_count,
                    "map": "All maps",
                    "side": display_side,
                    "navigation_tab": "Operator Profiler",
                })
    return cards


def generate_counter_cards(
    rounds, casts, buys, kills, damage, spawn_positions, team_id, team_name, map_name, side,
    site_centres=None, self_scout=False, spawn_estimates=None, position_mode=None,
):
    """Build strong local rule-based cards, ordered by confidence and prevalence."""
    return generate_counter_plan(
        rounds, casts, buys, kills, damage, spawn_positions, team_id, team_name, map_name,
        side, site_centres, self_scout, spawn_estimates, position_mode,
    )["cards"]


def generate_counter_plan(
    rounds, casts, buys, kills, damage, spawn_positions, team_id, team_name, map_name, side,
    site_centres=None, self_scout=False, spawn_estimates=None, position_mode=None,
):
    """Build ranked strong tendencies and lower-confidence watch-list entries."""
    site_centres = site_centres or {}
    utility_cards, standard_setup = _utility_cards(
        rounds, casts, team_id, team_name, map_name, side, site_centres, self_scout, position_mode,
    )
    cards = utility_cards
    cards.extend(_operator_cards(
        rounds, buys, kills, damage, spawn_positions, team_id, team_name, map_name, side,
        site_centres, self_scout, spawn_estimates,
    ))
    sort_key = lambda card: (card["confidence_order"], -card["frequency"], card["type"], card["tendency"])
    strong = sorted((card for card in cards if card["confidence"] != "Low"), key=sort_key)
    watch_list = sorted((card for card in cards if card["confidence"] == "Low"), key=sort_key)
    return {"cards": strong[:8], "watch_list": watch_list, "standard_setup": standard_setup}