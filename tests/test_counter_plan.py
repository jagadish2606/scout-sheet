import unittest
from pathlib import Path

import pandas as pd

from analysis.counter_plan import confidence_level, generate_counter_cards, generate_counter_plan
from analysis.sites import load_cached_site_centres
from analysis.zones import (
    casts_for_position,
    default_position_mode,
    eligible_rounds,
    filter_casts,
    match_casts_to_rounds,
    utility_zones,
)


class CounterPlanTests(unittest.TestCase):
    def _empty_buys(self):
        return pd.DataFrame(columns=[
            "team_id", "map", "side", "series_id", "game_id", "round_number",
            "player_id", "player_name", "agent", "has_operator",
        ])

    def _utility_plan(self, used_rounds, live_cast_index=None, in_round_seconds=10):
        live_cast_indices = (
            set() if live_cast_index is None
            else {live_cast_index} if isinstance(live_cast_index, int)
            else set(live_cast_index)
        )
        rounds = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "g2", "map": "Lotus", "side": "defender",
            }
            for number in range(1, 51)
        ])
        casts = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "g2", "map": "Lotus", "side": "defender",
                "player_id": "p1", "player_name": "Player", "agent": "cypher",
                "ability": "trapwire",
                "seconds_into_round": in_round_seconds if number in live_cast_indices else -10,
                "x": 6368.0, "y": 668.2,
            }
            for number in range(1, used_rounds + 1)
        ])
        return generate_counter_plan(
            rounds, casts, self._empty_buys(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "g2", "G2 Esports", "Lotus", "defender",
            {"lotus": {"B": {"x": 6368.0, "y": 668.2}}},
        )

    def test_utility_responses_match_ability_categories(self):
        rounds = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "g2", "map": "Lotus", "side": "defender",
            }
            for number in range(1, 51)
        ])
        abilities = [
            ("cypher", "trapwire"),
            ("jett", "cloudburst"),
            ("raze", "guided-salvo"),
            ("sova", "recon-bolt"),
            ("phoenix", "curveball"),
            ("phoenix", "blaze"),
            ("breach", "fault-line"),
        ]
        casts = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "g2", "map": "Lotus", "side": "defender",
                "player_id": "p1", "player_name": "Player", "agent": agent,
                "ability": ability, "seconds_into_round": 10, "x": 2500.0, "y": 0.0,
            }
            for agent, ability in abilities
            for number in range(1, 51)
        ])
        empty_buys = self._empty_buys()
        cards = generate_counter_plan(
            rounds, casts, empty_buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "g2", "G2 Esports", "Lotus", "defender",
            {"lotus": {"A": {"x": 0.0, "y": 0.0}}},
        )["cards"]
        by_ability = {card["ability"]: card for card in cards if card["type"] == "Utility"}

        self.assertIn("clear it before you commit", by_ability["trapwire"]["response"].casefold())
        self.assertIn("expect this vision block every round", by_ability["cloudburst"]["response"].casefold())
        self.assertIn("plan your entry around it", by_ability["cloudburst"]["response"].casefold())
        self.assertIn("don't stack on this spot", by_ability["guided-salvo"]["response"].casefold())
        self.assertIn("expect them to know you're there", by_ability["recon-bolt"]["response"].casefold())
        self.assertIn("play cover or shoot the device", by_ability["recon-bolt"]["response"].casefold())
        self.assertIn("turn away or swing off-angle", by_ability["curveball"]["response"].casefold())
        self.assertIn("expect this vision block every round", by_ability["blaze"]["response"].casefold())
        self.assertNotIn("clear", by_ability["fault-line"]["response"].casefold())
        self.assertNotIn("vision block", by_ability["fault-line"]["response"].casefold())
        self.assertTrue(all("at near" not in card["tendency"].casefold() for card in by_ability.values()))

        smoke_casts = casts[casts["ability"].eq("cloudburst")].head(30)
        most_rounds_plan = generate_counter_plan(
            rounds, smoke_casts, empty_buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "g2", "G2 Esports", "Lotus", "defender",
            {"lotus": {"A": {"x": 0.0, "y": 0.0}}},
        )
        smoke_card = next(card for card in most_rounds_plan["cards"] if card["type"] == "Utility")
        self.assertIn("in most rounds", smoke_card["response"])
        self.assertNotIn("every round", smoke_card["response"])

    def test_buy_phase_standard_setup_is_not_a_counter_card(self):
        plan = self._utility_plan(46)

        self.assertFalse(any(card["type"] == "Utility" for card in plan["cards"]))
        self.assertEqual(len(plan["standard_setup"]), 1)
        self.assertIn("Trapwire", plan["standard_setup"][0])
        self.assertIn("set up before the round starts — expect it waiting when you arrive", plan["standard_setup"][0])
        self.assertNotIn("during the buy phase", plan["standard_setup"][0])
        self.assertIn("46 of 50", plan["standard_setup"][0])

        exact_threshold = self._utility_plan(45)
        self.assertFalse(any(card["type"] == "Utility" for card in exact_threshold["cards"]))
        self.assertEqual(len(exact_threshold["standard_setup"]), 1)

        one_live_cast = self._utility_plan(46, live_cast_index=1)
        self.assertFalse(any(card["type"] == "Utility" for card in one_live_cast["cards"]))
        self.assertEqual(len(one_live_cast["standard_setup"]), 1)

        two_live_casts = self._utility_plan(46, live_cast_index=(1, 2))
        self.assertFalse(any(card["type"] == "Utility" for card in two_live_casts["cards"]))
        self.assertEqual(len(two_live_casts["standard_setup"]), 1)

        below_cast_threshold = self._utility_plan(46, live_cast_index=(1, 2, 3))
        self.assertTrue(any(card["type"] == "Utility" for card in below_cast_threshold["cards"]))
        self.assertEqual(below_cast_threshold["standard_setup"], [])

        below_threshold = self._utility_plan(44)
        self.assertTrue(any(card["type"] == "Utility" for card in below_threshold["cards"]))
        self.assertEqual(below_threshold["standard_setup"], [])

    def test_buy_phase_utility_card_says_to_expect_it_waiting(self):
        plan = self._utility_plan(40)
        card = next(card for card in plan["cards"] if card["type"] == "Utility")

        self.assertIn("set up before the round starts — expect it waiting when you arrive", card["tendency"])
        self.assertIn("set up before the round starts — expect it waiting when you arrive", card["facts"][1])
        self.assertNotIn("during the buy phase", " ".join([card["tendency"], *card["facts"], card["response"]]))

    def test_later_in_round_utility_card_uses_later_timing_wording(self):
        plan = self._utility_plan(40, live_cast_index=range(1, 41), in_round_seconds=30)
        card = next(card for card in plan["cards"] if card["type"] == "Utility")

        self.assertIn("later in the round", card["tendency"])

    def test_site_and_near_site_zones_combine_distinct_rounds_in_cards_and_watch_list(self):
        rounds = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "c9", "map": "Lotus", "side": "defender",
            }
            for number in range(1, 51)
        ])
        site_centres = {"lotus": {"A": {"x": 0.0, "y": 0.0}}}
        empty_events = pd.DataFrame()

        def make_plan(site_rounds, near_rounds):
            casts = pd.DataFrame([
                {
                    "series_id": "s1", "game_id": "g1", "round_number": number,
                    "team_id": "c9", "map": "Lotus", "side": "defender",
                    "player_id": "p1", "player_name": "Player", "agent": "cypher",
                    "ability": "trapwire", "seconds_into_round": 10.0,
                    "x": x, "y": 0.0,
                }
                for x, cast_rounds in ((0.0, site_rounds), (2500.0, near_rounds))
                for number in cast_rounds
            ])
            return generate_counter_plan(
                rounds, casts, self._empty_buys(), empty_events, empty_events, empty_events,
                "c9", "Cloud9", "Lotus", "defender", site_centres,
            )

        main_plan = make_plan(range(1, 21), range(20, 40))
        main_utility_cards = [card for card in main_plan["cards"] if card["type"] == "Utility"]
        self.assertEqual(len(main_utility_cards), 1)
        self.assertEqual(main_utility_cards[0]["title"], "Trapwire at or near A site")
        self.assertEqual(main_utility_cards[0]["rounds"], 39)
        self.assertEqual(main_utility_cards[0]["frequency"], 78.0)

        watch_plan = make_plan(range(1, 9), range(8, 16))
        watch_utility_cards = [card for card in watch_plan["watch_list"] if card["type"] == "Utility"]
        self.assertEqual(len(watch_utility_cards), 1)
        self.assertEqual(watch_utility_cards[0]["title"], "Trapwire at or near A site")
        self.assertEqual(watch_utility_cards[0]["rounds"], 15)
        self.assertEqual(watch_utility_cards[0]["frequency"], 30.0)

    def test_top_utility_card_matches_merged_estimated_landing_zone(self):
        rounds = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "c9", "map": "Lotus", "side": "defender",
            }
            for number in range(1, 51)
        ])
        casts = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "c9", "map": "Lotus", "side": "defender",
                "player_id": "p1", "player_name": "OXY", "agent": "cypher",
                "ability": "trapwire", "seconds_into_round": 10.0,
                "x": caster_x, "y": 100.0, "landing_x": landing_x,
                "landing_y": 100.0, "estimated": True,
            }
            for landing_x, caster_x, start in ((10000.0, 100.0, 1), (10400.0, 5000.0, 16))
            for number in range(start, start + 15)
        ])
        site_centres = {"lotus": {"A": {"x": 10000.0, "y": 100.0}}}
        position_mode = default_position_mode(casts)
        position_casts = casts_for_position(casts, position_mode)
        empty_buys = pd.DataFrame(columns=[
            "team_id", "map", "side", "series_id", "game_id", "round_number",
            "player_id", "player_name", "agent", "has_operator",
        ])
        map_zones = utility_zones(position_casts, rounds, "Lotus", site_centres)
        plan = generate_counter_plan(
            rounds, casts, empty_buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "c9", "Cloud9", "Lotus", "defender", site_centres, position_mode=position_mode,
        )
        utility_cards = [card for card in plan["cards"] if card["type"] == "Utility"]

        self.assertEqual(position_mode, "Estimated landing")
        self.assertEqual(len(map_zones), 1)
        self.assertEqual(utility_cards[0]["rounds"], 30)
        self.assertEqual(utility_cards[0]["total_rounds"], 50)
        self.assertEqual(utility_cards[0]["frequency"], 60.0)
        self.assertEqual(
            (utility_cards[0]["rounds"], utility_cards[0]["total_rounds"], utility_cards[0]["frequency"]),
            (int(map_zones.iloc[0]["rounds_used"]), int(map_zones.iloc[0]["total_rounds"]), map_zones.iloc[0]["percentage"]),
        )
        self.assertEqual(utility_cards[0]["position_mode"], "Estimated landing")

    def test_cloud9_lotus_defense_counter_card_matches_cached_utility_map_zone(self):
        cache_dir = Path(__file__).parent.parent / "cache"
        rounds_path = cache_dir / "rounds.parquet"
        casts_path = cache_dir / "casts.parquet"
        if not rounds_path.is_file() or not casts_path.is_file():
            self.skipTest("Local GRID cache is not available")

        rounds = pd.read_parquet(rounds_path)
        casts = pd.read_parquet(casts_path)
        cloud9_rounds = rounds[rounds["team_name"].astype(str).str.casefold().eq("cloud9")]
        if cloud9_rounds.empty:
            self.skipTest("Cloud9 rounds are not present in the local GRID cache")
        team_id = cloud9_rounds["team_id"].astype(str).value_counts().index[0]
        team_rounds = rounds[rounds["team_id"].astype(str).eq(team_id)]
        team_casts = casts[casts["team_id"].astype(str).eq(team_id)]
        site_centres = load_cached_site_centres(cache_dir) if (cache_dir / "site_centres.json").is_file() else {}
        denominator = eligible_rounds(team_rounds, team_id, "Lotus", "defender")
        if denominator.empty:
            self.skipTest("Cloud9 Lotus defense rounds are not present in the local GRID cache")
        matched, _ = match_casts_to_rounds(team_casts, denominator)
        filtered = filter_casts(
            matched, seconds_range=(0, 100), include_remote=False, include_buy_phase=True,
        )
        position_mode = default_position_mode(filtered)
        all_category_zones = utility_zones(
            casts_for_position(filtered, position_mode), denominator, "Lotus", site_centres,
        )
        empty_buys = pd.DataFrame(columns=[
            "team_id", "map", "side", "series_id", "game_id", "round_number",
            "player_id", "player_name", "agent", "has_operator",
        ])
        plan = generate_counter_plan(
            team_rounds, team_casts, empty_buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            team_id, "Cloud9", "Lotus", "defender", site_centres, self_scout=True,
            position_mode=position_mode,
        )
        utility_cards = [card for card in plan["cards"] if card["type"] == "Utility"]
        self.assertTrue(utility_cards)
        card = utility_cards[0]
        top_zone = all_category_zones.iloc[0]
        self.assertEqual(card["ability"], top_zone["ability"])
        self.assertEqual(
            (card["rounds"], card["total_rounds"], card["frequency"]),
            (int(top_zone["rounds_used"]), int(top_zone["total_rounds"]), top_zone["percentage"]),
        )

        map_filters = filter_casts(
            matched, category=card["category"], agent=card["agent"], seconds_range=(0, 100),
            include_remote=False, include_buy_phase=True,
        )
        card_filter_zones = utility_zones(
            casts_for_position(map_filters, card["position_mode"]), denominator, "Lotus", site_centres,
        )
        matching_zones = card_filter_zones[card_filter_zones["ability"].eq(card["ability"])]
        self.assertFalse(matching_zones.empty)
        self.assertEqual(
            (card["rounds"], card["total_rounds"], card["frequency"]),
            (
                int(matching_zones.iloc[0]["rounds_used"]),
                int(matching_zones.iloc[0]["total_rounds"]),
                matching_zones.iloc[0]["percentage"],
            ),
        )
    @staticmethod
    def _operator_profile_tables(early=False, aggressive=False):
        rounds = pd.DataFrame([
            {
                "series_id": "s1", "game_id": map_name.lower(), "round_number": number,
                "team_id": "c9", "map": map_name, "side": "defender",
            }
            for map_name in ("Lotus", "Ascent")
            for number in range(1, 21)
        ])
        buys = pd.DataFrame([
            {
                "series_id": row.series_id, "game_id": row.game_id, "round_number": row.round_number,
                "team_id": "c9", "map": row.map, "side": row.side, "player_id": "p1",
                "player_name": "OXY", "agent": "jett", "has_operator": True,
            }
            for row in rounds.itertuples(index=False)
        ])
        kills = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "ascent", "map": "Ascent", "round_number": number,
                "killer_id": "p1", "killer_name": "OXY", "killer_team_id": "c9",
                "killer_side": "defender", "killer_agent": "jett", "victim_id": f"v{number}",
                "weapon": "operator", "seconds_into_round": 5 if early else 35 + number,
                "killer_x": 950 if aggressive else 50, "killer_y": 0,
            }
            for number in range(1, 11)
        ])
        spawn_positions = pd.DataFrame([
            {"map": map_name, "side": side, "x": x, "y": 0}
            for map_name in ("Lotus", "Ascent")
            for side, x in (("defender", 0), ("attacker", 1000))
        ])
        return rounds, buys, kills, spawn_positions

    def test_confidence_threshold_boundaries(self):
        self.assertEqual(confidence_level(40, 50), "High")
        self.assertEqual(confidence_level(60, 49.9), "Medium")
        self.assertEqual(confidence_level(20, 35), "Medium")
        self.assertIsNone(confidence_level(19, 100))
        self.assertIsNone(confidence_level(40, 34.9))

    def test_utility_cards_count_each_ability_in_its_own_rounds(self):
        rounds = pd.DataFrame([
            {
                "series_id": "s1" if number <= 25 else "s2", "game_id": "g1",
                "round_number": number, "team_id": "c9", "map": "Lotus", "side": "defender",
            }
            for number in range(1, 51)
        ])
        casts = pd.DataFrame([
            {
                "series_id": "s1" if number <= 25 else "s2", "game_id": "g1",
                "round_number": number, "team_id": "c9", "map": "Lotus", "side": "defender",
                "player_id": "p1", "player_name": "OXY", "agent": "cypher",
                "ability": ability, "seconds_into_round": 10.0, "x": 100.0, "y": 100.0,
            }
            for ability, limit in (("trapwire", 30), ("spycam", 10))
            for number in range(1, limit + 1)
        ])
        buys = pd.DataFrame([
            {
                "series_id": row.series_id, "game_id": row.game_id, "round_number": row.round_number,
                "team_id": "c9", "map": "Lotus", "side": "defender", "player_id": "p1",
                "player_name": "OXY", "agent": "cypher", "has_operator": False,
            }
            for row in rounds.itertuples(index=False)
        ])
        empty_events = pd.DataFrame()
        cards = generate_counter_cards(
            rounds, casts, buys, empty_events, empty_events, pd.DataFrame(), "c9", "Cloud9",
            "Lotus", "defender", {"lotus": {"A": {"x": 200.0, "y": 200.0}}}, self_scout=True,
        )

        utility_cards = [card for card in cards if card["type"] == "Utility"]
        self.assertEqual(len(utility_cards), 1)
        card = utility_cards[0]
        self.assertIn("mostly in the first 20 s", card["tendency"])
        self.assertEqual(card["evidence"], "30/50 rounds (60%), 2 series.")
        self.assertEqual(card["confidence"], "High")
        self.assertIn(
            "Opponents can expect Trapwire at A site in 60% of your defense rounds (30/50)",
            card["tendency"],
        )
        self.assertEqual(card["response"], "Consider varying timing or position.")
        self.assertEqual(len(card["facts"]), 2)
        self.assertEqual(card["agent"], "cypher")
        self.assertEqual(card["navigation_tab"], "Utility Map")

    def test_operator_and_side_economy_cards_use_round_counts_and_self_scout_language(self):
        rounds = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "c9", "map": "Lotus", "side": side,
            }
            for side, start in (("defender", 1), ("attacker", 51))
            for number in range(start, start + 50)
        ])
        buys = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": row.round_number,
                "team_id": "c9", "map": "Lotus", "side": row.side, "player_id": "p1",
                "player_name": "OXY", "agent": "jett",
                "has_operator": row.side == "defender" and row.round_number <= 20
                or row.side == "attacker" and row.round_number <= 52,
            }
            for row in rounds.itertuples(index=False)
        ])
        cards = generate_counter_cards(
            rounds, pd.DataFrame(), buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "c9", "Cloud9", "Lotus", "defender",
        )

        by_type = {card["type"]: card for card in cards}
        self.assertIn("Operator", by_type)
        self.assertIn("Side economy", by_type)
        self.assertEqual(by_type["Operator"]["confidence"], "Medium")
        self.assertIn("OXY holds Cloud9's Operator in 100%", by_type["Operator"]["tendency"])
        self.assertIn("20/20", by_type["Operator"]["tendency"])
        self.assertNotIn("Early/late", by_type["Operator"]["tendency"])
        self.assertNotIn("first 20 s", by_type["Operator"]["response"])
        self.assertEqual(by_type["Operator"]["map"], "All maps")
        self.assertEqual(by_type["Side economy"]["confidence"], "High")
        self.assertIn("40% of defense rounds versus 4% on attack", by_type["Side economy"]["tendency"])

        sparse_buys = buys[buys["side"].eq("defender") | buys["round_number"].le(55)]
        sparse_cards = generate_counter_cards(
            rounds, pd.DataFrame(), sparse_buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "c9", "Cloud9", "Lotus", "defender",
        )
        self.assertNotIn("Side economy", {card["type"] for card in sparse_cards})

        self_cards = generate_counter_cards(
            rounds, pd.DataFrame(), buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "c9", "Cloud9", "Lotus", "defender", self_scout=True,
        )
        self_economy = next(card for card in self_cards if card["type"] == "Side economy")
        self.assertIn("your Operator", self_economy["tendency"])
        self.assertIn("Consider varying", self_economy["response"])
        self.assertNotIn("Expect the Operator more", self_economy["response"])
        self.assertNotIn("dry-peek", self_economy["response"])

    def test_side_buy_rate_gap_is_a_main_card_even_when_prevalence_is_low(self):
        rounds = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "team-a", "map": "Lotus", "side": side,
            }
            for side, start in (("defender", 1), ("attacker", 51))
            for number in range(start, start + 50)
        ])
        buys = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": row.round_number,
                "team_id": "team-a", "map": "Lotus", "side": row.side,
                "player_id": "p1", "player_name": "Player", "agent": "jett",
                "has_operator": (row.side == "defender" and row.round_number <= 15)
                or (row.side == "attacker" and row.round_number <= 55),
            }
            for row in rounds.itertuples(index=False)
        ])

        plan = generate_counter_plan(
            rounds, pd.DataFrame(), buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "team-a", "Test Team", "Lotus", "defender",
        )
        card = next(card for card in plan["cards"] if card["type"] == "Side economy")

        self.assertIn("30% of defense rounds versus 10% on attack", card["tendency"])
        self.assertEqual(card["confidence"], "High")
        self.assertNotIn(card, plan["watch_list"])

    def test_operator_location_uses_selected_map_engagements_only(self):
        rounds, buys, kills, spawn_positions = self._operator_profile_tables()
        centres = {
            "ascent": {"A": {"x": 50.0, "y": 0.0}},
            "lotus": {"B": {"x": 50.0, "y": 0.0}},
        }

        lotus_plan = generate_counter_plan(
            rounds, pd.DataFrame(), buys, kills, pd.DataFrame(), spawn_positions,
            "c9", "G2 Esports", "Lotus", "defender", centres,
        )
        ascent_plan = generate_counter_plan(
            rounds, pd.DataFrame(), buys, kills, pd.DataFrame(), spawn_positions,
            "c9", "G2 Esports", "Ascent", "defender", centres,
        )
        lotus_response = next(card for card in lotus_plan["cards"] if card["type"] == "Operator")["response"]
        ascent_response = next(card for card in ascent_plan["cards"] if card["type"] == "Operator")["response"]

        self.assertIn("across the map pool", lotus_response)
        self.assertNotIn("Ascent A site", lotus_response)
        self.assertIn("on Ascent, at A site", ascent_response)

    def test_operator_late_passive_profile_never_gets_first_twenty_advice(self):
        rounds, buys, kills, spawn_positions = self._operator_profile_tables()

        plan = generate_counter_plan(
            rounds, pd.DataFrame(), buys, kills, pd.DataFrame(), spawn_positions,
            "c9", "G2 Esports", "Lotus", "defender",
        )
        card = next(card for card in plan["cards"] if card["type"] == "Operator")

        self.assertEqual(card["map"], "All maps")
        self.assertIn("40/40", card["tendency"])
        self.assertIn("late", card["response"])
        self.assertIn("passive Op holding deep", card["response"])
        self.assertNotIn("first 20 s", card["response"])
        self.assertIn("No attack buy-phase observations recorded (0 observed)", " ".join(card["facts"]))
        self.assertNotIn("attack 0/0 (0%)", " ".join(card["facts"]))

    def test_operator_early_aggressive_profile_gets_matching_advice(self):
        rounds, buys, kills, spawn_positions = self._operator_profile_tables(early=True, aggressive=True)

        plan = generate_counter_plan(
            rounds, pd.DataFrame(), buys, kills, pd.DataFrame(), spawn_positions,
            "c9", "G2 Esports", "Ascent", "defender",
        )
        card = next(card for card in plan["cards"] if card["type"] == "Operator")

        self.assertIn("early, aggressive Op", card["response"])
        self.assertIn("first 20 s", card["response"])

    def test_operator_cards_prefer_saved_full_data_anchors_over_team_proxy(self):
        rounds, buys, kills, spawn_positions = self._operator_profile_tables(early=True)

        plan = generate_counter_plan(
            rounds, pd.DataFrame(), buys, kills, pd.DataFrame(), spawn_positions,
            "c9", "G2 Esports", "Ascent", "defender",
            spawn_estimates={"ascent": {"defender": (1000.0, 0.0), "attacker": (0.0, 0.0)}},
        )
        card = next(card for card in plan["cards"] if card["type"] == "Operator")

        self.assertIn("early, aggressive Op", card["response"])
        self.assertIn("aggressive", " ".join(card["facts"]))

    def test_operator_mixed_profile_mentions_both_early_and_late_patterns(self):
        rounds, buys, kills, spawn_positions = self._operator_profile_tables()
        kills.loc[:4, "seconds_into_round"] = 5
        kills.loc[:4, "killer_x"] = 950
        kills.loc[5:, "killer_x"] = 50

        plan = generate_counter_plan(
            rounds, pd.DataFrame(), buys, kills, pd.DataFrame(), spawn_positions,
            "c9", "G2 Esports", "Lotus", "defender",
        )
        card = next(card for card in plan["cards"] if card["type"] == "Operator")

        self.assertIn("both early pressure and late deep holds", card["response"])

    def test_self_scout_operator_response_uses_our_point_of_view(self):
        rounds, buys, kills, spawn_positions = self._operator_profile_tables(early=True, aggressive=True)

        plan = generate_counter_plan(
            rounds, pd.DataFrame(), buys, kills, pd.DataFrame(), spawn_positions,
            "c9", "Cloud9", "Lotus", "defender", self_scout=True,
        )
        card = next(card for card in plan["cards"] if card["type"] == "Operator")

        self.assertIn("your Operator", card["tendency"])
        self.assertIn("Consider varying", card["response"])
        self.assertNotIn("dry-peek", card["response"])
        self.assertNotIn("Expect an", card["response"])

    def test_watch_list_includes_twenty_five_to_under_thirty_five_percent(self):
        rounds = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "c9", "map": "Lotus", "side": "defender",
            }
            for number in range(1, 51)
        ])
        casts = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "c9", "map": "Lotus", "side": "defender", "player_id": "p1",
                "player_name": "OXY", "agent": "cypher", "ability": "trapwire",
                "seconds_into_round": 5, "x": cell * 1200 + 100, "y": 100,
            }
            for cell, count in ((0, 13), (1, 17), (2, 18))
            for number in range(1, count + 1)
        ])
        buys = pd.DataFrame([
            {
                "series_id": "s1", "game_id": "g1", "round_number": number,
                "team_id": "c9", "map": "Lotus", "side": "defender", "player_id": "p1",
                "player_name": "OXY", "agent": "jett", "has_operator": False,
            }
            for number in range(1, 51)
        ])

        plan = generate_counter_plan(
            rounds, casts, buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "c9", "G2 Esports", "Lotus", "defender",
        )

        percentages = {round(card["frequency"]) for card in plan["watch_list"]}
        self.assertEqual(percentages, {26, 34})
        self.assertTrue(all(card["confidence"] == "Low" for card in plan["watch_list"]))
        self.assertTrue(all(card["frequency"] < 35 for card in plan["watch_list"]))

    def test_cards_sort_by_confidence_then_frequency_and_limit_to_eight(self):
        rounds = pd.DataFrame([
            {
                "series_id": "s1" if number <= 25 else "s2", "game_id": "g1",
                "round_number": number, "team_id": "c9", "map": "Lotus", "side": "defender",
            }
            for number in range(1, 51)
        ])
        casts = pd.DataFrame([
            {
                "series_id": "s1" if number <= 25 else "s2", "game_id": "g1",
                "round_number": number, "team_id": "c9", "map": "Lotus", "side": "defender",
                "player_id": "p1", "player_name": "OXY", "agent": "cypher",
                "ability": "trapwire", "seconds_into_round": 10.0,
                "x": cell * 1200 + 100.0, "y": 100.0,
            }
            for cell in range(9)
            for number in range(1, (41 if cell == 0 else 26))
        ])
        buys = pd.DataFrame([
            {
                "series_id": "s1" if number <= 25 else "s2", "game_id": "g1",
                "round_number": number, "team_id": "c9", "map": "Lotus", "side": "defender",
                "player_id": "p1", "player_name": "OXY", "agent": "cypher", "has_operator": False,
            }
            for number in range(1, 51)
        ])

        cards = generate_counter_cards(
            rounds, casts, buys, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            "c9", "Cloud9", "Lotus", "defender",
        )

        self.assertEqual(len(cards), 8)
        self.assertEqual(cards[0]["confidence"], "High")
        self.assertEqual(cards[0]["frequency"], 80.0)
        self.assertTrue(all(card["confidence_order"] == 0 for card in cards))


if __name__ == "__main__":
    unittest.main()