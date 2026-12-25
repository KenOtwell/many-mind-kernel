"""Wake events (Ken, 2026-12-19; build order step 3): the conditions that give an NPC a prompt without player text.

A wake makes an NPC ELIGIBLE; the round policy still chooses. Edges only, never a standing condition; the first view of a
session is a baseline. The pending reasons are shown to the NPC as news when it fires, and cleared only once its prompt was
answered.
"""
from __future__ import annotations

import asyncio

import pytest

from progeny.api import routes
from progeny.src import agent_scheduler, identity_kernel, round_policy, wakes
from progeny.src.identity_kernel import IdentityKernel
from progeny.src.wakes import HostileFact, SceneView, WakeBoard, WakeDetector, place_name, speech_wakes
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_inputtext_event
from tests.test_round_abort import Watched, _patched, _scene, _turn
from tests.test_round_delivery import Frames, _state  # noqa: F401  (_state is an autouse fixture)

REG = frozenset({"Lydia", "Belethor", "Ysolda"})


def V(listed=(), far=(), hostile=None, hostile_near=(), combat=(), registered=REG, location="Whiterun", version=1, facts=None):
    """A scene view: `listed` names are near, `far` names are listed but far away; `facts` is the scene poll's hostile_facts."""
    return SceneView(location=location, list_version=version,
                     listed={**{n: False for n in listed}, **{n: True for n in far}},
                     hostile=dict(hostile or {}), hostile_near=frozenset(hostile_near),
                     in_combat=frozenset(combat), registered=frozenset(registered),
                     hostile_facts={f.name.casefold(): f for f in (facts or [])})


def kinds(postings) -> list[tuple[str, str, str]]:
    return [(p.agent_id, p.kind, p.subject) for p in postings]


def detector(named=("Belethor", "Ysolda", "Lydia")) -> tuple[WakeDetector, list[float]]:
    clock = [0.0]
    return WakeDetector(is_named=lambda n: n in named, clock=lambda: clock[0]), clock


class TestEdgesOnly:
    def test_the_first_view_is_a_baseline_and_wakes_nobody(self):
        d, _ = detector()
        assert d.observe(V(listed=["Lydia"], hostile={"Bear": 1}, hostile_near=["Bear"], combat=["Lydia"])) == []

    def test_the_first_list_after_a_reset_shows_what_was_already_there(self):
        d, _ = detector()
        d.observe(V(version=0))
        assert d.observe(V(listed=["Lydia", "Bear"], hostile={"Bear": 1}, hostile_near=["Bear"], version=1)) == []

    def test_a_standing_condition_wakes_nobody_again(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"], version=1))
        first = d.observe(V(listed=["Lydia", "Bear"], hostile={"Bear": 1}, hostile_near=["Bear"], version=2))
        again = d.observe(V(listed=["Lydia", "Bear"], hostile={"Bear": 1}, hostile_near=["Bear"], version=3))
        assert kinds(first) == [("Lydia", "hostile_seen", "Bear")] and again == []

    def test_a_reset_makes_the_next_view_a_baseline_again(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"]))
        d.reset()
        assert d.observe(V(listed=["Lydia"], hostile={"Bear": 1}, hostile_near=["Bear"], version=2)) == []


class TestCombat:
    def test_it_starts_and_it_stops(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia", "Belethor"]))
        started = d.observe(V(listed=["Lydia", "Belethor"], combat=["Lydia"], version=2))
        ended = d.observe(V(listed=["Lydia", "Belethor"], version=3))
        assert sorted(kinds(started)) == [("Belethor", "combat_started", "combat"), ("Lydia", "combat_started", "combat")]
        assert "Lydia" in started[0].text
        assert sorted(kinds(ended)) == [("Belethor", "combat_ended", "combat"), ("Lydia", "combat_ended", "combat")]

    def test_another_joining_a_fight_is_not_a_new_start(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"], combat=["Lydia"]))
        assert d.observe(V(listed=["Lydia"], combat=["Lydia", "Bandit"], version=2)) == []

    def test_only_npcs_in_earshot_or_fighting_are_woken(self):
        d, _ = detector()
        d.observe(V(listed=["Belethor"], far=["Ysolda"]))
        woken = {p.agent_id for p in d.observe(V(listed=["Belethor"], far=["Ysolda"], combat=["Lydia"], version=2))}
        assert woken == {"Belethor", "Lydia"}  # Ysolda is far away and not fighting


class TestDangerousBeings:
    def test_a_hostile_coming_into_range_wakes_those_in_earshot_so_they_can_prepare(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"], far=["Ysolda"]))
        out = d.observe(V(listed=["Lydia", "Bear"], far=["Ysolda"], hostile={"Bear": 1}, hostile_near=["Bear"], version=2))
        assert kinds(out) == [("Lydia", "hostile_seen", "Bear")]
        assert out[0].text == "A hostile Bear is in range, not known to be attacking."

    def test_the_words_claim_only_what_the_game_says(self):
        """2026-12-22: "has appeared, close by" read as a bear on top of them and NPCs charged bears that were out of sight."""
        d, _ = detector()
        d.observe(V(listed=["Lydia"]))
        out = d.observe(V(listed=["Lydia", "Bear"], hostile={"Bear": 1}, hostile_near=["Bear"], version=2))
        assert "close by" not in out[0].text and "appeared" not in out[0].text

    def test_one_seen_far_off_then_in_range(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"]))
        far = d.observe(V(listed=["Lydia"], far=["Wolf"], hostile={"Wolf": 1}, version=2))
        near = d.observe(V(listed=["Lydia", "Wolf"], hostile={"Wolf": 1}, hostile_near=["Wolf"], version=3))
        assert kinds(far) == [("Lydia", "hostile_seen", "Wolf")] and far[0].text == "A hostile Wolf is far away."
        assert kinds(near) == [("Lydia", "hostile_near", "Wolf")] and near[0].text == "The hostile Wolf is now in range."
        assert "closing" not in near[0].text      # nothing measures movement

    def test_more_of_them_is_no_news_while_nobody_is_fighting(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia", "Wolf"], hostile={"Wolf": 1}, hostile_near=["Wolf"]))
        assert d.observe(V(listed=["Lydia", "Wolf"], hostile={"Wolf": 3}, hostile_near=["Wolf"], version=2)) == []

    def test_but_it_is_once_there_is_a_fight(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia", "Wolf"], hostile={"Wolf": 1}, hostile_near=["Wolf"], combat=["Lydia"]))
        out = d.observe(V(listed=["Lydia", "Wolf"], hostile={"Wolf": 3}, hostile_near=["Wolf"], combat=["Lydia"], version=2))
        assert kinds(out) == [("Lydia", "hostile_seen", "Wolf")] and "3 hostile Wolfs in range" in out[0].text

    def test_one_leaving_is_a_resolution_not_a_wake_and_comes_after_the_hold(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Bear"], hostile={"Bear": 1}, hostile_near=["Bear"]))
        assert d.observe(V(listed=["Lydia"], version=2)) == []      # gone from the list: not gone yet
        clock[0] += wakes.HOSTILE_HOLD_SECONDS
        out = d.observe(V(listed=["Lydia"], version=3))
        assert len(out) == 1 and out[0].kind == "hostile_gone" and out[0].agent_id == ""
        assert out[0].resolves == ("hostile_seen", "hostile_near", "hostile_closing", "hostile_attacking")
        assert d.observe(V(listed=["Lydia"], version=4)) == []      # said once

    def test_a_harmless_animal_is_not_a_danger(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"]))
        assert d.observe(V(listed=["Lydia", "Rabbit"], version=2)) == []  # listed, not marked hostile, not an agent


class TestAHostileThatFlickers:
    """The game lists creatures as they come in and out of range: 27 `hostile_seen` against 5 `hostile_gone` in one session."""

    BEAR = dict(hostile={"Bear": 1}, hostile_near=["Bear"])

    def test_dropping_off_the_list_and_coming_back_is_the_same_bear(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia"]))
        first = d.observe(V(listed=["Lydia", "Bear"], version=2, **self.BEAR))
        woken = []
        for version in range(3, 9):
            clock[0] += 6                                            # a list every ~6 s
            woken += d.observe(V(listed=["Lydia"] + (["Bear"] if version % 2 else []), version=version,
                                 **(self.BEAR if version % 2 else {})))
        assert kinds(first) == [("Lydia", "hostile_seen", "Bear")] and woken == []

    def test_going_far_and_coming_near_again_is_not_closing_in(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia"]))
        d.observe(V(listed=["Lydia", "Bear"], version=2, **self.BEAR))
        clock[0] += 6
        d.observe(V(listed=["Lydia"], far=["Bear"], hostile={"Bear": 1}, version=3))
        clock[0] += 6
        assert d.observe(V(listed=["Lydia", "Bear"], version=4, **self.BEAR)) == []

    def test_one_to_two_to_one_is_no_news(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Bear"], **self.BEAR))
        out = d.observe(V(listed=["Lydia", "Bear"], hostile={"Bear": 2}, hostile_near=["Bear"], version=2))
        clock[0] += 6
        out += d.observe(V(listed=["Lydia", "Bear"], version=3, **self.BEAR))
        assert out == []

    def test_back_after_the_hold_is_new_again_and_the_old_one_was_declared_gone(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia"]))
        d.observe(V(listed=["Lydia", "Bear"], version=2, **self.BEAR))
        clock[0] += wakes.HOSTILE_HOLD_SECONDS
        gone = d.observe(V(listed=["Lydia"], version=3))
        clock[0] += 6
        again = d.observe(V(listed=["Lydia", "Bear"], version=4, **self.BEAR))
        assert [p.kind for p in gone] == ["hostile_gone"] and kinds(again) == [("Lydia", "hostile_seen", "Bear")]

    def test_a_reset_forgets_what_was_held(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Bear"], **self.BEAR))
        d.reset()
        d.observe(V(listed=["Lydia"], version=2))
        clock[0] += wakes.HOSTILE_HOLD_SECONDS
        assert d.observe(V(listed=["Lydia"], version=3)) == []      # nothing was held, so nothing is gone


class TestNpcsComingAndGoing:
    def test_a_named_npc_arriving_wakes_the_others_in_earshot_and_itself(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"]))
        out = d.observe(V(listed=["Lydia", "Belethor"], version=2))
        assert sorted(kinds(out)) == [("Belethor", "self_arrived", "Belethor"), ("Lydia", "arrived", "Belethor")]

    def test_an_unnamed_npc_arriving_wakes_only_itself(self):
        d, _ = detector(named=("Lydia",))
        d.observe(V(listed=["Lydia"]))
        out = d.observe(V(listed=["Lydia", "Belethor"], version=2))
        assert kinds(out) == [("Belethor", "self_arrived", "Belethor")]

    def test_leaving_earshot_is_leaving_whether_it_goes_far_or_unlisted(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Belethor", "Ysolda"]))
        assert d.observe(V(listed=["Lydia"], far=["Belethor"], version=2)) == []   # held: it may be back by the next list
        clock[0] += wakes.PRESENCE_HOLD_SECONDS
        out = d.observe(V(listed=["Lydia"], far=["Belethor"], version=3))  # Belethor far, Ysolda unlisted
        assert sorted(kinds(out)) == [("Belethor", "self_left", "Belethor"), ("Lydia", "left", "Belethor"),
                                      ("Lydia", "left", "Ysolda"), ("Ysolda", "self_left", "Ysolda")]

    def test_a_creature_is_not_an_agent_so_it_wakes_nobody_by_arriving(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"]))
        assert d.observe(V(listed=["Lydia", "Rabbit"], version=2)) == []

    def test_an_npc_that_merely_registers_while_already_listed_did_not_arrive(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia", "Belethor"], registered={"Lydia"}))
        assert d.observe(V(listed=["Lydia", "Belethor"], registered={"Lydia", "Belethor"}, version=2)) == []

    def test_the_dead_do_not_leave(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia", "Belethor"]))
        out = d.observe(V(listed=["Lydia"], registered={"Lydia", "Ysolda"}, version=2))  # Belethor died: not registered
        assert out == []


class TestPeopleThatFlicker:
    """2026-12-24, Riverwood: "Sigrid has come near. Sigrid has gone out of earshot." over and over, wake lists of eight."""

    def test_dropping_off_the_list_and_coming_back_is_not_a_departure_or_an_arrival(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Belethor"]))
        woken = []
        for version in range(2, 10):
            clock[0] += 6
            woken += d.observe(V(listed=["Lydia"] + (["Belethor"] if version % 2 else []), version=version))
        assert woken == []

    def test_going_far_and_coming_near_again_is_the_same(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Belethor"]))
        clock[0] += 6
        d.observe(V(listed=["Lydia"], far=["Belethor"], version=2))
        clock[0] += 6
        assert d.observe(V(listed=["Lydia", "Belethor"], version=3)) == []

    def test_gone_for_the_hold_is_a_departure_once(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Belethor"]))
        d.observe(V(listed=["Lydia"], version=2))
        clock[0] += wakes.PRESENCE_HOLD_SECONDS
        out = d.observe(V(listed=["Lydia"], version=3))
        assert sorted(kinds(out)) == [("Belethor", "self_left", "Belethor"), ("Lydia", "left", "Belethor")]
        assert d.observe(V(listed=["Lydia"], version=4)) == []

    def test_back_after_the_hold_is_an_arrival(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Belethor"]))
        d.observe(V(listed=["Lydia"], version=2))
        clock[0] += wakes.PRESENCE_HOLD_SECONDS
        d.observe(V(listed=["Lydia"], version=3))
        clock[0] += 6
        out = d.observe(V(listed=["Lydia", "Belethor"], version=4))
        assert ("Belethor", "self_arrived", "Belethor") in kinds(out)

    def test_a_new_arrival_is_not_delayed(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"]))
        assert ("Belethor", "self_arrived", "Belethor") in kinds(d.observe(V(listed=["Lydia", "Belethor"], version=2)))

    def test_a_cell_change_is_not_held_and_does_not_fire_a_departure_a_minute_later(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Belethor"], location="Bannered Mare"))
        d.observe(V(listed=["Lydia", "Belethor"], location="Whiterun"))
        d.observe(V(listed=["Lydia", "Ysolda"], location="Whiterun", version=2))      # the move resolves: Belethor is not here
        clock[0] += wakes.SETTLE_SECONDS + 1
        d.observe(V(listed=["Lydia", "Ysolda"], location="Whiterun", version=3))
        clock[0] += wakes.PRESENCE_HOLD_SECONDS + 1
        assert d.observe(V(listed=["Lydia", "Ysolda"], location="Whiterun", version=4)) == []

    def test_a_reset_forgets_who_was_held(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Belethor"]))
        d.reset()
        d.observe(V(listed=["Lydia"], version=2))
        clock[0] += wakes.PRESENCE_HOLD_SECONDS
        assert d.observe(V(listed=["Lydia"], version=3)) == []


class TestThePlaceTheNpcsAreTold:
    RIVERWOOD = "(Context new location: Riverwood outdoors ,Hold: Whiterun, current date Sundas, 12:01 PM, 17th of Summer, 4E 201, current weather: pleasant,)"

    def test_the_games_sentence_is_a_place(self):
        assert place_name(self.RIVERWOOD) == "Riverwood (Whiterun Hold)"
        assert place_name("(Context new location:  outdoors ,Hold: Falkreath, current date Sundas, 1:11 PM, 17th of Summer, 4E 201,)") == "outdoors in Falkreath Hold"
        assert place_name("(Context new location: Skyrim, outdoors, current date Sundas, 10:05 AM, 17th of Summer, 4E 201,)") == "outdoors in Skyrim"

    def test_a_plain_name_is_left_alone(self):
        assert place_name("The Bannered Mare") == "The Bannered Mare" and place_name("") == ""

    def test_the_move_wakes_name_the_place_not_the_sentence(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia", "Belethor"], location="The Bannered Mare"))
        d.observe(V(listed=["Lydia", "Belethor"], location=self.RIVERWOOD))
        out = d.observe(V(listed=["Lydia"], location=self.RIVERWOOD, version=2))
        assert ("Lydia", "player_entered", "Riverwood (Whiterun Hold)") in kinds(out)
        assert [p.text for p in out if p.kind == "player_entered"] == ["The player has come into Riverwood (Whiterun Hold)."]
        assert [p.text for p in out if p.kind == "player_left"] == ["The player has left The Bannered Mare."]


def fact(name="Wolf", distance=900.0, **kw) -> HostileFact:
    return HostileFact(name=name, distance=distance, **kw)


class TestHostilesFromTheScenePoll:
    """Scene poller v2 (2026-12-24): a creature's combat flag and target, and how fast it is coming."""

    def _seen(self, *facts_):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Belethor"], facts=()))
        return d, clock

    def test_a_creature_attacking_an_npc_wakes_those_in_earshot_and_the_target_is_told_you(self):
        d, _ = self._seen()
        out = d.observe(V(listed=["Lydia", "Belethor", "Wolf"], hostile={"Wolf": 1}, hostile_near=["Wolf"], version=2,
                          facts=[fact(in_combat=True, target="Lydia")]))
        attacking = {p.agent_id: p.text for p in out if p.kind == "hostile_attacking"}
        assert attacking == {"Belethor": "The hostile Wolf is attacking Lydia.", "Lydia": "The hostile Wolf is attacking you."}

    def test_a_creature_attacking_the_player_is_told_as_the_player(self):
        d, _ = self._seen()
        out = d.observe(V(listed=["Lydia", "Belethor"], version=2, facts=[fact(in_combat=True, targets_player=True, target="Ken")]))
        assert {p.text for p in out if p.kind == "hostile_attacking"} == {"The hostile Wolf is attacking the player."}

    def test_a_creature_fighting_a_deer_is_not_the_npcs_business(self):
        d, _ = self._seen()
        assert d.observe(V(listed=["Lydia"], version=2, facts=[fact(in_combat=True, target="Deer")])) == []

    def test_a_flickering_flag_is_one_fight_and_a_new_target_is_news(self):
        d, clock = self._seen()
        a = d.observe(V(listed=["Lydia", "Belethor"], version=2, facts=[fact(in_combat=True, target="Lydia")]))
        clock[0] += 6
        d.observe(V(listed=["Lydia", "Belethor"], version=3, facts=[fact(in_combat=False)]))
        clock[0] += 6
        again = d.observe(V(listed=["Lydia", "Belethor"], version=4, facts=[fact(in_combat=True, target="Lydia")]))
        clock[0] += 6
        other = d.observe(V(listed=["Lydia", "Belethor"], version=5, facts=[fact(in_combat=True, target="Belethor")]))
        assert [p.kind for p in a] == ["hostile_attacking"] * 2 and again == []
        assert {p.text for p in other} == {"The hostile Wolf is attacking Belethor.", "The hostile Wolf is attacking you."}

    def test_after_the_hold_a_second_fight_is_news_again(self):
        d, clock = self._seen()
        d.observe(V(listed=["Lydia"], version=2, facts=[fact(in_combat=True, target="Lydia")]))
        d.observe(V(listed=["Lydia"], version=3, facts=[]))
        clock[0] += wakes.HOSTILE_ATTACK_HOLD_SECONDS
        d.observe(V(listed=["Lydia"], version=4, facts=[]))
        assert [p.kind for p in d.observe(V(listed=["Lydia"], version=5, facts=[fact(in_combat=True, target="Lydia")]))] == ["hostile_attacking"]

    def test_a_fight_already_on_when_the_session_starts_is_a_baseline(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia"], facts=[fact(in_combat=True, target="Lydia")]))
        assert d.observe(V(listed=["Lydia"], version=2, facts=[fact(in_combat=True, target="Lydia")])) == []

    def test_names_match_without_case(self):
        d, _ = self._seen()
        out = d.observe(V(listed=["Lydia"], version=2, facts=[fact(name="wolf", in_combat=True, target="lydia")]))
        assert [p.text for p in out] == ["The hostile wolf is attacking you."]

    def test_one_coming_fast_is_news_once_and_then_not_until_the_repeat_gap(self):
        d, clock = self._seen()
        fast = fact(closing=wakes.CLOSING_UNITS_PER_SECOND + 50, distance=1400.0)
        first = d.observe(V(listed=["Lydia", "Belethor"], version=2, facts=[fast]))
        again = d.observe(V(listed=["Lydia", "Belethor"], version=3, facts=[fast]))
        assert [p.kind for p in first] == ["hostile_closing"] * 2 and again == []
        assert first[0].text == "The hostile Wolf is coming at the player fast, roughly 20 m away."
        d.observe(V(listed=["Lydia", "Belethor"], version=4, facts=[fact()]))                    # no longer
        clock[0] += 10
        assert d.observe(V(listed=["Lydia", "Belethor"], version=5, facts=[fast])) == []          # inside the repeat gap
        d.observe(V(listed=["Lydia", "Belethor"], version=6, facts=[fact()]))
        clock[0] += wakes.CLOSING_REPEAT_SECONDS
        assert [p.kind for p in d.observe(V(listed=["Lydia", "Belethor"], version=7, facts=[fast]))] == ["hostile_closing"] * 2

    def test_slow_or_unknown_or_already_fighting_or_too_far_is_not_closing(self):
        d, _ = self._seen()
        for n, f in enumerate([fact(closing=wakes.CLOSING_UNITS_PER_SECOND - 1), fact(closing=None),
                               fact(closing=500.0, in_combat=True, target="Deer"), fact(closing=500.0, distance=99999.0)], start=2):
            assert d.observe(V(listed=["Lydia"], version=n, facts=[f])) == []

    def test_the_first_sight_says_how_far_and_that_it_is_not_fighting_when_the_poll_knows(self):
        d, _ = self._seen()
        out = d.observe(V(listed=["Lydia", "Bear"], hostile={"Bear": 1}, hostile_near=["Bear"], version=2,
                          facts=[fact(name="Bear", distance=2100.0)]))
        assert [p.text for p in out if p.kind == "hostile_seen"] == ["A hostile Bear is in range, roughly 30 m away, and is not fighting."]

    def test_without_the_poll_the_old_words_stand(self):
        d, _ = self._seen()
        out = d.observe(V(listed=["Lydia", "Bear"], hostile={"Bear": 1}, hostile_near=["Bear"], version=2))
        assert out[0].text == "A hostile Bear is in range, not known to be attacking."

    def test_a_hostile_that_is_gone_resolves_the_attack_and_the_approach_too(self):
        board = WakeBoard()
        board.post("Lydia", "hostile_attacking", "Wolf", "The hostile Wolf is attacking you.")
        board.post("Belethor", "hostile_closing", "Wolf", "The hostile Wolf is coming at the player fast.")
        holders = board.resolve_all("hostile_gone", "Wolf", "The hostile Wolf is gone.",
                                    ("hostile_seen", "hostile_near", "hostile_closing", "hostile_attacking"))
        assert sorted(holders) == ["Belethor", "Lydia"]


class TestThePlayerChangesCell:
    def _moved(self):
        d, clock = detector()
        d.observe(V(listed=["Lydia", "Belethor"], location="Bannered Mare"))
        return d, clock

    def test_the_move_waits_for_the_next_list_which_says_who_is_here(self):
        d, clock = self._moved()
        assert d.observe(V(listed=["Lydia", "Belethor"], location="Whiterun")) == []  # no new list yet
        out = d.observe(V(listed=["Lydia", "Ysolda"], location="Whiterun", version=2))
        assert sorted(kinds(out)) == [("Belethor", "player_left", "Bannered Mare"), ("Lydia", "player_entered", "Whiterun"),
                                      ("Ysolda", "player_entered", "Whiterun")]

    def test_the_changes_the_move_causes_are_not_arrivals_or_departures(self):
        d, clock = self._moved()
        d.observe(V(listed=["Lydia", "Belethor"], location="Whiterun"))
        d.observe(V(listed=["Lydia", "Ysolda"], location="Whiterun", version=2))
        clock[0] += 5
        assert d.observe(V(listed=["Lydia"], location="Whiterun", version=3)) == []  # still settling

    def test_after_it_settles_arrivals_count_again(self):
        d, clock = self._moved()
        d.observe(V(listed=["Lydia"], location="Whiterun"))
        d.observe(V(listed=["Lydia"], location="Whiterun", version=2))
        clock[0] += wakes.SETTLE_SECONDS + 1
        out = d.observe(V(listed=["Lydia", "Belethor"], location="Whiterun", version=3))
        assert ("Belethor", "self_arrived", "Belethor") in kinds(out)

    def test_a_move_with_no_list_in_time_is_dropped_quietly(self):
        d, clock = self._moved()
        d.observe(V(listed=["Lydia", "Belethor"], location="Whiterun"))
        clock[0] += wakes.MOVE_RESOLVE_SECONDS + 1
        assert d.observe(V(listed=["Lydia", "Belethor"], location="Whiterun")) == []

    def test_the_first_place_is_not_a_move(self):
        d, _ = detector()
        d.observe(V(listed=["Lydia"], location="Unknown"))
        assert d.observe(V(listed=["Lydia"], location="Whiterun", version=2)) == []


class TestSpeechToAnNpc:
    @staticmethod
    def _line(speaker, listener, speech="Hello."):
        return TypedEvent(event_type="_speech", local_ts="t", game_ts=1.0, raw_data="{}",
                          parsed_data={"speaker": speaker, "listener": listener, "speech": speech})

    def test_the_npc_it_was_said_to_is_woken(self):
        out = speech_wakes([self._line("Belethor", "Lydia")], REG)
        assert kinds(out) == [("Lydia", "spoken_to", "Belethor")] and out[0].text == "Belethor spoke to you."

    def test_the_players_speech_and_lines_to_the_player_wake_nobody(self):
        assert speech_wakes([self._line("Ken", "Lydia"), self._line("Lydia", "Ken")], REG,
                            is_non_agent=lambda n: n == "Ken") == []

    def test_an_empty_line_wakes_nobody(self):
        assert speech_wakes([self._line("Belethor", "Lydia", "  ")], REG) == []


class FakeClock:
    def __init__(self): self.now = 0.0
    def __call__(self): return self.now


class TestTheBoard:
    def test_the_same_reason_within_the_window_is_one_reason_with_a_count(self):
        clock = FakeClock(); board = WakeBoard(clock=clock)
        board.post("Lydia", "hostile_seen", "Wolf", "A hostile Wolf has appeared.")
        clock.now = 2; board.post("Lydia", "hostile_seen", "Wolf", "There are now 2 hostile Wolfs.")
        shown, ids = board.view("Lydia")
        assert len(ids) == 1 and shown[0]["what"] == "There are now 2 hostile Wolfs. (x2)"

    def test_after_the_window_it_is_a_new_reason(self):
        clock = FakeClock(); board = WakeBoard(clock=clock)
        board.post("Lydia", "hostile_seen", "Wolf", "first")
        clock.now = wakes.COALESCE_SECONDS + 1; board.post("Lydia", "hostile_seen", "Wolf", "second")
        assert len(board.view("Lydia")[1]) == 2

    def test_a_different_subject_is_a_different_reason(self):
        board = WakeBoard()
        board.post("Lydia", "hostile_seen", "Wolf", "a"); board.post("Lydia", "hostile_seen", "Bear", "b")
        assert len(board.pending("Lydia")) == 2

    def test_the_oldest_go_when_over_the_cap(self):
        board = WakeBoard(max_pending=3)
        for n in range(5):
            board.post("Lydia", "k", f"s{n}", f"t{n}")
        assert [w.subject for w in board.pending("Lydia")] == ["s2", "s3", "s4"]

    def test_a_silent_reason_makes_it_eligible_but_is_not_shown(self):
        board = WakeBoard()
        board.post("Lydia", "player_spoke", "Ken", "", silent=True)
        shown, ids = board.view("Lydia")
        assert board.has("Lydia") and shown == [] and len(ids) == 1

    def test_the_reasons_are_shown_oldest_first_with_their_age(self):
        clock = FakeClock(); board = WakeBoard(clock=clock)
        board.post("Lydia", "a", "x", "first"); clock.now = 10; board.post("Lydia", "b", "y", "second"); clock.now = 14
        assert board.view("Lydia")[0] == [{"what": "first", "seconds_ago": 14}, {"what": "second", "seconds_ago": 4}]

    def test_clearing_drops_what_was_shown_and_keeps_what_came_after(self):
        board = WakeBoard()
        board.post("Lydia", "a", "x", "shown")
        _, ids = board.view("Lydia")
        board.post("Lydia", "b", "y", "posted after the prompt was built")
        board.clear("Lydia", ids)
        assert [w.text for w in board.pending("Lydia")] == ["posted after the prompt was built"]

    def test_a_resolution_reaches_only_those_still_holding_the_earlier_reason(self):
        board = WakeBoard()
        board.post("Lydia", "hostile_seen", "Bear", "A hostile Bear has appeared.")
        board.post("Belethor", "combat_started", "combat", "Fighting.")
        holders = board.resolve_all("hostile_gone", "Bear", "The hostile Bear is gone.", ("hostile_seen", "hostile_near"))
        assert holders == ["Lydia"] and not any(w.kind == "hostile_gone" for w in board.pending("Belethor"))
        assert [w.kind for w in board.pending("Lydia")] == ["hostile_seen", "hostile_gone"]

    def test_a_reset_empties_it(self):
        board = WakeBoard(); board.post("Lydia", "a", "x", "t"); board.reset()
        assert not board.has("Lydia")


class TestThePolicySeesIt:
    def test_a_pending_wake_raises_priority_in_proportion_to_proximity(self):
        near = round_policy.NpcSignal("a", distance=100)
        far = round_policy.NpcSignal("b", distance=2500)
        gain = lambda s: round_policy.priority(NpcSignalWithWake(s)) - round_policy.priority(s)  # noqa: E731
        assert gain(near) > gain(far) > 0

    def test_a_far_npc_with_a_wake_does_not_jump_ahead_of_a_near_one_that_is_otherwise_as_ready(self):
        near_idle = round_policy.priority(round_policy.NpcSignal("a", distance=100, staleness=1.0))
        far_woken = round_policy.priority(round_policy.NpcSignal("b", distance=2500, staleness=1.0, has_wake=True))
        assert far_woken < near_idle

    def test_but_a_wake_can_outweigh_a_modest_difference_in_distance(self):
        nearer = round_policy.priority(round_policy.NpcSignal("a", distance=100, staleness=1.0))
        woken = round_policy.priority(round_policy.NpcSignal("b", distance=300, staleness=1.0, has_wake=True))
        assert woken > nearer


def NpcSignalWithWake(signal: round_policy.NpcSignal) -> round_policy.NpcSignal:
    import dataclasses
    return dataclasses.replace(signal, has_wake=True)


def _beings(*entries):
    """The game's list: (name, far_away, [status marks])."""
    return TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="(beings in range)",
                      parsed_data={"beings": [{"name": n, "far_away": far, "status": list(marks)} for n, far, marks in entries]})


def _tick(events, ids=("Lydia", "Belethor"), scene=None) -> TickPackage:
    return TickPackage(events=list(events), active_npc_ids=list(ids), scene=_scene(scene), player_name="Ken")


def _block(llm: Watched, agent: str) -> dict:
    from tests.fixtures.factories import prompt_payload
    prompt = [m for _, a, m in llm.history if a == agent][-1]
    return prompt_payload(prompt)["agents"][0]


@pytest.fixture
def seeded(monkeypatch):
    """Everyone has a seeded profile (so is named); nothing is fetched from Qdrant."""
    monkeypatch.setattr(identity_kernel, "_cache", {n: IdentityKernel(agent_id=n, slug=n.lower(), bio_text="a person")
                                                    for n in ("Lydia", "Belethor", "Ysolda")})


class TestThroughThePipeline:
    @pytest.mark.asyncio
    async def test_a_hostile_arriving_is_news_to_those_in_earshot_when_they_next_fire_and_is_then_answered(self, seeded):
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_tick([_beings(("Lydia", False, ()), ("Belethor", False, ()))]))
            await routes.ingest_tick(_tick([_beings(("Lydia", False, ()), ("Belethor", False, ()),
                                                    ("Bear", False, ("hostile",)))]))
            assert routes._wake_board.has("Lydia") and routes._wake_board.has("Belethor")
            await routes.ingest_tick(_turn("Hello everyone!", ["Lydia", "Belethor"]), emit=Frames())
        shown = _block(llm, "Lydia")["wake"]
        assert [w["what"] for w in shown] == ["A hostile Bear is in range, not known to be attacking."]
        assert isinstance(shown[0]["seconds_ago"], int) and shown[0]["seconds_ago"] >= 0
        assert not routes._wake_board.has("Lydia") and not routes._wake_board.has("Belethor")  # answered, so cleared

    @pytest.mark.asyncio
    async def test_loading_into_a_scene_with_a_bear_already_there_wakes_nobody(self, seeded):
        listing = _beings(("Lydia", False, ()), ("Bear", False, ("hostile",)))
        with _patched(Watched()):
            await routes.ingest_tick(_tick([listing], ids=["Lydia"]))
            await routes.ingest_tick(_tick([listing], ids=["Lydia"]))
        assert not routes._wake_board.has("Lydia")

    @pytest.mark.asyncio
    async def test_a_wake_makes_an_npc_eligible_it_does_not_fire_it(self, seeded, monkeypatch):
        """Room for one. Lydia (farther) has the wake, Belethor (nearer) has none: the wake outweighs the distance, and
        only one of them fires; the other keeps whatever is pending."""
        monkeypatch.setattr(round_policy, "ROUND_SIZE", 1)
        near = {"Belethor": 100.0, "Lydia": 300.0}
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_tick([_beings(("Lydia", False, ()))], scene=near))
            await routes.ingest_tick(_tick([_beings(("Lydia", False, ()), ("Bear", False, ("hostile",)))], scene=near))
            assert routes._wake_board.has("Lydia") and not routes._wake_board.has("Belethor")
            await routes.ingest_tick(_turn("Hello everyone!", ["Lydia", "Belethor"], near), emit=Frames())
        assert [a for _, a in llm.calls] == ["Lydia"]

    @pytest.mark.asyncio
    async def test_hearing_the_player_is_a_silent_wake_cleared_when_the_npc_fires(self, seeded, monkeypatch):
        monkeypatch.setattr(round_policy, "ROUND_SIZE", 1)
        near = {"Belethor": 100.0, "Lydia": 900.0}
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Hello everyone!", ["Lydia", "Belethor"], near), emit=Frames())
        assert [a for _, a in llm.calls] == ["Belethor"]
        assert "wake" not in _block(llm, "Belethor")             # the player's words are not shown as news
        assert not routes._wake_board.has("Belethor")            # it fired, so its reason is cleared
        assert routes._wake_board.has("Lydia")                   # she heard it and waits, eligible

    @pytest.mark.asyncio
    async def test_a_wake_is_not_cleared_if_the_generation_never_answered(self, seeded):
        gate = asyncio.Event()
        llm = Watched(gates={"Lydia": gate})
        ids = ["Lydia"]
        with _patched(llm):
            await routes.ingest_tick(_tick([_beings(("Lydia", False, ()))], ids=ids))
            await routes.ingest_tick(_tick([_beings(("Lydia", False, ()), ("Bear", False, ("hostile",)))], ids=ids))
            first = asyncio.create_task(routes.ingest_tick(_turn("Lydia, look out!", ids), emit=Frames()))
            await asyncio.wait_for(llm.started["Lydia"].wait(), 2)
            second = asyncio.create_task(routes.ingest_tick(_turn("Lydia, again!", ids), emit=Frames()))
            await asyncio.sleep(0.05)
            assert any(w.kind == "hostile_seen" for w in routes._wake_board.pending("Lydia"))  # cancelled: still pending
            gate.set()
            await asyncio.wait_for(asyncio.gather(first, second), 5)
        assert not routes._wake_board.has("Lydia")  # shown again in round two, answered, cleared

    @pytest.mark.asyncio
    async def test_a_tier_3_stub_shows_no_wake_so_it_keeps_it(self, seeded, monkeypatch):
        real = agent_scheduler._compute_tier
        monkeypatch.setattr(agent_scheduler, "_compute_tier",
                            lambda info, pos, cfg: 3 if info is not None and info.agent_id == "Lydia" else real(info, pos, cfg))
        ids = ["Lydia", "Belethor"]
        with _patched(Watched()):
            await routes.ingest_tick(_tick([_beings(("Lydia", False, ()), ("Belethor", False, ()))], ids=ids))
            await routes.ingest_tick(_tick([_beings(("Lydia", False, ()), ("Belethor", False, ()),
                                                    ("Bear", False, ("hostile",)))], ids=ids))
            await routes.ingest_tick(_turn("Hello everyone!", ids), emit=Frames())
        assert not any(w.kind == "hostile_seen" for w in routes._wake_board.pending("Belethor"))  # a full block answered it
        assert any(w.kind == "hostile_seen" for w in routes._wake_board.pending("Lydia"))         # the stub did not

    @pytest.mark.asyncio
    async def test_a_line_said_to_an_npc_wakes_it(self, seeded):
        line = TypedEvent(event_type="_speech", local_ts="t", game_ts=1.0, raw_data="{}",
                          parsed_data={"speaker": "Belethor", "listener": "Lydia", "speech": "A word?"})
        await routes.ingest_tick(_tick([line]))
        assert [w.kind for w in routes._wake_board.pending("Lydia")] == ["spoken_to"]
        assert not routes._wake_board.has("Belethor")

    @pytest.mark.asyncio
    async def test_a_session_reset_clears_the_board_and_the_baseline(self, seeded):
        await routes.ingest_tick(_tick([_beings(("Lydia", False, ()))]))
        await routes.ingest_tick(_tick([_beings(("Lydia", False, ()), ("Bear", False, ("hostile",)))]))
        assert routes._wake_board.has("Lydia")
        await routes.ingest_tick(_tick([TypedEvent(event_type="init", local_ts="t", game_ts=2.0, raw_data="1.0")]))
        assert not routes._wake_board.has("Lydia")

    @pytest.mark.asyncio
    async def test_unnamed_means_no_profile(self, monkeypatch):
        """Belethor has a profile, Ysolda does not (an empty sentinel): only Belethor's arrival wakes the others."""
        monkeypatch.setattr(identity_kernel, "_cache", {
            "Lydia": IdentityKernel(agent_id="Lydia", slug="lydia", bio_text="a housecarl"),
            "Belethor": IdentityKernel(agent_id="Belethor", slug="belethor", bio_text="a merchant"),
            "Ysolda": IdentityKernel(agent_id="Ysolda", slug="ysolda")})
        ids = ["Lydia", "Belethor", "Ysolda"]
        await routes.ingest_tick(_tick([_beings(("Lydia", False, ()))], ids=ids))
        await routes.ingest_tick(_tick([_beings(("Lydia", False, ()), ("Belethor", False, ()), ("Ysolda", False, ()))], ids=ids))
        assert sorted(w.kind for w in routes._wake_board.pending("Lydia")) == ["arrived"]
        assert [w.subject for w in routes._wake_board.pending("Lydia")] == ["Belethor"]  # Ysolda is not named

    def test_a_seeded_profile_is_one_that_was_found(self):
        assert not IdentityKernel(agent_id="X", slug="x").is_seeded()
        assert IdentityKernel(agent_id="X", slug="x", tags=["merchant"]).is_seeded()
        assert IdentityKernel(agent_id="X", slug="x", has_personality=True).is_seeded()
