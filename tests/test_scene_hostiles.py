"""Scene poller v2 hostiles in Progeny (Ken, 2026-12-24): `scene.hostiles` gives a creature's combat flag and target, the player's line of
sight to it, its distance, and (with a few positions kept here, because Falcon sends only the latest) how fast it is coming.

Pins down: the tracker (closing speed, repeat polls, noise, a count change, stale polls), the accumulator's `hostile_facts()` (names
matched without case, the `infonpc` spelling kept, a stale poll unused, the dead left out), the enriched `nearby` entries, and a
creature attacking an NPC waking it through the real pipeline.
"""
from __future__ import annotations

import pytest

from progeny.api import routes
from progeny.src import event_accumulator as ea
from progeny.src import hostile_track as ht
from progeny.src.event_accumulator import EventAccumulator
from shared.schemas import SceneHostile, ScenePlayer, SceneSnapshot, TickPackage
from tests.test_round_delivery import _state  # noqa: F401  (autouse)
from tests.test_wakes import _beings, seeded  # noqa: F401


def hostile(name="wolf", distance=900.0, **kw) -> SceneHostile:
    return SceneHostile(name=name, x=distance, y=0, z=0, distance=distance, **kw)


def scene(*hostiles, age_ms=0, **kw) -> SceneSnapshot:
    return SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0), hostiles=list(hostiles), age_ms=age_ms, **kw)


class TestTheTracker:
    def _walk(self, tracker, distances, step=2.0, name="wolf", start=100.0):
        for n, d in enumerate(distances):
            tracker.observe(scene(hostile(name, d)), start + n * step)

    def test_a_steady_approach_is_its_speed(self):
        t = ht.HostileTracker()
        self._walk(t, [1500, 1200, 900, 600, 300], step=1.0)        # 300 units per second
        assert t.closing_speed("wolf") == pytest.approx(300.0)

    def test_a_receding_one_is_not_an_approach(self):
        t = ht.HostileTracker()
        self._walk(t, [300, 500, 700, 900, 1100], step=1.0)
        assert t.closing_speed("wolf") is None    # it grew by more than the noise: not an approach (and not reported either way)

    def test_too_little_time_says_nothing(self):
        t = ht.HostileTracker()
        self._walk(t, [1500, 1200], step=1.0)
        assert t.closing_speed("wolf") is None and ht.HostileTracker().closing_speed("wolf") is None

    def test_the_same_poll_on_later_ticks_is_not_a_new_sample(self):
        t = ht.HostileTracker()
        for n in range(6):                                           # one poll taken at t=99.5, stamped on six ticks
            t.observe(scene(hostile(distance=1000.0), age_ms=500 + n * 2000), 100.0 + n * 2.0)
        assert t.closing_speed("wolf") is None                       # still one sample

    def test_a_little_noise_is_allowed_a_lot_is_not(self):
        t = ht.HostileTracker()
        self._walk(t, [1500, 1210, 1230, 900, 600], step=1.5)        # one step back of 20 units
        assert t.closing_speed("wolf") is not None
        t2 = ht.HostileTracker()
        self._walk(t2, [1500, 1200, 1500, 900, 600], step=1.5)
        assert t2.closing_speed("wolf") is None

    def test_another_of_the_name_appearing_starts_the_track_again(self):
        t = ht.HostileTracker()
        self._walk(t, [1500, 1200, 900], step=2.0)
        t.observe(scene(hostile(distance=600.0), hostile(distance=2500.0)), 106.0)
        assert t.closing_speed("wolf") is None

    def test_one_that_leaves_the_poll_loses_its_track(self):
        t = ht.HostileTracker()
        self._walk(t, [1500, 1200, 900, 600], step=2.0)
        t.observe(scene(), 108.0)
        assert t.closing_speed("wolf") is None

    def test_names_are_matched_without_case(self):
        t = ht.HostileTracker()
        self._walk(t, [1500, 1200, 900, 600], step=2.0, name="Wolf")
        assert t.closing_speed("WOLF") is not None

    def test_a_stale_poll_or_none_changes_nothing(self):
        t = ht.HostileTracker()
        self._walk(t, [1500, 1200, 900], step=2.0)
        t.observe(None, 120.0)
        t.observe(scene(hostile(distance=50.0), age_ms=ht.MAX_SCENE_AGE_MS + 1), 121.0)
        assert t.closing_speed("wolf") == pytest.approx(150.0)      # 600 units over 4 s, as before

    def test_the_player_running_at_a_creature_that_stands_still_is_not_the_creature_closing(self):
        """2026-12-24 replay: a mudcrab 17 m away was reported "coming at the player fast" because the PLAYER was running at it."""
        t = ht.HostileTracker()
        for n, player_x in enumerate([0, 400, 800, 1200, 1600]):
            snap = SceneSnapshot(player=ScenePlayer(x=player_x, y=0, z=0),
                                 hostiles=[SceneHostile(name="mudcrab", x=2000.0, y=0, z=0, distance=2000.0 - player_x)])
            t.observe(snap, 100.0 + n * 1.0)
        assert t.closing_speed("mudcrab") == pytest.approx(0.0)

    def test_a_creature_running_at_a_player_who_stands_still_is_closing(self):
        t = ht.HostileTracker()
        for n, x in enumerate([2000.0, 1700.0, 1400.0, 1100.0, 800.0]):
            t.observe(SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0), hostiles=[SceneHostile(name="wolf", x=x, y=0, z=0, distance=x)]), 100.0 + n)
        assert t.closing_speed("wolf") == pytest.approx(300.0)

    def test_the_metres_are_an_estimate_for_words_only(self):
        assert ht.approx_metres(1000) == 14 and ht.approx_metres(1) == 1


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(ea.time, "monotonic", c)
    return c


def tick(acc, *hostiles, beings=(), age_ms=0, ids=("Lydia", "Belethor")):
    events = [_beings(*beings)] if beings else []
    acc.ingest(TickPackage(events=events, active_npc_ids=list(ids), scene=scene(*hostiles, age_ms=age_ms)))


class TestTheAccumulatorsFacts:
    def test_nothing_without_a_fresh_poll(self, clock):
        acc = EventAccumulator()
        assert acc.hostile_facts() == {}
        tick(acc, hostile(), age_ms=ht.MAX_SCENE_AGE_MS + 1)
        assert acc.hostile_facts() == {}

    def test_a_poll_is_facts_by_folded_name_with_the_infonpc_spelling(self, clock):
        acc = EventAccumulator()
        tick(acc, hostile("wolf", 900.0, in_combat=True, target="Lydia", player_sees=True),
             beings=[("Lydia", False, ()), ("Wolf", False, ("hostile",))])
        fact = acc.hostile_facts()["wolf"]
        assert (fact.name, fact.distance, fact.in_combat, fact.target, fact.sees_player) == ("Wolf", 900.0, True, "Lydia", True)

    def test_the_nearest_of_a_name_and_any_of_them_fighting(self, clock):
        acc = EventAccumulator()
        tick(acc, hostile("wolf", 2000.0, in_combat=True, targets_player=True), hostile("wolf", 700.0))
        fact = acc.hostile_facts()["wolf"]
        assert fact.distance == 700.0 and fact.in_combat and fact.targets_player

    def test_the_dead_are_left_out(self, clock):
        acc = EventAccumulator()
        tick(acc, hostile("wolf"), beings=[("Lydia", False, ()), ("Wolf", False, ("hostile", "dead"))])
        assert acc.hostile_facts() == {}

    def test_the_closing_speed_comes_from_the_polls_over_time(self, clock):
        acc = EventAccumulator()
        for d in (1500, 1200, 900, 600, 300):
            tick(acc, hostile(distance=float(d)))
            clock.now += 1.0
        assert acc.hostile_facts()["wolf"].closing == pytest.approx(300.0)

    def test_a_session_reset_forgets_the_track(self, clock):
        from shared.schemas import TypedEvent
        acc = EventAccumulator()
        for d in (1500, 1200, 900, 600):
            tick(acc, hostile(distance=float(d)))
            clock.now += 2.0
        acc.ingest(TickPackage(events=[TypedEvent(event_type="init", local_ts="t", game_ts=1.0, raw_data="1")], active_npc_ids=[]))
        tick(acc, hostile(distance=300.0))
        assert acc.hostile_facts()["wolf"].closing is None

    def test_the_view_the_detector_reads_carries_them(self, clock):
        acc = EventAccumulator()
        tick(acc, hostile("wolf", 900.0), beings=[("Lydia", False, ()), ("Wolf", False, ("hostile",))])
        assert acc.scene_view().hostile_facts["wolf"].distance == 900.0


class TestTheNearbyList:
    def test_a_creature_gets_what_the_poll_says_and_a_flag_the_game_never_sets(self, clock):
        acc = EventAccumulator()
        tick(acc, hostile("wolf", 900.0, in_combat=True, targets_player=True, player_sees=True),
             beings=[("Lydia", False, ()), ("Wolf", False, ("hostile",))])
        acc.player_name = "Ken"
        wolf = next(e for e in acc.nearby() if e["name"] == "Wolf")
        assert wolf == {"name": "Wolf", "status": ["hostile", "in combat"], "fighting": "Ken",
                        "in_player_sight": True, "distance_from_player": 900}

    def test_its_target_when_it_is_not_the_player(self, clock):
        acc = EventAccumulator()
        tick(acc, hostile("wolf", 900.0, in_combat=True, target="Lydia"), beings=[("Lydia", False, ()), ("Wolf", False, ("hostile",))])
        assert next(e for e in acc.nearby() if e["name"] == "Wolf")["fighting"] == "Lydia"

    def test_not_in_sight_and_not_fighting(self, clock):
        acc = EventAccumulator()
        tick(acc, hostile("bear", 2500.0), beings=[("Lydia", False, ()), ("Bear", False, ("hostile",))])
        bear = next(e for e in acc.nearby() if e["name"] == "Bear")
        assert bear == {"name": "Bear", "status": ["hostile"], "in_player_sight": False, "distance_from_player": 2500}

    def test_closing_at_a_run_is_said_and_slower_is_not(self, clock):
        acc = EventAccumulator()
        for d in (1500, 1200, 900, 600, 300):
            tick(acc, hostile(distance=float(d)), beings=[("Lydia", False, ()), ("Wolf", False, ("hostile",))])
            clock.now += 1.0
        assert next(e for e in acc.nearby() if e["name"] == "Wolf")["closing_on_player"] is True
        acc2 = EventAccumulator()
        for d in (1500, 1450, 1400, 1350, 1300):
            tick(acc2, hostile(distance=float(d)), beings=[("Lydia", False, ()), ("Wolf", False, ("hostile",))])
            clock.now += 1.0
        assert "closing_on_player" not in next(e for e in acc2.nearby() if e["name"] == "Wolf")

    def test_a_hostile_the_game_does_not_list_near_is_not_added(self, clock):
        acc = EventAccumulator()
        tick(acc, hostile("wolf", 2800.0), beings=[("Lydia", False, ()), ("Wolf", True, ("hostile",))])    # listed far away
        assert [e["name"] for e in acc.nearby()] == ["Lydia"]

    def test_without_the_poll_it_is_what_it_was(self, clock):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[_beings(("Lydia", False, ()), ("Wolf", False, ("hostile",)))], active_npc_ids=["Lydia"]))
        assert acc.nearby() == [{"name": "Lydia", "npc": True}, {"name": "Wolf", "status": ["hostile"]}]


class TestThroughThePipeline:
    @pytest.mark.asyncio
    async def test_a_creature_attacking_an_npc_wakes_it_and_the_others_in_earshot(self, seeded):
        ids = ["Lydia", "Belethor"]
        listing = _beings(("Lydia", False, ()), ("Belethor", False, ()), ("Wolf", False, ("hostile",)))
        await routes.ingest_tick(TickPackage(events=[listing], active_npc_ids=ids, scene=scene(hostile("wolf", 900.0))))
        await routes.ingest_tick(TickPackage(events=[listing], active_npc_ids=ids,
                                             scene=scene(hostile("wolf", 900.0, in_combat=True, target="Lydia"))))
        shown = {a: [w.text for w in routes._wake_board.pending(a) if w.kind == "hostile_attacking"] for a in ids}
        assert shown == {"Lydia": ["The hostile Wolf is attacking you."], "Belethor": ["The hostile Wolf is attacking Lydia."]}
