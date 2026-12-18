"""The one policy for who answers a player's turn (queue Phase 2, step B; Ken, 2026-12-18).

The addressee first, then the highest priority, up to a cap; everyone else stays eligible and their silence keeps
raising their priority. Distance, salience, staleness and a task decide the priority; combat gets no override.
"""
from __future__ import annotations

import pytest

from progeny.src import round_policy as rp
from progeny.src.agent_scheduler import AgentScheduler, NpcScheduleInfo
from progeny.src.round_policy import FireLog, NpcSignal, choose, priority, proximity, rank, salience


def S(agent_id: str, **kw) -> NpcSignal:
    return NpcSignal(agent_id=agent_id, **kw)


class TestProximity:
    def test_nearer_is_higher(self):
        assert proximity(50, None) > proximity(300, None) > proximity(3000, None)

    def test_it_is_half_at_the_scale(self):
        assert proximity(rp.PROXIMITY_SCALE, None) == pytest.approx(0.5)

    def test_the_far_away_flag_stands_in_for_a_missing_distance(self):
        assert proximity(None, True) == rp.FAR_AWAY_PROXIMITY < proximity(None, False)

    def test_a_distance_beats_the_flag(self):
        assert proximity(10, True) > rp.FAR_AWAY_PROXIMITY

    def test_nothing_known_is_neutral_and_the_same_for_everyone(self):
        assert proximity(None, None) == proximity(None, False) == rp.UNKNOWN_PROXIMITY


class TestSalience:
    def test_it_rises_with_curvature_and_snap_and_saturates(self):
        assert salience(0, 0) == 0
        assert 0 < salience(0.1, 0) < salience(0.3, 0) <= 1
        assert salience(0.2, 0.0) == salience(0.0, 0.2) == salience(0.0, -0.2)
        assert salience(5, 5) == 1.0


class TestPriority:
    def test_nearer_wins_when_all_else_is_equal(self):
        assert priority(S("near", distance=100)) > priority(S("far", distance=2500))

    def test_a_moving_state_wins(self):
        assert priority(S("tense", curvature=0.4)) > priority(S("calm"))

    def test_a_task_adds_a_bonus(self):
        assert priority(S("errand", has_task=True)) == pytest.approx(priority(S("idle")) + rp.TASK_BONUS)

    def test_silence_raises_it_without_limit(self):
        assert priority(S("a", staleness=1)) < priority(S("a", staleness=10)) < priority(S("a", staleness=1000))

    def test_a_far_quiet_npc_eventually_outranks_a_near_one(self):
        """Nobody is starved: staleness is not capped, so distance only delays an NPC."""
        near = S("near", distance=100, staleness=0.0)
        far = S("far", distance=2900, staleness=0.0)
        assert priority(far) < priority(near)
        assert priority(S("far", distance=2900, staleness=40.0)) > priority(near)

    def test_combat_gets_no_override(self):
        """There is no combat input to the score at all: a fight reaches it only through curvature and snap."""
        assert not any("combat" in name for name in NpcSignal.__dataclass_fields__)


class TestChoose:
    def test_the_addressee_is_always_first_even_with_the_lowest_priority(self):
        signals = [S("A", distance=50, curvature=0.5), S("B", distance=60), S("C", distance=3000)]
        assert choose(signals, "C", size=3)[0] == "C"

    def test_then_the_best_of_the_rest_up_to_the_size(self):
        signals = [S("addr", distance=900), S("near", distance=50), S("mid", distance=400), S("far", distance=2500)]
        assert choose(signals, "addr", size=3) == ["addr", "near", "mid"]

    def test_the_size_counts_the_addressee(self):
        signals = [S(n) for n in "ABCDE"]
        assert len(choose(signals, "A", size=3)) == 3

    def test_with_nobody_addressed_the_best_fill_every_place(self):
        signals = [S("far", distance=2500), S("near", distance=50), S("mid", distance=400), S("mid2", distance=500)]
        assert choose(signals, None, size=3) == ["near", "mid", "mid2"]

    def test_everyone_fits_when_there_are_few(self):
        assert choose([S("A"), S("B")], "B", size=3) == ["B", "A"]

    def test_a_size_of_zero_means_no_cap(self):
        signals = [S(n) for n in "ABCDEFG"]
        assert len(choose(signals, "A", size=0)) == 7

    def test_an_addressee_who_is_not_present_is_ignored(self):
        assert choose([S("A"), S("B")], "Ghost", size=3) == ["A", "B"]

    def test_ties_keep_the_roster_order(self):
        signals = [S("Lydia"), S("Belethor"), S("Ysolda")]
        assert choose(signals, None, size=3) == ["Lydia", "Belethor", "Ysolda"]
        assert [s.agent_id for s in rank(signals)] == ["Lydia", "Belethor", "Ysolda"]

    def test_the_left_out_rise_until_they_are_chosen(self):
        """Round after round the same two near NPCs win, but the far one's staleness keeps climbing."""
        clock = [0.0]
        log = FireLog(clock=lambda: clock[0])
        for npc in ("near1", "near2", "far"):
            log.mark(npc)
        chosen_far_at = None
        for round_no in range(1, 200):
            clock[0] += 10.0  # ten seconds between rounds
            signals = [S("near1", distance=100, staleness=log.staleness("near1")),
                       S("near2", distance=120, staleness=log.staleness("near2")),
                       S("far", distance=2800, staleness=log.staleness("far"))]
            picked = choose(signals, None, size=2)
            for npc in picked:
                log.mark(npc)
            if "far" in picked:
                chosen_far_at = round_no
                break
        assert chosen_far_at is not None, "a quiet, distant NPC was starved"


class TestFireLog:
    def test_an_npc_that_never_fired_starts_with_a_head_start(self):
        assert FireLog().staleness("new") == rp.NEVER_FIRED_STALENESS

    def test_staleness_grows_with_silence_and_resets_when_it_fires(self):
        clock = [100.0]
        log = FireLog(clock=lambda: clock[0])
        log.mark("Lydia")
        assert log.staleness("Lydia") == 0.0
        clock[0] += rp.STALENESS_SECONDS
        assert log.staleness("Lydia") == pytest.approx(1.0)
        clock[0] += rp.STALENESS_SECONDS * 4
        assert log.staleness("Lydia") == pytest.approx(5.0)
        log.mark("Lydia")
        assert log.staleness("Lydia") == 0.0

    def test_a_reset_makes_everyone_new_again(self):
        log = FireLog()
        log.mark("Lydia")
        log.reset()
        assert log.staleness("Lydia") == rp.NEVER_FIRED_STALENESS


class TestTheSchedulerNoLongerFiltersByTier:
    """`apply_cadence=False` hands every present NPC to the policy; the default keeps the old behaviour."""

    @staticmethod
    def _info(*ids, tier3_far=True):
        return [NpcScheduleInfo(agent_id=i, position=[0.0, 0.0, 0.0] if i == "near" else [9999.0, 0.0, 0.0])
                for i in ids]

    def test_every_npc_is_in_the_roster_whatever_its_tier(self):
        sched = AgentScheduler()
        ids = ["near", "far1", "far2"]
        for _ in range(3):  # across several turns, so a cadence of 4 or 16 would have skipped them
            roster = sched.schedule(ids, npc_info=self._info(*ids), player_position=[0.0, 0.0, 0.0],
                                    apply_cadence=False)
            assert sorted(a.agent_id for a in roster) == sorted(ids)
        assert {a.tier for a in roster} >= {0, 3}  # the tier is still computed, for the size of the prompt block

    def test_the_per_prompt_cap_does_not_apply_either(self):
        sched = AgentScheduler()
        ids = [f"npc{i}" for i in range(40)]
        assert len(sched.schedule(ids, apply_cadence=False)) == 40

    def test_the_default_still_filters_by_cadence(self):
        sched = AgentScheduler()
        ids = ["near", "far1"]
        info = self._info(*ids)
        first = sched.schedule(ids, npc_info=info, player_position=[0.0, 0.0, 0.0])
        second = sched.schedule(ids, npc_info=info, player_position=[0.0, 0.0, 0.0])
        assert {a.agent_id for a in first} == {"near", "far1"}  # a new NPC always appears on its first turn
        assert {a.agent_id for a in second} == {"near"}         # far1 (tier 3) waits for its cadence
