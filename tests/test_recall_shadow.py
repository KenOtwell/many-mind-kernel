"""Recall wakes in shadow mode, and leaving a memory out of the prompt when it is already in it (Ken, 2026-12-19).

Shadow mode: the detector judges every candidate as it would if it could wake an NPC, writes the judgement down, and posts and
changes NOTHING. These tests pin down the judgement (self-match, in context, habituation, threshold), the log, the thought's
wording, the wiring into the accept phase (and that it stays out of a player's tick), and the prompt dedupe.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from progeny.api import routes
from progeny.src import context_dedupe, recall_shadow
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import AgentBuffer, TieredMemory, TurnContext
from progeny.src.memory_retrieval import MemoryRetriever, RetrievalResult
from progeny.src.prompt_formatter import build_prompt
from progeny.src.recall_shadow import Habituation, NpcView, RecallShadow, thought
from shared.schemas import TickPackage
from tests.fixtures.factories import make_info_event, prompt_payload
from tests.test_round_delivery import _state  # noqa: F401  (autouse: fresh accumulator and locks)


# ---------------------------------------------------------------------------
# context_dedupe
# ---------------------------------------------------------------------------

class TestContextDedupe:
    def test_a_memory_on_screen_is_in_context_whatever_the_punctuation_or_case(self):
        assert context_dedupe.in_context("Lydia said to Ken: Stay close, Belethor!", ["lydia said to ken stay close belethor"])

    def test_the_memory_inside_a_longer_text_is_in_context(self):
        assert context_dedupe.in_context("A bear came into the tavern.", ["Earlier: a bear came into the tavern, and Lydia ran."])

    def test_a_line_wrapped_as_a_memory_is_the_same_thing(self):
        assert context_dedupe.in_context("Lydia said to Ken: Aye, my Thane, I will carry your burdens.",
                                         ["Aye, my Thane, I will carry your burdens."])

    def test_a_short_phrase_inside_a_long_summary_does_not_count(self):
        summary = "Over the winter the party crossed the Pale, lost a horse at the pass and argued about the way. " * 2
        assert not context_dedupe.in_context(summary, ["lost a horse at the pass and argued about the way"])

    def test_a_short_memory_is_never_matched_by_containment(self):
        assert not context_dedupe.in_context("Hello.", ["Hello. How are you doing today, friend?"])

    def test_nothing_in_context_means_not_in_context(self):
        assert not context_dedupe.in_context("A bear came into the tavern.", [])
        assert not context_dedupe.in_context("A bear came into the tavern.", ["", "unrelated words entirely here"])

    def test_same_text(self):
        assert context_dedupe.same_text("Hulda said: Welcome!", "hulda said welcome")
        assert not context_dedupe.same_text("A bear.", "A bear appeared in the market and everyone ran away screaming.")


# ---------------------------------------------------------------------------
# the thought
# ---------------------------------------------------------------------------

class TestTheThought:
    def test_thinking_style_is_a_first_person_thought(self):
        assert thought("memory", "The brawl cost Hulda a table.", "thinking") == \
            "<thinking>That reminds me of something... The brawl cost Hulda a table.</thinking>"

    def test_a_goal_is_worded_as_something_to_do(self):
        assert thought("goal", "Find the missing ledger.", "thinking") == \
            "<thinking>That reminds me of something I mean to do... Find the missing ledger.</thinking>"

    def test_plain_style_has_no_tags(self):
        assert thought("memory", "The brawl cost Hulda a table.", "plain") == "You remember: The brawl cost Hulda a table."
        assert "<" not in thought("goal", "Find the ledger.", "plain")

    def test_a_long_memory_is_cut(self):
        assert len(thought("memory", "word " * 200, "plain")) < 320


# ---------------------------------------------------------------------------
# habituation
# ---------------------------------------------------------------------------

class TestHabituation:
    def test_something_new_counts_in_full_and_each_wake_halves_it(self):
        h = Habituation(decay=0.5, recovery_seconds=300, clock=lambda: 0.0)
        assert h.factor("Hulda", "m1") == 1.0
        h.note("Hulda", "m1")
        assert h.factor("Hulda", "m1") == pytest.approx(0.5)
        h.note("Hulda", "m1")
        assert h.factor("Hulda", "m1") == pytest.approx(0.25)

    def test_it_is_per_npc_and_per_memory(self):
        h = Habituation(clock=lambda: 0.0)
        h.note("Hulda", "m1")
        assert h.factor("Lydia", "m1") == 1.0 and h.factor("Hulda", "m2") == 1.0

    def test_it_recovers_with_time_and_is_not_a_cooldown(self):
        clock = [0.0]
        h = Habituation(decay=0.5, recovery_seconds=300, clock=lambda: clock[0])
        h.note("Hulda", "m1")
        h.note("Hulda", "m1")
        clock[0] = 300.0                                   # one recovery period: the count halves, 2 -> 1
        assert h.factor("Hulda", "m1") == pytest.approx(0.5)
        clock[0] = 3000.0
        assert h.factor("Hulda", "m1") > 0.99

    def test_reset(self):
        h = Habituation(clock=lambda: 0.0)
        h.note("Hulda", "m1")
        h.reset()
        assert h.factor("Hulda", "m1") == 1.0


# ---------------------------------------------------------------------------
# the detector
# ---------------------------------------------------------------------------

def hit(pid: str, text: str, semantic: float, *, made_at: float = 1.0, emotional: float = 0.3, tier: str = "RAW"):
    return SimpleNamespace(point_id=pid, content=text, tier=tier, score=semantic, semantic_score=semantic,
                           emotional_score=emotional, recency_score=0.9, anchor_boost=0.0, payload={"game_ts": made_at})


def goal(gid: str, name: str, statement: str, activation: float):
    return SimpleNamespace(goal_id=gid, name=name, statement=statement, activation=activation, semantic_score=activation,
                           emotional_score=0.1, cross_score=0.0)


def shadow(tmp_path, memories=None, goals=None, *, clock=None, ready=True):
    memories, goals = memories or {}, goals or {}
    calls = {"embed": 0, "resonate": [], "prime": []}

    async def embed(text):
        calls["embed"] += 1
        return [0.1] * 4

    async def resonate(**kw):
        calls["resonate"].append(kw)
        return memories.get(kw["agent_id"], [])

    async def prime(agent_id, semantic, emotional, lambda_t=0.5):
        calls["prime"].append(agent_id)
        return SimpleNamespace(activations=goals.get(agent_id, []))

    clk = clock or (lambda: 1000.0)
    s = RecallShadow(embed, resonate, prime, ready=lambda: ready, clock=clk, wall=lambda: 5.0,
                     log_path=str(tmp_path / "shadow.jsonl"))
    s.calls = calls
    return s


def view(name="Hulda", context=None):
    return NpcView(agent_id=name, emotional_query=[0.0] * 15, lambda_t=0.5, referents=["Hulda", "Lydia"], context=context or [])


PERCEPT = "Fighting has broken out in the tavern: Lydia, Bandit."
BRAWL = "Last winter a brawl wrecked half the Bannered Mare and Ken paid for the tables."


class TestJudgement:
    @pytest.mark.asyncio
    async def test_a_strong_old_memory_would_wake_and_is_written_down_with_its_thought(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.71, made_at=100)]})
        [rec] = await s.observe(PERCEPT, [view()], game_ts=5000.0)
        assert rec["would_wake"] is True and rec["excluded"] is None and rec["trigger"] == "memory"
        assert rec["semantic"] == 0.71 and rec["effective"] == 0.71 and rec["habituation"] == 1.0
        assert rec["thought"].startswith("<thinking>That reminds me of something... Last winter")
        line = json.loads((tmp_path / "shadow.jsonl").read_text().splitlines()[0])
        assert line["agent"] == "Hulda" and line["id"] == "m1" and line["percept"] == PERCEPT

    @pytest.mark.asyncio
    async def test_below_the_threshold_it_is_written_down_but_would_not_wake(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.40, made_at=100)]})
        [rec] = await s.observe(PERCEPT, [view()], game_ts=5000.0)
        assert rec["would_wake"] is False and rec["thought"] is None and rec["excluded"] is None

    @pytest.mark.asyncio
    async def test_below_the_log_floor_it_is_not_written_at_all(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.10, made_at=100)]})
        assert await s.observe(PERCEPT, [view()], game_ts=5000.0) == []
        assert not (tmp_path / "shadow.jsonl").exists()

    @pytest.mark.asyncio
    async def test_the_percept_itself_is_a_self_match_and_never_counts(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", "Fighting has broken out in the tavern: Lydia, Bandit", 0.99, made_at=100)]})
        [rec] = await s.observe(PERCEPT, [view()], game_ts=5000.0)
        assert rec["excluded"] == "self: the percept itself" and rec["would_wake"] is False

    @pytest.mark.asyncio
    async def test_a_memory_formed_moments_ago_is_the_present_not_a_recollection(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.9, made_at=4990)]})      # 10 game units ago
        [rec] = await s.observe(PERCEPT, [view()], game_ts=5000.0)
        assert rec["excluded"] == "self: formed moments ago" and rec["would_wake"] is False

    @pytest.mark.asyncio
    async def test_a_memory_with_no_time_is_not_moments_ago(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.9, made_at=0)]})
        [rec] = await s.observe(PERCEPT, [view()], game_ts=0.0)
        assert rec["excluded"] is None and rec["would_wake"] is True

    @pytest.mark.asyncio
    async def test_a_memory_already_in_front_of_the_npc_is_not_news(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.9, made_at=100)]})
        [rec] = await s.observe(PERCEPT, [view(context=["Earlier: " + BRAWL])], game_ts=5000.0)
        assert rec["excluded"] == "in context" and rec["would_wake"] is False

    @pytest.mark.asyncio
    async def test_the_same_memory_wakes_less_each_time_and_fades_out(self, tmp_path):
        clock = [1000.0]
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.80, made_at=100)]}, clock=lambda: clock[0])
        seen = []
        for _ in range(3):
            clock[0] += 60                                 # past the per-NPC look interval
            [rec] = await s.observe(PERCEPT, [view()], game_ts=5000.0)
            seen.append((rec["habituation"], rec["would_wake"]))
        assert seen[0] == (1.0, True)
        assert seen[1][0] < 0.6 and seen[1][1] is False    # 0.8 * ~0.55 = 0.44: below the threshold, faded, not removed
        assert seen[2][0] > seen[1][0]                     # it was not counted, so it only recovers

    @pytest.mark.asyncio
    async def test_an_excluded_memory_is_not_habituated(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.9, made_at=4990)]})
        await s.observe(PERCEPT, [view()], game_ts=5000.0)
        assert s.habituation.factor("Hulda", "m1") == 1.0

    @pytest.mark.asyncio
    async def test_a_goal_the_percept_resonates_with(self, tmp_path):
        s = shadow(tmp_path, goals={"Hulda": [goal("g1", "protect_inn", "Keep the Bannered Mare standing.", 0.62)]})
        [rec] = await s.observe(PERCEPT, [view()], game_ts=5000.0)
        assert rec["trigger"] == "goal" and rec["would_wake"] is True and rec["activation"] == 0.62
        assert rec["thought"] == "<thinking>That reminds me of something I mean to do... Keep the Bannered Mare standing.</thinking>"

    @pytest.mark.asyncio
    async def test_a_weak_goal_is_below_the_floor_and_unwritten(self, tmp_path):
        s = shadow(tmp_path, goals={"Hulda": [goal("g1", "x", "y", 0.2)]})
        assert await s.observe(PERCEPT, [view()], game_ts=5000.0) == []

    @pytest.mark.asyncio
    async def test_stats_count_what_was_judged(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.8, made_at=100), hit("m2", "x" * 30, 0.9, made_at=4990)]})
        await s.observe(PERCEPT, [view()], game_ts=5000.0)
        assert s.stats["memory_candidates"] == 2 and s.stats["memory_would_wake"] == 1
        assert s.stats["memory_excluded: self: formed moments ago"] == 1


class TestWhoIsLookedAt:
    @pytest.mark.asyncio
    async def test_each_npc_at_most_once_per_interval(self, tmp_path):
        clock = [1000.0]
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.8, made_at=100)]}, clock=lambda: clock[0])
        await s.observe(PERCEPT, [view()], game_ts=5000.0)
        assert await s.observe(PERCEPT, [view()], game_ts=5000.0) == []          # same moment: skipped
        assert len(s.calls["resonate"]) == 1
        clock[0] += recall_shadow.MIN_INTERVAL_SECONDS + 1
        await s.observe(PERCEPT, [view()], game_ts=5000.0)
        assert len(s.calls["resonate"]) == 2

    @pytest.mark.asyncio
    async def test_the_percept_is_embedded_once_for_everyone(self, tmp_path):
        s = shadow(tmp_path)
        await s.observe(PERCEPT, [view("Hulda"), view("Lydia"), view("Mikael")], game_ts=5000.0)
        assert s.calls["embed"] == 1 and len(s.calls["resonate"]) == 3 and len(s.calls["prime"]) == 3

    @pytest.mark.asyncio
    async def test_at_most_max_npcs(self, tmp_path, monkeypatch):
        monkeypatch.setattr(recall_shadow, "MAX_NPCS", 2)
        s = shadow(tmp_path)
        await s.observe(PERCEPT, [view(n) for n in ("A", "B", "C", "D")], game_ts=5000.0)
        assert len(s.calls["resonate"]) == 2

    @pytest.mark.asyncio
    async def test_it_is_a_no_op_when_not_ready_or_off_or_nothing_to_say(self, tmp_path, monkeypatch):
        assert await shadow(tmp_path, ready=False).observe(PERCEPT, [view()], 5000.0) == []
        assert await shadow(tmp_path).observe("   ", [view()], 5000.0) == []
        assert await shadow(tmp_path).observe(PERCEPT, [], 5000.0) == []
        monkeypatch.setattr(recall_shadow, "ENABLED", False)
        assert await shadow(tmp_path).observe(PERCEPT, [view()], 5000.0) == []

    @pytest.mark.asyncio
    async def test_one_npcs_failed_search_does_not_cost_the_others(self, tmp_path):
        s = shadow(tmp_path, {"Lydia": [hit("m1", BRAWL, 0.8, made_at=100)]})
        original = s._resonate

        async def flaky(**kw):
            if kw["agent_id"] == "Hulda":
                raise RuntimeError("qdrant down")
            return await original(**kw)

        s._resonate = flaky
        records = await s.observe(PERCEPT, [view("Hulda"), view("Lydia")], game_ts=5000.0)
        assert [r["agent"] for r in records] == ["Lydia"] and s.stats["errors"] == 1

    @pytest.mark.asyncio
    async def test_a_failed_embedding_is_survived(self, tmp_path):
        s = shadow(tmp_path)

        async def broken(text):
            raise RuntimeError("model not loaded")

        s._embed = broken
        assert await s.observe(PERCEPT, [view()], game_ts=5000.0) == []

    @pytest.mark.asyncio
    async def test_an_empty_log_path_writes_no_file(self, tmp_path):
        s = shadow(tmp_path, {"Hulda": [hit("m1", BRAWL, 0.8, made_at=100)]})
        s._log_path = ""
        assert len(await s.observe(PERCEPT, [view()], game_ts=5000.0)) == 1
        assert not (tmp_path / "shadow.jsonl").exists()


# ---------------------------------------------------------------------------
# resonate(): the scored anchors without the expansion
# ---------------------------------------------------------------------------

class TestResonate:
    @pytest.mark.asyncio
    async def test_it_returns_the_scored_anchors_and_retrieve_for_agent_expands_the_same(self, monkeypatch):
        sem = [{"id": "p1", "score": 0.8, "payload": {"text": "a bear came", "tier": "RAW", "game_ts": 10}},
               {"id": "p2", "score": 0.5, "payload": {"text": "the market", "tier": "RAW", "game_ts": 20}}]
        emo = [{"id": "p1", "score": 0.6, "payload": {"text": "a bear came", "tier": "RAW", "game_ts": 10}}]

        async def fake_search(collection, vector_name, query, limit, query_filter=None, **kw):
            return sem if vector_name == "semantic" else emo

        monkeypatch.setattr("progeny.src.memory_retrieval.search_vector", fake_search)
        r = MemoryRetriever()
        anchors = await r.resonate("Hulda", [0.0], [0.0], 0.5, 100.0, final_limit=5)
        assert [a.point_id for a in anchors] == ["p1", "p2"] and isinstance(anchors[0], RetrievalResult)
        assert anchors[0].semantic_score == 0.8 and anchors[0].emotional_score == 0.6 and anchors[0].content == "a bear came"
        bundle = await r.retrieve_for_agent("Hulda", [0.0], [0.0], 0.5, 100.0, final_limit=5)
        assert [m["text"] for m in bundle.recent] == ["a bear came", "the market"]


# ---------------------------------------------------------------------------
# the prompt leaves out what is already in it
# ---------------------------------------------------------------------------

IDS = ["Lydia", "Hulda"]
HULDA = [ScheduledAgent(agent_id="Hulda", tier=0, ticks_since_last_action=0)]


def _bundle(*recent_texts, summaries=()):
    from progeny.src.memory_retrieval import MemoryBundle
    return MemoryBundle(agent_id="Hulda", recent=[{"text": t, "game_ts": 1.0, "event_type": "x"} for t in recent_texts],
                        summaries=[{"text": t, "tier": "MOD"} for t in summaries], expandable_refs=["ref-1"])


def _ctx(history=None, verbatim=None):
    buffers = {n: AgentBuffer(agent_id=n) for n in IDS}
    if history:
        buffers["Hulda"].dialogue_history = history
    return TurnContext(player_input="hi", agent_buffers=buffers, active_npc_ids=IDS, world_events=[], session_events=[],
                       group_memory=TieredMemory(verbatim=verbatim or []))


class TestPromptDedupe:
    def _history(self, ctx, bundle, **kw):
        data = prompt_payload(build_prompt(ctx, HULDA, all_active_npc_ids=IDS, memory_bundles={"Hulda": bundle}, **kw))
        return data["agents"][0].get("state_history")

    def test_a_memory_the_npc_just_said_is_not_shown_again(self):
        ctx = _ctx(history=[{"role": "assistant", "content": "Welcome to the Bannered Mare, traveler."}])
        h = self._history(ctx, _bundle("Hulda said: Welcome to the Bannered Mare, traveler.", "A bear came into the tavern."))
        assert [m["text"] for m in h["recent"]] == ["A bear came into the tavern."]

    def test_a_memory_on_the_shared_timeline_is_not_shown_again(self):
        ctx = _ctx(verbatim=[{"role": "Lydia", "content": "Stay close, Belethor, the road is dangerous."}])
        h = self._history(ctx, _bundle("Lydia said: Stay close, Belethor, the road is dangerous.", "A bear came."))
        assert [m["text"] for m in h["recent"]] == ["A bear came."]

    def test_a_memory_that_is_one_of_the_unseen_events_is_not_shown_again(self):
        ctx = _ctx()
        data = prompt_payload(build_prompt(ctx, HULDA, all_active_npc_ids=IDS, memory_bundles={"Hulda": _bundle("A bear came into the tavern.")},
                                           unseen_events={"Hulda": ["A bear came into the tavern."]}))
        assert data["agents"][0]["state_history"] == {"expandable_refs": ["ref-1"]}          # the memory itself is left out
        assert data["agents"][0]["recent_events"] == ["A bear came into the tavern."]

    def test_a_memory_in_this_rounds_heard_lines_is_not_shown_again(self):
        h = self._history(_ctx(), _bundle("Lydia said: Everyone get back from the door!", "A bear came."),
                          round_lines=[{"role": "Lydia", "content": "Everyone get back from the door!"}])
        assert [m["text"] for m in h["recent"]] == ["A bear came."]

    def test_summaries_are_deduped_too_and_references_stay(self):
        ctx = _ctx(history=[{"role": "user", "content": "The brawl last winter wrecked the tables."}])
        h = self._history(ctx, _bundle(summaries=("The brawl last winter wrecked the tables.", "Ken helped Hulda in the spring.")))
        assert [m["text"] for m in h["summaries"]] == ["Ken helped Hulda in the spring."] and h["expandable_refs"] == ["ref-1"]

    def test_when_everything_is_in_context_only_the_references_remain_and_with_none_the_block_goes(self):
        ctx = _ctx(history=[{"role": "user", "content": "A bear came into the tavern."}])
        h = self._history(ctx, _bundle("A bear came into the tavern."))
        assert h == {"expandable_refs": ["ref-1"]}
        bare = _bundle("A bear came into the tavern.")
        bare.expandable_refs = []
        data = prompt_payload(build_prompt(ctx, HULDA, all_active_npc_ids=IDS, memory_bundles={"Hulda": bare}))
        assert "state_history" not in data["agents"][0]

    def test_a_memory_not_in_context_is_kept_as_it_was(self):
        h = self._history(_ctx(), _bundle("A bear came into the tavern."))
        assert [m["text"] for m in h["recent"]] == ["A bear came into the tavern."]

    def test_a_long_summary_is_kept_when_only_a_phrase_of_it_is_on_screen(self):
        summary = "Over the winter the party crossed the Pale, lost a horse at the pass and argued about the way. " * 2
        ctx = _ctx(history=[{"role": "user", "content": "lost a horse at the pass and argued about the way"}])
        h = self._history(ctx, _bundle(summaries=(summary,)))
        assert len(h["summaries"]) == 1


# ---------------------------------------------------------------------------
# wiring: the accept phase
# ---------------------------------------------------------------------------

class TestInTheAcceptPhase:
    def _install(self, tmp_path, memories=None):
        s = shadow(tmp_path, memories or {"Hulda": [hit("m1", BRAWL, 0.8, made_at=100)]})
        routes._recall_shadow = s
        routes._accumulator._active_npc_ids = ["Hulda", "Lydia"]
        return s

    async def _drain(self):
        import asyncio
        for task in list(routes._shadow_tasks):
            await task
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_a_tick_with_something_that_happened_is_observed_and_nothing_is_posted(self, tmp_path):
        s = self._install(tmp_path)
        before = routes._wake_board.pending("Hulda")
        await routes.ingest_tick(TickPackage(events=[make_info_event("Fighting has broken out in the tavern.")],
                                             active_npc_ids=["Hulda", "Lydia"]))
        await self._drain()
        assert {c["agent_id"] for c in s.calls["resonate"]} == {"Hulda", "Lydia"}
        assert s.calls["embed"] == 1 and s.stats["memory_would_wake"] == 1
        assert routes._wake_board.pending("Hulda") == before          # SHADOW: no wake, no prompt change, no frame
        assert not routes._wake_board.has_news("Hulda")

    @pytest.mark.asyncio
    async def test_the_percept_is_what_happened_and_the_npcs_context_goes_with_it(self, tmp_path):
        s = self._install(tmp_path)
        routes._accumulator.record_agent_output("Hulda", "Welcome to the Bannered Mare, traveler.")
        await routes.ingest_tick(TickPackage(events=[make_info_event("Fighting has broken out in the tavern.")],
                                             active_npc_ids=["Hulda", "Lydia"]))
        await self._drain()
        written = [json.loads(l) for l in (tmp_path / "shadow.jsonl").read_text().splitlines()]
        assert written and written[0]["percept"] == "Fighting has broken out in the tavern."

    @pytest.mark.asyncio
    async def test_a_tick_with_nothing_that_happened_is_not_observed(self, tmp_path):
        s = self._install(tmp_path)
        await routes.ingest_tick(TickPackage(events=[], active_npc_ids=["Hulda"]))
        await self._drain()
        assert s.calls["embed"] == 0

    @pytest.mark.asyncio
    async def test_a_players_tick_is_not_observed(self, tmp_path):
        from tests.fixtures.factories import make_turn_package
        from tests.test_round_delivery import Scripted, _play
        s = self._install(tmp_path)
        await _play(make_turn_package("Hulda, any news?", ["Hulda", "Lydia"]), Scripted(), None)
        await self._drain()
        assert s.calls["embed"] == 0

    @pytest.mark.asyncio
    async def test_only_npcs_in_earshot_are_asked(self, tmp_path):
        s = self._install(tmp_path)
        routes._accumulator._earshot_beings = {"Hulda": False, "Lydia": True}      # Lydia is far away
        await routes.ingest_tick(TickPackage(events=[make_info_event("Fighting has broken out in the tavern.")],
                                             active_npc_ids=["Hulda", "Lydia"]))
        await self._drain()
        assert {c["agent_id"] for c in s.calls["resonate"]} == {"Hulda"}

    @pytest.mark.asyncio
    async def test_it_does_not_run_when_the_pipeline_is_not_loaded(self, tmp_path):
        s = self._install(tmp_path)
        s._ready = lambda: False
        await routes.ingest_tick(TickPackage(events=[make_info_event("Fighting has broken out.")], active_npc_ids=["Hulda"]))
        await self._drain()
        assert s.calls["embed"] == 0 and not routes._shadow_tasks

    @pytest.mark.asyncio
    async def test_a_failure_inside_it_never_reaches_the_tick(self, tmp_path):
        s = self._install(tmp_path)

        async def broken(text):
            raise RuntimeError("boom")

        s._embed = broken
        result = await routes.ingest_tick(TickPackage(events=[make_info_event("Fighting has broken out.")],
                                                      active_npc_ids=["Hulda"]))
        await self._drain()
        assert result.__class__.__name__ == "AckResponse"

    def test_the_context_texts_cover_history_timeline_unseen_and_wakes(self):
        routes._accumulator.record_agent_output("Hulda", "Welcome, traveler.")
        routes._wake_board.post("Hulda", "hostile_seen", "Bear", "A hostile Bear is in range, not known to be attacking.")
        texts = routes._context_texts("Hulda")
        assert "Welcome, traveler." in texts and "A hostile Bear is in range, not known to be attacking." in texts
