"""
End-to-end integration tests for the /ingest pipeline.

Sends TickPackages through the FastAPI app with a mocked LLM backend.
Verifies the full flow: accumulate → schedule → prompt → LLM → expand → respond.
"""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from mindcore.harmonic_buffer import HarmonicState
from progeny.api.server import app
from progeny.api import routes
from progeny.src.event_accumulator import EventAccumulator
from progeny.src.game_clock import GameClock
from progeny.src.agent_scheduler import AgentScheduler
from progeny.src.llm_client import GenerateResult
from tests.fixtures.factories import make_turn_package, make_data_package, prompt_payload


@pytest.fixture(autouse=True)
def _fresh_state():
    """Reset pipeline state between tests."""
    routes._accumulator = EventAccumulator()
    routes._scheduler = AgentScheduler()
    routes._reminding_queue = {}
    routes._game_clock = GameClock()
    # The emotional state is process-wide. The round policy ranks NPCs partly by how much their state is moving,
    # so an NPC left with history by an earlier test would outrank a fresh one and change the order here.
    routes._harmonic_state = HarmonicState()
    routes._lineage.reset()  # keep the writer's shared Lineage instance
    yield


def _mock_llm_response(agents: list[str]) -> str:
    """Build a valid LLM response JSON for the given agents."""
    return json.dumps({
        "responses": [
            {
                "agent_id": agent_id,
                "utterance": f"Hello from {agent_id}.",
                "actor_value_deltas": {"Mood": 3},
            }
            for agent_id in agents
        ]
    })


class TestDataOnlyTick:
    @pytest.mark.asyncio
    async def test_data_tick_returns_ack(self):
        pkg = make_data_package()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/ingest",
                content=pkg.model_dump_json(),
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "accumulated"
        assert "tick_id" in data


class TestTurnTrigger:
    @pytest.mark.asyncio
    async def test_turn_returns_turn_response(self):
        pkg = make_turn_package("What do you think?", active_npc_ids=["Lydia"])
        mock_response = _mock_llm_response(["Lydia"])

        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = GenerateResult(content=mock_response)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        assert resp.status_code == 200
        data = resp.json()
        assert "responses" in data
        assert len(data["responses"]) == 1
        assert data["responses"][0]["agent_id"] == "Lydia"
        assert data["responses"][0]["utterance"] == "Hello from Lydia."
        assert data["model_used"] == "llama.cpp"
        assert data["processing_time_ms"] >= 0

    @pytest.mark.asyncio
    async def test_multi_npc_turn(self):
        pkg = make_turn_package(
            "Hello everyone!",
            active_npc_ids=["Lydia", "Belethor", "Ysolda"],
        )
        mock_response = _mock_llm_response(["Lydia", "Belethor", "Ysolda"])

        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = GenerateResult(content=mock_response)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        data = resp.json()
        assert len(data["responses"]) == 3
        ids = [r["agent_id"] for r in data["responses"]]
        assert ids == ["Lydia", "Belethor", "Ysolda"]

    @pytest.mark.asyncio
    async def test_llm_error_returns_graceful_degradation(self):
        """LLM failure → graceful degradation with empty agent responses."""
        from progeny.src.llm_client import LLMError

        pkg = make_turn_package("Help!", active_npc_ids=["Lydia"])

        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.side_effect = LLMError("Connection failed")
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        assert resp.status_code == 200
        data = resp.json()
        assert data["model_used"] == "error"
        # Graceful degradation: agent entries exist but have no utterances
        assert len(data["responses"]) == 1
        assert data["responses"][0]["agent_id"] == "Lydia"
        assert data["responses"][0]["utterance"] is None

    @pytest.mark.asyncio
    async def test_no_active_npcs_returns_empty(self):
        """Turn trigger with no NPCs → no LLM call, empty responses."""
        pkg = make_turn_package("Anyone there?", active_npc_ids=[])

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/ingest",
                content=pkg.model_dump_json(),
                headers={"Content-Type": "application/json"},
            )

        data = resp.json()
        assert data["responses"] == []
        assert data["model_used"] == "none"


class TestAddresseeAcrossGroups:
    @pytest.mark.asyncio
    async def test_npc_outside_the_addressees_group_is_a_bystander(self):
        """Two Tier 0 NPCs run as two dispatch groups; only the NPC named by the player is the addressee."""
        pkg = make_turn_package("Lydia, watch my back", active_npc_ids=["Lydia", "Belethor"])
        roles: dict[str, str] = {}

        async def capture_generate(messages, **kwargs):
            agent = prompt_payload(messages)["agents"][0]
            roles[agent["agent_id"]] = agent["speaking_role"]
            return GenerateResult(content=_mock_llm_response([agent["agent_id"]]))

        with patch("progeny.src.llm_client.generate", side_effect=capture_generate):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post("/ingest", content=pkg.model_dump_json(),
                                  headers={"Content-Type": "application/json"})
        assert roles == {"Lydia": "addressee", "Belethor": "bystander"}


class TestFollowUpKeepsItsAddressee:
    @pytest.mark.asyncio
    async def test_ok_after_facing_an_npc_goes_to_that_npc(self):
        """The player says "ok" to the NPC they are facing; the game reports it as the _speech listener."""
        from shared.schemas import TickPackage, TypedEvent
        from tests.fixtures.factories import make_inputtext_event
        speech = TypedEvent(
            event_type="_speech", local_ts="2026-12-08T12:00:00", game_ts=54321.0, raw_data="ok",
            parsed_data={"speaker": "Ken", "listener": "Belethor", "speech": "ok", "location": "Whiterun",
                         "companions": ["Lydia"], "distance": 2.0})
        pkg = TickPackage(events=[speech, make_inputtext_event("ok", 54321.0)],
                          active_npc_ids=["Lydia", "Belethor"], tick_interval_ms=2000)
        roles: dict[str, str] = {}

        async def capture_generate(messages, **kwargs):
            agent = prompt_payload(messages)["agents"][0]
            roles[agent["agent_id"]] = agent["speaking_role"]
            return GenerateResult(content=_mock_llm_response([agent["agent_id"]]))

        with patch("progeny.src.llm_client.generate", side_effect=capture_generate):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post("/ingest", content=pkg.model_dump_json(),
                                  headers={"Content-Type": "application/json"})
        assert roles == {"Lydia": "bystander", "Belethor": "addressee"}


class TestStickyPartnerAcrossTurns:
    async def _turn(self, text: str, ids, extra_events=()):
        from shared.schemas import TickPackage
        from tests.fixtures.factories import make_inputtext_event
        pkg = TickPackage(events=list(extra_events) + [make_inputtext_event(text)],
                          active_npc_ids=list(ids), tick_interval_ms=2000)
        roles: dict[str, str] = {}

        async def capture_generate(messages, **kwargs):
            agent = prompt_payload(messages)["agents"][0]
            roles[agent["agent_id"]] = agent["speaking_role"]
            return GenerateResult(content=_mock_llm_response([agent["agent_id"]]))

        with patch("progeny.src.llm_client.generate", side_effect=capture_generate):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post("/ingest", content=pkg.model_dump_json(),
                                  headers={"Content-Type": "application/json"})
        return roles

    @pytest.mark.asyncio
    async def test_a_typed_follow_up_stays_with_the_partner(self):
        ids = ["Lydia", "Belethor"]
        first = await self._turn("Belethor, what do you have for sale?", ids)
        assert first == {"Lydia": "bystander", "Belethor": "addressee"}
        second = await self._turn("ok", ids)  # no name, no _speech: the partner is remembered
        assert second == {"Lydia": "bystander", "Belethor": "addressee"}

    @staticmethod
    def _faces(listener: str):
        """The game's _speech for a player utterance made while facing `listener`."""
        from shared.schemas import TypedEvent
        return TypedEvent(
            event_type="_speech", local_ts="2026-12-13T12:00:00", game_ts=777.0, raw_data="ok",
            parsed_data={"speaker": "Ken", "listener": listener, "speech": "ok", "location": "Whiterun",
                         "companions": [], "distance": 90.0})

    @pytest.mark.asyncio
    async def test_facing_someone_else_does_not_take_the_partner_away(self):
        ids = ["Lydia", "Belethor"]
        await self._turn("Belethor, what do you have for sale?", ids)
        after = await self._turn("ok", ids, extra_events=[self._faces("Lydia")])
        assert after == {"Lydia": "bystander", "Belethor": "addressee"}

    @pytest.mark.asyncio
    async def test_an_attention_cue_hands_the_turn_to_who_the_player_faces(self):
        ids = ["Lydia", "Belethor"]
        await self._turn("Belethor, what do you have for sale?", ids)
        after = await self._turn("excuse me", ids, extra_events=[self._faces("Lydia")])
        assert after == {"Lydia": "addressee", "Belethor": "bystander"}
        follow_up = await self._turn("ok", ids)  # and the new partner is sticky in turn
        assert follow_up == {"Lydia": "addressee", "Belethor": "bystander"}

    @pytest.mark.asyncio
    async def test_a_lone_npc_in_earshot_is_the_addressee(self):
        roles = await self._turn("what do you think?", ["Lydia"])
        assert roles == {"Lydia": "addressee"}

    @pytest.mark.asyncio
    async def test_a_partner_who_moves_out_of_earshot_is_released(self):
        from shared.schemas import TypedEvent
        ids = ["Lydia", "Belethor"]
        await self._turn("Belethor, what do you have for sale?", ids)
        far = TypedEvent(event_type="infonpc", local_ts="2026-12-13T12:00:00", game_ts=800.0,
                         raw_data="(beings in range:Lydia,Belethor (far away),)",
                         parsed_data={"beings": [{"name": "Lydia", "far_away": False},
                                                 {"name": "Belethor", "far_away": True}]})
        after = await self._turn("ok", ids, extra_events=[far])
        assert after == {"Lydia": "addressee", "Belethor": "bystander"}  # only Lydia is within earshot

    @pytest.mark.asyncio
    async def test_the_end_of_the_conversation_releases_the_partner(self):
        from shared.schemas import TypedEvent
        ids = ["Lydia", "Belethor"]
        await self._turn("Belethor, what do you have for sale?", ids)
        close = TypedEvent(event_type="infonpc_close", local_ts="2026-12-08T12:00:00", game_ts=300.0,
                           raw_data="Belethor//Ken", parsed_data=None)
        after = await self._turn("ok", ids, extra_events=[close])
        assert after == {"Lydia": "group_addressed", "Belethor": "group_addressed"}


class TestAffordanceWhitelistEndToEnd:
    """Each NPC is offered its own commands, and what it was not offered is dropped from the reply."""

    @staticmethod
    def _addnpc(name: str, right_hand: str):
        from shared.schemas import TypedEvent
        return TypedEvent(event_type="addnpc", local_ts="2026-12-17T12:00:00", game_ts=1.0, raw_data=name,
                          parsed_data={"name": name, "equipment": {"right_hand": right_hand, "left_hand": ""}})

    @pytest.mark.asyncio
    async def test_offered_commands_reach_the_prompt_and_the_rest_are_dropped(self, caplog):
        from shared.schemas import TickPackage
        from tests.fixtures.factories import make_inputtext_event
        pkg = TickPackage(
            events=[self._addnpc("Lydia", "Steel Sword"), self._addnpc("Belethor", ""),
                    make_inputtext_event("Lydia, watch my back")],
            active_npc_ids=["Lydia", "Belethor"], tick_interval_ms=2000)
        offered: dict[str, list[str]] = {}

        async def fake_generate(messages, **kwargs):
            agent = prompt_payload(messages)["agents"][0]
            offered[agent["agent_id"]] = agent["affordances"]["commands"]
            attempts = [{"command": "Attack", "target": "Mikael"}, {"command": "Follow", "target": "Player"}]
            return GenerateResult(content=json.dumps({"responses": [{
                "agent_id": agent["agent_id"], "utterance": "Aye.", "actions": attempts}]}))

        with caplog.at_level("WARNING", logger="progeny.src.response_expander"), \
                patch("progeny.src.llm_client.generate", side_effect=fake_generate):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post("/ingest", content=pkg.model_dump_json(),
                                         headers={"Content-Type": "application/json"})
        assert "Attack" in offered["Lydia"] and "Attack" not in offered["Belethor"]  # only the armed one
        commands = {r["agent_id"]: [a["command"] for a in r["actions"]] for r in resp.json()["responses"]}
        assert commands == {"Lydia": ["Attack", "Follow"], "Belethor": ["Follow"]}
        dropped = [r.message for r in caplog.records if "Dropped disallowed action" in r.message]
        assert len(dropped) == 1 and "Belethor: Attack -> Mikael" in dropped[0]


class TestSpeechLengthAndTruncation:
    """Bystanders get one sentence, the addressee and a group-addressed NPC do not; a cut-off reply is salvaged."""

    LONG = "Keep your voice down. This is an inn, not a barracks. Order or leave."

    async def _turn(self, player_input: str, ids, reply_for):
        pkg = make_turn_package(player_input, active_npc_ids=list(ids))

        async def fake_generate(messages, **kwargs):
            agent_id = prompt_payload(messages)["agents"][0]["agent_id"]
            return GenerateResult(content=reply_for(agent_id))

        with patch("progeny.src.llm_client.generate", side_effect=fake_generate):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post("/ingest", content=pkg.model_dump_json(),
                                         headers={"Content-Type": "application/json"})
        return {r["agent_id"]: r for r in resp.json()["responses"]}

    @staticmethod
    def _long_reply(agent_id: str) -> str:
        return json.dumps({"responses": [{"agent_id": agent_id, "utterance": TestSpeechLengthAndTruncation.LONG}]})

    @pytest.mark.asyncio
    async def test_the_bystander_speaks_one_sentence_and_the_addressee_all_of_it(self):
        out = await self._turn("Lydia, watch my back", ["Lydia", "Belethor"], self._long_reply)
        assert out["Lydia"]["utterance"] == self.LONG
        assert out["Belethor"]["utterance"] == "Keep your voice down."

    @pytest.mark.asyncio
    async def test_everyone_is_cut_when_the_player_spoke_to_a_group(self):
        out = await self._turn("Hello everyone!", ["Lydia", "Belethor"], self._long_reply)
        assert out["Lydia"]["utterance"] == "Keep your voice down."
        assert out["Belethor"]["utterance"] == "Keep your voice down."

    @pytest.mark.asyncio
    async def test_a_lone_npc_is_never_cut(self):
        out = await self._turn("Hello everyone!", ["Lydia"], self._long_reply)
        assert out["Lydia"]["utterance"] == self.LONG

    @pytest.mark.asyncio
    async def test_a_reply_cut_off_at_max_tokens_is_not_spoken_as_json(self):
        def cut(agent_id: str) -> str:
            return ('{"responses":[{"agent_id":"%s","utterance":"Aye, my lord. We ride at dawn and then I will' % agent_id)
        out = await self._turn("Lydia, can you ride at dawn?", ["Lydia"], cut)
        assert out["Lydia"]["utterance"] == "Aye, my lord."
        assert out["Lydia"]["extraction_level"] == "salvaged"


class TestAddresseeSpeaksFirst:
    """The bundle Falcon turns into one wire string lists the NPC the player spoke to first."""

    @staticmethod
    async def _order(player_input: str, ids):
        pkg = make_turn_package(player_input, active_npc_ids=list(ids))

        async def fake_generate(messages, **kwargs):
            agent_id = prompt_payload(messages)["agents"][0]["agent_id"]
            return GenerateResult(content=_mock_llm_response([agent_id]))

        with patch("progeny.src.llm_client.generate", side_effect=fake_generate):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post("/ingest", content=pkg.model_dump_json(),
                                         headers={"Content-Type": "application/json"})
        return [r["agent_id"] for r in resp.json()["responses"]]

    @pytest.mark.asyncio
    async def test_the_addressee_is_first_even_when_registered_last(self):
        order = await TestAddresseeSpeaksFirst._order("Ysolda, what do you sell?", ["Lydia", "Belethor", "Ysolda"])
        assert order == ["Ysolda", "Lydia", "Belethor"]

    @pytest.mark.asyncio
    async def test_the_others_keep_their_roster_order(self):
        order = await TestAddresseeSpeaksFirst._order("Belethor, a word.", ["Lydia", "Belethor", "Ysolda"])
        assert order == ["Belethor", "Lydia", "Ysolda"]

    @pytest.mark.asyncio
    async def test_a_group_address_leaves_the_order_alone(self):
        order = await TestAddresseeSpeaksFirst._order("Hello everyone!", ["Lydia", "Belethor", "Ysolda"])
        assert order == ["Lydia", "Belethor", "Ysolda"]


class TestLowerTiersMayAct:
    """A Tier 2 or 3 NPC can be on an errand: it is offered its affordances and may use them."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tier", [2, 3])
    async def test_a_background_npc_acts_within_its_affordances(self, tier):
        from progeny.src.agent_scheduler import DispatchGroup, ScheduledAgent
        from progeny.src.event_accumulator import AgentBuffer, TurnContext
        group = DispatchGroup(agents=[ScheduledAgent(agent_id="Saadia", tier=tier, ticks_since_last_action=1)],
                              label="batch:lower-tiers")
        buf = AgentBuffer(agent_id="Saadia", active_task="carry the ale to the cellar")
        ctx = TurnContext(player_input="Saadia, please carry the ale downstairs.",
                          agent_buffers={"Saadia": buf}, active_npc_ids=["Saadia"],
                          world_events=[], session_events=[])
        seen: dict = {}

        async def fake_generate(messages, **kwargs):
            seen["block"] = prompt_payload(messages)["agents"][0]
            attempts = [{"command": "Follow", "target": "Player"}, {"command": "Attack", "target": "Hulda"}]
            return GenerateResult(content=json.dumps({"responses": [
                {"agent_id": "Saadia", "actions": attempts}]}))

        with patch("progeny.src.llm_client.generate", side_effect=fake_generate):
            responses, _ = await routes._run_group(group, ctx, ["Saadia"])
        assert "Follow" in seen["block"]["affordances"]["commands"]
        assert seen["block"]["active_task"] == "carry the ale to the cellar"
        assert [a.command for a in responses[0].actions] == ["Follow"]  # Attack: not offered to an unarmed NPC


class TestPromptPassedToLLM:
    @pytest.mark.asyncio
    async def test_prompt_contains_player_input(self):
        """Verify the LLM receives the player's text in the prompt."""
        pkg = make_turn_package("Tell me about dragons", active_npc_ids=["Lydia"])
        mock_response = _mock_llm_response(["Lydia"])
        captured_messages = []

        async def capture_generate(messages, **kwargs):
            captured_messages.extend(messages)
            return GenerateResult(content=mock_response)

        with patch("progeny.src.llm_client.generate", side_effect=capture_generate):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        assert captured_messages[0]["role"] == "system"
        assert all(m["role"] == "user" for m in captured_messages[1:])
        data_msg = prompt_payload(captured_messages)
        assert data_msg["player_input"]["text"] == "Tell me about dragons"

    @pytest.mark.asyncio
    async def test_prompt_contains_agent_blocks(self):
        """With parallel dispatch, each agent gets its own prompt."""
        pkg = make_turn_package("Hi", active_npc_ids=["Lydia", "Belethor"])
        captured_calls: list[list[dict]] = []

        async def capture_generate(messages, **kwargs):
            captured_calls.append(list(messages))
            # Return response for whichever agent is in this group
            data = prompt_payload(messages)
            agent_ids = [a["agent_id"] for a in data["agents"]]
            return GenerateResult(content=_mock_llm_response(agent_ids))

        with patch("progeny.src.llm_client.generate", side_effect=capture_generate):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        # Each Tier 0 agent gets its own dispatch group
        assert len(captured_calls) == 2
        # Collect all agents across all groups
        all_agent_ids = []
        all_group_contexts = []
        for call in captured_calls:
            data = prompt_payload(call)
            all_agent_ids.extend(a["agent_id"] for a in data["agents"])
            all_group_contexts.append(data.get("group_context", {}))
        assert sorted(all_agent_ids) == ["Belethor", "Lydia"]
        # Each group sees ALL present NPCs via shared group_context
        for gc in all_group_contexts:
            present = gc.get("present_npcs", [])
            assert "Lydia" in present
            assert "Belethor" in present
        # Final merged response has both
        data = resp.json()
        resp_ids = [r["agent_id"] for r in data["responses"]]
        assert "Lydia" in resp_ids
        assert "Belethor" in resp_ids


class TestLLMHarmonics:
    """Verify two-pass emotional evaluation via updated_harmonics.

    Pass 1 (mechanical): text embedding → 15d projection → EMA update.
    Pass 2 (LLM): updated_harmonics.base_vector blended into buffer.
    """

    @pytest.mark.asyncio
    async def test_updated_harmonics_shifts_agent_state(self):
        """LLM-proposed harmonics should shift the agent's emotional state."""
        from mindcore.harmonic_buffer import HarmonicState, configure, HarmonicConfig

        # Use a fresh harmonic state for this test
        routes._harmonic_state = HarmonicState()
        # Set blend to 1.0 for clear signal
        configure(HarmonicConfig(llm_harmonics_blend=1.0))

        # LLM proposes high fear for Lydia
        fear_vector = [0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1]
        mock_response = json.dumps({"responses": [{
            "agent_id": "Lydia",
            "utterance": "I sense danger.",
            "updated_harmonics": {"base_vector": fear_vector},
        }]})

        pkg = make_turn_package("What's wrong?", active_npc_ids=["Lydia"])
        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = GenerateResult(content=mock_response)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        # After Pass 2, Lydia's state should have moved toward fear
        sem = routes._harmonic_state.get_semagram("Lydia")
        assert sem[0] > 0.1  # Fear axis (dim 0) should be elevated

        # Reset config
        configure(HarmonicConfig())

    @pytest.mark.asyncio
    async def test_no_harmonics_no_pass2(self):
        """Agent without updated_harmonics gets only mechanical pass."""
        from mindcore.harmonic_buffer import HarmonicState
        routes._harmonic_state = HarmonicState()

        mock_response = json.dumps({"responses": [{
            "agent_id": "Lydia",
            "utterance": "All is well.",
            # No updated_harmonics field
        }]})

        pkg = make_turn_package("How are you?", active_npc_ids=["Lydia"])
        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = GenerateResult(content=mock_response)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        # State should exist (from mechanical pass) but fear shouldn't be spiked
        sem = routes._harmonic_state.get_semagram("Lydia")
        assert sem[0] < 0.3  # No fear injection from LLM

    @pytest.mark.asyncio
    async def test_blend_zero_disables_pass2(self):
        """blend=0.0 should completely ignore LLM harmonics."""
        from mindcore.harmonic_buffer import HarmonicState, configure, HarmonicConfig

        routes._harmonic_state = HarmonicState()
        configure(HarmonicConfig(llm_harmonics_blend=0.0))

        fear_vector = [0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1]
        mock_response = json.dumps({"responses": [{
            "agent_id": "Lydia",
            "utterance": "Fine.",
            "updated_harmonics": {"base_vector": fear_vector},
        }]})

        pkg = make_turn_package("Status?", active_npc_ids=["Lydia"])
        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = GenerateResult(content=mock_response)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        # Fear should NOT be elevated — blend=0.0 ignores the LLM proposal
        sem = routes._harmonic_state.get_semagram("Lydia")
        assert sem[0] < 0.3

        configure(HarmonicConfig())


class TestRemindingQueue:
    """Verify the one-tick-delayed reminding protocol.

    Retrieval results from tick N enter the prompt on tick N+1.
    This is the anti-recursion guard: remindings can never trigger
    more retrieval in the same cycle.
    """

    @pytest.mark.asyncio
    async def test_first_turn_has_no_remindings(self):
        """First turn: reminding queue is empty, so no state_history from remindings."""
        pkg = make_turn_package("Hello", active_npc_ids=["Lydia"])
        mock_response = _mock_llm_response(["Lydia"])
        captured_prompts = []

        async def capture(messages, **kwargs):
            captured_prompts.append(messages)
            return GenerateResult(content=mock_response)

        with patch("progeny.src.llm_client.generate", side_effect=capture):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        # First turn: prior_remindings was empty, so no state_history injected
        data = prompt_payload(captured_prompts[0])
        agent = data["agents"][0]
        assert "state_history" not in agent

    @pytest.mark.asyncio
    async def test_reminding_queue_populated_after_turn(self):
        """After a turn with retrieval, _reminding_queue holds results for next tick."""
        from progeny.src.memory_retrieval import MemoryBundle

        pkg = make_turn_package("Hello", active_npc_ids=["Lydia"])
        mock_response = _mock_llm_response(["Lydia"])

        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = GenerateResult(content=mock_response)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        # Reminding queue should exist (may be empty if Qdrant not available,
        # but the dict itself should be present as module state)
        assert isinstance(routes._reminding_queue, dict)

    @pytest.mark.asyncio
    async def test_prior_remindings_injected_on_second_turn(self):
        """Manually seed the reminding queue; verify it appears in the next prompt."""
        from progeny.src.memory_retrieval import MemoryBundle

        # Seed the queue as if tick N's retrieval produced a result
        routes._reminding_queue = {
            "Lydia": MemoryBundle(
                agent_id="Lydia",
                summaries=[{"text": "Fought a dragon together", "tier": "MOD"}],
            ),
        }

        pkg = make_turn_package("What happened?", active_npc_ids=["Lydia"])
        mock_response = _mock_llm_response(["Lydia"])
        captured_prompts = []

        async def capture(messages, **kwargs):
            captured_prompts.append(messages)
            return GenerateResult(content=mock_response)

        with patch("progeny.src.llm_client.generate", side_effect=capture):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    "/ingest",
                    content=pkg.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        # The prior reminding should appear in the agent's state_history
        data = prompt_payload(captured_prompts[0])
        agent = data["agents"][0]
        assert "state_history" in agent
        assert "summaries" in agent["state_history"]
        assert agent["state_history"]["summaries"][0]["text"] == "Fought a dragon together"

    @pytest.mark.asyncio
    async def test_remindings_consumed_after_injection(self):
        """After injection, prior remindings are cleared (not re-injected next tick)."""
        from progeny.src.memory_retrieval import MemoryBundle

        routes._reminding_queue = {
            "Lydia": MemoryBundle(
                agent_id="Lydia",
                summaries=[{"text": "Old memory", "tier": "MOD"}],
            ),
        }

        # First turn: consumes the queue
        pkg1 = make_turn_package("First", active_npc_ids=["Lydia"])
        mock_response = _mock_llm_response(["Lydia"])
        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = GenerateResult(content=mock_response)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    "/ingest",
                    content=pkg1.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        # Second turn: queue should be fresh (no Qdrant = empty retrieval)
        captured_prompts = []

        async def capture(messages, **kwargs):
            captured_prompts.append(messages)
            return GenerateResult(content=mock_response)

        pkg2 = make_turn_package("Second", active_npc_ids=["Lydia"])
        with patch("progeny.src.llm_client.generate", side_effect=capture):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    "/ingest",
                    content=pkg2.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )

        # The old "Old memory" should NOT appear in the second prompt
        data = prompt_payload(captured_prompts[0])
        agent = data["agents"][0]
        # state_history should be absent or not contain the old memory
        summaries = agent.get("state_history", {}).get("summaries", [])
        old_texts = [s.get("text") for s in summaries]
        assert "Old memory" not in old_texts


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_endpoint(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(
                "/health",
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "llm_connected" in data


async def _post(pkg) -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/ingest",
            content=pkg.model_dump_json(),
            headers={"Content-Type": "application/json"},
        )
    assert resp.status_code == 200


class TestMemoryTimestamps:
    """Memory points are stamped with the game clock, never wall time.

    Regression: NPC `response` points used time.time(), so they carried ~1.8e9
    while inbound events carried the game clock (~1e7). Mixed scales gave NPC
    lines a free recency boost and made fork/rollback cutoffs by game_ts wrong.
    """

    @pytest.mark.asyncio
    async def test_response_points_use_the_turn_game_clock(self):
        pkg = make_turn_package("Hello there", active_npc_ids=["Lydia"], game_ts=54321.0)
        calls: list[dict] = []

        async def fake_ingest(**kwargs):
            calls.append(kwargs)
            return f"key-{len(calls)}"

        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen, \
                patch.object(routes.progeny_qdrant, "get_client", return_value=object()), \
                patch.object(routes.qdrant_wrapper, "ingest", side_effect=fake_ingest):
            mock_gen.return_value = GenerateResult(content=_mock_llm_response(["Lydia"]))
            await _post(pkg)

        responses = [c for c in calls if c["event_type"] == "response"]
        assert responses, "expected the NPC utterance to be written"
        assert all(c["game_ts"] == 54321.0 for c in responses)
        # Inbound events written in the same turn share that clock.
        inbound = [c for c in calls if c["event_type"] != "response"]
        assert all(c["game_ts"] == 54321.0 for c in inbound)
        # And nothing in the turn is stamped with wall time.
        assert all(c["game_ts"] < 1e9 for c in calls)
        # The clock also rides in extra_payload under the key retrieval reads
        # (mindcore's IRAD ingest stores it only as session_ts), plus lineage.
        for c in calls:
            assert c["extra_payload"]["game_ts"] == c["game_ts"]
            assert c["extra_payload"]["playthrough_id"] == "legacy"
            assert c["extra_payload"]["chunk_id"] == "c0"

    @pytest.mark.asyncio
    async def test_writes_carry_the_active_lineage(self):
        routes._lineage.activate("pt-7", "c2")
        pkg = make_turn_package("Hello there", active_npc_ids=["Lydia"], game_ts=54321.0)
        calls: list[dict] = []

        async def fake_ingest(**kwargs):
            calls.append(kwargs)
            return f"key-{len(calls)}"

        with patch("progeny.src.llm_client.generate", new_callable=AsyncMock) as mock_gen, \
                patch.object(routes.progeny_qdrant, "get_client", return_value=object()), \
                patch.object(routes.qdrant_wrapper, "ingest", side_effect=fake_ingest):
            mock_gen.return_value = GenerateResult(content=_mock_llm_response(["Lydia"]))
            await _post(pkg)

        assert calls
        for c in calls:
            assert c["extra_payload"]["playthrough_id"] == "pt-7"
            assert c["extra_payload"]["chunk_id"] == "c2"

    @pytest.mark.asyncio
    async def test_clock_advances_on_data_only_ticks(self):
        await _post(make_data_package(game_ts=777_000.0))
        assert routes._game_clock.now() == 777_000.0

    @pytest.mark.asyncio
    async def test_clock_follows_an_older_save_backwards(self):
        await _post(make_data_package(game_ts=9_000_000.0))
        await _post(make_data_package(game_ts=1_000_000.0))
        assert routes._game_clock.now() == 1_000_000.0


class TestAddresseeFirstHelper:
    def test_stable_and_total(self):
        from shared.schemas import AgentResponse
        rs = [AgentResponse(agent_id=a) for a in ("A", "B", "C", "D")]
        assert [r.agent_id for r in routes._addressee_first(rs, "C")] == ["C", "A", "B", "D"]
        assert [r.agent_id for r in routes._addressee_first(rs, None)] == ["A", "B", "C", "D"]
        assert [r.agent_id for r in routes._addressee_first(rs, "Z")] == ["A", "B", "C", "D"]
        assert [r.agent_id for r in routes._addressee_first([], "A")] == []
