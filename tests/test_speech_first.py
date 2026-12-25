"""Speech first (Ken, 2026-12-25): an NPC's words leave the moment they are written, not when the whole reply is.

Pins down: the watcher that finds a COMPLETE utterance string in a growing reply (and stays quiet otherwise); the streaming client
(server-sent events: text, logprobs, timings, no retry after text arrived); and the round: the words go out as a frame of their own with
`final=False`, the rest of the reply follows without them, the line is recorded once, a gated line stays dropped, a round aborted after the
words were said still counts them said, and anything that cannot stream behaves exactly as before.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from progeny.api import routes
from progeny.src import llm_client, prompt_formatter
from progeny.src.llm_client import GenerateResult, LLMError
from progeny.src.speech_stream import SpeechWatcher
from tests.fixtures.factories import make_turn_package, prompt_payload
from tests.test_round_delivery import Frames, Scripted, _state  # noqa: F401  (_state is an autouse fixture)


def reply(agent="Lydia", words="Aye, my Thane.", rest=',"actor_value_deltas":{"Mood":3},"actions":[{"command":"LookAt","target":"Bear"}]'):
    return '{"responses":[{"agent_id":"%s","utterance":%s%s}]}' % (agent, json.dumps(words), rest)


def fire_points(text: str, agent="Lydia") -> list[tuple[int, str]]:
    """Feed the text one character at a time: where (how many characters in) and with what the watcher fires."""
    watcher, out = SpeechWatcher(agent), []
    for n in range(1, len(text) + 1):
        said = watcher.feed(text[:n])
        if said:
            out.append((n, said))
    return out


class TestTheWatcher:
    def test_it_fires_once_when_the_closing_quote_arrives_and_not_before(self):
        text = reply()
        [(n, said)] = fire_points(text)
        assert said == "Aye, my Thane." and text[:n].endswith('Thane."') and n < text.index('"actor_value_deltas"')

    def test_escapes_are_decoded(self):
        text = reply(words='She said, "Stay close." Then\nhe left. Caf\u00e9.')
        [(_, said)] = fire_points(text)
        assert said == 'She said, "Stay close." Then\nhe left. Caf\u00e9.'

    def test_a_key_inside_a_string_is_not_a_key(self):
        tricky = 'He cried "utterance": no. And "agent_id": nothing.'
        [(_, said)] = fire_points(reply(words=tricky))
        assert said == tricky

    def test_the_words_after_other_fields_are_still_found(self):
        text = '{"responses":[{"agent_id":"Lydia","actor_value_deltas":{"Mood":3},"actions":[],"utterance":"Late."}]}'
        assert [s for _, s in fire_points(text)] == ["Late."]

    def test_pretty_printed_json_is_fine(self):
        text = json.dumps(json.loads(reply()), indent=2)
        assert [s for _, s in fire_points(text)] == ["Aye, my Thane."]

    def test_someone_elses_entry_switches_it_off(self):
        assert fire_points(reply(agent="Hulda")) == []

    def test_null_or_empty_words_are_no_speech(self):
        assert fire_points('{"responses":[{"agent_id":"Lydia","utterance":null,"actions":[]}]}') == []
        assert fire_points(reply(words="   ")) == []

    def test_a_reply_with_no_utterance_never_fires(self):
        assert fire_points('{"responses":[{"agent_id":"Lydia","actor_value_deltas":{"Mood":3}}]}') == []

    def test_a_reply_cut_off_inside_the_words_never_fires(self):
        text = reply(words="A long line that never finishes")
        assert fire_points(text[: text.index("never") + 3]) == []

    def test_once_it_has_fired_it_stays_quiet(self):
        w = SpeechWatcher("Lydia")
        assert w.feed(reply()) == "Aye, my Thane." and w.feed(reply()) is None

    def test_chunks_of_any_size_find_the_same_words(self):
        text = reply(words="Hold the line, all of you.")
        for size in (1, 3, 7, 50):
            w, got = SpeechWatcher("Lydia"), []
            for end in range(size, len(text) + size, size):
                said = w.feed(text[:end])
                if said:
                    got.append(said)
            assert got == ["Hold the line, all of you."]


def sse(chunks: list[str], extra: dict | None = None, done: bool = True) -> bytes:
    """The body of a server-sent-event reply: one `data:` event per piece of text, then the finish with timings, then [DONE]."""
    out = []
    for piece in chunks:
        out.append("data: " + json.dumps({"choices": [{"index": 0, "finish_reason": None, "delta": {"content": piece},
                                                      "logprobs": {"content": [{"token": piece, "logprob": -0.5, "top_logprobs": []}]}}]}))
    out.append("data: " + json.dumps({"choices": [{"index": 0, "finish_reason": "stop", "delta": {}}],
                                      "timings": {"prompt_n": 11, "prompt_ms": 5.5, "predicted_n": len(chunks), "predicted_ms": 9.0,
                                                  "cache_n": 4}, **(extra or {})}))
    if done:
        out.append("data: [DONE]")
    return ("\n\n".join(out) + "\n\n").encode()


async def serve(monkeypatch, body: bytes, requests: list, break_after: int | None = None):
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seen = b""
        while b"\r\n\r\n" not in seen:
            seen += await reader.read(4096)
        head, _, rest = seen.partition(b"\r\n\r\n")
        length = int([l.split(b":")[1] for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")][0])
        while len(rest) < length:
            rest += await reader.read(4096)
        requests.append(json.loads(rest))
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
        data = body if break_after is None else body[:break_after]
        for i in range(0, len(data), 40):
            piece = data[i:i + 40]
            writer.write(b"%x\r\n%s\r\n" % (len(piece), piece))
            await writer.drain()
        if break_after is None:
            writer.write(b"0\r\n\r\n")
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(llm_client, "_config", llm_client.LLMConfig(host="127.0.0.1", port=port, retry_attempts=1))
    return server


class TestTheStreamingClient:
    @pytest.mark.asyncio
    async def test_it_reads_the_events_into_the_same_result_as_a_plain_call(self, monkeypatch):
        requests, seen = [], []
        server = await serve(monkeypatch, sse(['{"responses":[{"agent_id":"Lydia",', '"utterance":"Hi."}]}']), requests)
        try:
            result = await llm_client.generate([{"role": "user", "content": "x"}], on_text=seen.append)
        finally:
            server.close()
            await server.wait_closed()
        assert requests[0]["stream"] is True
        assert result.content == '{"responses":[{"agent_id":"Lydia","utterance":"Hi."}]}'
        assert seen == ['{"responses":[{"agent_id":"Lydia",', result.content]          # the text so far, growing
        assert (result.prompt_tokens, result.generated_tokens, result.cache_tokens, result.finish_reason) == (11, 2, 4, "stop")
        assert [e["token"] for e in result.token_logprobs] == ['{"responses":[{"agent_id":"Lydia",', '"utterance":"Hi."}]}']

    @pytest.mark.asyncio
    async def test_without_a_listener_it_does_not_stream(self, monkeypatch):
        requests = []

        async def handle(reader, writer):
            seen = b""
            while b"\r\n\r\n" not in seen:
                seen += await reader.read(4096)
            head, _, rest = seen.partition(b"\r\n\r\n")
            length = int([l.split(b":")[1] for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")][0])
            while len(rest) < length:
                rest += await reader.read(4096)
            requests.append(json.loads(rest))
            body = json.dumps({"choices": [{"message": {"content": "plain"}, "finish_reason": "stop"}]}).encode()
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: %d\r\n\r\n%s" % (len(body), body))
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        monkeypatch.setattr(llm_client, "_config", llm_client.LLMConfig(host="127.0.0.1", port=server.sockets[0].getsockname()[1]))
        try:
            result = await llm_client.generate([{"role": "user", "content": "x"}])
        finally:
            server.close()
            await server.wait_closed()
        assert requests[0]["stream"] is False and result.content == "plain"

    @pytest.mark.asyncio
    async def test_a_stream_that_breaks_after_text_is_not_asked_for_again(self, monkeypatch):
        """The words may already have been spoken: never generate them twice."""
        requests = []
        body = sse(['{"responses":[{"agent_id":"Lydia",', '"utterance":"Hi."}]}'], done=False)
        server = await serve(monkeypatch, body, requests, break_after=len(body) // 2)
        try:
            with pytest.raises(LLMError):
                await llm_client.generate([{"role": "user", "content": "x"}], on_text=lambda text: None)
        finally:
            server.close()
            await server.wait_closed()
        assert len(requests) == 1

    @pytest.mark.asyncio
    async def test_a_failing_listener_does_not_cost_the_reply(self, monkeypatch):
        requests = []
        server = await serve(monkeypatch, sse(["abc", "def"]), requests)
        try:
            def boom(text):
                raise RuntimeError("listener bug")
            result = await llm_client.generate([{"role": "user", "content": "x"}], on_text=boom)
        finally:
            server.close()
            await server.wait_closed()
        assert result.content == "abcdef"


class Streamer(Scripted):
    """llm_client.generate that streams: the reply grows in small pieces; it can wait (`hold`) right after the words are complete, so a
    test can look at what has gone out while the rest of the reply is "still being written"."""

    def __init__(self, replies: dict | None = None, hold: asyncio.Event | None = None, reached: asyncio.Event | None = None,
                 hold_at: int | None = None) -> None:
        super().__init__(replies)
        self.hold, self.reached, self.hold_at = hold, reached, hold_at
        self.streamed: list[str] = []

    async def __call__(self, messages, on_text=None, **kwargs):
        data = prompt_payload(messages)
        agent = data["agents"][0]["agent_id"]
        text = self.replies.get(agent) or reply(agent)
        if on_text is None:
            return await super().__call__(messages, **kwargs)
        self.calls.append((data["player_input"]["text"] if "player_input" in data else "", agent))
        self.streamed.append(agent)
        self.prompts[agent] = messages
        # Where the words are complete (or `hold_at`, a character position, to hold in the middle of them).
        key = text.find('"utterance"')
        words_end = text.index('","', key) + 1 if key >= 0 and '","' in text[key:] else len(text)
        hold_after = words_end if self.hold_at is None else self.hold_at
        for end in sorted(set(range(5, len(text), 9)) | {words_end, hold_after, len(text)}):
            if end > hold_after and self.hold is not None and not self.hold.is_set():
                if self.reached is not None:
                    self.reached.set()
                await self.hold.wait()
            outcome = on_text(text[:end])
            if hasattr(outcome, "__await__"):
                await outcome
            await asyncio.sleep(0)
        return GenerateResult(content=text, prompt_tokens=10, generated_tokens=5)


def patched(llm: Streamer):
    from unittest.mock import patch

    async def generate(messages, **kwargs):
        return await llm(messages, **kwargs)
    return patch("progeny.src.llm_client.generate", side_effect=generate)


class TestTheRound:
    @pytest.mark.asyncio
    async def test_the_words_go_out_before_the_rest_of_the_reply_is_written(self):
        hold, reached, sink = asyncio.Event(), asyncio.Event(), Frames()
        llm = Streamer({"Lydia": reply("Lydia")}, hold, reached)
        with patched(llm):
            task = asyncio.create_task(routes.ingest_tick(make_turn_package("Lydia, a word?", ["Lydia"]), emit=sink))
            await asyncio.wait_for(reached.wait(), 5)
            await asyncio.sleep(0.05)
            # the model is still writing its dials and actions; the words are already out
            assert [[r.utterance for r in f.responses] for f in sink.frames] == [["Aye, my Thane."]]
            assert sink.finals() == [False] and not sink.frames[0].responses[0].actions
            hold.set()
            await asyncio.wait_for(task, 5)
        assert [[r.utterance for r in f.responses] for f in sink.frames] == [["Aye, my Thane."], [None]]
        rest = sink.frames[1].responses[0]
        assert [a.command for a in rest.actions] == ["LookAt"] and rest.actor_value_deltas.Mood == 3
        assert sink.finals() == [False, True]
        assert len({f.turn_id for f in sink.frames}) == 1                              # one line, one turn id

    @pytest.mark.asyncio
    async def test_the_line_is_recorded_once_and_the_dials_are_still_applied(self):
        sink = Frames()
        with patched(Streamer({"Lydia": reply("Lydia")})):
            await routes.ingest_tick(make_turn_package("Lydia, a word?", ["Lydia"]), emit=sink)
        history = routes._accumulator._agent_buffers["Lydia"].dialogue_history
        assert [m["content"] for m in history if m["role"] == "assistant"] == ["Aye, my Thane."]
        assert routes._fire_log.since("Lydia") is not None

    @pytest.mark.asyncio
    async def test_words_alone_are_one_frame_and_no_empty_frame_follows(self):
        sink = Frames()
        with patched(Streamer({"Lydia": reply("Lydia", rest="")})):
            await routes.ingest_tick(make_turn_package("Lydia, a word?", ["Lydia"]), emit=sink)
        assert [[r.utterance for r in f.responses] for f in sink.frames] == [["Aye, my Thane."]]

    @pytest.mark.asyncio
    async def test_a_reply_with_no_words_sends_only_the_ordinary_frame(self):
        sink = Frames()
        text = '{"responses":[{"agent_id":"Lydia","actions":[{"command":"LookAt","target":"Bear"}]}]}'
        with patched(Streamer({"Lydia": text})):
            await routes.ingest_tick(make_turn_package("Lydia, look!", ["Lydia"]), emit=sink)
        assert len(sink.frames) == 1 and sink.frames[0].final and sink.frames[0].responses[0].actions[0].command == "LookAt"

    @pytest.mark.asyncio
    async def test_a_bystander_is_cut_to_one_sentence_in_the_early_frame_too(self):
        sink = Frames()
        text = reply("Lydia", words="Mind the bear. I will watch the door. And the roof.")
        llm = Streamer({"Lydia": text, "Belethor": reply("Belethor", rest="")})
        with patched(llm):
            await routes.ingest_tick(make_turn_package("Belethor, a word?", ["Lydia", "Belethor"]), emit=sink)
        said = {r.agent_id: r.utterance for f in sink.frames for r in f.responses if r.utterance}
        assert said["Lydia"] == "Mind the bear."

    @pytest.mark.asyncio
    async def test_each_npc_of_a_round_streams_in_turn_and_the_next_hears_the_first(self, monkeypatch):
        monkeypatch.setattr(prompt_formatter, "_urgency", lambda deltas: 0.0)       # calm, or the prompt drops the shared history
        sink = Frames()
        llm = Streamer({"Lydia": reply("Lydia", words="Get back!", rest=""), "Belethor": reply("Belethor", words="Mind the glasses!", rest="")})
        with patched(llm):
            await routes.ingest_tick(make_turn_package("Hello everyone!", ["Lydia", "Belethor"]), emit=sink)
        assert [[r.agent_id for r in f.responses] for f in sink.frames] == [["Lydia"], ["Belethor"]]
        assert llm.streamed == ["Lydia", "Belethor"]
        assert "Get back!" in json.dumps(prompt_payload(llm.prompts["Belethor"])["group_context"])

    @pytest.mark.asyncio
    async def test_a_round_aborted_after_the_words_were_said_counts_them_said(self):
        hold, reached, sink = asyncio.Event(), asyncio.Event(), Frames()
        llm = Streamer({"Lydia": reply("Lydia")}, hold, reached)
        with patched(llm):
            task = asyncio.create_task(routes.ingest_tick(make_turn_package("Lydia, a word?", ["Lydia"]), emit=sink))
            await asyncio.wait_for(reached.wait(), 5)
            await asyncio.sleep(0.05)
            routes._abort_active_round()                                         # the player spoke again
            await asyncio.wait_for(task, 5)
        assert [[r.utterance for r in f.responses] for f in sink.frames] == [["Aye, my Thane."]]
        history = routes._accumulator._agent_buffers["Lydia"].dialogue_history
        assert [m["content"] for m in history if m["role"] == "assistant"] == ["Aye, my Thane."]
        assert routes._fire_log.since("Lydia") is not None                      # it fired: it said something
        assert routes._wake_board.pending("Lydia") == []

    @pytest.mark.asyncio
    async def test_a_round_aborted_before_any_words_records_nothing(self):
        hold, reached, sink = asyncio.Event(), asyncio.Event(), Frames()
        text = '{"responses":[{"agent_id":"Lydia","actions":[{"command":"LookAt","target":"Bear"}],"utterance":"Late."}]}'

        llm = Streamer({"Lydia": text}, hold, reached, hold_at=text.index("Late") + 2)   # held in the middle of the words
        with patched(llm):
            task = asyncio.create_task(routes.ingest_tick(make_turn_package("Lydia, a word?", ["Lydia"]), emit=sink))
            await asyncio.wait_for(reached.wait(), 5)
            routes._abort_active_round()
            await asyncio.wait_for(task, 5)
        assert [f for f in sink.frames if any(r.utterance for r in f.responses)] == []
        assert routes._fire_log.since("Lydia") is None

    @pytest.mark.asyncio
    async def test_the_http_path_has_no_sink_so_it_does_not_stream(self):
        llm = Streamer({"Lydia": reply("Lydia")})
        with patched(llm):
            merged = await routes.ingest_tick(make_turn_package("Lydia, a word?", ["Lydia"]))
        assert llm.streamed == [] and merged.responses[0].utterance == "Aye, my Thane."

    @pytest.mark.asyncio
    async def test_switched_off_the_whole_reply_comes_first_as_before(self, monkeypatch):
        monkeypatch.setattr(routes, "STREAM_SPEECH", False)
        sink, llm = Frames(), Streamer({"Lydia": reply("Lydia")})
        with patched(llm):
            await routes.ingest_tick(make_turn_package("Lydia, a word?", ["Lydia"]), emit=sink)
        assert llm.streamed == [] and len(sink.frames) == 1
        assert sink.frames[0].responses[0].utterance == "Aye, my Thane." and sink.frames[0].responses[0].actions


class TestAnIdleRound:
    """The same streaming for an NPC speaking unprompted, where the words are gated (who is listening, the floor) and cut to a sentence."""

    @pytest.mark.asyncio
    async def test_the_line_goes_out_first_and_the_deed_follows_without_it(self):
        from tests.test_idle_worker import news, scene, sent
        sink = scene(["Lydia"])
        news("Lydia")
        llm = Streamer({"Lydia": reply("Lydia", words="A bear! Stay behind me. I will hold it.")})
        with patched(llm):
            async with routes._round_lock:
                await routes._play_idle_round()
        assert llm.streamed == ["Lydia"]
        assert sent(sink) == [("Lydia", "A bear!"), ("Lydia", None)]                  # one sentence, once
        assert [a.command for a in sink.frames[1].responses[0].actions] == ["LookAt"]
        assert [l.agent_id for l in routes._own_lines.pending()] == ["Lydia"]       # registered once

    @pytest.mark.asyncio
    async def test_nobody_listening_drops_the_words_early_and_keeps_the_deed(self):
        from tests.test_idle_worker import news, scene, sent
        sink = scene(["Lydia"], far=("Lydia",))
        news("Lydia")
        llm = Streamer({"Lydia": reply("Lydia", words="A bear!")})
        with patched(llm):
            async with routes._round_lock:
                await routes._play_idle_round()
        assert llm.streamed == ["Lydia"]
        assert sent(sink) == [("Lydia", None)]                                        # the words never left, and are not sent at the end
        assert [a.command for a in sink.frames[0].responses[0].actions] == ["LookAt"]
        assert routes._own_lines.pending() == []

    @pytest.mark.asyncio
    async def test_the_floor_busy_at_the_start_drops_the_words_early(self):
        from tests.test_idle_worker import news, scene, sent
        sink = scene(["Lydia"], floor_free=False)
        news("Lydia")
        with patched(Streamer({"Lydia": reply("Lydia", words="A bear!")})):
            async with routes._round_lock:
                await routes._play_idle_round()
        assert sent(sink) == [("Lydia", None)]
