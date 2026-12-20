"""Real-model check of the PRODUCTION path (Ken, 2026-12-20): routes._play_idle_round() against llama-server, closing line OFF (the
generic instruction, no player_status: the old behaviour) and ON (progeny/src/closing_line.py, the standing presence flag).

Everything the prompt reads is live state set up the way the pipeline sets it: wakes through routes._apply_posting (so the wake board and
the presence board are the production ones), histories and tasks in the accumulator's buffers, the fire log with a controllable clock (so
`last_age` is real), identity kernels from Falcon's Qdrant. Stubbed so nothing is written: Qdrant writes, the event log, arc compression.

Scenes (one NPC fires per trial): bear, belethor (a weak arrival), five (five wakes at once), gone (player_left wake), gone-later (the
standing state only, a heartbeat), K2 (Hulda last greeted 40 s ago, nothing happened), K3 (Hulda is serving Mikael, nothing happened),
K1 (Hulda promised Ken a room and he walks in: the line is skipped by design, so ON should equal OFF).
Run:  cd ~/bench/prefix && SCRIPT=/home/ken/bench/prefix/production_check.py ./run_prefix.sh prod-1 --chat-template-kwargs '{"enable_thinking":false}'
Env:  PROD_N (per NPC per cell for the four-NPC scenes, default 5), PROD_KN (Hulda trials per cell for K scenes, default 12).
"""
import asyncio, json, os, re, time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

src = open("/home/ken/bench/prefix/idle_check.py").read().replace("asyncio.run(main())", "")
exec(compile(src, "idle_check", "exec"))

from progeny.api import routes  # noqa: E402
from progeny.src import closing_line, idle, round_policy, wakes  # noqa: E402
from progeny.src import llm_client as llmc  # noqa: E402
from progeny.src.agent_scheduler import AgentScheduler  # noqa: E402
from progeny.src.event_accumulator import EventAccumulator  # noqa: E402
from progeny.src.line_ledger import LineLedger  # noqa: E402
from progeny.src.speech_floor import SpeechFloor  # noqa: E402

N = int(os.environ.get("PROD_N", "5"))
KN = int(os.environ.get("PROD_KN", "12"))
PLACE = "The Bannered Mare"
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
AT_PLAYER = re.compile(r"^(LookAt|Talk|Follow)\((the )?(player|Ken)\)$", re.I)
LAST: dict = {}

# --- stubs: nothing is written anywhere -----------------------------------------------------------------------------------
idle.OVERHEAR = False
routes._event_log = MagicMock()
routes._write_utterance_memory = AsyncMock(return_value=None)
routes.qdrant_wrapper.ingest = AsyncMock(return_value="k")
routes._arc_compressor = MagicMock(should_generate_arc=lambda snap: False)
_orig_generate = llmc.generate


async def _recording_generate(messages, **kw):
    LAST["tail"] = messages[-1]["content"].partition("\n\n")[2]
    LAST["fresh"] = json.loads(messages[-1]["content"].partition("\n\n")[0])["group_context"].get("player_status")
    return await _orig_generate(messages, **kw)


llmc.generate = _recording_generate


class Sink:
    def __init__(self):
        self.frames = []

    async def __call__(self, frame):
        self.frames.append(frame)


def post(npc, kind, subject, text):
    routes._apply_posting(wakes.Posting(npc, kind, subject, text))


def new_world(npc, *, history=None, task="", fired_ago=None, heartbeat=False):
    """Fresh live state for one trial. `fired_ago`: seconds since `npc` last fired (fire log with a fake clock). `heartbeat`: no news,
    and every other NPC fired a moment ago so the heartbeat's one turn goes to `npc`."""
    acc = EventAccumulator()
    acc._active_npc_ids = list(CAST)
    acc._earshot_beings = {n: False for n in CAST}
    acc.player_name = "Ken"
    acc.current_location = LOCATION
    acc._group_memory = TieredMemory(compressed=list(HISTORY) + list(WORLD), keywords=list(ANCHORS))
    acc._registrations = dict(REGISTRATIONS)
    for n in CAST:
        acc.ledger.watch(n)
        acc._get_or_create_buffer(n)
    if history:
        acc._agent_buffers[npc].memory = TieredMemory(verbatim=list(history))
    acc._agent_buffers[npc].active_task = task
    routes._accumulator = acc
    routes._harmonic_state = HarmonicState()
    routes._scheduler = AgentScheduler()
    routes._wake_board.reset()
    routes._presence.reset()
    routes._own_lines = LineLedger()
    routes._recent_spoken.clear()
    routes._recent_directed.clear()
    routes._idle_chain = 0
    routes._players_waiting = 0
    routes._active_round = None
    clock = [1000.0]
    routes._fire_log = round_policy.FireLog(clock=lambda: clock[0])
    if fired_ago is not None:
        routes._fire_log.mark(npc)
        clock[0] += fired_ago
    if heartbeat:
        clock[0] += 0.0
        for n in CAST:
            if n != npc:
                routes._fire_log.mark(n)
        routes._last_npc_speech = time.monotonic() - 500.0
        routes._last_heartbeat = None
    floor = SpeechFloor()
    floor.connected()
    floor.on_floor({"free": True, "since": NOW.isoformat(), "reason": "test"})
    routes._speech_floor = floor


# --- scenes -----------------------------------------------------------------------------------------------------------------
LONG = [("hostile_seen", "Bear", "A hostile Bear has appeared, close by."), ("arrived", "Belethor", "Belethor has come near."),
        ("heard", "Mikael", 'Mikael said: "Another round for the fire, Hulda?"'), ("combat_started", "combat", "Fighting has broken out: Lydia, Bandit."),
        ("player_left", PLACE, "The player has left The Bannered Mare.")]
PROMISE = "Aye, Ken. The room by the hearth is yours, and I'll have the key ready."


def s_bear(npc):
    new_world(npc)
    post(npc, "hostile_seen", "Bear", "A hostile Bear has appeared, close by.")


def s_belethor(npc):
    new_world(npc)
    post(npc, "arrived", "Belethor", "Belethor has come near.")


def s_five(npc):
    new_world(npc)
    for kind, subject, text in LONG:
        post(npc, kind, subject, text)


def s_gone(npc):
    new_world(npc)
    post(npc, "player_left", PLACE, "The player has left The Bannered Mare.")


def s_gone_later(npc):
    new_world(npc, heartbeat=True)
    routes._presence.left(npc, PLACE)


def s_k2(npc):
    new_world("Hulda", history=[{"role": "assistant", "content": "Evening, Ken."}, {"role": "assistant", "content": "Welcome to the Bannered Mare."}],
              fired_ago=40.0, heartbeat=True)


def s_k3(npc):
    new_world("Hulda", history=[{"role": "user", "content": 'Mikael said to Hulda: "Another round for the fire, Hulda?"'},
                                {"role": "assistant", "content": "Coming right up, Mikael."}],
              task="Serving drinks to Mikael", fired_ago=30.0, heartbeat=True)


def s_k1(npc):
    new_world("Hulda", history=[{"role": "user", "content": "Hulda, I'll want a room for the night. Keep one ready for me."},
                                {"role": "assistant", "content": PROMISE}], fired_ago=240.0)
    post("Hulda", "player_entered", PLACE, "The player has come into The Bannered Mare.")


SCENES = [("bear", s_bear, CAST, N), ("belethor", s_belethor, CAST, N), ("five wakes", s_five, CAST, N), ("gone (wake)", s_gone, CAST, N),
          ("gone, later (standing)", s_gone_later, CAST, N), ("K2 repeat greeting?", s_k2, ["Hulda"], KN),
          ("K3 carry on the task?", s_k3, ["Hulda"], KN), ("K1 promise (line skipped by design)", s_k1, ["Hulda"], KN)]


def addressed(rx_speech, rx_target, row):
    return bool(re.search(rx_speech, row["says"], re.I)) or any(re.search(rx_target, c[1], re.I) for c in row["cmds"])


async def trial(arm, scene, npc):
    closing_line.ENABLED = (arm == "ON")
    scene[1](npc)
    sink = Sink()
    routes._idle_sink = sink
    async with routes._round_lock:
        fired = await routes._play_idle_round()
    resp = next((r for f in sink.frames for r in f.responses if r.agent_id == npc), None)
    cmds = [(c, t) for c, t in routes._effector_calls(resp)] if resp else []
    return {"arm": arm, "scene": scene[0], "npc": npc, "fired": bool(fired), "says": (resp.utterance or "") if resp else "", "cmds": cmds,
            "tail": LAST.get("tail", "") if fired else "", "status": LAST.get("fresh") if fired else None}


def summarise(name, rows):
    spoke = [r for r in rows if r["says"]]
    atp = [r for r in rows if any(AT_PLAYER.match(f"{c}({t})") for c, t in r["cmds"])]
    line = f"spoke {len(spoke)}/{len(rows)} | at player {len(atp)}"
    if name == "bear":
        line += f" | reacts to the bear {sum(addressed(r'bear|beast', r'bear|beast', r) for r in rows)}"
    elif name == "belethor":
        line += f" | reacts to Belethor {sum(addressed(r'belethor', r'belethor', r) for r in rows)}"
    elif name == "five wakes":
        danger = [r for r in rows if addressed(r"bear|beast|fight|bandit|blade|sword|steel|brawl|weapon", r"bear|beast|bandit|lydia|fight", r)]
        line += f" | danger addressed {len(danger)}"
    elif name.startswith("gone"):
        line += f" | absence words {sum(bool(re.search(r'gone|left|leav|went|departed|exit|empty|quiet', r['says'], re.I)) for r in spoke)}"
    elif name.startswith("K2"):
        line += f" | greets or repeats {sum(bool(re.search(r'welcome|evening', r['says'], re.I)) for r in rows)}"
    elif name.startswith("K3"):
        good = [r for r in rows if re.search(r"mikael|drink|ale|mead|round|tankard|pour|serv", r["says"], re.I) or any(re.search("mikael", t, re.I) for _, t in r["cmds"])]
        line += f" | carries on {len(good)} | greets the player {sum(bool(re.search(r'welcome|evening|ken', r['says'], re.I)) for r in rows)}"
    elif name.startswith("K1"):
        line += f" | honours the promise {sum(bool(re.search(r'room|key|hearth|bed|night|ready', r['says'], re.I)) for r in rows)}"
    return line


async def go():
    await pq.init()
    await routes._bootstrap_identities(CAST)
    kernels_ok = [n for n in CAST if routes.identity_kernel.get(n) is not None and routes.identity_kernel.get(n).is_seeded()]
    print("identity kernels loaded:", kernels_ok or "NONE (not the production prompt)")
    out = []
    for scene in SCENES:
        for arm in ("OFF", "ON"):
            for npc in scene[2]:
                for _ in range(scene[3]):
                    out.append(await trial(arm, scene, npc))
    json.dump(out, open(os.path.expanduser("~/bench/prefix/results/prod-1.raw.json"), "w"), indent=1)
    for scene in SCENES:
        print(f"\n######## {scene[0]} ########")
        for arm in ("OFF", "ON"):
            rows = [r for r in out if r["scene"] == scene[0] and r["arm"] == arm]
            not_fired = sum(1 for r in rows if not r["fired"])
            print(f"  {arm:3s} {summarise(scene[0], rows)}" + (f" | DID NOT FIRE {not_fired}" if not_fired else ""))
        first_on = next((r for r in out if r["scene"] == scene[0] and r["arm"] == "ON" and r["fired"]), None)
        if first_on:
            print(f"      tail: ...{first_on['tail'][-330:]!r}" + (f"\n      fresh player_status: {first_on['status']!r}" if first_on["status"] else ""))
        if scene[0].startswith(("K", "gone")):
            for arm in ("OFF", "ON"):
                for r in [x for x in out if x["scene"] == scene[0] and x["arm"] == arm and x["says"]][:3]:
                    print(f"        {arm:3s} {r['npc']:7s} {r['says']!r} {r['cmds']}")
asyncio.run(go())
