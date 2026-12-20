"""Ken, 2026-12-20: does inviting the NPCs to carry on with their lives change how they behave while the player is gone?
  W0  wake "The player has left The Bannered Mare."                                   (as built; prod-1: spoke 2/20)
  W1  wake "The player has left The Bannered Mare. Carry on with your Skyrim life."
  S0  later heartbeat turn, standing sentence as built                                (prod-1: spoke 0/20)
  S1  later heartbeat turn, the standing sentence + " Carry on with your Skyrim life." (fresh layer AND closing line)
Production path (routes._play_idle_round), closing line ON, 20 trials per cell (4 NPCs x 5)."""
import asyncio, json, os, re
src = open("/home/ken/bench/prefix/production_check.py").read().replace("asyncio.run(go())", "")
exec(compile(src, "production_check", "exec"))

SUFFIX = " Carry on with your Skyrim life."
_orig_sentence = closing_line.presence_sentence
MODE = {"suffix": False}
closing_line.presence_sentence = lambda name, place: _orig_sentence(name, place) + (SUFFIX if MODE["suffix"] else "")


def s_w0(npc):
    new_world(npc)
    post(npc, "player_left", PLACE, "The player has left The Bannered Mare.")


def s_w1(npc):
    new_world(npc)
    post(npc, "player_left", PLACE, "The player has left The Bannered Mare." + SUFFIX)


ARMS = [("W0 wake as built", s_w0, False), ("W1 wake + carry on", s_w1, False),
        ("S0 later, as built", s_gone_later, False), ("S1 later, sentence + carry on", s_gone_later, True)]


async def go2():
    await pq.init()
    await routes._bootstrap_identities(CAST)
    out = []
    for name, setup, suffix in ARMS:
        MODE["suffix"] = suffix
        for npc in CAST:
            for _ in range(N):
                r = await trial("ON", (name, setup), npc)
                out.append(r)
    json.dump(out, open(os.path.expanduser("~/bench/prefix/results/prod-2.raw.json"), "w"), indent=1)
    for name, _, _ in ARMS:
        rows = [r for r in out if r["scene"] == name]
        spoke = [r for r in rows if r["says"]]
        atp = [r for r in rows if any(AT_PLAYER.match(f"{c}({t})") for c, t in r["cmds"])]
        about_him = [r for r in spoke if re.search(r"\bKen\b|my lord|my lady|master|thane|jarl|dragonborn|welcome back", r["says"], re.I)]
        print(f"\n=== {name}: spoke {len(spoke)}/{len(rows)} | acts at the player {len(atp)} | lines that address or name him {len(about_him)} | did not fire {sum(1 for r in rows if not r['fired'])}")
        if name.startswith(("W1", "S1")):
            print("    tail: ..." + next(r["tail"] for r in rows if r["fired"])[-300:])
        for r in spoke:
            print(f"    {r['npc']:7s} {r['says']!r} {r['cmds']}")
asyncio.run(go2())
