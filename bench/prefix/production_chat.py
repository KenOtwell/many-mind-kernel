"""Ken, 2026-12-20: three ways to get NPCs talking among themselves while the player is gone, each appended LAST in the closing line:
  V1 "Carry on with your Skyrim life."   V2 "<the others> are here with you."   V3 "Speaking to the NPCs here is welcome."
plus V0 as built. Scenes: the departure wake, and a later heartbeat turn. Production path, closing line ON, 20 trials per cell."""
import asyncio, json, os, re
src = open("/home/ken/bench/prefix/production_carry_on.py").read().replace("asyncio.run(go2())", "")
exec(compile(src, "production_carry_on", "exec"))
closing_line.presence_sentence = _orig_sentence   # undo the suffix patch of the previous script
_orig_line = closing_line.closing_line
V = {"v": "V0"}
TEXT = {"V1": " Carry on with your Skyrim life.", "V3": " Speaking to the NPCs here is welcome."}


def patched(notes):
    r = _orig_line(notes)
    if "Not present" not in r or V["v"] == "V0":
        return r
    if V["v"] == "V2":
        others = [n for n in CAST if n != notes[0].agent_id]
        return r + f" {', '.join(others[:-1])} and {others[-1]} are here with you."
    return r + TEXT[V["v"]]


closing_line.closing_line = patched
SC = [("wake", s_w0), ("later", s_gone_later)]


async def go3():
    await pq.init()
    await routes._bootstrap_identities(CAST)
    out = []
    for v in ("V0", "V1", "V2", "V3"):
        V["v"] = v
        for sname, setup in SC:
            for npc in CAST:
                for _ in range(N):
                    r = await trial("ON", (f"{v} {sname}", setup), npc)
                    r["v"], r["sc"] = v, sname
                    out.append(r)
    json.dump(out, open(os.path.expanduser("~/bench/prefix/results/prod-3.raw.json"), "w"), indent=1)
    for v in ("V0", "V1", "V2", "V3"):
        for sname, _ in SC:
            rows = [r for r in out if r["v"] == v and r["sc"] == sname]
            spoke = [r for r in rows if r["says"]]
            atp = sum(any(AT_PLAYER.match(f"{c}({t})") for c, t in r["cmds"]) for r in rows)
            to_npc = [r for r in rows if any(re.search(rf"\b({'|'.join(n for n in CAST if n != r['npc'])})\b", r["says"]) for _ in [0])
                      or any(c in ("Talk", "LookAt") and t in CAST and t != r["npc"] for c, t in r["cmds"])]
            print(f"=== {v} {sname:5s}: spoke {len(spoke)}/20 | at player {atp} | speaks to or looks at another NPC {len(to_npc)}")
            if sname == "later" or v == "V0":
                for r in spoke[:4]:
                    print(f"      {r['npc']:7s} {r['says'][:110]!r} {r['cmds']}")
    print("tail V3 later: ..." + next(r["tail"] for r in out if r["v"] == "V3" and r["sc"] == "later" and r["fired"])[-230:])
asyncio.run(go3())
