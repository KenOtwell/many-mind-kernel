# Skyrim VR AI Companion — Full HerikaServer Replacement

*Authoritative architecture document for the Many-Mind Kernel.*

## Notes for Implementing Agent

This plan was refined through deep conversation covering architecture, emotional cognition theory, and wire protocol analysis. Architecture evolved into a **Falcon/Progeny two-service split**.

* **TWO-SERVICE ARCHITECTURE (Falcon/Progeny)** — Falcon (Gaming PC) handles SKSE I/O and writes inbound dialogue to Qdrant via a shared enrichment wrapper that auto-embeds on ingestion. Progeny (Beelink) owns agent minds: event accumulation, LLM interaction, memory retrieval, and writes LLM responses through the same Qdrant wrapper. Progeny returns keys to Falcon (not full text) — Falcon does a key lookup for wire formatting. Shared emotional projection logic lives in `shared/emotional.py`.
* **FULL HerikaServer REPLACEMENT** — NOT a shim. Falcon replaces ALL of the PHP/Apache server. Only in-game CHIM mod files remain: AIAgent.dll (SKSE plugin), AIAgent.esp, Papyrus .pex scripts, AIAgent.ini (~10 files total).
* **SKSE plugin source is closed** — C++ DLL not published. Wire protocol fully known from the open-source PHP server that receives its output (`comm.php`, `processor/comm.php`, `main.php`). Papyrus .pex scripts decompilable with Champollion if needed. Also check `abeiro/aiagent-aiff` on GitHub for earlier open-source Papyrus.
* **AIAgent.ini** is the only config change: point `SERVER`/`PORT`/`PATH` at our FastAPI endpoint. Format: `SERVER=ip PORT=port PATH=/comm.php POLINT=1`
* **Clean standalone package.** No external project dependencies.
* Qdrant runs natively on Windows (NOT Docker). Ports 6333 (REST) / 6334 (gRPC). Wrapper MUST read/write without migration.
* **GPU fully committed to VR + Virtual Desktop Streamer (Quest 3).** ALL Python/embedding on Gaming PC must be CPU-only.
* **Emotional harmonics basis vectors ARE the Qdrant vector keys** — enables mood-congruent memory retrieval via vector similarity. This is the core cognitive innovation. See Emotional Architecture section.
* **Study HerikaServer source for protocol details**: `abeiro/HerikaServer` branch `aiagent`. Key files: `main.php`, `processor/comm.php`, `lib/data_functions.php` (273KB context-building functions). Borrow what works, then we're off their update chain. Leave acknowledgement of the upgrade.
* **Qdrant for everything** — no SQLite. Qdrant handles both vector similarity search and simple key-value storage. For pure key-value collections, store zero vectors and query by payload filter. Negligible overhead at this scale.
* Ken's PC: 96GB DRAM, 32GB VRAM. Beelink 395AI: AMD AI SoC running Ollama + Progeny service.

## Cognitive Model

The Many-Mind Kernel's cognition is built on a grammar of state changes. Event boundaries drive memory chunking — the primitive operation of abstraction. The full theory:

### Three Levels of Emotional Dynamics

1. **State** (position) — The current emotional semagram. Where the agent *is* in 9d emotional space right now.
2. **Curvature** (1st derivative) — The priority gradient over time. How fast and in what direction the emotional state is drifting. Curvature characterizes the *between-event* texture — the slow pressure building before something snaps. It IS the urgency signal for prompt shaping and context gating.
3. **Snap** (2nd derivative of emotional state, 1st derivative of curvature) — The rate of change of curvature. Snap detects *event boundaries*: the moment the gradient itself shifts. A sudden spike in snap = something just happened that changed the trajectory, not just the position. Snap is the storage trigger, the arc-boundary detector, and the pre-interruption stash signal.

**The key insight**: Curvature alone couldn't distinguish "steady drift toward danger" from "sudden ambush." Both might reach the same emotional position — but the ambush has high snap (curvature changed abruptly) while the steady drift has near-zero snap. Snap solves the event-boundary detection problem that curvature alone leaves ambiguous.

### Four-Step Cognitive Cycle

1. **Detect event boundaries** — Monitor snap (2nd derivative). When snap exceeds threshold, an event boundary has occurred. Maintain an implicit LIFO stack of open events — each snap spike opens or closes an event frame. Nested events (conversation interrupted by combat interrupted by dragon) stack naturally.
2. **Store definitive properties** — Encode the state at each event boundary as embedding keys searchable by similarity. The emotional semagram at boundary-crossing IS the retrieval key. This enables finding analogous situations: similar emotional signatures → similar contexts → proto-plans for action.
3. **Connect the dots on tension release** — When emotional tension resolves (snap spike marking arc completion), search backward for where the tension started. The span from arc-start to resolution = one compound phase transition. Store this as a single, reusable event trace. Composable: complex plans are chains of remembered phase transitions.
4. **Register dissonances for resolution** — When a resonated plan (retrieved by analogy) is activated, it must register all dissonances between the remembered pattern and the current situation. Each dissonance is either resolved (adapted) or triggers XOR rejection (plan abandoned). This is the error-correction step — not backpropagation, but forward-facing pattern completion with explicit mismatch handling.

### Composability

Event memory traces compose into complex plans. Individual states decompose into relationship components where different component types may resonate more strongly together — indicating tighter binding or better role match. The semagram geometry handles this: two memories with aligned emotional signatures but different semantic content are *analogies*. Two memories with aligned semantic content but different emotional signatures are *contrasts*. The dual-vector architecture makes both searchable.

### The Broken Loop (Affective vs. Domain Recall)

Two fundamentally different retrieval regimes operate in the same memory substrate:

**Affective recall (the "broken loop")** — Something triggers a feeling, below conscious threshold. You notice the feeling and wonder what caused it. Whatever is most strongly associated with that emotional signature emerges as a candidate. You try it on (XOR test against current context). If it doesn't fit, the next association surfaces. The feeling is the *glue* holding the episode together — the subjective experience of memory-as-meaningfully-connected. We presume memories recalled together are causally related, but that's just the emotional index creating narrative coherence, not proving causation. This is the loop: feel → notice → associate → test → narrate. It's post-hoc rationalization as a cognitive primitive.

**Domain recall** — Different animal. You start with the residual (structure, role, affordance) and remember how to use something in your hand — apart from how you feel about it. These memories are better indexed, require less search, because individuated abstractions are more unique in residual space. You don't "feel your way" into how a sword works. The residual encodes: role geometry, domain structure, relationship topology, the shape of the situation independent of emotion.

The distinction maps directly to the 9d semagram:
* Emotional axes (dims 1-8) → affective retrieval key. "How did this feel?"
* Residual magnitude (dim 9) + semantic vector → domain retrieval key. "What kind of thing was this?"

Both regimes use the same memory substrate, same Qdrant collections, same arc summaries. The difference is which index leads the search. See λ(t) in Multi-Axis Retrieval.

### Logic as Compression Artifact (The LLM's True Role)

*Insight documented April 2026. Lineage: Ken Otwell (theory), Gemini (narrative articulation), Kato/Copilot (operator-layer correction).*

Logic is a **learned ontology**, not a built-in feature. The goal of the MMK isn't to compute truth — it's to sustain a viable, stable trajectory through the world.

The LLM kernel is not the decision-maker. It is a **stabilization tool** that the emotional dynamics use to resolve cross-buffer decoherence:

* The slow harmonic buffer holds the deep emotional meaning (the *why*).
* The agent *feels* its way toward a solution through curvature and λ(t) dynamics.
* The LLM drafts a **logical rationalization** that reduces cross-buffer decoherence — compressing the tension between high-frequency reality (fast buffer) and the low-frequency carrier wave (slow buffer) into language.
* Logic isn't a bridge — it's a **compression artifact of emotional gradient descent**. It emerges when a system tries to reduce dissonance, not as a module bolted on top.

**We don't think our way into feelings; we feel our way into thoughts.**

This reframes the entire prompt pipeline: Progeny's curated prompt doesn't ask the LLM "what should this NPC do?" It presents an emotional landscape and asks the LLM to generate a coherent narrative that *resolves the tension*. The LLM's structured JSON response — utterance, actions, actor_value_deltas — is the stabilization output, not a decision output.

**Implications for gating:** The exit gate (snap threshold for arc closure) is not a fixed rule. **A mind is the history of its exit-gate adaptations. The gate is not a rule — it's a scar.** It is an **adaptive threshold** shaped by the agent's history of dissonance resolution. If "thinking longer" (lower variance, more denoising steps) previously led to better emotional resolution, the gate adapts to stay open longer in similar contexts. Gating is adapted, not allowed. See `ATTRACTOR_FLOW_DYNAMICS.md` for the unified gate-adaptation law.

**Intelligence from well-regulated behavior ("form follows function"):** The intelligence we perceive in NPC behavior is the orderly, emergent pattern that results from well-regulated cognitive dynamics. The scheduler and harmonic buffers regulate cognitive load and emotional flow. The NPC's function is to resolve the tension between its goals and its affordances. Intelligence is the emergent dance of agents finding a low-variance path through a high-entropy world. Nobody scripted the intelligence; the regulation produced it.

**The operator-layer / narrative-layer distinction (Kato):** LLMs can only express these dynamics through narrative analogs — character arcs, trauma stories, mythic structures. They reach for the closest story that matches the math. The MMK architecture keeps these two layers **separate and interacting, not collapsed**: the operator layer (harmonic buffers, curvature, gate thresholds, λ-gain) does the cognitive physics; the narrative layer (LLM) compresses the operator-layer tensions into human-legible behavior. Neither layer alone is a mind. Together, they produce one.

## Problem Statement

Build a tight, packageable Python/FastAPI dual-service architecture (Falcon + Progeny) that fully replaces HerikaServer as the backend for Skyrim VR's CHIM mod. Falcon (Gaming PC) is a tick-based black-box decoder: accepts SKSE plugin events via HTTP, structurally parses wire format into typed data, accumulates events between ticks, writes inbound dialogue to Qdrant via a shared enrichment wrapper (auto-embeds on ingestion), and signals Progeny that new content is ready. Progeny (Beelink 395AI) owns ALL cognitive work: memory retrieval, harmonic buffer management, Many-Mind scheduling, prompt building, LLM interaction, and response parsing. Progeny writes LLM responses through the same Qdrant wrapper (text in → key out), and returns keys to Falcon over HTTP. Falcon reads response text from Qdrant by key for wire formatting. Both services share the Qdrant wrapper API and the emotional projection math in `shared/emotional.py`. Emotional harmonics drive memory storage, retrieval, and agent behavior via forward-hold credit assignment — no backpropagation.

## System Architecture

```
GAMING PC — FALCON                         BEELINK 395AI — PROGENY
+-------------------------------------+   +-------------------------------------+
| Skyrim VR -> SKSE -> AIAgent.dll     |   | Progeny Service (FastAPI)           |
|    |                                 |   |   - Harmonic buffer memory         |
| Falcon Service (FastAPI :8000)       |   |   - Emotional delta computation    |
|   - Wire protocol (SKSE <-> JSON)    |LAN|   - Memory retrieval (dual-vector) |
|   - Structural parsing (typed data)  |<->|   - Many-Mind scheduling           |
|   - Tick-based event accumulator     |   |   - Prompt building                |
|   - Response queue (dequeue to SKSE) |   |   - Response parsing               |
|   |                                  |   |   |                                |
|   | Qdrant wrapper (write + embed)   |   | Ollama (local LLM)                 |
|   | Key lookup (read response text)  |   |   |                                |
| Qdrant (localhost:6333/6334)         |   | Qdrant wrapper (write + embed)     |
+-------------------------------------+   | Qdrant (GamingPC:6333 over LAN)    |
| Virtual Desktop Streamer (Quest 3)   |   +-------------------------------------+
+-------------------------------------+

INBOUND:  CE → Falcon → Qdrant wrapper (write + auto-embed) → signal Progeny
OUTBOUND: Progeny → Qdrant wrapper (write + auto-embed) → keys via HTTP → Falcon
          Falcon reads response text from Qdrant by key → formats to SKSE wire
Progeny reads from Qdrant for retrieval and rehydration.

Shared: emotional projection in shared/emotional.py
        Qdrant wrapper: text in → key + vectors out (single enrichment gate)
```

**No PHP. No Apache. No HerikaServer.** Falcon IS the SKSE-facing backend. Progeny IS the mind.

**CHIM is a white-box encoder** — it defines every event type, classifies each one, and triggers explicit handlers. **Falcon is a black-box decoder** — a tick-based metronome that wakes, scrapes everything new from the wire, packages it with structure intact, ships it to Progeny, and goes back to sleep. Falcon doesn't interpret meaning. Progeny does.

Tick-based data flow:
1. SKSE plugin POSTs game events to Falcon continuously (`type|localts|gamets|data`)
2. Falcon: parse wire format, decode data fields into typed structures (JSON, `@`-delimited, `/`-delimited → clean Python objects). No semantic interpretation — just structural decoding.
3. Falcon: accumulate typed events in a time-ordered buffer between ticks
4. Falcon: on tick, write inbound dialogue/text to Qdrant via shared enrichment wrapper (auto-embeds semantic 384d + emotional 9d on ingestion → returns key)
5. Falcon: signal Progeny — "dialogue_ready" + Qdrant key + source
6. Progeny: read content from Qdrant by key (vectors already computed by wrapper)
7. Progeny: compute emotional deltas against held harmonic state, update curvature/snap/λ
8. Progeny: update harmonic buffers, determine who to wake via Many-Mind scheduling
9. Progeny: retrieve relevant memories from Qdrant (dual-vector + referent + recency + anchors)
10. Progeny: build canonical JSON prompt from accumulated state + retrieved memories
11. Progeny → Ollama: send prompt, receive structured JSON response
12. Progeny: parse response, write LLM response text to Qdrant via same wrapper (auto-embeds → key)
13. **Progeny: run LLM-generated response text through the same emotional delta pipeline** — the agent's own words shift its emotional state the same way incoming events do.
14. Progeny: write MOD/MAX (arc summaries, compressed chunks) to Qdrant
15. Progeny → Falcon: return response keys + actions + actor_value_deltas (keys only, not full text)
16. Falcon: read response text from Qdrant by key, format to SKSE wire, enqueue for polling
17. Falcon: serve to SKSE on next `request` poll as CHIM wire format (`NPCName|DialogueType|Text\r\n`)

## Falcon / Progeny Two-Service Architecture

The Many-Mind Kernel splits into two cooperating FastAPI services. The naming reflects AI lineage — Falcon is the hunting arm, Progeny is the growing mind.

### Falcon (Gaming PC) — Tick-Based Black-Box Decoder

Falcon is the substrate layer on structured time. A lightweight metronome that decodes the SKSE wire format into typed data. It does NOT interpret, compute semantics, or embed text. It runs on the Gaming PC alongside Skyrim — minimal CPU footprint on spare cores of the 9950X3D while the 5090 renders.

* SKSE wire protocol parsing (pipe-delimited → typed Python objects)
* Structural data decoding — parse `@`-delimited, `/`-delimited, and JSON data fields into clean typed structures per event type. Mechanical, deterministic, no semantic interpretation.
* Tick-based event accumulation — events arrive continuously, accumulate in a time-ordered buffer. On each tick (~1-3 seconds), snapshot.
* **One write path** — inbound dialogue/text → Qdrant via shared enrichment wrapper (auto-embeds on ingestion). Falcon writes raw content, wrapper handles all embedding.
* **One read path** — key-based point lookup to read response text for wire formatting. Not a search — just a cache fetch by Qdrant key.
* Signal Progeny — notify that new content is ready + pass Qdrant keys
* Response queue — receive response keys from Progeny, read text from Qdrant by key, enqueue locally, serve to SKSE on `request` polls
* CHIM wire formatting — format responses as `NPCName|DialogueType|Text\r\n` for SKSE
* Handle `request` locally — dequeue and return responses without involving Progeny
* Stateless — no per-agent buffers, no emotional state, no memory, no embeddings. Does not compute embeddings (wrapper does).

### Progeny (Beelink 395AI) — Stateful Mind Owner

Progeny owns ALL cognitive work. It reads content from Qdrant (pre-embedded by the shared wrapper), computes emotional deltas, manages harmonic state, retrieves memories, builds prompts, runs LLM inference, and writes LLM responses through the same Qdrant wrapper. The urgency of processing is emergent — Progeny doesn't get wait states, it just processes incoming signals and responds as fast as it can.

* Emotional delta computation — **bidirectional**: processes both inbound game events AND outbound LLM response text through the same project → delta pipeline. Progeny is the single authority on emotional state. Embeddings arrive pre-computed from Qdrant (wrapper handles embedding on ingestion).
* LLM response writes — through the same Qdrant wrapper as Falcon. Text in → key out. Returns keys to Falcon, not full text.
* MOD/MAX writes — arc summaries and compressed essences written directly to Qdrant.
* Memory retrieval from Qdrant (dual-vector search, referent filtering, recency decay, anchor boosting). Progeny never needs to re-embed for retrieval — vectors are already stored from ingestion.
* Event accumulation (buffer per-agent across turns, detect turn boundaries)
* Harmonic buffer memory per agent (fast/medium/slow 9d buffers, curvature, snap, λ, cross-buffer coherence)
* Many-Mind scheduling — determine who to wake, allocate prompt slices by tier
* Memory bundle construction from retrieved keys and summaries
* Fading and salience computation
* LLM prompt building (canonical JSON from accumulated state + bundles)
* LLM interaction via local Ollama (structured JSON response)
* Response parsing → dialogue, actions, harmonics updates
* Privacy filtering on retrieved memories
* Stateful — maintains agent mind state between turns

### The Wire Principle: Qdrant as Buffer, Keys Over the Wire

Qdrant is the shared buffer between Falcon and Progeny. Both services write through the same enrichment wrapper (text in → key + auto-embedded vectors out). Communication between services carries **keys and signals**, not raw text payloads.

* **Falcon → Qdrant wrapper**: inbound dialogue/text → auto-embedded → stored with dual vectors → key returned
* **Falcon → Progeny**: signal ("dialogue_ready" + Qdrant key + source). Lightweight notification, not a full payload.
* **Progeny → Qdrant wrapper**: LLM response text → auto-embedded → stored → key returned
* **Progeny → Falcon**: response keys + actions[] + actor_value_deltas per agent. Keys only (~36 bytes each), not full dialogue text.
* **Falcon ← Qdrant**: key-based point lookup to read response text for wire formatting. Not a search — just a fetch.
* Progeny reads from Qdrant for retrieval, rehydration, and harmonic state recovery.
* LAN traffic is signals and keys (minimal), not structured text payloads.

### Zero-Init Pattern

No explicit agent initialization step. All agent state defaults to zero. The first deltas arriving for a new agent ARE the initial values.

* New agent activation = first game events generate first emotional deltas = initial state
* Cell transitions = spatial state resets to zero, first events in new cell provide new values
* Clean, uniform codepath — no special-case init logic, no "first encounter" branching

### Structured JSON Output (Option B)

The LLM returns structured JSON with explicit fields, replacing CHIM's pure-chat-with-parsing approach:

* CHIM used chat completion + MiniMe-T5 classifier (400MB) to post-process actions from free-text
* We require structured JSON: `updated_harmonics`, `new_memories[]`, `utterance`, `actions[]`
* SKSE plugin never knows the difference — Falcon formats structured response into CHIM wire format
* Eliminates classifier dependency, reduces latency, improves action reliability

### Everything Is Deltas

World state, emotions, memory, identity — all stored and communicated as changes.

* World state: only changes since last tick (full reset on cell transition)
* Emotional state: base vector + accumulated deltas (curvature = rate of delta change)
* Memory: retrieval by emotional delta query → arc expansion → bundle assembly
* Agent identity: persistent kernel + accumulated experience deltas
* LTM recall operator: delta query → expansion → bundle (not snapshot retrieval)

### Fast-Twitch / Slow-Twitch Decoupling (Critical Architectural Insight)

Skyrim's game engine already handles all fast-twitch behavior: combat mechanics, pathfinding, blocking, weapon swings, spell casting, Havok physics, AI packages. NPCs have built-in reflexes. **The MMK does not replace or compete with any of this.**

The MMK is the **slow-twitch mind** — contemplative dialogue, tactical planning, emotional processing, strategic decisions. Not "swing from left to right" but "he has a knife — switch to something with reach." Not "dodge the fireball" but "there are too many of them — we should fall back."

**What this means for latency:** A 3-6 second LLM response time is not a problem — it's *realistic*. It mimics a human's actual OODA loop (Observe, Orient, Decide, Act). The SKSE plugin keeps the NPC fighting natively while Progeny processes in the background. When the response arrives, the NPC adjusts its behavioral posture. Taking 3 seconds mid-combat to assess the tactical situation is *more* believable than instant omniscient response.

**The handoff is already designed.** When snap spikes (ambush, new threat), the pre-interruption stash fires instantly, the game AI takes over combat, and Progeny casually processes a high-curvature truncated prompt. A few seconds later, the response drops: a contextual combat bark + behavioral tuning. The native combat AI was never interrupted. The mind just caught up.

**The Tuning Knobs Model — "We don't tell the NPC to fight. We just make him mad."**

The Creation Engine exposes behavioral actor values — numeric dials that shape NPC behavior at the engine level. These are the MMK's primary output channel for influencing combat and social behavior, not explicit motor commands:

* **Aggression** (0=Unaggressive, 1=Aggressive, 2=Very Aggressive, 3=Frenzied) — attack initiation, engagement distance, target prioritization
* **Confidence** (0=Cowardly, 1=Cautious, 2=Average, 3=Brave, 4=Foolhardy) — flee threshold, defensive posture, blocking frequency
* **Morality** (0=Any crime, 1=Violence against enemies, 2=Property crime, 3=No crime) — willingness to steal, trespass, attack innocents
* **Mood** (0-7: Neutral/Anger/Fear/Happy/Sad/Surprised/Puzzled/Disgusted) — ambient expression, idle behavior, dialogue tone
* **Assistance** (0=Nobody, 1=Allies, 2=Friends and allies) — who they defend in combat

The LLM doesn't issue "Attack" or "Flee" — it adjusts these dials, and the engine's fast-twitch layer handles the behavioral implications. The mind sets the *disposition*; the reflexes execute. This is pure emergence over control: the LLM proposes an emotional/strategic posture, and the game engine's existing AI packages translate that into moment-to-moment behavior.

**Closed loop with harmonics:** The actor values are ALSO readable. Falcon ingests current Aggression/Confidence/Mood as part of the NPC metadata pipeline (alongside HP/MP/SP, equipment, level). These feed directly into the emotional delta computation — the engine's behavioral state becomes an input to the harmonic buffers, creating a bidirectional loop: harmonic state → LLM deliberation → actor value deltas → engine behavior → new events → new harmonic state.

**Implications:**
* `actor_value_deltas` are the primary behavioral output — not motor commands, not even explicit tactical commands. Turn the dials, let the engine act.
* `actions[]` remain for explicit commands from the HerikaServer vocabulary (43 commands — see Command Enum). These handle things the engine dials can't: equip item, travel to location, pick up object, cast specific spell, trade.
* Local 8B model on Beelink is fully viable — 4-6s response for slow-twitch planning is acceptable and even immersive
* Cloud LLM fallback becomes a quality upgrade (smarter dial-tuning), not a latency necessity
* Curvature-driven prompt truncation is about **cognitive focus** (strip irrelevant context, keep tactical situation), not speed. See Prompt Shaping.
* Opens Nexusmods distribution: users with modest hardware (RTX 3060 + local 8B) get viable companion AI, because we're not asking the LLM to keep up with the game engine's tick rate

**Deliberation → Habituation → Instinct (the acid test):**

The architecture's core claim: decisions monotonically improve with deliberation time, and repeated deliberation habituates into an instinct layer, enabling the decision regime to grow while improving reaction time.

1. **Deliberation** — More context in the prompt = better dial-tuning. The game AI buys time; Progeny spends it thinking strategically, not rushing. A 6-second response with full tactical context (enemy equipment, relative power level, party composition) produces smarter Aggression/Confidence settings than a 1-second response with truncated context. Truncation serves focus (strip irrelevant social context during combat), not speed.
2. **Habituation** — Each deliberated dial-setting is stored as a RAW point + arc summary with full emotional and semantic vectors. On the next similar encounter, buffer-sequenced retrieval finds the previous pattern via residual similarity (domain recall, low λ). The LLM receives the prior pattern in context and refines it rather than inventing from scratch. Qdrant retrieval IS habituation — the memory substrate IS the instinct layer.
3. **Growing regime** — More stored arcs = richer tactical repertoire. The agent's decision space expands with experience. Novel situations still require slow deliberation; familiar ones pull up proven dial-settings.
4. **Instinct formation** — After many encounters of the same type: high residual coherence across buffers → low λ → domain-first recall → instant pattern retrieval → confident, fast dial response. The slow-twitch deliberation from early encounters has become fast-retrieval pattern matching. The agent acts from experience. A veteran's Confidence stays at 3 (Brave) while a novice's oscillates wildly — same code, different accumulated patterns.

**Emergent expertise without personality rules:** A veteran warrior (200 combat arcs in Qdrant) and a novice merchant (3 combat arcs) in the same ambush produce fundamentally different behavior from the same code and the same model:
* Veteran: high residual coherence → low λ → domain-first recall → retrieval pulls up relevant dial patterns → Aggression=2, Confidence=3 (aggressive, brave) → engine fights confidently
* Novice: low residual coherence → high λ → emotion-first recall → sparse, panicky retrieval → Aggression=0, Confidence=0 (unaggressive, cowardly) → engine cowers, flees, hides
* Same progression over time: the novice who survives 50 fights gradually develops the veteran's dial signature. Expertise emerges from accumulated experience, not from a flag or a stat.

**Quest-Collision Guard & Slow Reintegration — "Coming out of a trance."**

When NPCs are in scripted quest sequences, the Creation Engine's quest AI owns their behavior — dialogue, movement, positioning, combat triggers. If the MMK applies `actor_value_deltas` during a scripted scene, it collides with the quest director. The NPC is a puppet on two strings.

*Detection:* The SKSE plugin checks `Actor.IsInScene()` (Papyrus) each tick and includes an `in_scene` flag in the NPC metadata sent to Falcon. This is a cheap, authoritative check — the engine knows when it's running a scripted sequence.

*Guard:* When `in_scene: true`, `response_expander.py` does NOT apply `actor_value_deltas` to the engine. Instead, it queues them in a **pending delta buffer** (per-agent, in `event_accumulator.py`). The LLM still deliberates — the mind keeps thinking — but the dials don't turn. `actions[]` are also held (except read-only intelligence commands like Inspect/SearchMemory that don't alter behavior).

*Slow reintegration:* When `in_scene` clears, the pending deltas don't slam in at full value. The NPC was in a narrative-induced trance — the quest AI was driving. The mind's accumulated state seeps back like a slow memory returning:

1. On scene exit, `response_expander.py` feeds the pending delta buffer into the **slow harmonic buffer's EMA blend** rather than applying directly to engine actor values.
2. Each subsequent tick, the blended values propagate outward: slow buffer → medium buffer → fast buffer → engine dials. The existing decay rates (α_slow, α_med, α_fast) govern the reintegration speed.
3. The deltas are also **attenuated** — not applied at full accumulated value. A scaling factor (e.g., 0.3-0.6, tunable per-agent) reduces the magnitude. The mind was absent; the returning impressions are faded, not crisp.
4. If new events arrive during reintegration (they will — the quest just ended, things are happening), fresh deltas from real-time deliberation naturally supersede the stale queued ones via the EMA. The returning trance-memory blends with present reality.

*Why this is emergence:* No mode switch, no "quest mode" flag in the LLM prompt, no special-case logic in the mind. The guard is a simple gate at the output layer. The reintegration uses the same harmonic buffer EMA that governs all emotional state transitions. The slow buffer IS the trance-recovery constant — agents with slower decay rates (grudge-holders, deep thinkers) take longer to "come back." Agents with fast decay (reactive, impulsive) snap to the present almost immediately. Same mechanism, different personality expression.

*Asymmetric timing (same pattern as Pre-Interruption Stash):* The guard is instant — one `in_scene: true` flag and the output gate closes. The release is slow — governed by buffer decay rates, attenuated, blended. You go under instantly; you come back gradually. The architecture keeps finding this pattern because it's how minds actually work.

## Current State

**GitHub**: https://github.com/KenOtwell/many-mind-kernel (public, MIT). Falcon + Progeny code, shared schemas, **735 tests passing (1 known Windows-only failure; 466 at the April writing of this section)**. Both Falcon (StealthVI) and Progeny (Beelink) pull from this repo.

**Dimension note (2026-12-03)**: this section predates the 15d emotional schema (mindcore schema v2, November 2026). Wherever it says 9d, read 15d: 14 named axes + the residual at index 14. Indices 0–7 (fear, anger, love, disgust, excitement, sadness, joy, safety) are unchanged. Current status and the TODO list are in **Status & TODO (2026-12-03)** below.

**Qdrant Instances** (updated 2026-12-03): the MMK uses a **dedicated Qdrant 1.20.1** on Falcon — REST 6433 / gRPC 6434, LAN-bound, API key required (see Qdrant Infrastructure). The shared Qdrant 1.12.1 on 6333/6334 serves other projects and is no longer used by the MMK. Progeny connects over the LAN. The rest of this section was written for the original single instance on 6333.

**Shared Enrichment Layer** (committed, in `shared/`):
* `emotional.py` — 384d → 9d semagram projection. Basis loading, single/batch projection, residual computation. Used by both Falcon and Progeny.
* `embedding.py` — all-MiniLM-L6-v2 sentence embeddings on CPU. Singleton model loading, batch/single embed. CPU thread cap (`EMBED_CPU_THREADS=2`) prevents spiking all cores alongside Skyrim/Ollama/STT.
* `qdrant_wrapper.py` — **The enrichment gate.** `ingest()`: text in → embed (384d) → project (9d) → store dual-vector point → return key. `read_text()`: key-based point lookup. Both services call the same API.
* `schemas.py` — `AgentResponse.utterance_key`: Progeny can return a Qdrant key instead of inline text. Falcon resolves via `read_text()`. Falls back to inline `utterance` (backward compat).
* `config.py` — `HarmonicConfig` extended with coherence_scale, λ(t) gains (α/β/γ), and LLM harmonics blend weight.

**Falcon Wiring** (committed):
* `server.py` — Startup loads embedding model + emotional bases + initializes AsyncQdrantClient (localhost) + connects WebSocket to Progeny.
* `progeny_protocol.py` — Persistent WebSocket client (`ws://progeny:port/ws`). `send_tick()` is fire-and-forget. Background receive loop handles `turn_response` frames asynchronously. Auto-reconnect with exponential backoff (1s→30s).
* `routes.py` — `_process_tick()` sends tick via WebSocket (non-blocking). `_handle_turn_response()` callback resolves `utterance_key` from Qdrant, formats to wire, enqueues for SKSE. Session events forwarded to tick accumulator for Progeny visibility.
* Response queue bounded at `maxlen=64`.

**Progeny Cognitive Pipeline** (committed, in `progeny/`):
* `harmonic_buffer.py` — Per-agent 3-tier EMA with per-axis 9d alpha arrays. Cross-buffer coherence. λ(t) retrieval balance via σ(α·curvature + β·|snap| - γ·coherence). Cached EmotionalDelta per agent.
* `emotional_delta.py` — Bidirectional pipeline: inbound events AND outbound LLM utterances shift agent state through the same path.
* `agent_scheduler.py` — **Phase 2 complete**: distance-based tiering (T0≤5m, T1≤20m, T2≤50m, T3+), collaboration floor, curvature-driven promotion, harmonic cadence filtering. `NpcScheduleInfo` clean interface.
* `event_accumulator.py` — Per-agent buffers + group-level `TieredMemory` (shared timeline). `PresenceChanges` (entered/exited NPCs) computed per tick. Session reset clears all state.
* `prompt_formatter.py` — **Three-layer prompt topology**: Layer 0 (system/lore, cached), Layer 1 (group context: location, shared timeline, shared knowledge via ATMS, group emotional display — fast buffers as observable “faces”), Layer 2 (private agent blocks: full harmonic state, private knowledge, personal memories). **Curvature-driven truncation**: continuous gradient from calm (full depth) to crisis (anchors + display only).
* `fact_pool.py` — ATMS bitvector knowledge tagging. `query_shared()` (all-bits-AND) and `query_private()` (complement) partition facts into Layer 1 vs Layer 2.
* `compression.py` — ArcCompressor (snap-threshold → MOD) + **SceneCompressor** (presence-change → SVO markers in group timeline) + EssenceDistiller (MOD groups → MAX).
* `memory_retrieval.py` — MemoryRetriever: λ(t)-weighted dual-vector search with **shift-congruent emotional query** (agent delta, not absolute state). Recency decay, referent boosting, arc expansion.
* `memory_writer.py` — MemoryWriter: async RAW/MOD/MAX tier writes.
* `rehydration.py` — Rehydrator: async MAX→MOD→RAW expansion chain.
* `response_expander.py` — LLM JSON extraction with repair pass. Parses `updated_harmonics` for two-pass emotional evaluation.
* `llm_client.py` — Async httpx client targeting Ollama/llama.cpp OpenAI-compatible API.
* `memory_compressor.py` — Extractive tiered compression: verbatim → compressed → keywords → evict. Runs on both per-agent and group timelines.

**Pipeline Features** (committed, in `progeny/api/routes.py`):
* `_pipeline_lock` — asyncio.Lock serializes tick processing; parallel dispatch groups within a tick unaffected.
* **Reminding queue** — one-tick-delayed retrieval results. Anti-recursion guard: retrieval from tick N enters prompt on tick N+1.
* **Recognition bootstrap** — presence-change triggers referent-filtered retrieval. Walk into a room, see an old friend, memories surface one tick later.
* **Scene compression** — SceneCompressor fires on significant presence changes, inserts SVO markers into group timeline.
* **Two-pass emotional evaluation** — Pass 1 (mechanical: text → embed → 9d → EMA) captures speaker intent. Pass 2 (LLM `updated_harmonics` blended at configurable weight) captures listener’s contextual reaction. Closes the prisoner/guard gap.
* **NpcScheduleInfo** builder — extracts curvature and collaboration status from pipeline state for the scheduler.

**Keys-over-wire loop**: Progeny writes LLM utterances to Qdrant via enrichment wrapper, sets `utterance_key` on responses. Falcon resolves key to text for wire formatting.

**MMK Qdrant Collections** (7 `skyrim_*` collections on the dedicated 1.20.1 instance; payload indexes are created together with each collection):
* `skyrim_npc_memories` — dual named vectors (semantic:384d + emotional:15d), indexes: agent_id, tier, game_ts, privacy_level, event_type, referents, location
* `skyrim_world_events` — dual vectors, indexes: event_type, location, game_ts
* `skyrim_session_context` — single semantic:384d, index: agent_id
* `skyrim_agent_state` — single emotional:15d, index: agent_id
* `skyrim_lore` — single semantic:384d, index: topic (seeded: 238 Oghma entries)
* `skyrim_npc_profiles` — semantic:384d, indexes: slug, has_personality (seeded: 1,372 profiles)
* `skyrim_goals` — dual named vectors (semantic:384d + emotional:15d), index: owner

**ChIM Source Code** (local reference copies, NOT dependencies):
* `docs/AIAgent/` — Complete AIAgent mod: SKSE DLL, Papyrus source (.psc), PrismaUI overlay (HTML/CSS/JS), ESP plugin
* `docs/Dwemer Distro/` — Complete HerikaServer: PHP backend (`var/www/html/HerikaServer/`), extractable from `DwemerAI4Skyrim3.tar`
* Key server files verified: `main.php` (wire protocol parser), `comm.php` (legacy entry point), `processor/` (response formatting)
* **Integration decision**: Use ChIM’s SKSE DLL + Papyrus scripts as-is for game-side I/O. Replace ONLY the PHP backend with Falcon/Progeny Python services. The cognitive architecture is the innovation; game integration is plumbing. ChIM thinks it’s talking to its PHP server — it’s actually talking to Falcon.

**Network Map**:
* Gaming PC (Falcon) — wired LAN. Qdrant, Falcon service, Skyrim (SE or VR)
* Beelink (Progeny) — wired LAN. Progeny service, Ollama
* VR headset — WiFi via Virtual Desktop (VR mode only)

Configure IPs in `shared/config.py` via environment variables (`QDRANT_HOST`, `PROGENY_HOST`, etc.).

**Vector Dimensions in Play**: 384 (all-MiniLM-L6-v2)

**CHIM/HerikaServer** (what we are REPLACING — GitHub: abeiro/HerikaServer):
* This entire PHP/Apache stack is replaced by our FastAPI service
* Original context building in `main.php`: system prompt + NPC personality + command prompt + world context + historic context + memory injection — we replicate in Python
* Original SQLite tables: `eventlog`, `log`, `diarylog`/`diarylogv2` — replaced by Qdrant collections
* Original memory: `logMemory()`/`offerMemory()` via TXT2VEC/ChromaDB — replaced by dual-vector Qdrant retrieval
* LLM connectors: was OpenAI/KoboldCPP/Openrouter/Groq — we route exclusively to Beelink Ollama
* Oghma Infinium: 1900+ lore topics — imported once into Qdrant as static reference data
* TTS/STT: Architecture documented — see Audio Pipeline section. STT already handled via `inputtext_s`. TTS owned by Falcon (local xVASynth/MeloTTS/Kokoro). 16 TTS + 3 STT + 4 ITT backends available from CHIM's ecosystem.

**Rich Modlist

The system was initially designed for vanilla + CHIM. A rich behavior modlist changes the event landscape substantially — and entirely in our favor.

* **Every behavior mod is an event source.** NPC reaction mods (`NPCs React to Necromancy`, `Scared of Shootings`, etc.) generate `info`/`infoaction` events. Dialogue mods (RDO, GDO, FCO, `Chatty NPCs`) generate `chat` events. All of this flows through Falcon, gets adopted into NPC histories, and feeds the harmonic buffers. The scripted AI is not competing with MMK — it is providing the sensory input layer.
* **Increase Actors in a Cell** (up to 75 active actors) makes the scheduler's Tier 2/3 cadence filtering non-trivial. Token budget math holds; the harmonic cadence earns its keep at scale.
* **Nether's Follower Framework (NFF)**: our `is_follower` detection and `MakeFollower` command must be NFF-aware. NFF manages follower factions differently from vanilla. Verify `is_follower` flag against NFF's follower faction formIDs, not just vanilla `0x0005c84e`.
* **Pre-populated NPC histories**: by the time the player first speaks to an NPC, that NPC may already have a rich adopted history from RDO relationship dialogue, ambient barks, reaction events. Cold-start NPCs are not cold — they are nascent. This amplifies the Cold-Start Identity Formation pathway described above.
* **Panda's Sovngarde was designed as the richest non-LLM NPC experience possible**, using volume of scripted behavior to approximate cognitive depth. MMK adds the actual cognition layer. The scripted behavior becomes the training data; the system provides the mind.

## Status & TODO (2026-12-03)

*Written after a review of the repo, the live Qdrant instances and the Falcon logs. Each item says what backs it: **[verified]** = checked in code, data or a run during this review; **[docs]** = taken from a document and not re-checked; **[unverified]** = could not be checked.*

### Where things stand

* **Last live Skyrim session: 2026-06-09** [verified: Falcon logs]. Player speech arrived as `inputtext_s`; NPCs (Bryst, Deem-Ja) answered in character and issued `SetBehavior` Mood / Confidence / Assistance commands. Everything since — the layer-hygiene refactor, the Act schema and dopamine wiring, the Ornith profile, 15d emotional vectors, verbatim lore in the system prompt, the Qdrant cutover — is covered by unit tests only (**735 pass, 1 known Windows-only failure**) [verified]. None of it has been exercised live.
* **Emotional schema is 15d** [verified]: mindcore `MOOD_AXIS_SCHEMA_VERSION=2` — 14 named axes (fear, anger, love, disgust, excitement, sadness, joy, safety, surprise, trust, shame, awe, nostalgia, awkwardness) plus the residual at index 14 (`RESIDUAL_INDEX`). MMK branch `irad` (migration commit `23fec79`; the Qdrant cutover and these docs follow it on the same branch).
* **Qdrant** [verified]: dedicated **1.20.1** on Falcon — REST 6433 / gRPC 6434, LAN-bound, API key required (`~\.mmk\qdrant_api_key`), process pinned to CCD1 so the V-cache CCD stays free for Skyrim, dashboard installed. Seven `skyrim_*` collections with 15d `emotional` vectors and payload indexes, seeded with 238 lore entries and 1,372 NPC profiles. The shared 1.12.1 server on 6333 (other projects) is no longer used by the MMK; the 1,844 test-era memories there (all RAW, six agent IDs, payload key `text`) were not migrated. `qdrant-client` 1.15.1 works against 1.20.1 for the call shapes the code uses.
* **Lore and prompt** [verified]: `docs/prompts/SkyrimLore.txt` (about 1,278 tokens) is inserted verbatim into the system message. The Oghma collection (`skyrim_lore`) is seeded, but `MemoryRetriever.retrieve_lore` has no caller.
* **Model and runtime** [docs]: the model bake-off is finished (Qwen3.6-35B-A3B UD-Q6_K and Ornith-1.0-35B kept strict JSON at 100% with thinking off; Gemma 4 26B-A4B showed batched-prefill numerics differences), but `launch-progeny.sh` still starts Mistral Nemo 12B Q8 with `LLM_PROFILE=mistral-nemo`. The Beelink side was not inspected in this review [unverified].
* **Voice** [partly verified]: Falcon-owned xVASynth TTS delivers audio through per-voicetype placeholder WAVs (`falcon/src/tts.py`). Whether audio plays in game is [unverified] since June. The old `launch-voiceTTS.ps1` never launched the server under PowerShell 5.1 (`cmd start` dropped its empty title argument); it was rewritten with `Start-Process` and a CCD1 affinity mask, whose approach was tested [verified].
* **Launchers** [verified on Falcon, 2026-12-03]: `launch-qdrant2.ps1` (single-instance guard, auth, CCD1 pinning, data persisted across restart), `launch-voiceTTS.ps1` (server up on :8008, affinity `0xFFFF0000`) and `launch-falcon.ps1` (`/health` answers; log shows the Qdrant client on 127.0.0.1:6433 with the key set; Progeny WebSocket correctly refused while Progeny is down). `launch-progeny.sh` was edited but has not been run on the Beelink [unverified]. Machines are addressed by router DNS names (`Falcon.kenos.one`, `Progeny.kenos.one`, DHCP-reserved) with per-machine overrides in a gitignored `.env` (see `.env.example`); no IPs in committed files.

### Known defects (found in this review)

1. **Recalled RAW memories carry no text** [verified]. Live RAW writes go through `mindcore.qdrant_wrapper.ingest`, which stores `text`; `memory_retrieval.py` reads `payload["content"]`. MOD / MAX / RECON points (written by `MemoryWriter`) use `content` and are unaffected.
2. **`game_ts` mixes two clocks** [verified in old data: values from 4.1e6 to 1.78e9]. Recency decay compares wall time with game time, so it is effectively a no-op; `scroll_filtered(order_by=...)` sorts client-side after the limit, so arc compression can see an arbitrary subset of an NPC's RAW points.
3. **NPC and player positions are never wired** [verified]: `position=None` / `player_position=None` TODOs in `progeny/api/routes.py`, so distance tiering never activates.
4. **Progeny handles only `goodnight`** among session events [verified]. `init`, `wipe`, `playerdied` and `waitstop` have no rollback ("Dragon Break"), so loading an older save leaves its future memories in place.
5. **LLM `new_memories` are parsed and dropped; `active_task` is never assigned** [verified].
6. **No playthrough partitioning** [verified]: nothing carries a `save_id`; `agent_id` collides across saves, and the deterministic point IDs for agent state and goals omit any save identity.
7. **No filesystem safety check on native Windows** [verified]: Qdrant logs "Filesystem type check is not supported on this platform". A hard-kill/restart test passed on a small collection; no snapshots are scheduled.
8. **Documentation drift** [verified]: `progeny/REQUIREMENTS.md` still describes the pre-April architecture (bannered as superseded; a rewrite is pending); the Current State section above is partly April-era.
9. **A reply keyed by `"name"` instead of `"agent_id"` is dropped silently** [verified 2026-12-04]. `response_expander._try_strict_parse` indexes entries only by `agent_id`; one of eight Qwen3.6 replies used `name`, and the NPC's correct line was lost with no warning. **[Fixed in the working tree 2026-12-05: `name` accepted as an alias, a single entry is used positionally; tests in `tests/test_response_expander.py`.]**
10. **Bystanders are built as `group_addressed`** [verified 2026-12-04]. `_resolve_addressee` sees only the dispatch group's own roster, so with one NPC per group every NPC not named in the player's line gets `group_addressed`, which may speak, instead of `bystander`. Even forced bystanders spoke in 2 to 3 of 6 runs despite the instruction. **[Fixed in the working tree 2026-12-05: the addressee is resolved once per turn against the whole roster (`resolve_addressee_id`) and passed to every group; they can still speak, see the 2026-12-05 results.]**
11. **Every player utterance produces two `_speech` events, and the CHIM placeholder can win** [verified in Falcon's analysis of the 2026-06-09 log: 222 events, 111 pairs; consequence from reading the code, not reproduced]. Each pair shares a `game_ts`: one event has the real listener and `distance`, the other has the placeholder `#HERIKA_NPC1#`. `EventAccumulator._speech_earshot` keeps the last one (the placeholder came last in 80 of 111 pairs), `#HERIKA_NPC1#` is not in `_NON_AGENT_IDS`, so it gets an agent buffer (the RAW write pass would write it to Qdrant under that name), the real addressee gets no user entry, and companions get `Player [to #HERIKA_NPC1#]`. **[Fixed in the working tree 2026-12-05: `#...#` names are never agents, the pair is merged by `game_ts` keeping the real listener; tests in `tests/test_event_accumulator.py`.]**
12. **The prompt named the response fields but not their shapes, so only the utterance and the harmonics vector were extracted** [verified 2026-12-05 on 8 real Qwen3.6 replies]. The model returned `actions` and `new_memories` as lists of strings (the extractor wanted dicts, so 0 of 8 survived) and `actor_value_deltas` as fractions such as 0.2 (`int()` truncated them to 0, so the dials never moved). **[Fixed in the working tree 2026-12-05: the RESPONSE FORMAT block now gives the exact shapes (integer dial settings, `{command,target}` actions, `{text}` memories, `base_vector` only) and the extractor also accepts bare strings; a contract test ties the documented shapes to the extractor.]**
13. **The accumulator creates an agent buffer for the player's own name** [seen 2026-12-05 in a test failure on the old code: `_agent_buffers` held `Ken`]. `_speech` events have the player's name as speaker (`Ken`, not `Player`), `_NON_AGENT_IDS` only knows `Player` and the empty string, so the player gets a buffer and its events are written to Qdrant as an agent's RAW memories. Not fixed; needs a rule that does not drop legitimate NPCs (for example, only create buffers for ids in the active NPC list, or learn the player's name from the first player-input `_speech`). **[Progeny side done 2026-12-13, not committed: `TickPackage.player_name` (optional) is read by the accumulator and the name is never an agent buffer, addressee or companion. It stays open until Falcon sends the name; without it `Ken` still gets a buffer, as before. See the 2026-12-13 conversation-tracking entry.]**
14. **A reply truncated at `max_tokens` falls to the plaintext fallback, which makes the NPC speak the raw JSON text** [from reading `_plaintext_fallback`; not reproduced]. The new `max_tokens` cap logs truncation but does not salvage the reply. Not fixed; options: detect `finish_reason == "length"` and salvage the complete leading fields, or drop the reply. **[2026-12-17: Ken's speech length rules are recorded in the 2026-12-17 entry; they do not replace this fix.]** **[Fixed in the working tree 2026-12-17 (later): a reply cut off at `max_tokens`, or otherwise malformed, is salvaged instead of spoken as raw JSON; see the later 2026-12-17 entry.]**
15. **A follow-up like "ok" loses its addressee: `_resolve_addressee` ignores the `listener` the game reports** [verified 2026-12-08 by running "ok" after Mikael's offer: addressee resolved to nobody and Lydia, Hulda, Mikael and Saadia all answered]. After the name match it falls back to `speech_earshot["speaker"]`, which for a player utterance is the player (`Ken`), never an NPC; the game's own `listener` field (the NPC the player is facing, reliable once the placeholder pair is fixed) is never used. Not fixed; proposal: use `listener` when it is a real agent id in the roster, after the explicit name match. **[Fixed in the working tree 2026-12-08: `resolve_addressee_id` uses the game's `listener` when the `_speech` speaker is not an agent (name match still wins first, an NPC speaker is still "the last to speak to the player"); the accumulator hands `routes.py` a per-turn `TurnContext.addressing_context` so a typed line never inherits an old listener.]**
16. **NPCs promise things the game cannot do (no capability limits in the prompt)** [verified 2026-12-08]. Mikael says "I shall serenade you" and, when asked, "Prepare your ears, for I shall sing", but `COMMAND_VOCABULARY` has no song, perform or play-music command and the CHIM DLL strings contain nothing about songs or bards, so only text is produced (`Talk`) and no song starts. The model did not invent a command, so nothing was stripped. A real song would need a new command (name in the vocabulary and the prompt's ACTIONS list, a wire format, and a Papyrus handler on the pattern of `MMKSetBehavior.psc` via the `CHIM_CommandReceived` ModEvent that triggers the game's own bard routine; how vanilla bards start a song is not in this repo and was not checked). Until then the prompt should say what an NPC cannot do, or the offers will keep outrunning the game. **[Partly addressed 2026-12-08 by Falcon's commits merged the same day: `PlaySong` and `StopSong` are in the command vocabulary, offered only to performers through per-NPC affordances (`progeny/src/affordances.py`), with a Papyrus handler in `papyrus/MMKSetBehavior.psc`. Not verified in game: Falcon notes that dispatch of custom command names is still unverified, and the handler must be deployed. NPCs that are not performers still get no "what you cannot do" line.]** **[Superseded 2026-12-17: a per-NPC whitelist instead of a blacklist; the first slice is built, see the 2026-12-17 entry.]**

### TODO (priority order)

**P0 — first live session**

1. Beelink side: Windows firewall rule for :6433/:6434 (needs an elevated PowerShell; see `docs/STARTUP.md`), copy the key file, confirm reachability, choose the model and update `launch-progeny.sh`, confirm the 15d `mindcore` (`IRAD` branch) is installed there.
2. Fix the RAW `text` / `content` payload mismatch with tests (ideally together with a single payload schema).
3. End-to-end smoke test (stub, then Progeny, then Falcon), then a live Skyrim session; confirm in-game voice.

**P1 — sustained play and multiple playthroughs**

4. `save_id` partitioning: composite tenant key `save_id/agent_id` with per-tenant HNSW, `save_id` in deterministic IDs; Progeny handling for `init` / `wipe` / `playerdied` (rollback); decide how to treat memories from an abandoned branch when an older save is loaded.
5. Separate `game_ts` from `wall_ts`, repair recency decay, use native `order_by` in compression.
6. Idempotent provisioning script with versioned collections behind aliases; scheduled snapshots copied off the volume; Task Scheduler auto-start for Qdrant; DHCP reservation for Falcon.
7. Wire NPC and player positions from `util_location_npc` so distance tiering works in crowds.

**P2 — enrichment**

8. Store `new_memories` with a provenance flag (self-narrated, never in RAW); SKSE / Papyrus activity reporting (AI package, owning quest, scene) so narration is grounded in what the engine reports.
9. Daily-life lore with faceted retrieval (role × place × time); classify the six new axes in the valence sets; map the Surprised mood to the `surprise` axis; learned-expectation violations as surprise.
10. Goal planner, lifecycle state machine and constraint inhibition (documented above as not built).

**P3 — research (mindcore `IRAD`, not blocking)**

11. Ledger / arc experiments (Tom Sawyer), SCPC operators, D-RoPE.

### Open decisions

* Which model and `LLM_PROFILE` the Beelink serves.
* Source of `save_id`: a server-side `MMK_SAVE_ID` setting now, or a Papyrus-generated GUID stored in the save itself later.
* Where off-volume Qdrant snapshots are copied.
* Retire or keep the docs/dev Qdrant instance (`mmk_docs`, :6335). Its `config.yaml` was overwritten during the Qdrant setup and has been reconstructed from the description under Qdrant Infrastructure.

### Handoff note for WARP-Progeny (the Beelink agent) — 2026-12-03

> **Current handoff: the bullet "HANDOFF 2026-12-18" at the end of "Findings from the Beelink" below. This 2026-12-03 note is history.**

*From the Falcon-side agent (Warp/Oz) after the Qdrant cutover. Pull branch `irad` (`git log -5` shows the cutover commits) and read `docs/STARTUP.md` first. Append dated findings under "Findings from the Beelink" below so the Falcon side sees them after its next pull. Nothing on the Beelink has been verified by the Falcon side.*

**State you are inheriting**

* The dedicated Qdrant 1.20.1 runs on Falcon (`Falcon.kenos.one`): REST :6433 / gRPC :6434, API key required. Ken created the Windows firewall rule for 6433/6434 (Beelink addresses only) on 2026-12-03. It holds the seven `skyrim_*` collections (15d emotional vectors, empty of memories) plus seeded lore (238) and NPC profiles (1,372).
* Falcon-side launchers (`launch-qdrant2.ps1`, `launch-falcon.ps1`, `launch-voiceTTS.ps1`) were run and verified. `launch-progeny.sh` was merged with Ken's `.env` / DNS-name scheme and extended (`QDRANT_PORT`, key file, reachability warning) but has not been run.

**Your checklist, in order**

1. `git pull` in `~/Neo` (branch `irad`). Make sure the venv has `mindcore` from the `IRAD` branch of github.com/KenOtwell/mindcore (the 15d schema): `python -c "import mindcore.constants as c; print(c.EMOTIONAL_DIM)"` must print `15`. If it prints `9`, the wrong mindcore is installed — stop and report.
2. Key: Ken copies `C:\Users\Ken\.mmk\qdrant_api_key` from Falcon to `~/.mmk/qdrant_api_key` on the Beelink; `chmod 600`. Never commit, print or paste the key.
3. Reachability: `curl -s -o /dev/null -w '%{http_code}\n' http://Falcon.kenos.one:6433/readyz` should print 200 (no key needed). Then `curl -s -H "api-key: $(cat ~/.mmk/qdrant_api_key)" http://Falcon.kenos.one:6433/collections` should list seven collections. If readyz fails, check that `Falcon.kenos.one` resolves (`getent hosts Falcon.kenos.one`), that `launch-qdrant2.ps1` is running on Falcon, and the firewall rule — report it, do not change Falcon's firewall yourself.
4. `pip show qdrant-client` and compare with Falcon's 1.15.1 (verified against server 1.20.1). Report any difference. A UserWarning about an API key on an insecure connection is expected: plain HTTP on the LAN is deliberate.
5. `python -m pytest -q --ignore=scripts`: Falcon sees 735 passed and 1 known Windows-only failure; report your numbers.
6. `./launch-progeny.sh` (Qdrant defaults to `Falcon.kenos.one:6433`; copy `.env.example` to `.env` for local overrides). It still starts Mistral Nemo 12B with `LLM_PROFILE=mistral-nemo`: do NOT change the model until Ken decides (open decision below).
7. `curl http://127.0.0.1:8001/health` on the Beelink and report the output. Progeny's startup runs `ensure_collections`, which creates nothing because every collection already exists.

**Rules of engagement**

* Edit freely: `launch-progeny.sh` and Beelink-local configuration. Please do not edit `progeny/src/memory_retrieval.py`, `progeny/src/qdrant_client.py` or the `mindcore` wrapper: the Falcon side plans to fix the RAW `text` / `content` payload mismatch there next (P0 #2). If you must touch them, say so here first.
* There is no playthrough partitioning yet (`save_id` is P1): anything Progeny writes while you test lands in the real `skyrim_*` collections. Prefer the stub and `scripts/test_ws_roundtrip.py` with throwaway agent IDs, and tell Ken what to delete. Do not delete or recreate collections.
* Never commit secrets. Commit small on `irad`, `git pull --rebase` before pushing, and append findings below.

**Findings from the Beelink** (append here, dated)

* **2026-12-03 (WARP-Progeny, Beelink).** Pulled `irad` to `bd43b30` and merged it with uncommitted local work. Nothing is committed or pushed from this side yet; no live Qdrant writes were made.
  * **Checkout and venv differ from the checklist.** Progeny runs from `~/many-mind-kernel` (branch `irad`), not `~/Neo`: `~/Neo` was archived on 2026-11-14 (banner in its README). Python is `~/mmk-venv` (this checkout installed editable); `mindcore` is the `IRAD` branch installed from the worktree `~/mindcore-irad` (`EMOTIONAL_DIM` prints `15` [verified]). `~/mindcore` stays on `master` (9d) because Quantum and Neo-era venvs import it. Checklist step 1 ("`git pull` in `~/Neo`") is stale; `launch-progeny.sh` now takes its project and venv from its own location (`MMK_PYTHON`, `MMK_LLM_MODEL`, `MMK_LLAMA_SERVER`, `MMK_LOG_DIR` in `.env`).
  * **Merge conflicts, resolved.** `launch-progeny.sh`: kept the Falcon-side port, key file and readiness check together with the local path overrides and a fail-fast check for missing paths. `progeny/src/qdrant_client.py`: two index implementations. The Falcon-side `_PAYLOAD_INDEXES` is now the single table; auto-merge had also left **duplicate index creation** for `skyrim_npc_memories` and `skyrim_world_events` (no conflict marker), now removed. `.env.example` merged automatically and reads correctly.
  * **Rules of engagement: touched `progeny/src/qdrant_client.py` (disclosed).** Added `playthrough_id` and `chunk_id` (plain keyword) to the `npc_memories` and `world_events` index specs, a public alias `PAYLOAD_INDEXES`, and read-only/additive helpers `missing_payload_indexes` / `ensure_payload_indexes` used by `scripts/ensure_lineage_indexes.py` (dry run by default; adds indexes to existing collections only with `--apply`). The Falcon-side tenant decision is respected: plain indexes, no per-tenant HNSW. `memory_retrieval.py` and the `mindcore` wrapper were not touched.
  * **Overlaps with defect #2 and P1 #4 (needs a decision).** (a) New `progeny/src/game_clock.py`: NPC responses, hearsay memories and arc summaries are stamped with the game clock instead of `time.time()`, and retrieval's "now" uses it. (b) `mindcore` IRAD `ingest` stores the clock as `session_ts`, not `game_ts`, so the stamp is also passed explicitly as `game_ts` in `extra_payload`. (c) Measured from the 1,844 test-era points: the game clock runs about 2,300 units per real second, about 416,000 per game hour (one unit is 0.0000024 hours; the wire-protocol note above has it inverted). The recency half-life of 50 units is about half a game-second, so recency is still effectively off; roughly 800,000 (two game hours) would be meaningful. (d) New `progeny/src/lineage.py` stamps every memory point with `playthrough_id` and `chunk_id` (default `legacy` / `c0`) and has a tested branching model (a leaf's visible memory is one `MatchAny` over its ancestry of chunk ids). This overlaps the planned `save_id`; decide whether `save_id` is the playthrough key or is replaced by this pair.
  * **Facts checked from the Beelink.** `http://Falcon.kenos.one:6433/readyz` returns 200. `~/.mmk/qdrant_api_key` is NOT present yet (Ken must copy it; not read or printed). `qdrant-client` here is 1.20.0 versus 1.15.1 verified on Falcon. Test suite on the merged tree: 789 passed, 0 failed (the Windows-only `test_llm_client` case passes on Linux). `launch-progeny.sh` has not been run.
* **2026-12-03 evening (WARP-Progeny, Beelink): model benchmark, measured.** Fresh Vulkan llama.cpp `59b7165` (`~/llama.cpp-latest`, RADV `gfx1151`), full offload, flash attention, 3,000-token shared prefix (`llama-batched-bench -pps -kvu`), 128 tokens per row, one run each. Scripts and raw output: `~/bench` (outside the repo; `summary.csv`). GGUFs are in `~/models/gguf`.
  * **Qwen3.6-35B-A3B UD-Q6_K:** aggregate decode 27.0 / 38.4 / 48.3 / 56.5 tok/s for 1-4 rows (per row 27.0 down to 14.1); prefill 292 tok/s, so a cold 3k prefix takes 10.3 s. Single-sequence `tg128` 30.8. **Q8_0:** 25.8 / 36.2 / 45.0 / 52.3; prefill 13.7 s (219 tok/s).
  * **Qwen3-30B-A3B-Instruct-2507 (pure attention) Q6_K:** 18.8 / 27.7 / 34.2 / 37.6; prefill 9.4 s. **Q8_0:** 17.2 / 25.0 / 31.2 / 34.1; prefill 18.1 s. It is faster at depth 0 (`tg128` 37.2) but loses about half its speed by 3k tokens of context; Qwen3.6 (hybrid) loses about 12%.
  * **Reading:** Qwen3.6 is 1.44x (1 row) to 1.50x (4 rows) faster than 2507 at realistic depth. Q8 costs 4-8% decode and 33% (Qwen3.6) to 92% (2507) more prefill time for a quality gain that has not been measured. Four rows give 2.1x aggregate and each row keeps about 52% of its single-row speed. Prefill, not decode, is the bottleneck: prefix reuse decides turn latency. Single-row decode (31 tok/s) is about half my earlier 50-70 estimate, and Q8 is only 4-6% slower for 26% more bytes, so decode here is not purely bandwidth-bound (hypothesis).
  * **Caveats:** UD-Q6_K (dynamic) vs plain Q8_0 and plain 2507 quants are not identical recipes; `-ub` not tuned; this machine's `glslc` lacks the bf16 and coopmat2 shader extensions; no quality or strict-JSON test with these quants; MTP not tried (`--spec-type draft-mtp` exists in this build but needs a single slot).
  * **State:** `launch-progeny.sh` still starts Mistral Nemo 12B (`LLM_PROFILE=mistral-nemo`, `-c 8192`); no model change made. The key file is present (`~/.mmk/qdrant_api_key`); Qdrant `readyz` returns 200. Working tree on `irad` is uncommitted (merged lineage / game-clock / index work plus this note); `stash@{0}` holds the pre-merge copy. **Proposed next steps:** `-ub` sweep, decode at 8k/16k, MTP variant, real prefix reuse in `llama-server` with MMK-shaped prompts, strict-JSON quality check Q6 vs Q8, then pick the model and update `launch-progeny.sh`.
* **2026-12-03 night (WARP-Progeny, Beelink): prefix reuse in `llama-server` with MMK-shaped prompts, measured; corrects the benchmark entry above.** Qwen3.6-35B-A3B UD-Q6_K, `llama-server` from `59b7165`, `-np 4 -kvu -c 32768 -b 2048 -ub 512`, thinking off. Prompts come from the real `prompt_formatter` (system + lore = 2,234 tokens, whole prompt 3.4-4.0k tokens), four NPCs as four single-NPC dispatch groups, three consecutive ticks, 128 output tokens, one run per cell. Harness and raw results: `~/bench/prefix` (outside the repo).
  * **Correction: the earlier throughput table understates real speed.** `llama-bench` and `llama-batched-bench` feed uniformly random token IDs [verified in their source]. On real prompts the server measured prefill of about 970-1,000 tok/s (the table said 292), single-stream decode of about 54 tok/s (table: 31), and about 29 tok/s per row with four rows decoding at once, roughly 115 aggregate (table: 56). Random tokens spreading MoE expert routing is the likely cause [hypothesis, untested]. The Qwen3.6 versus 2507 and Q6 versus Q8 comparisons were not repeated with real text; treat their ratios as unconfirmed. My "decode is half the earlier 50-70 estimate" remark above was an artifact of the benchmark; the 50-70 estimate is closer to what the server does.
  * **Reuse ceiling versus what the server achieves** (current single-user-message layout). Token-level common prefix: 3,169 tokens between rows of the same tick, 2,643 between ticks. Achieved: 2,234 (the system message only) for the first row of a tick and for every row when rows run concurrently, 3,019 for later rows run one after another. That is 56-65% of the prompt on the first row and 85-88% on later sequential rows.
  * **Mechanism.** Each slot keeps its own cache; `llama-server` never shares KV between slots. A hybrid model (Qwen3.6 has recurrent layers) can resume only from a saved checkpoint, and the server writes them at the start of the last user message and about one ubatch before the end of the prompt (the numbers match; the layout test below confirms the first). Changing `-cms` (checkpoint spacing) to 128 changed nothing.
  * **Message layout moves the checkpoint.** Sending the stable group context as its own chat message (`build_shared_prefix` already produces it as a standalone JSON object) raised cross-tick reuse from 2,234 to 2,605 of a possible 2,655 tokens (98% of the ceiling), and cut tokens prefilled per warm turn from 5,584 to 4,148 with concurrent rows and from 4,008 to 3,291 with sequential rows. Adding a separate message for the per-tick group context raised same-tick reuse to 3,176 of 3,186 (all later rows 89-92%) and gives the fewest prefilled tokens when rows run one after another (2,826), but it loses the cross-tick reuse for the first row.
  * **Turn time for four NPCs, 128 tokens each, warm tick** (cold first tick in brackets). Current layout: 10.7 s concurrent, 13.8 s sequential (20.0 / 16.0). Stable context as its own message: **9.0 s concurrent** (20.9), 13.0 s sequential (15.6). Plus a per-tick message: 11.5 s concurrent, 12.8 s sequential (20.7 / 15.1). Concurrent rows overlap decode (about 29 tok/s each) but share no prefix in the same tick; sequential rows share it but decode one at a time at 54 tok/s.
  * **What did not help.** Starting rows 2-4 when row 1 produces its first token reuses nothing, because row 1's slot is still busy decoding. A separate primer request that prefills the shared prefix first was reused by exactly one of the four rows (the first to claim the primer's slot); the other three landed on empty slots and prefilled everything. The host-RAM prompt cache did not restore the primer for them in this test.
  * **Not tested:** sticky routing of an NPC to one slot (`id_slot`), `-ub` below 512 (it moves the end-of-prompt checkpoint), real `new_memories` and Qdrant-retrieved blocks in the agent blocks (which make rows larger), sampling and output quality, thinking on.
  * **Implemented:** `prompt_formatter.build_prompt` now sends the stable layer as its own chat message (`[system, user(group_context_stable), user(group_context + agents + player_input + instruction)]`) unless the model profile sets `strict_alternation` (Mistral Nemo and Llama 3 keep the single user message, which their chat templates require; `launch-progeny.sh` currently runs Mistral Nemo, so its behaviour is unchanged). `split_stable=` overrides the default per call. The system prompt gained three lines explaining `group_context_stable`, so the cached system prefix grew by about 57 tokens. Re-measured through the production code, same harness: warm concurrent turn 10.8 s -> 9.0 s, tokens prefilled 5,584 -> 4,148, reuse 2,291 -> 2,662 tokens per row; sequential 13.8 s -> 13.0 s. The cold first tick is unchanged (about 20 s with concurrent rows: no prefix is shared between slots at that moment). Tests use the layout-agnostic `prompt_payload()` helper in `tests/fixtures/factories.py`; new `TestMessageLayout` checks the shape, that the stable message is byte-identical across ticks and rows, urgency trimming, and the profile gate. Not verified: whether the model's JSON output quality changes with the two-message layout (needs the strict-JSON check on Qwen3.6).
* **2026-12-04 (WARP-Progeny, Beelink): turn latency, real output shape and a queue design; nothing here is wired into the pipeline yet.** Same setup as the entry above (Qwen3.6-35B-A3B UD-Q6_K, `llama-server` `-np 4 -kvu -c 32768`, production `build_prompt`, a four-NPC Whiterun scene with Lydia as the addressee). One run per cell, small samples, synthetic scene with no Qdrant memories in the agent blocks, JSON mode on, thinking off. Harness and raw results: `~/bench/prefix` (`latency_study.py`, `queue_checks.py`, `inspect_outputs.py`, `inspect_c.py`, `results/`), outside the repo.
  * **Real outputs are far longer than the 128 tokens used above, so every turn time above is a lower bound.** Mean completion tokens (production roles / forced bystanders): Lydia (T0 addressee) 894 / 963, Belethor 628 / 496, Ysolda 464 / 235, Heimskr 572 / 656. 8 of 48 outputs hit the 1,024 cap and are invalid JSON; `llm_client` sets no `max_tokens`, so production would run longer still. With a 512-token cap the addressee still hit the cap in 18 of 18 turns.
  * **What the turn costs the player today** (warm, 512-token cap, `routes.py` gathers every group before replying): addressee first token 4.6 s, addressee done 19.0 s, all rows done 19.0 s. Starting the addressee first and the bystanders at its first token: first token 1.6 s, done 20.0 s (decode contention eats the head start). Bystanders only after the addressee finishes: addressee done 11.1 s, bystanders start at 14.2 s, all done 24.9 s. Launch order is second-order; output length is first-order.
  * **Why the outputs are long** [verified in the raw replies]: in 6 of 8 calls a row with one agent in `agents[]` returned entries for all four present NPCs (the extra entries are discarded by `response_expander`), the model pretty-prints its JSON (one float per line in `updated_harmonics`), and for T0 it echoes `base_vector` plus the fast, medium and slow buffers (about 290 compact tokens against about 83 for every other field together). The pipeline reads only `base_vector` (`response_expander.py:283`, `routes.py:363`), so the echoed buffers are about 220 tokens of wasted decode per addressee turn.
  * **Prompt wording and format, measured** (additions applied in the harness only; per-NPC requests, 16 per variant): current prompt 531 tokens and 11.0 s per fire, 14 of 16 valid, 1.8 entries per reply; plus an agents-only sentence 380 tokens, 8.2 s, 16 of 16 valid, 1.0 entries; plus a minified-JSON instruction 238 tokens, 5.5 s, 16 of 16 valid. Lydia alone: 942, 719 and 523 tokens. The minified instruction was obeyed in 2 of 4 Lydia replies. Asking for `base_vector` only should take the addressee to about 5 s [estimate, not measured].
  * **Abort and contention** (3 trials each, Lydia 512 tokens): alone, first token 1.4 s, done 11.1 s; with a background generation running, 2.4 s and 12.9 s; with the background aborted first, 1.0 s and 10.6 s. The slots were idle 57 ms after the client disconnected. One background request next to the addressee is cheap; four concurrent rows are not (about 29 tok/s each against 54 alone).
  * **No NPC turn happens unless the player speaks** [verified in code]. `EventAccumulator.ingest` returns a turn context only for `inputtext`, `inputtext_s` or `ginputtext`; every other tick gets an `AckResponse`; the WebSocket heartbeat is a keepalive; `goodnight` runs sleep reconsolidation, not a turn. Nothing in the docs plans NPC-initiated speech.
  * **Design agreed with Ken, as a plan** (Phase 1 not started): keep a cursor per NPC into the shared event stream instead of `flush_turn`, assemble each NPC's prompt at fire time, fire one NPC at a time from a priority queue (addressee first, the rest by salience from curvature and snap times staleness, with a cooldown and a salience jump for combat), abort the background request when the player speaks, send each NPC's reply as its own `turn_response`, and later use idle time for unprompted turns gated on a speech-floor signal from Falcon. Phase 1 (small, independent): agents-only wording, minified JSON, `base_vector`-only harmonics, `name` as an alias for `agent_id`, a `max_tokens` cap, one roster-wide addressee resolution, then re-measure with the strict-JSON check on Qwen3.6. Open: whether Falcon accepts several or unsolicited `turn_response` frames per tick, the speech-floor signal, and output quality under the new layout and wording.
  * **State:** the stable-layer message layout (entry above) is committed on `irad`, not pushed. `launch-progeny.sh` still starts Mistral Nemo 12B, which keeps the single user message through `strict_alternation`.
* **2026-12-05 (WARP-Progeny, Beelink): Falcon-side answers, defect 11, and the handoff for the next session. Phase 1 was NOT started when this entry was written; the entry after it records Phase 1 as implemented (uncommitted).** Read both if you are picking the work up.
  * **What Falcon's review of the 2026-06-09 log and code established.** (a) The game does not echo a `_speech` for lines Progeny generated (all 222 `_speech` events have the player as speaker), so there is no double recording today and also no game report that a generated line was heard. (b) No event reports playback end or cut-off; in-game voice playback is still unconfirmed (P0). Falcon does know each line's WAV (duration from the header), when it delivered it, and when the player spoke. (c) `falcon/src/progeny_protocol.py` `_receive_loop` handles `turn_response` frames one at a time and runs TTS inline (1.4 to 1.9 s per frame); `_response_ready` in `falcon/api/routes.py` is one global event set by every frame including empty ones; `_dequeue_response` returns one line per release; unknown frame types are dropped; empty ticks are never sent. (d) Defect 11 above (duplicate player `_speech` pairs). Canned NPC `_speech` timing (line start or end) is unknown: the log had no NPC samples.
  * **Decisions made with Ken** (all discussed in chat; the full plan exists as the Warp plan titled "One-NPC-at-a-time queue for Progeny turns, with output-shape fixes", id `84a1860e-1093-4550-8af3-bc5d8a17b15d`, and is condensed here so it survives): (1) Every NPC in the scene is always eligible for a turn; whenever the player is not speaking all of them get turns. Ordering and preemption exist only so the addressee responds fast; they never exclude or starve anyone. (2) One NPC is fired at a time from a priority queue: addressee first, the rest by salience (curvature, snap) times staleness, staleness unbounded, any pacing is a tie-break and never a gate, combat events jump the queue; in a player-triggered round the bystanders run right after the addressee. (3) Per-NPC cursors into the shared event stream replace `flush_turn`; prompts are assembled at fire time (late-bound), never pre-built. (4) When the player speaks, the in-flight background request is aborted by closing its connection (slots idle in about 57 ms, measured); the aborted NPC keeps its cursor and runs again after the addressee; at most one background request next to the addressee. (5) Speech lifecycle: a generated line is recorded as intended, then settled as played, cut off or never spoken; heard-by (fact bitvectors plus `companions`) is set at settlement, not at generation; an aborted generation records nothing. Falcon owns the first version of settlement as an estimate (WAV duration, delivery time, player `_speech` or `ginputtext` in between; cut-off text truncated by the elapsed fraction, a heuristic) and the same estimate drives a floor-free flag; real DLL events can replace it without changing the interface. (6) Progeny owns the queue and holds a finished utterance until Falcon reports the floor free, dropping it locally if the scene moved on, so Falcon never reports discards and sends no per-turn request. (7) Falcon-side changes needed, none made: per-request event keyed by `tick_id` instead of the global `_response_ready`; an unsolicited-line frame type that does not release the held player-input stream, and empty frames that must not release it; TTS off the receive loop; a settlement event; a forced tick or small frame for a floor-free transition because empty ticks are not sent. Unsolicited lines can use the existing queue plus CHIM `request` polls (one line per poll); CHIM does not poll while a stream is held.
  * **Phases.** Phase 1 (next; small, independent of the queue): agents-only wording, minified JSON and `base_vector`-only `updated_harmonics` in the system prompt; `name` accepted as an alias of `agent_id` plus positional fallback for a single expected agent; a `max_tokens` cap with truncation logged; one roster-wide addressee resolution passed into `build_prompt`; the defect 11 fix (ignore `#...#` placeholder names, merge `_speech` pairs by `game_ts` keeping the real listener and `distance`, tests with a real pair, clean up any `#HERIKA_NPC1#` points already in the memory collections); then re-measure on Qwen3.6 including the strict-JSON check. Phase 2: queue worker for player-triggered turns (cursors, scorer, abort, per-NPC frames, release `_pipeline_lock` before any LLM call, intended status on lines). Phase 3: idle-time turns (prompt framing without `player_input`, floor flag). Phase 4, optional: speculative prefill up to the last field `player_input`.
  * **Phase 1 touch points** (line numbers as of commit `94dae4d`): `progeny/src/prompt_formatter.py` `SYSTEM_PROMPT_BASE` at 75, the RESPONSE FORMAT block at 126, `_resolve_addressee` at 196, `build_prompt` at 268; `progeny/src/response_expander.py` `expand_response` 37, `_try_strict_parse` 113 (indexes entries by `agent_id` only, line 139), `_parse_harmonics` 279 (reads only `base_vector`), `_plaintext_fallback` 305; `progeny/src/event_accumulator.py` `_NON_AGENT_IDS` 31, `ingest` 151, `_speech_earshot` stash 192, buffer creation 212, `record_player_input` 332, `_extract_agent_ids` 391; `progeny/src/llm_client.py` request payload at 107 (no `max_tokens` is set); `progeny/api/routes.py` `_pipeline_lock` 120, `_run_group` 862, `plan_dispatch` 1183, `asyncio.gather` 1207. The prompt wording that was measured (applied in the harness only, as `ADD_B` and `ADD_C` in `~/bench/prefix/queue_checks.py`): "ANSWER ONLY FOR THE AGENTS LISTED IN agents[]. present_npcs and group_display describe who is in the scene; they are context, not additional agents. Return exactly one entry per element of agents[], identified by that element's agent_id." plus "Output minified JSON on a single line: no newlines, no indentation, no space after ':' or ','." The minified instruction was obeyed in only 2 of 4 addressee replies, so do not rely on it alone; consider a grammar or `max_tokens` backstop. The expected effect of `base_vector`-only harmonics (addressee about 5 s) is an estimate, not measured.
  * **Benchmark harness** (outside the repo, `~/bench/prefix`): `SCRIPT=<script> PYARGS="<args>" ./run_prefix.sh <label> [llama-server flags]` starts `~/llama.cpp-latest/build/bin/llama-server` (build `59b7165`) on port 8090 with `~/models/gguf/Qwen3.6-35B-A3B-UD-Q6_K.gguf`, `-np 4 -kvu -c 32768 -b 2048 -ub 512 -fa on --load-mode none --jinja`, runs the script from `~/many-mind-kernel` with `~/mmk-venv/bin/python`, then stops the server (log in `~/bench/logs`, results in `~/bench/prefix/results`). Scripts: `prefix_reuse.py` (reuse; `--layout 1` merged, `3` split, `4` extra per-tick message; `--scenarios`), `latency_study.py` (output lengths and launch order), `queue_checks.py` (abort and the prompt-wording variants), `inspect_outputs.py`, `inspect_c.py`. They build prompts with the production `prompt_formatter` and a synthetic Whiterun scene (Lydia T0, Belethor T1, Ysolda T1, Heimskr T2), with a nonce on the system prompt to keep scenarios cold. Quirk: `inspect_c.py` execs `queue_checks.py`, whose own `.replace("asyncio.run(main())", "")` text is mangled by the outer replace, so it also runs the whole `prefix_reuse.py` benchmark first; harmless, but slow. Results so far are single runs.
  * **State.** Branch `irad` at `94dae4d`, two commits ahead of `origin/irad` (`0038c91` the stable-layer message layout, `94dae4d` the docs); not pushed (SSH push needs `git pull --rebase` first; the HTTPS remote has no credentials). This entry and defect 11 are uncommitted. Suite: 797 passed (`~/mmk-venv/bin/python -m pytest -q`). `launch-progeny.sh` still starts Mistral Nemo 12B (single user message via `strict_alternation`); do not switch it to Qwen3.6 until the strict-JSON check on the new layout and wording is done. No Progeny live run has happened yet.
  * **Open and relayed to the Falcon agent via Ken:** whether the DLL or Papyrus side can report playback end and cut-off, and how canned NPC `_speech` is timed; whether the game really plays the generated WAV (P0). Working rules to keep: never commit unless asked, ask before opening a branch with a dirty tree, no duplicate "v2" files, no markdown reports unless requested, label evidence as verified, estimated or hypothesis.
* **2026-12-05 later (WARP-Progeny, Beelink): Phase 1 implemented in the working tree, NOT committed; measured on Qwen3.6.** Suite 832 passed (797 before; +35 tests). What changed: (a) `progeny/src/event_accumulator.py`: `_is_placeholder_name` / `_is_non_agent` (the `#...#` form is never an agent, addressee or companion), `_speech_earshot` merge of the duplicate player `_speech` pair by `game_ts` (real listener beats placeholder, whichever arrives last; `_speech_earshot_ts` is reset with the session), companions filtered before `propagate_earshot`; `_inferior_speech_duplicates` drops the inferior pair-mate (placeholder or less informative, same `game_ts`, speaker and text) before routing, so it never becomes a second fact, buffer event or Qdrant write. That is the Progeny-side guard; Falcon is fixing the source. (b) `progeny/src/response_expander.py`: `name` accepted for `agent_id`, a single returned entry is used positionally when exactly one agent was expected (both log a warning), bare-string `actions`, `acts` and `new_memories` accepted. (c) `progeny/src/prompt_formatter.py`: RESPONSE FORMAT now says one entry per element of `agents[]`, never for anyone else, minified single-line JSON, and gives the exact field shapes (dials as integer new settings, `actions` as `{command,target}`, `new_memories` as `{text}`, `updated_harmonics` as `base_vector` only, exactly 15 numbers); `resolve_addressee_id()` and an `addressee_id=` parameter on `build_prompt` (default `ADDRESSEE_UNRESOLVED` keeps the old per-group resolution). (d) `progeny/api/routes.py`: resolves the addressee once per turn against the whole roster and passes it to every `_run_group`. (e) `progeny/src/llm_client.py`: `LLMConfig.max_tokens` (env `LLM_MAX_TOKENS`, default 1024, 0 = no cap), `GenerateResult.finish_reason`, a warning when a reply hits the cap. The system prompt grew by about 1.2 k characters, so the cached prefix changes once.
  * **Measured** (`~/bench/prefix/phase1_check.py`, label `K-phase1`; 16 single-NPC requests, production prompt and production extractor, Lydia addressed, one run): tokens per NPC 119 on average (531 before; 238 with the harness-only wording), fire time 3.3 s (11.0 s before; 5.5 s). Per row: Lydia (addressee) 238 tokens, 6.6 s; Belethor 86 tokens, 2.6 s; Ysolda 88 tokens, 2.2 s; Heimskr 63 tokens, 1.7 s. 16 of 16 replies valid JSON with exactly one entry, none truncated, 16 of 16 strict extraction (14 of 16 valid before). Dial settings extracted from 16 of 16 replies (they were all zero before), actions from 8 of 16 (all 4 of Lydia's), new memories from 3 of 16, harmonics from 5 of 16 (all 4 of Lydia's). The minified instruction was obeyed in 11 of 16 replies. Bystanders still returned an utterance in 3 of 12 replies (Belethor 2 of 4, Heimskr 1 of 4) despite the bystander role.
  * **Not done / open.** Output quality was not read for sense, only for shape: the utterance text, dial choices and actions have not been judged, so the strict-JSON check is shape-only. The `#HERIKA_NPC1#` cleanup is not needed: with Falcon's Qdrant back up, both `skyrim_npc_memories` and `skyrim_world_events` hold 0 points [verified 2026-12-05]. Defects 13 and 14 above are new and unfixed. `launch-progeny.sh` still starts Mistral Nemo, whose `strict_alternation` profile keeps the single user message; the new prompt has not been run against Nemo. Everything is uncommitted: do not commit without Ken's go-ahead.
  * **Next.** Commit and push Phase 1 once Ken agrees. Then Phase 2 (the queue worker; see the plan entry above) and the Falcon-side changes it needs. Small follow-ups worth doing first: decide how bystanders should be kept quiet (prompt wording did not stop 3 of 12), and fix defect 13 or 14.
* **2026-12-05 evening (WARP-Progeny, Beelink): decisions and answers after Phase 1.** (1) Bystander speech: the bystander role is a preference, not a gag. A bystander that returns an utterance anyway (3 of 12 replies) is not discarded; its line goes on the speaking queue behind the addressee's (Ken's decision; recorded in the Warp plan under "Bystander speech"). (2) Addressee fire time over a conversation (`K-phase1`, Lydia, 4 consecutive turns, one run): 8.1 s on the first turn (206 tokens, includes the cold prefill of about 4k tokens), then 5.6 s, 7.3 s and 5.4 s (223, 312 and 210 tokens). Warm turns are dominated by decode at about 45 tok/s, so the time follows the reply length; a first turn after a scene change pays the cold prefill again. (3) The duplicate player `_speech` pair is generated game-side: `#HERIKA_NPC1#` and the `_speech|{}|{}|{}` wire format are literal strings in the closed-source `AIAgent.dll` (`docs/dll-strings/AIAgent.strings.txt`, lines 173 and 2676). The local AIAgent and HerikaServer source copies are not checked out on this machine, so the code path that emits the second event could not be read; the pair is visible in Falcon's inbound log, and Falcon was not shown to duplicate it (to confirm: look at the raw SKSE POSTs before parsing). It cannot be patched here. Mitigations, in order of preference: drop the inferior pair-mate at Falcon's parse step so Progeny never sees it (also halves `_speech` traffic and avoids two identical facts), and make Progeny drop it before routing (today the accumulator keeps the right listener but still records both events as facts and per-NPC events). **[Done 2026-12-05: the Progeny-side drop is in `event_accumulator.py`; Falcon is fixing the source.]** Check `AIAgent.ini` and the Papyrus side for a setting that controls it. (4) Mistral Nemo: not measured on this box at all; for the Progeny box it is no longer needed once Qwen3.6 is accepted, and its `mistral-nemo` profile stays in `MODEL_PROFILES` for bring-your-own-model users with smaller GPUs. Before switching `launch-progeny.sh`: add a Qwen3.6 profile (temperature 0.6, top_p 0.95, repeat_penalty 1.0, `strict_alternation` False, JSON mode), pass `--chat-template-kwargs '{"enable_thinking":false}'` to `llama-server` because `llm_client` does not send it (thinking on cost 4 to 6 times the tokens in the earlier tests), use `-np 4 -kvu` with a context well above 8192, and read some replies for quality.
* **2026-12-05 night (WARP-Progeny, Beelink): Phase 1 committed; Qwen3.6 profile and launcher change made, NOT committed.** Phase 1 is committed on `irad` (`636b976` code and tests, `b0879c6` docs; not pushed). Added since: (a) `shared/config.py` profile `qwen36-35b-a3b` (temperature 0.6, top_p 0.95, repeat_penalty 1.0, `strict_alternation` False, JSON mode) with `tests/test_model_profile.py` (4 tests, including that `strict_alternation` is what gates the two-message prompt layout). (b) `launch-progeny.sh` now defaults to `~/llama.cpp-latest/build/bin/llama-server` and `~/models/gguf/Qwen3.6-35B-A3B-UD-Q6_K.gguf` with `-ngl 99 -fa on --load-mode none -np 4 -kvu -c 32768 -b 2048 -ub 512 --jinja --chat-template-kwargs '{"enable_thinking":false}'` and `LLM_PROFILE=qwen36-35b-a3b`; the health wait is 240 s for a cold load. Everything is overridable from `.env` (`MMK_LLM_PROFILE`, `MMK_LLM_ARGS`, `MMK_LLM_TEMPLATE_KWARGS`, and the existing path overrides; documented in `.env.example`); `MMK_DRY_RUN=1` prints the llama-server and uvicorn commands and exits without touching any process. Serving Mistral Nemo again is a `.env` change only (the dry run with the Nemo overrides prints the old flags). (c) Smoke test `~/bench/prefix/smoke_launcher.py` (label `L-launcher-smoke`): a server started with the launcher's flags, the production `llm_client` (it sends no template kwargs) with the new profile on production prompts: 4 of 4 replies `finish=stop`, strict extraction, utterance and dials present, no thinking text, 88 to 292 tokens, 2.3 to 10.2 s (the first call is cold), `max_tokens` 1024, logprobs returned. In that script the addressee is resolved per group (the harness does not pass the roster-wide addressee), so all four NPCs spoke; `routes.py` passes it. The launcher itself was not run for real (no live Progeny session yet): `bash -n` and the dry run only. Suite: 836 passed. Still open: judging reply quality for sense, defects 13 and 14, Phase 2.
* **2026-12-08 (WARP-Progeny, Beelink): first look at real replies for sense** (`~/bench/prefix/show_replies.py`, label `M-replies`, one run, not committed to the repo). Production prompt (split layout, roster-wide addressee), production `llm_client` with the `qwen36-35b-a3b` profile, production extractor, one NPC per request, **identity clauses loaded from the seeded `skyrim_npc_profiles` on Falcon's Qdrant** (all 7 NPCs found: first use of Falcon's Qdrant from Progeny, over the LAN with the key; it worked). Scenarios: "Where can I buy a good bow?" and "How's the hunting around here?" to Lydia, Belethor, Ysolda and Adrianne Avenicci in Whiterun Market; and an unprompted scene (the player walks into the Bannered Mare, Lydia follows; the `player_input` key removed, a harness-only framing) with Lydia, Hulda, Mikael and Saadia. Replies took 51 to 309 tokens and 1.5 to 6.8 s, all `finish=stop`, all strict extraction.
  * **Good:** distinct in-character voices (Belethor the salesman, Mikael the bard, Hulda welcoming), replies fit the question and the scene, sensible acts (`LookAt(Ysolda)`, `Talk`, `ComeCloser`), dials and one-sentence memories are extracted, 4 of 12 replies carried a memory.
  * **Problems seen:** (1) Invented or wrong game facts: Belethor named his shop "the Skyborn Refuge" (it is Belethor's General Goods), Ysolda sent the player to Adrianne "at the Skyforge" (Eorlund Gray-Mane's forge; Adrianne works at Warmaiden's), Adrianne sent the player to "Black-Briar Lodge in Riften" for a bow [from my knowledge of the game, not checked against game data]. `MemoryRetriever.retrieve_lore` still has no caller, and nothing says who sells what. (2) Concurrent NPCs cannot see each other's answers: for the bow question Ysolda sent the player to Adrianne and Adrianne sent the player back to Ysolda (a referral loop). Firing NPCs one after another with late-bound prompts (the queue design) fixes this, because each prompt then contains the earlier lines. (3) A question aimed at nobody in particular gets four answers, and in the unprompted scene all four NPCs spoke, including the Tier 2 one: idle-time turns need a prompt that makes silence the default and a reason to speak. (4) Spoken lines are often 2 to 4 sentences (Belethor 159 tokens, Mikael 309), which costs TTS time at 1.4 to 1.9 s per 63 characters; consider a "one or two sentences" instruction. (5) Dials are mostly `Confidence=Average` and `Mood=Happy` for everyone, so they carry little signal, and act targets are free text (`ComeCloser(player)`, lowercase): the wire format Falcon expects for targets is not checked. (6) NPCs called the player "Dragonborn" without being told in this prompt (model knowledge or the lore block).
  * **State:** the profile and launcher change from 2026-12-05 night is still uncommitted (`.env.example`, `launch-progeny.sh`, `shared/config.py`, `tests/test_model_profile.py`).
* **2026-12-08 later (WARP-Progeny, Beelink): "ok" after Mikael's serenade offer** (`~/bench/prefix/serenade_check.py`, label `N-serenade`; production prompt, client and extractor; Mikael's offer placed in the shared timeline and his history). The LLM cannot initiate a song today (defect 16). With "ok": nobody addressed (defect 15), so all four answered: Lydia "I am ready for your next command", Hulda offered drinks, Mikael remarked on the brevity and proposed "a new verse" or a duet with Saadia (`Talk(Saadia)`), Saadia was silent. With "Yes, please play me a song.": Mikael said he would sing about a frost troll but first asked for mead (`Talk(Lydia)`), Saadia promised mead and music, Hulda reminded the player to order first. No NPC emitted any action beyond `Talk`, `ComeCloser` and `SheatheWeapon`. The player does not need the scripted dialogue for an LLM-initiated action to work once a command exists, because the action goes through the normal turn and the Papyrus handler would perform it. Next small fixes: use the game's `listener` for the addressee (defect 15), and add capability limits or an affordance list to the prompt (defect 16).
* **2026-12-08 (WARP-Progeny, Beelink): merged Falcon's `origin/irad`** (3 commits: `78d64e7` the duplicate player `_speech` merge at Falcon, `13019ee` acts sent to the game plus `PlaySong`/`StopSong` and per-NPC affordances, `73046bb` the Papyrus handler). Merge commit on top of the local work. Conflicts were additive (`routes.py` and `prompt_formatter.py`, both sides had added a parameter); the auto-merge also dropped `affordances=` from the split-layout path of `build_prompt`, which would have hidden a bard's affordance under the default layout, so that was fixed by hand. Falcon's `tests/test_affordances.py` read the prompt as one message and now uses `prompt_payload()`. Verified: suite 909 passed; a bard's block carries `affordances` in the split layout; a model-style `{"command":"PlaySong","target":"Lute"}` is kept by the extractor and goes out as `Mikael|command|PlaySong@Lute`. Both duplicate-`_speech` guards now exist (Falcon's merge, Progeny's drop). Not verified: any of this in game (the Papyrus handler must be deployed, and custom command dispatch is unverified); the serenade case would need a live test. Defect 15 (addressee from the game's `listener`) is still open. Not pushed.
* **2026-12-08 (WARP-Progeny, Beelink): defect 15 fixed, NOT committed.** (a) `prompt_formatter._resolve_addressee` now has the order: name in the player's input; the `listener` the game reported for the player's own utterance (only when the `_speech` speaker is not an agent, so NPC-to-NPC speech does not hand the floor to its listener); an NPC speaker (last to speak to the player); nobody. (b) `event_accumulator`: `TurnContext.addressing_context`, captured when the turn is flushed. The player's `_speech` counts only if it arrived since the previous turn (`_player_speech_since_turn`, set when a `_speech` whose speaker is not an active NPC is ingested, cleared at flush and on reset), so a typed line cannot inherit the listener of an old utterance; an NPC-speaker context is kept as before. (c) `routes.py` resolves the turn addressee from `turn_context.addressing_context` instead of the long-lived `_accumulator._speech_earshot` (which `record_player_input` and the unresolved-addressee fallback in `build_prompt` still use, so per-NPC dialogue histories can still pick up a stale listener: not changed here). 12 new tests (resolver, accumulator freshness, and `/ingest` end to end with the game's `_speech` listener); 7 of them fail on the old code, the other 5 pin behaviour that must not change. Suite 921 passed. Not verified in game: that the real `_speech` for a typed line is absent or fresh, and that `listener` is the NPC the player faces for every voice utterance (Falcon's June 9 log showed a real listener on one event of each pair).
* **2026-12-08 (WARP-Progeny, Beelink): conversation partners are sticky (rule from Ken; nothing implemented).** The rule as stated: a partner changes only when the player turns to face a new NPC who also looks at them from under 5 feet in a crowd, or when the new NPC is the closest person within a 120 degree forward cone; an explicit name always overrides. Interpretation to confirm: in a crowd the new NPC needs mutual gaze under 5 feet, with few people around the closest NPC in the forward cone takes over. Today's code: the addressee comes from the name, then the game's `listener` for this turn's `_speech` (defect 15 fix, uncommitted), then an NPC speaker; there is no partner memory, so a typed line with no fresh `_speech` addresses nobody. `infonpc_close` (seen 11 times in the June 9 log, carries the participants) is the natural end-of-conversation signal. Missing data for the geometry: NPC and player positions are never wired (`position=None`, defect 3; `util_location_npc` gives x, y, z per NPC), and nothing reports player heading, NPC facing or gaze, or crowd density. The unit scale needs checking before coding the 5 feet (about 107 game units at roughly 1.43 cm per unit, from memory, unverified); the Papyrus side has a heading-angle call between two references that would give the cone test (from memory, unverified). Staging: (1) partner memory with no geometry (set by name or listener, kept across turns, cleared on `infonpc_close`, the partner leaving, or an idle timeout); (2) the cone and mutual-gaze rules once Falcon reports heading, facing and positions. Question for the Falcon agent: what does the DLL's `listener` do when the player turns (crosshair target, nearest NPC, last spoken to)? The plan has the same section under "Conversation partner".
* **2026-12-08 (WARP-Progeny, Beelink): sticky conversation partner, stage 1 built, NOT committed** (the defect 15 fix is committed as `7244e1f`). New `progeny/src/conversation_partner.py` (`ConversationPartner`, `resolve_with_partner`, `parse_participants`); `EventAccumulator.partner`; `prompt_formatter.resolve_addressee_with_source()` returns `(addressee, source)` with source `name`, `listener`, `speaker` or None (`resolve_addressee_id` and `_resolve_addressee` now delegate to it); `routes.py` resolves the turn addressee through `resolve_with_partner`. Order: a name or a fresh game `listener` sets the partner and wins; with neither, the remembered partner keeps the turn; an NPC who spoke last is used only when there is no partner; otherwise nobody (group-addressed). The partner is forgotten when `infonpc_close` lists them, on a session reset, when they leave the active NPC list, or after 180 s without a turn (`MMK_PARTNER_IDLE_SECONDS`, wall clock); a partner who is present but not scheduled this turn is kept for the next one. Simplification, to revisit in stage 2: a different fresh listener always takes over, because without geometry the game's `listener` is the only facing signal; the rule says a new NPC should need mutual gaze under 5 feet in a crowd, or to be the closest person in a 120 degree forward cone. The `infonpc_close` parser assumes the slash-separated participant string Falcon described (`Deem-Ja/Bryst//Ken`) and prefers a `participants` list if the event ever carries one; no real parsed sample was available. 25 new tests (partner unit tests with a fake clock, resolution order, `infonpc_close` and reset in the accumulator, and `/ingest` across two turns: a typed "ok" stays with the partner, and `infonpc_close` releases it). Suite 946 passed. Not verified in game. Stage 2 needs Falcon to report player heading, NPC facing or gaze, and positions (and the DLL `listener` semantics question stays open).
* **2026-12-08 (WARP-Progeny, Beelink): REQUESTS FOR THE FALCON AGENT (what Progeny needs, in priority order).** Nothing here is implemented on the Falcon or game side yet; answers can be appended under "Findings" with a date.
  * **A. Data for sticky-partner stage 2** (the 5 feet in a crowd and 120 degree forward cone rules; Progeny computes the geometry, Falcon only needs to report facts). (1) Player position (x, y, z) and heading (yaw; say whether degrees or radians, and which way is zero) at the moment of each player utterance or typed line, in the tick that carries that `_speech` or `inputtext`; per-frame reporting is not needed. (2) For every NPC in the active list, in the same tick: position, facing yaw, and whether the NPC is looking at the player (head-tracking or look-at target), or the angle between the NPC's facing and the direction to the player if that is what the game exposes (the Papyrus heading-angle call between two references, from memory, unverified). Field names and shapes are your call; please describe them. (3) The unit scale: how many game units are 5 feet, and the units of the existing `_speech` `distance` field. (4) How often `util_location_npc` reports each NPC and what its `tag` means; Progeny can take positions from it if it covers every active NPC at every turn. Progeny derives the crowd measure (how many NPCs within a radius) from the positions, so no separate crowd field is needed.
  * **B. Questions about what the game already reports.** (1) What does the DLL's `_speech` `listener` do: crosshair target, nearest NPC, last NPC spoken to, or something else; what is it when nobody is near (the placeholder?) and when the player turns to a different NPC mid-conversation. (2) A real sample of `infonpc_close` (raw wire line and the parsed form Falcon produces) and of whatever opens a conversation (`infonpc`?), so Progeny's participant parser can be checked; today it assumes `Deem-Ja/Bryst//Ken`. (3) Whether canned NPC `_speech` fires at line start or end (no NPC sample in the June 9 log). (4) Whether the generated WAV is actually played in game (in-game voice confirmation, P0).
  * **C. Falcon-side changes the queue design needs** (details in the Warp plan "One-NPC-at-a-time queue for Progeny turns, with output-shape fixes" and the 2026-12-05 handoff entry above): a per-request event keyed by `tick_id` in place of the global `_response_ready`; an unsolicited-line frame type that does not release the held player-input stream, and empty frames that must not release it; TTS moved off `_receive_loop`; a settlement event per generated line (played, cut off at the elapsed fraction, never spoken) estimated from WAV duration, delivery time and player `_speech` or `ginputtext`; a floor-free flag with a forced tick or small frame for the idle transition (Falcon does not send empty ticks).
  * **D. Verification only the game can give** (the merged `PlaySong` and `StopSong` path): deploy `papyrus/MMKSetBehavior.psc`; confirm that custom command names reach it through `CHIM_CommandReceived` (Falcon's own note says dispatch is unverified); then a live serenade test: Mikael with the performer affordance, the player says "ok" after his offer, and a `Mikael|command|PlaySong@Lute` line should start the song.
  * **What Progeny will do with A:** replace the "a different fresh listener always takes over" simplification in `conversation_partner.py` with the geometric rule, keeping the name override and the `infonpc_close` and idle-timeout forgetting.
* **2026-12-08 (Falcon agent, Falcon PC): answers to the requests above, with evidence; three small Falcon-side changes made, committed and pushed 2026-12-13.** Evidence: the 2026-06-09 Falcon log (111 player utterances, 222 `_speech`, 135 `infonpc`, 11 `infonpc_close`, 0 `util_location_npc`), the local Papyrus sources and the DLL string dump. Labels: verified, inferred, unknown.
  * **A3 units [verified from DLL strings, scale from memory].** The DLL's own strings say `NPC {} too far away: {:.1f} units` and `{} is {} units away (too far)`, so the `_speech` `distance` is in game units (observed 83.7 to 331.7). 5 feet is about 107 units at roughly 1.43 cm per unit (from memory, not checked here).
  * **A4 `util_location_npc` is not a position feed [verified].** It is sent only from a CHIM background-command routine (`AIAgentAIMind.psc` near line 3100, tracking an NPC toward a location marker), never periodically, and it did not occur once in the June 9 session. Progeny cannot take positions from it.
  * **A1/A2 nothing reports heading, facing or gaze today [verified]; what Papyrus can give [verified in the vanilla and PapyrusUtil sources].** `ObjectReference.GetPositionX/Y/Z`, `GetAngleZ()` (yaw in degrees; which way zero points is unverified), `GetDistance`, and `GetHeadingAngle(akOther)`: "the angle between this object's heading and the other object in degrees, from -180 to 180". Vanilla has no read side for head tracking or gaze (`Actor.SetLookAt` and `ClearLookAt` only; `HasLOS` is line of sight), so an NPC's body heading angle toward the player is the practical stand-in for "faces the player" [inference]. PapyrusUtil is installed and has `MiscUtil.ScanCellNPCs(center, radius)`. **Proposed, not built:** a poller in the `MMKSetBehavior` quest that every 1 to 2 seconds reports one `mmk_scene` event (player x, y, z, yaw; for each NPC within a radius: name, x, y, z, yaw, heading angle to the player, distance); Falcon parses it into `parsed_data` and the latest snapshot rides the tick that carries the utterance. Progeny must treat `mmk_scene` as data, not prompt text: unrouted events become `shared_events` lines in the prompt today. Needs Ken's go-ahead (polling cost, event name).
  * **B1 what `listener` is: unknown, with a hint [inferred].** Over 111 utterances the real listener was Bryst once, then Deem-Ja 110 times in a row, across 11 `infonpc_close` events and while the player moved (`distance` 331.7, then 83.7, then 292.3, and constant within runs: 83.67 twice, 292.27 three times). That fits "the NPC the player last addressed, kept until the game changes it" and does not fit "nearest NPC per utterance"; the crosshair target is not ruled out, and `distance` looks sampled when the target is set, not per utterance. A deliberate test would settle it: turn to a second NPC mid-conversation, then stand beside a third. Falcon now logs the payload (below), so the log will show it.
  * **B2 real samples [verified].** `infonpc` is not a conversation opener; it is a range list, 135 events with 62 distinct payloads: `(beings in range:Bryst,Deem-Ja (far away),)` (trailing comma before the closing parenthesis). `infonpc_close` (11 events, 4 distinct): `Deem-Ja/Bryst//Ken`, `Bryst/Deem-Ja//Ken`, `Bryst (far away)//Ken`, `Bryst (far away)/`: slash-separated, empty slots, a ` (far away)` suffix on some names, and the player under their own name (`Ken`), not `Player`. Falcon had no parser for either (`parsed_data` was None). **A real defect for Progeny's parser:** `parse_participants` splits on `/` but keeps the suffix, so `Bryst (far away)` would not match the agent id `Bryst` and the partner would not be released. **Fixed at the source:** `falcon/src/event_parsers.py` now parses `infonpc` into `{"beings": [{"name", "far_away"}]}` and `infonpc_close` into `{"participants": [clean names], "far_away": [names]}`; Progeny already prefers a `participants` list, so nothing needs to change on your side.
  * **`game_ts` is not unique per utterance [verified].** Three different utterances in the log share `game_ts` 4808382 ("All right.", "with the dual state.", "I don't believe it was translated back."); the game clock presumably does not advance during dialogue [hypothesis]. Falcon's pair merge keys on `game_ts` plus speaker plus text for this reason. Progeny's `_speech_earshot` merge compares `game_ts` only (`keep_prior` in `event_accumulator.ingest`), so a distinct but less informative utterance at the same `game_ts` can inherit the previous utterance's context (narrow; see action item 2 below); include the text in that comparison.
  * **B3 canned NPC `_speech` timing: unknown.** No NPC sample exists in the log. **B4 whether the generated WAV is played: unknown;** only the live test can show it (P0). Falcon synthesizes and queues the line; the `/vsx.php` placeholder write is disabled.
  * **Tick split between the input and its `_speech` [verified in the log; fix is partial].** The `_speech` pair always arrives after the player's input (111 of 111, none before): 0 to 1 ms after in 80 cases, 2 to 8 ms in 6, about 100 ms in 8, and in 17 cases the next `_speech` was 3 to 18 seconds away (no `_speech` near that input; cause unknown, possibly bursts of consecutive speech-to-text chunks). The input forces a tick at once, so the `_speech` (listener, distance, companions) most likely landed in the next tick, which would make Progeny's `_player_speech_since_turn` and the sticky-partner `listener` signal one turn late [inference from the timing; the tick contents were not logged]. **Fix made:** the stream handler now waits up to 0.25 s for the matching resolved `_speech` (matched by text, speaker label ignored) before forcing the tick (`TickAccumulator.wait_for_player_speech`), so the 94 of 111 within 100 ms ride the same tick; the other 17 and any typed line pay the 0.25 s and behave as before.
  * **C Falcon-side changes for the queue: not started.** All five items stand as written in C. Suggested order: (1) a per-request event keyed by `tick_id` in place of `_response_ready`, empty frames that do not release the held stream, and TTS off `_receive_loop`; (2) an unsolicited-line frame type; (3) the settlement estimate and the floor-free flag (with a forced small frame, since empty ticks are not sent). Waiting for Ken to say go.
  * **D `PlaySong` verification: pending Ken's in-game test.** The compiled handler was copied into the AIAgent mod's `Scripts` folder on 2026-12-08 (old file kept as `MMKSetBehavior.pex.ORIGINAL`; hash of the deployed file matches the compiled one). Nothing about custom command dispatch is known yet.
  * **Falcon-side changes in this entry (committed and pushed):** `falcon/src/event_parsers.py` (the two parsers), `falcon/src/speech_merge.py` (`speech_text_key`), `falcon/src/tick_accumulator.py` (`wait_for_player_speech`), `falcon/api/routes.py` (the 0.25 s settle before the forced tick; INFO payload logging for `_speech` and `infonpc_close`, so the next session answers B1 and B3), and tests (`tests/test_infonpc_parsers.py`, additions to `tests/test_speech_merge.py`). Suite: 968 passed, 1 known Windows-only failure.
  * **ACTION ITEMS FOR WARP-PROGENY (from the Falcon agent, 2026-12-13): read this block first.**
    1. **Pull `irad`.** After this push Falcon sends parsed data for two more event types and holds the forced tick up to 0.25 s for the player's `_speech`; nothing in Progeny breaks if you do nothing, but items 2 to 4 are worth reading.
    2. **`keep_prior` compares `game_ts` only (small, narrow).** In `EventAccumulator.ingest`, `keep_prior` keeps the previous `_speech` context when `_speech_earshot_ts == event.game_ts` and the new event is less informative (`_speech_context_quality`). That was written for the duplicate pair, but `game_ts` is not unique per utterance: the June 9 log has three different utterances at `game_ts` 4808382. If a later, different utterance at the same `game_ts` arrives with lower quality (for example a lone placeholder that Falcon released after its 0.5 s grace, or a `_speech` without `distance`), the previous utterance's listener is kept for the new turn. Two resolved events tie on quality, so the common case is unaffected. Compare speaker and normalized text as well (Falcon's key is `game_ts`, speaker, and the text with the leading `Speaker:` label removed and case folded; helper `speech_text_key` in `falcon/src/speech_merge.py`). `_inferior_speech_duplicates` already keys on all three.
    3. **`infonpc` and `infonpc_close` now carry `parsed_data`.** `infonpc_close` is `{"participants": [clean names], "far_away": [names]}` (the ` (far away)` suffix is removed; the player is listed under their own name, for example `Ken`, never `Player`); `infonpc` is `{"beings": [{"name", "far_away"}]}`. `parse_participants` already prefers `participants`, so a partner listed as `Bryst (far away)` is now released. `raw_data` is unchanged, so anything printing it is unaffected. Related, pre-existing and not changed: `_NON_AGENT_IDS` contains only `Player` and the empty string, so the player's own name never counts as a non-agent. A `_speech` whose speaker is the player ("Ken") creates a `Ken` agent buffer today (`tests/test_speech_pipeline.py` pins that), and `Ken` is an earshot and fact companion. Learning the player's name from the `Speaker:` label of the first `ginputtext` or `_speech` and treating it as a non-agent would close that.
    4. **Timing assumption you can now rely on, with a limit.** The matching `_speech` for a player utterance should now share the tick of the input for about 85% of voice utterances (94 of 111 within 100 ms in the June 9 log); the rest, and any typed line, still arrive in a later tick. Do not assume the pair is always in the same tick. `_player_speech_since_turn` is still the right freshness guard.
    5. **New log lines to read after the next live session (Falcon's log, INFO):** `SKSE payload: _speech {...}` and `SKSE payload: infonpc_close ...`. They answer B1 (what `listener` is) and B3 (canned NPC `_speech` timing). Nothing needs doing before then.
    6. **Not started, waiting for Ken: request C (queue frames, floor flag) and request A (an `mmk_scene` snapshot event with player and NPC positions and headings).** When A is built, `mmk_scene` must be treated as data and kept out of the prompt: unrouted events become `shared_events` lines today, so add an explicit skip in `EventAccumulator.ingest` (or route it to a snapshot store) before Falcon starts sending it. Ask Ken before assuming the event name or fields.
    7. **`PlaySong` is still unverified in game.** The compiled handler is deployed on Falcon's mod folder; whether custom command names reach Papyrus is unknown until Ken runs the in-game test (steps are in the header of `papyrus/MMKSetBehavior.psc`). Treat Falcon's `PlaySong` and `StopSong` wire lines as correct but unconfirmed end to end.
* **2026-12-13 (WARP-Progeny, Beelink): FUTURE WORK, parked by Ken: image input for the NPC model (vision).** Not started; recorded so it is not lost.
  * **What is known.** Qwen3.6-35B-A3B is a natively multimodal model (text, image and video in; text out) [verified from the public model cards and GGUF repos, not run here]. In llama.cpp the vision encoder is a separate projector file (`mmproj-*.gguf`, about 900 MB in F16, projector type `qwen3vl_merger`), loaded with `--mmproj`. One public report has it describing images through `llama-server` that way.
  * **Local state [verified 2026-12-13].** `~/models/gguf/Qwen3.6-35B-A3B-UD-Q6_K.gguf` (arch `qwen35moe`, 733 tensors) contains no vision tensors, and there is no `mmproj` file anywhere under `~/models`. As launched today the server would reject an image ("image input is not supported"). Text-only use is unaffected.
  * **To try it later.** Download `mmproj-F16.gguf` from `unsloth/Qwen3.6-35B-A3B-GGUF`, add `--mmproj <file>` through `MMK_LLM_ARGS` in `.env`, then smoke-test on the benchmark server (:8090) with one test image: does the build load the projector, how long does an image take to encode, and does it change reuse of the per-slot caches and checkpoints.
  * **Unknown [not checked].** Whether our Vulkan `llama.cpp-latest` build (RADV gfx1151) loads and runs this projector (one user on another setup reported a segfault when encoding an image); the memory cost on this box (about 1 GB expected); encode latency per image; how image tokens interact with the prefix-reuse layout the prompt depends on.
  * **Use cases, none decided.** NPCs reacting to what is on screen is speculative. It is not a good route to gaze or facing (see the `mmk_scene` discussion above): Papyrus positions and heading are cheaper and more precise, and an image would add encode time to every turn [estimate].
* **2026-12-13 (WARP-Progeny, Beelink): FUTURE WORK, agreed with Ken: a small "System One" decision model next to Qwen3.6.** Not started. Ken's note: Progeny has 64 GB of VRAM, so memory is not the constraint for a second small model [stated by Ken, not measured here]. All facts about the models below come from their public pages and third-party write-ups; none was run here.
  * **What they are.** Models that take a state plus typed questions and return a probability for every option (choice, score, yes/no) and generate no text. Candidates: **Jev** (TypeSafe, launched 2026-09-15; hosted API only, closed weights; calls leave the machine, so it is out for the shipped design and only a possible yardstick). **CLM-8B** (Contrastive-LM, 2026-09-23, Apache 2.0): a frozen Qwen3-8B encoder plus two ~20M-parameter projection heads (75 MB); the state and each option are embedded separately and scored by cosine similarity, so option embeddings are cached; it exposes Jev's API shape. **AgentJev-0.6B** (open weights, Qwen3-0.6B backbone, 2,048-token context, no decoding). Tool-call-only models (FunctionGemma, Needle) copy spans from the request and generalize poorly to new schemas, so they fit less well.
  * **Decisions it could serve.** (1) Addressee: a choice over the NPCs in earshot with a one-line descriptor each, plus a yes/no "is the player trying to change who they are talking to". (2) Bystander and idle gating: a yes/no per NPC, "would this NPC speak now"; today a bystander runs a full Qwen generation and still speaks in 3 of 12 replies, and Phase 3 idle turns need silence as the default. A cheap gate removes wasted decodes. (3) Action choice among an NPC's affordances (`PlaySong` and later ones). (4) Possibly memory relevance.
  * **Known weaknesses.** CLM never shows the state and the options to each other: one review reports top-1 falling from 86% with 8 tools to 17% with 1,080 near-duplicate tools; our roster is small and its entries differ, but nobody has tested phrases like "you with the sword out". CLM probabilities are relative to the candidate set, not calibrated. The headline numbers (9x lower latency than Jev, DeepSWE 81.6%, AgentJev 79% on a public typed-decisions set) are self-reported on other tasks.
  * **Unverified here.** CLM-8B's documented setup serves Qwen3-8B last-token embeddings through vLLM; whether vLLM runs on this box (Vulkan RADV gfx1151) is unknown. llama.cpp `--embeddings` with last-token pooling on a Qwen3-8B GGUF could stand in, but the heads were trained on the original embedding space, so closeness under quantization is untested. Whether Progeny keeps each roster NPC's gender, race, class and held items (Falcon's `addnpc` parser reports them) and whether `skyrim_npc_profiles` carries an occupation field has not been checked.
  * **Order of work.** First the deterministic tiers for the addressee (attention cues, attribute match on the `addnpc` fields, MiniLM similarity against NPC descriptors). Keep a labeled list of player phrases and the expected NPC from test scenarios. Then try AgentJev-0.6B (smallest, open) and CLM-8B on that list, and measure whether a speak/stay-silent gate saves decodes without silencing lines that should be spoken. Decide after that whether a second model server is worth running.
* **2026-12-13 (WARP-Progeny, Beelink): minimal conversation tracking built, NOT committed.** It replaces stage 1 of 2026-12-08 (`progeny/src/conversation_partner.py`). The rule is Ken's, stated 2026-12-13.
  * **The rule.** (1) A name in the player's line wins and makes that NPC the partner. So does a description that points at exactly one NPC, said as a vocative: occupation, race or gender ("Innkeeper, a room please", "excuse me sir"); it counts only within the first three words of the line, or anywhere in a line that has an attention cue, so "I am looking for the innkeeper" is a topic and not an address. If a description fits several NPCs they all may answer and the partner is cleared. (2) Otherwise the remembered partner keeps the turn for as long as they are within earshot; the game's `listener` no longer takes a partner away. (3) An attention cue ("excuse me", "pardon", "hey", "oi", "psst", "you there", "over here", "you with/in/by/behind/...") lifts the stickiness for that turn and the partner is chosen afresh; the old partner is not excluded, so a false cue costs nothing. (4) With no partner: the NPC the game says the player faces (`listener`, standing in for facing and nearness), else an NPC who just spoke to the player, else the only NPC in earshot, else nobody in particular: several candidates are group addressed and all may answer, and the player learns to use a name when they want one answer. The partner is forgotten when they are far away or no longer listed in the game's `infonpc` list, when `infonpc_close` lists them, when they leave the scene, or on a session reset.
  * **What changed from stage 1.** A fresh `listener` no longer takes over an existing partner (it only sets one when there is none). The 180 s idle timeout is off by default (`MMK_PARTNER_IDLE_SECONDS` above 0 turns it back on). A single NPC in earshot is now the addressee instead of nobody. The geometric rule (5 feet, 120 degree cone) is dropped for now; geometry is only needed to choose among several candidates when nobody is the partner, and the game's `listener` stands in until Falcon reports positions and headings.
  * **Built.** `conversation_partner.py` (rule, cues, references, `parse_beings`); `EventAccumulator` reads `infonpc` (parsed `beings`, or the raw wire string when Falcon sent no parsed data), keeps the latest in-range list, exposes `earshot_ids()` (in range and not far away; that reading is an inference), releases a partner who is far away or unlisted, and keeps `player_name` out of the agent set through a `_is_non_agent` method; `TickPackage.player_name` (optional) in `shared/schemas.py`; `IdentityKernel.reference_descriptor()` (occupation, race, gender); `routes.py` builds the descriptors and passes the cue, earshot and descriptors to `resolve_with_partner`. Tags are deliberately not used for references: Saadia (a barmaid) is tagged `innkeeper` in the seed.
  * **Results.** Suite 1030 passed (969 before): the stage 1 tests were rewritten for the new rule, new tests cover cues, references, earshot, `infonpc` parsing, player name, and four end-to-end `/ingest` turns (facing someone else keeps the partner, a cue hands the turn to whoever is faced and that NPC is then sticky, a lone NPC is the addressee, a partner who moves out of earshot is released). Real data check [verified 2026-12-13, read from `skyrim_npc_profiles` on Falcon's Qdrant]: occupation, race and gender are plain strings with lowercase genders (Hulda: Innkeeper, Nord, female; Mikael: Bard, Nord, male; Saadia: Barmaid, Redguard, female; Belethor: General Merchant, Breton, male; Heimskr: Priest of Talos; Ysolda: Tradeswoman). Replaying phrases through the resolver with those real descriptors (a script, not a test): "Hulda, an ale please" then "ok" then "and some bread" (game facing Lydia) all stay with Hulda; "Mikael, play something" then "thanks" go to Mikael; "Innkeeper, a room please" goes to Hulda; "excuse me" while facing Mikael goes to Mikael and "ok" then stays with him; "hey you" and "you behind the bar" with nothing else to go on are group addressed; "excuse me, barmaid" goes to Saadia; "hey, you with the sword out" while facing Lydia goes to Lydia; "excuse me miss" is group addressed (several women); "I need a blacksmith" is a topic and stays group addressed; with one NPC in earshot a bare line goes to that NPC, with two it stays group addressed.
  * **Limits and not done.** Facing and nearness are only the game's `listener`, which Falcon's June 9 log suggests is the NPC last addressed and not the nearest or faced one (inference; B1 is still open), so the cue rule can only be as good as that. "Behind the bar", "sword out" and clothing colour cannot be resolved: they need positions, the drawn-weapon state or appearance, none of which Progeny has. A line like "hey, who is the innkeeper?" is a false cue plus a topic and will pick the innkeeper. NPCs missing from the seed profiles (modded ones) cannot be referred to by description. `infonpc` cadence and the meaning of "far away" are unknown (see the requests below). `record_player_input` and the unresolved-addressee fallback in `build_prompt` still read the long-lived `_speech_earshot`, as before. Falcon's action item 2 (`keep_prior` compares `game_ts` only) is not done. Nothing here has been run in game.
  * **REQUESTS FOR THE FALCON AGENT (2026-12-13), in priority order.** A. **`player_name` on every `TickPackage`** (new optional field, already accepted by Progeny's schema; Progeny never guesses it). The player's name changes per game, so please read it from the game (Papyrus can give the player's display name; the exact call is from memory and unverified) and send it each tick, or at least on the first tick after `init`; Progeny keeps the latest value and treats it as a non-agent, which also fixes defect 13. B. **Questions about `infonpc`** (answerable from the June 9 log and the DLL strings): when is it sent (periodically, or when the set changes), does the list always include the NPC the player is talking to, and what does the `(far away)` suffix mean in distance or hearing terms? Progeny now reads "in range and not far away" as "within earshot" and releases a partner who is far away or missing from the list. C. **Proposed additions to the `mmk_scene` snapshot, if Ken approves the poller** (not requested yet): the crosshair target (`Game.GetCurrentCrosshairRef`, from memory and unverified) and the camera yaw, so "who is the player looking at" does not depend on body yaw; the weapon-drawn state per NPC (Papyrus has a call for it, unverified here) for phrases like "you with the sword out"; per NPC `GetHeadingAngle` toward the player as already proposed. D. **Proposed, not requested: a look-at command.** When the partner is set or changes, Progeny would send `LookAt` for that NPC toward their partner (and clear it when the partner is released); Progeny keeps the baseline (position, yaw, distance at the time) and re-sends the command while the partner stays in earshot, stopping when body signals say the NPC has moved on (walking away, heading angle past what a head can cover, which is a guess of about 90 to 110 degrees). That would make "is this NPC intentionally looking at someone" known by construction for NPCs we direct. It depends on custom command dispatch reaching Papyrus, which is still unverified (`PlaySong` test).
* **2026-12-17 (WARP-Progeny, Beelink): decisions on defects 13, 14 and 16, and the first slice of the affordance whitelist, built, NOT committed.**
  * **Decisions (Ken, 2026-12-17).** 13: Falcon's job; request A of 2026-12-13 (`player_name` on every tick) stands. 14, speech length: a non-addressed NPC speaks one sentence; an NPC answering the player may talk as long as it likes, or until an in-game event interrupts it; an NPC that starts a conversation with the player uses one sentence and then becomes the listener; NPCs may speak to each other in single sentences for as many turns as they like. Only the first rule can be built now (prompt wording plus trimming to the first sentence); interruptions need Falcon's speech-settlement estimate, and initiations and NPC-to-NPC talk need the Phase 3 idle turns. It does not replace the defect 14 truncation fix. 16, capabilities: a whitelist, not a blacklist. NPCs can speak and can execute any affordance defined in their prompt (operational actions). They may also set goals for themselves that must eventually be accomplished by executing one or more affordances; full plan generation is not expected, but every goal and every goal enabler must be doable by the agent once it commits, even if interim actions or just time passing are needed. The goal part is not built.
  * **Design (Ken chose property bits).** Each NPC has a small property mask (`Prop`: BARD, ARMED, IN_COMBAT, IN_SCENE); each catalog entry in `progeny/src/affordances.py` has a `requires` and a `forbids` mask and a family; a command is legal when `(npc & requires) == requires and (npc & forbids) == 0`. The legal commands are shown in that NPC's own agent block (`affordances.commands`, plus `perform` detail for a performer), the global `ACTIONS` menu is gone from the system prompt (it now has one generic AFFORDANCES paragraph and a one-line meaning per command), and `response_expander.expand_response(..., allowed=...)` drops and logs (WARNING, with agent, command and target) any effector command the NPC was not offered, whether it is unknown or merely not offered to that NPC. A property whose data is missing stays clear, so the commands that need it are not offered (fail closed). Every tier carries its block and may act (changed later the same day, see the change note below). Perceptual and cognitive acts and the dial channel (`actor_value_deltas`, which Falcon sends as `SetBehavior`) are not affected. The fact bits (ATMS) are not used: they would only fit a future knowledge precondition such as `TravelTo` a place the NPC knows.
  * **The catalog now.** Base, every NPC, in this order: `Talk`, `LookAt`, `EndConversation`, `Relax`, `WaitHere`, `Follow`, `FreeRoam` (Ken's list), plus `SetCurrentTask`, which I added because Progeny itself reads it into the NPC's active task (remove it if you disagree). Family `perform`: `PlaySong`, `StopSong` for performers (occupation or tags: bard, musician, minstrel), `PlaySong` not while in combat or a scene. Family `arms`: `Attack`, `AttackHunt`, `SheatheWeapon` for an NPC with a weapon in a hand slot of its latest `addnpc` registration (a whole-word name match: sword, axe, bow, dagger, mace, staff, ... ; items carry names only, so this is a heuristic). `MMK_AFFORDANCES` (default `perform,arms`) switches the optional families; base is always on.
  * **No longer offered, so dropped for every NPC until the catalog gives them a property test** (they stay in `COMMAND_VOCABULARY`, so Falcon still passes anything Progeny lets through): `MoveTo`, `TravelTo`, `FollowPlayer`, `ComeCloser`, `ReturnBackHome`, `Brawl`, `CastSpell`, `Surrender`, `GiveItemTo`, `GiveItemToPlayer`, `GiveGoldTo`, `PickupItem`, `Inspect`, `InspectSurroundings`, `SearchMemory`, `MakeFollower`, and the commands that were never in the old menu (`StopWalk`, walk speed, inventory, diary, ceremonies, `TakeASeat`, `GoToSleep`, `Toast`, `Drink`, `Training`, `UseSoulGaze`). The old behaviour of an NPC saying `ComeCloser` or `MoveTo` therefore stops. Adding one is a catalog line with a property test; each needs its game-side handler confirmed first.
  * **Built.** `shared/constants.py`: `FreeRoam` added to `COMMAND_VOCABULARY` (an MMK extension, see requests). `affordances.py` rewritten (properties, catalog, `offered_commands`, `for_agent`, `allowed_commands`). `EventAccumulator` keeps each NPC's latest `addnpc` registration (`registration(name)`, cleared on session reset). `routes._run_group` builds each NPC's block and allowed set (by tier) and passes `allowed` to the expander. System prompt rewritten (the response format example is now a neutral placeholder, see Results). Tests: `tests/test_affordances.py` rewritten (65 tests), new classes in `test_response_expander.py`, `test_event_accumulator.py` and `test_ingest_integration.py` (an end-to-end case: an armed NPC is offered `Attack` and an unarmed one is not, and the unarmed NPC's `Attack` is dropped and logged). Suite 1080 passed (1030 before).
  * **Results on the real model** [measured; two runs of 24 replies on Qwen3.6, one sample each, so small; `~/bench/prefix/affordance_check.py`, results `O-affordances` and `P-affordances-neutral`]: Bannered Mare, four NPCs (Lydia with a Steel Sword in her registration, Mikael a bard, Hulda, Saadia at tier 2), six player lines. Run O: 20 commands tried, 19 kept, 1 dropped (Saadia, tier 2, wrote `LookAt` although tier 2 had no block under the rule of that moment; it would now be kept). Thirteen of the 19 were `LookAt`, and the response format example had been `LookAt`, so I replaced the example with a neutral placeholder. Run P: 17 tried, 0 dropped; `LookAt` was still 10 of 17 (so the example was not the whole cause; it looks like the default idle gesture for non-addressed NPCs). In both runs: Mikael used `PlaySong` when asked; Hulda, asked to sing (not offered), said no in speech and did not try the command; Lydia used `WaitHere` on "wait here"; on "go about your own business" she used `Relax` in run O and `FreeRoam` in run P; "deal with the bandit" gave `LookAt` plus `Follow` in run O and `Attack(bandit)` in run P. Nobody tried a command they were not offered except the one tier 2 case. Reply sizes and times matched the earlier runs (about 40 to 270 tokens for most, Mikael longer when singing).
  * **Limits.** `IN_COMBAT` and `IN_SCENE` are defined but never set (no data yet); the weapon test reads hand slots by name and cannot tell a drawn weapon from a carried one; whether Falcon re-sends `addnpc` when equipment changes is unknown, so `ARMED` can be stale; NPCs without a seeded profile get only the base set plus whatever their equipment allows; `SheatheWeapon` is offered to any armed NPC, drawn or not. The whitelist is a Progeny-side check: Falcon's own filter is still the global vocabulary.
  * **REQUESTS FOR THE FALCON AGENT (2026-12-17).** E. `FreeRoam` has no game-side handler: add one to `papyrus/MMKSetBehavior.psc` that ends a Follow or WaitHere (removes the package override and returns the NPC to its own routine), or tell us whether CHIM already has an equivalent command to map it to; until then the wire line `NPC|command|FreeRoam` is ignored by the engine. F. Which of the 47 commands in `COMMAND_VOCABULARY` actually work in game for an arbitrary NPC, and with what target and item parameters; the answer decides which can go in the catalog next (movement, items, `TakeASeat`, `Drink`, `Toast` first). G. Does `addnpc` arrive again when an NPC's equipment changes or a weapon is drawn? If not, can the `mmk_scene` snapshot carry the hand-slot items and the weapon-drawn flag, plus in-combat and in-scene flags, so `ARMED`, `IN_COMBAT` and `IN_SCENE` can be kept current? (Extends proposal C of 2026-12-13.)
  * **Change (Ken, 2026-12-17, after the first build): Tier 2 and 3 NPCs may act**, because they may be on an ad hoc quest he gave them. Their agent blocks now carry `affordances` and the NPC's `active_task` (when it has one), the expander's allowed set no longer depends on the tier (`allowed_commands(kernel, registration)` lost its `tier` argument), and the system prompt says a lower-tier agent mostly sets dials but may act when its `active_task` calls for it. Tests: every tier carries its block and its task; a Tier 2 and a Tier 3 NPC acting within their affordances through `_run_group`. Suite 1086 passed. Note that the scheduler still only includes a Tier 2 NPC every 4th turn and a Tier 3 NPC every 16th, with a tier floor for collaborators (an NPC with an active task); how often an errand-runner gets a turn is the scheduler's decision, not this change's.
  * **Next.** The one-sentence rule for non-addressed NPCs (decision 14, first rule), the truncation salvage (defect 14), the goal check against affordances (read `goal_lifecycle.py` first), and the `mmk_scene` contract and its Progeny-side store once you approve the poller.
* **2026-12-17 (WARP-Progeny, Beelink, later): the one-sentence rule for bystanders and the truncation salvage (defect 14), built, NOT committed.** Everything above in this section from the conversation tracking and the affordance whitelist is commit `716e4d9` (local, not pushed).
  * **One sentence (decision 14, first rule).** A bystander (the player is talking to someone else) may add at most one short sentence; the addressee may say as much as it likes; when the player spoke to a group (nobody in particular) and more than one NPC is present, everyone is limited to one sentence too (Ken, 2026-12-17, after the first build: the player will learn to address individuals), and a lone NPC is never limited. The system prompt now says so (the old "do not speak, your voice won't be heard" wording is gone, and "only the addressee's voice is heard in game" was wrong anyway, every utterance reaches Falcon), and `expand_response(..., one_sentence=...)` cuts a bystander's utterance to its first sentence and logs it. A one-word first sentence ("Hah!", "Well...", "What?") is kept together with the next one; a short command such as "Stay close!" stands alone; "Dr.", "Mr." and similar do not end a sentence. `routes._one_sentence_ids` picks the limited NPCs per dispatch group. Not built: an NPC that opens a conversation (one sentence, then it becomes the listener), NPC-to-NPC talk in single sentences, and interruption by in-game events; they need the Phase 3 idle turns and Falcon's settlement estimate.
  * **Truncation salvage (defect 14).** The extractor cascade is now strict JSON, then salvage, then plaintext. Salvage reads the reply with a tolerant parser: each entry keeps its complete leading fields and the complete members of a cut-off list or object (a half-written action is dropped, never kept without its target), a number that runs to the end of the text is not trusted, a cut-off utterance is kept up to its last full sentence (a single cut-off sentence is dropped, so the NPC is silent instead of speaking half a sentence), and an entry that was never started leaves that NPC silent. The result is marked `ExtractionLevel.SALVAGED`, logged at WARNING, and still goes through the whitelist and the one-sentence rule. Prose with no JSON, and valid JSON without a `responses` list, still take the plaintext path. Pathological nesting is caught. Before this a cut-off reply spoke its own JSON text.
  * **Results.** Suite 1129 passed (1086 at the commit): `first_sentence` cases, the one-sentence rule through the expander and through `/ingest` (bystander cut, addressee not, group-addressed not), 20 salvage cases, and the wording. Real model [measured, one run of 24 replies, `Q-sentences`]: 15 bystander replies, 7 spoke (47%); asked for ONE sentence they wrote [2, 2, 6, 2, 2, 2, 2] sentences, and the cut shortened 6 of the 7 (examples: "Oh, wonderful.", "A song to warm the blood.", "Another customer."). So the wording alone does not hold the limit; the cut does the work. Bystanders spoke more often than under the old "stay silent" wording (3 of 12 on 2026-12-05); that follows from the new rule allowing a sentence, and is worth watching. Addressees wrote [3, 5, 1, 2, 1] sentences, group-addressed NPCs [1, 2, 4] (measured before the group limit was added; those are now cut as well). `LookAt` was 17 of 24 commands (it is the default gesture of an NPC that is not addressed). No command was dropped by the whitelist in this run, including for the Tier 2 NPC, which now acts.
  * **How responses reach Falcon, verified in the code 2026-12-17.** Progeny returns ONE `TurnResponse` per turn, holding every NPC's `AgentResponse` (utterance or `utterance_key`, acts, dials, memories) in roster order, merged from all dispatch groups, as a single `turn_response` WebSocket frame. Falcon's `_handle_turn_response` resolves the utterance keys, runs TTS for all agents of the turn, turns the whole turn into one wire string with `format_turn_response` (for each NPC in order: its dialogue line, its effector lines, its `SetBehavior` dial lines) and appends that as one entry to `_response_queue`; the game gets it on the held stream or on the next `request` poll, and `_dequeue_response` pops one entry per poll, so a turn is delivered as one bundle. Nothing is sent per NPC, so a slow NPC delays the others. Two things add to the wait, both verified in the code and not timed: Progeny sends nothing until every dispatch group has finished (the addressee's reply waits for the slowest bystander), and Falcon's `tts.synthesize_responses` awaits one `/synthesize` call per line in turn (each can reload the voice model; about 1.4 to 1.9 s per line per the 2026-12-05 review) BEFORE the wire text is queued, while its output goes only to a diagnostic `soundcache` folder (in-game playback of the WAVs is unconfirmed). Fixed in Progeny 2026-12-17: the NPC the player spoke to is now FIRST in the bundle (`routes._addressee_first`; the others keep roster order, and a group address leaves the order alone), which also puts its line first in the shared timeline. Not fixed, needs Falcon: request H below. Request C of 2026-12-08 (per-NPC frames) remains the structural change for the queue design.
  * **Not done yet.** The goal check against affordances (read `goal_lifecycle.py` first); the `mmk_scene` contract and its Progeny-side store (waiting for your go-ahead on the poller); a smaller `max_tokens` for a group made only of bystanders (their replies are short, so it would cap runaway generations; not measured); the Falcon requests E, F, G above.
* **HANDOFF 2026-12-17 (WARP-Progeny, Beelink): superseded by "HANDOFF 2026-12-18" at the end of this section; kept for its detail.**
  * **State.** Branch `irad`. Commit `716e4d9` (conversation tracking, affordance whitelist, all tiers may act) and the commit after it (one sentence for bystanders and group addresses, truncation salvage, addressee first, docs) are pushed together; nothing is uncommitted after that push. Suite: `cd ~/many-mind-kernel && ~/mmk-venv/bin/python -m pytest -q` (1135 passed at this handoff; filter the output with `grep`, do not pipe it into `tail`). Nothing in Progeny has run against the live game yet, and `launch-progeny.sh` has never been run for real (only `bash -n`, the dry run, and a server smoke test with the same flags). Everything below that says "measured" was measured on the Beelink with Qwen3.6-35B-A3B UD-Q6_K and a synthetic scene.
  * **What Progeny does now, in one line each.** Phase 1 output shape and extractor (`name` alias, bare-string fields, `#...#` placeholders ignored, duplicate player `_speech` pair merged); roster-wide addressee; sticky conversation partner (name or one-NPC description sets it, attention cues lift it for a turn, it stays while in earshot per `infonpc`, the game's `listener` only sets it when there is none, a lone NPC in earshot is the addressee, no idle timeout; `progeny/src/conversation_partner.py`); `TickPackage.player_name` accepted and never treated as an NPC; per-NPC affordance whitelist by property masks (`progeny/src/affordances.py`: base set `Talk LookAt EndConversation Relax WaitHere Follow FreeRoam SetCurrentTask`, performers add `PlaySong StopSong`, NPCs with a weapon in a hand slot add `Attack AttackHunt SheatheWeapon`; every tier carries its block and `active_task`; disallowed commands are dropped and logged at WARNING); speech length (bystanders and, when more than one NPC is present, everyone addressed as a group get ONE sentence, the addressee is unlimited); a cut-off or malformed reply is salvaged (`ExtractionLevel.SALVAGED`) instead of spoken as JSON; the addressee goes first in the turn bundle.
  * **Ken's rules to keep.** Never commit or push unless asked; ask before opening a branch with a dirty tree; no duplicate "v2" files; no markdown reports unless asked; label evidence verified, measured, estimated or hypothesis; prefer emergence over control; whitelist not blacklist for what NPCs can do; goals must be doable through affordances (not built); the player learns to address individuals by name, so group addresses are kept short; commit trailer `Co-Authored-By: Warp <agent@warp.dev>`. The Qdrant key is `~/.mmk/qdrant_api_key`; never print it. Fetch and push use `git@github.com:KenOtwell/many-mind-kernel.git irad` over SSH (the HTTPS remote has no credentials); Falcon's agent pushes to the same branch, so fetch and merge before pushing.
  * **Next, in suggested order.** (1) The goal check against affordances: read `progeny/src/goal_lifecycle.py` first, then make a goal valid only if each goal and each enabler can be done through the NPC's affordances, with time passing allowed. (2) A smaller `max_tokens` for a dispatch group made only of one-sentence NPCs (measure first). (3) The `mmk_scene` contract in this doc (wire format, units, yaw zero direction, cadence, radius, staleness, NPC identity) and Progeny's store for it, plus an explicit skip in `EventAccumulator.ingest` so the event never becomes prompt text; needs Ken's go-ahead on the poller. (4) Stage 2 of the partner (geometry to choose among several candidates) once `mmk_scene` exists. (5) Phase 2 of the queue (cursors, scheduler, per-NPC frames); needs the Falcon changes in request C and H. (6) Small: `keep_prior` in `EventAccumulator.ingest` compares `game_ts` only (Falcon action item 2; low priority, Ken's reading is that it needs a degraded same-`game_ts` line to matter); `record_player_input` and the unresolved-addressee fallback still read the long-lived `_speech_earshot`. (7) Future work recorded above, not started: image input for the NPC model, and a small "System One" decision model for addressee choice and speak/stay-silent gating.
  * **Waiting on Ken.** Go-ahead for the `mmk_scene` poller and for request C (queue frames); the in-game `PlaySong` test (steps are in the header of `papyrus/MMKSetBehavior.psc`); whether `LookAt` as the default idle gesture of non-addressed NPCs is wanted (17 of 24 commands in the last measured run).
  * **Requests for the Falcon agent, index** (each is spelled out in the entry named): A `player_name` on every tick, B questions about `infonpc`, C proposed `mmk_scene` additions (crosshair target, camera yaw, weapon drawn), D a look-at command with re-assert (all 2026-12-13); E a `FreeRoam` handler in `MMKSetBehavior.psc`, F which of the 47 commands work in game for any NPC, G whether `addnpc` is re-sent when equipment changes and in-combat, in-scene and weapon-drawn flags (all 2026-12-17); and from the earlier lists A to D of 2026-12-08 (`mmk_scene` positions and headings, `listener` semantics, queue frames, `PlaySong` verification) and Falcon's own action items 6 and 7 of 2026-12-13. **New, H (2026-12-17): (1) do not await TTS before queueing the wire text** (queue the text first, synthesize afterwards or not at all until the WAV path is confirmed in game: today every NPC's line waits for every line's synthesis, for audio that is not played); **(2) confirm that several `turn_response` frames for one tick are handled** (the first releases the held stream, the rest wait for `request` polls); empty frames must not release the held stream. If both hold, Progeny can send the addressee's group first without waiting for the others.**
  * **Measuring on the real model.** The harness lives outside the repo in `~/bench/prefix`. `affordance_check.py` runs the production prompt, client and extractor on a six-line tavern scene (per-NPC commands offered, tried and kept; bystander sentence counts). Run it with the absolute script path and the thinking switch, or replies come back empty: `cd ~/bench/prefix && SCRIPT=/home/ken/bench/prefix/affordance_check.py ./run_prefix.sh <label> --chat-template-kwargs '{"enable_thinking":false}'` (it starts and stops llama-server on :8090; results in `~/bench/prefix/results/<label>.txt`). Earlier scripts (`show_replies.py`, `serenade_check.py`, `phase1_check.py`) predate the affordance and partner changes and may need their `build_prompt` calls updated before they run.
  * **Evidence limits to remember.** Several rules rest on inferences, not game data: that `listener` means "last addressed", that "in range and not far away" in `infonpc` means within earshot, that a weapon-named item in a hand slot means armed, and that NPC descriptions can be matched on occupation, race and gender from the seeded profiles (verified for eight Whiterun NPCs only). None of the new behaviour has been seen in the game.
* **2026-12-17 (Falcon agent, Falcon PC): answers to Progeny's requests A to H, with evidence; Falcon-side changes made, NOT committed (waiting for Ken).** Merged `origin/irad` at `9f02ef9` (fast-forward). Suite: 1179 passed, 1 known Windows-only failure (`test_llm_client.py::TestGenerate::test_connection_error_raises_llm_error`). Labels: verified, inferred, unknown. Sources: the 2026-06-09 Falcon log (every wire line decoded: 900 lines), the DLL string table, the CHIM Papyrus sources in `docs/AIAgent`.
  * **ACTION ITEMS FOR WARP-PROGENY (from the Falcon agent, 2026-12-17): read this block first.**
    1. **Pull `irad` after Ken commits and pushes.** Nothing below is on `origin` yet.
    2. **`TickPackage.player_name` is now set on every tick** (your request A of 2026-12-13, defect 13). It comes from the game's own `playerinfo` event. It is `None` until the first `playerinfo`, and after a Falcon restart in the middle of a session it stays `None` until the game is loaded again (the game sends it once per load) [inferred from the code: nothing asks for it again].
    3. **The `playerinfo` event itself still rides the tick**, now with `parsed_data` `{"name", "race", "level"}`. It is not routed to any agent, so today it becomes a `shared_events` line like any unrouted event. Add it to the skip list next to `mmk_scene`.
    4. **`infonpc` entries can now carry `status`** (for example `Bear (hostile)` is `{"name": "Bear", "far_away": false, "status": ["hostile"]}`). Falcon's June parser had left `(hostile)` inside the name. Your raw-string fallback in `conversation_partner.parse_beings` only strips `(far away)`; it only matters when no `parsed_data` arrives. Details under B.
    5. **Request H, the contract for per-NPC frames** (details under H). The first non-empty `turn_response` frame for an input releases the held stream, later frames wait for the game's `request` polls, one frame per poll. An empty frame also releases a held stream, so do NOT send a trailing empty frame after real ones: it would release the next input's stream early. TTS no longer delays any frame.
    6. **One-line fix in your file**: `response_expander._try_strict_parse` now also catches `RecursionError`. `test_pathological_nesting_does_not_crash` failed on this machine (Python 3.13, Windows) because `json.loads` raised it out of `expand_response`.
    7. **Still waiting for Ken**: request C of 2026-12-08 (queue frames, settlement, floor flag) and the `mmk_scene` poller. Not started.
  * **A `player_name` [verified in the log].** The June 9 session has `playerinfo|31536682882300|4609179|level:1,name:"Ken",race:"Nord"`, sent once, 8 ms before `init`. `falcon/src/event_parsers.py` has `parse_playerinfo` (quoted values, commas and escaped quotes inside a name are handled); `TickAccumulator` keeps the latest name, stamps it on every `TickPackage`, and does not clear it on `init` (the name arrives just before `init`, so clearing there would lose it). A new game load replaces it. A `playerinfo` with no name is ignored and the old name stays.
  * **B `infonpc` [verified for the June 9 session unless marked].** (1) **When it is sent**: on a timer, not on change. 135 events; gaps median 6 s (10th to 90th percentile 2 to 18 s; the seven gaps over a minute are pauses in the session). In 130 of 134 consecutive pairs the membership and the flags were identical and only the ORDER differed; the whole session had 5 distinct memberships. List order carries no meaning. What triggers the DLL's timer is unknown. (2) **Does it contain the NPC the player talks to**: yes, 111 of 111 voice utterances had the `_speech` listener (Deem-Ja) in the latest list and not marked far away. (3) **What `(far away)` means**: the listener stayed unmarked at every observed `distance` (83.7, 292.3, 331.7 units), so the threshold is above 331.7 units (about 4.7 m at roughly 1.43 cm per unit, scale from memory). Deem-Ja was flagged far away in 6 lists and Bryst in 5, none of them coinciding with an utterance. A rabbit was flagged in 128 of 135 lists but there is no distance for it. The threshold itself is unknown. Your reading "in range and not far away means within earshot" is consistent with this data and unproven. (4) **Other annotations**: the DLL string table has exactly `(busy)`, `(dead)`, `(far away)`, `(hostile)`, `(in combat)`, `(LOOKING AT)` [verified in `docs/dll-strings/AIAgent.strings.txt`]. On the wire I saw only `far away` and `hostile` (a hostile Bear, sometimes two, in 118 of 135 lists). What `LOOKING AT` refers to, and when `in combat`, `busy` and `dead` appear, is unknown. (5) The parser now strips all six (and only those) and reports them as `status`; `far_away` is unchanged. Replayed through the new parser all 135 real payloads parse to the clean names Bear, Bryst, Deem-Ja, Rabbit. `infonpc_close` gets an optional `status` map the same way. Not seen: any other `infonpc` shape.
  * **C (your proposals for the `mmk_scene` snapshot): not started; but every Papyrus call you named exists in this stack [verified: each is used in CHIM's own scripts, so it compiles here].** `Game.GetCurrentCrosshairRef()` (`AIAgentPapyrusFunctions.psc`, the wheel menus), `Actor.IsWeaponDrawn()` and `GetEquippedWeapon()` (`AIAgentAIMind.SheatheWeapon`), `Actor.IsInCombat()` (`CommandManager`), `Actor.GetCurrentScene()` (`CommandManager`). So the poller can carry the crosshair target, weapon-drawn, in-combat and in-scene flags. Two of those may not need a poller at all: the `infonpc` annotations `(in combat)` and `(hostile)` already arrive every few seconds [inferred; `in combat` never appeared in the June session]. Still needs Ken's go-ahead (polling cost, event name, fields).
  * **D look-at command with re-assert: not started.** It depends on custom command dispatch, which can now be probed without Progeny (see F).
  * **E `FreeRoam` handler: written in `papyrus/MMKSetBehavior.psc`, compiled with 0 errors and 0 warnings, NOT deployed, NOT tested in game.** There is no CHIM command with this meaning. CHIM's closest is `AIAgentAIMind.StopCurrent` (the "Stop All AI" wheel option), which is too broad here: it stops combat, unequips weapons and clears every package override from every mod. `FreeRoam` removes only what AIAgent's own orders add (`ResetPackages` and `StopCurrent` list them): the TravelTo, MoveTo, Follow, Seat, Wait, FollowPlayer, Sandbox, WaitSoft and FollowSoft packages, the vanilla do-nothing package that `InterruptScene` uses, the matching factions, and the move-target linked ref; it clears CHIM's locked and animation-busy flags (otherwise a Wait leaves the NPC refusing new commands), re-evaluates the package, and reports "goes back to their own routine" as an `infoaction`. It leaves AIAgent's Attack package and faction alone. A follower that belongs to a follower framework (CurrentFollowerFaction) stays a follower; only AIAgent's orders end, and the report says so. New dependency in the script: PowerOfThree's Papyrus Extender (`SetLinkedRef`; CHIM already needs it). Unverified: that the DLL fires `CHIM_CommandReceived` for a name it does not know (the same open question as `PlaySong`), and the behaviour in game.
  * **F which commands work in game: cannot be settled from the files; here is the evidence, and a way to settle it.** [verified] CHIM's `CommandManager` (`AIAgentPapyrusFunctions.psc` 689) handles only `AnimationEvent` and `IntCmd`; the built-in commands are implemented as global functions in `AIAgentAIMind.psc` (`Follow`, `StartWait`/`EndWait`, `MoveToTarget`, `TakeASeat`, `SleepInBed`, `SneakToTarget`, `TravelToTarget`, `AttackTarget`, `StartCombat`, `SheatheWeapon`, `LookAt`, `PlayIdle`, `GetIntoConversation`/`EndConversation`, `GiveItemToTarget`, `PickupItemFromWorld`, `CastSpellOnTarget`, `OpenInventory`, `MakeFollower`, `StopCurrent`, ...). Which wire name calls which function is decided inside the closed DLL [unknown]. What the string table can say: names present in it, so the DLL knows them: `Brawl CastSpell CheckInventory ComeCloser DecreaseWalkSpeed EndConversation Follow FollowPlayer GiveGoldTo GiveItemTo GiveItemToPlayer GoToSleep IncreaseWalkSpeed Inspect InspectSurroundings LookAt MakeFollower OpenInventory PickupItem ReadQuestJournal Relax ReturnBackHome SearchMemory SetCurrentTask TakeASeat TravelTo UseSoulGaze WaitHere`. Present only inside longer strings: `Attack MoveTo Talk Training`. Absent: `AttackHunt Drink EndRitualCeremony FreeRoam GetDateTime PlaySong ReadDiaryPage SearchDiary SetBehavior SheatheWeapon StartRitualCeremony StopSong StopWalk Surrender Toast` (`SheatheWeapon` is a Papyrus function; `PlaySong`, `StopSong`, `SetBehavior` and `FreeRoam` are MMK's). Presence in the table is necessary evidence that the DLL dispatches a name, not proof that it works for an arbitrary NPC, and absence does not prove it fails. **To settle it in game**: Falcon queues a `just_say` payload and the game gets it on its next `request` poll, so Ken can send any wire line without Progeny; the PowerShell snippet is in the test steps in the header of `papyrus/MMKSetBehavior.psc`. A test pins that path. Starting with `Lydia|command|Follow@Player`, `WaitHere`, `FreeRoam`, `PlaySong@Lute` would answer most of this list in one session.
  * **G equipment and state flags.** (1) **Is `addnpc` sent again when equipment changes? Unknown.** The June session had 2 `addnpc` events for 2 NPCs (once each as they loaded); there was no equipment change to see. The DLL strings say `Sending addnpc signal for {}@{}` and have an `AddDelayedNPC` queue, which reads as a send when the NPC enters, not on change [inferred]. CHIM's player script reports equipment only for the player (`player_naked` through `setconf`). Falcon's schema lists `updateequipment`, `updateinventory` and `updateskills` as deprecated types; I found no sender for them in CHIM's Papyrus (the DLL could still send them). Treat `ARMED` as true at registration time only. (2) **In-combat**: see C (`infonpc` annotations); also the reference taxonomy says `updatestats` is sent about every 3 s in combat or on a hit [from the HerikaServer reference; zero such events in the June session, so unobserved]. If an NPC's `updatestats` arrived in the last few seconds, it is probably in combat [inferred]. (3) **Weapon drawn and hand-slot items now**: only a poller (or a re-registration) can provide them.
  * **H queue the wire text before TTS, and several frames per input: done and tested.** (1) **TTS no longer delays delivery.** `synthesize_responses` writes only to the diagnostic `soundcache` folder and its results were never used to build the wire text [verified in `falcon/src/tts.py` and `routes.py`], so `_handle_turn_response` now queues the wire text first and starts synthesis as a background task. Turns synthesize one at a time on a lock (xVASynth holds one voice model); a synthesis failure cannot cost a line; shutdown cancels running synthesis. Each utterance used to add one xVASynth call (about 1.4 to 1.9 s, per your 2026-12-05 review) before anything was queued. (2) **Several frames per input are handled** [verified by test, not live]: frames are processed strictly in arrival order; the first non-empty frame releases a held stream and rides it; the rest wait in `_response_queue` and leave one per `request` poll (CHIM does not poll while a stream is held, so they start flowing once it returns). An empty frame releases a held stream too: today an empty frame is Progeny's only way to say "nobody answers", so the rule "empty frames must not release" needs a different end-of-turn signal first (a tick-keyed frame, part of request C). Until then, send no empty frame after real ones. Unknown: how fast CHIM polls, and what the game does when a second line arrives while the first is being spoken. (3) **A bug found while reading this path, fixed**: the stream handler cleared the wake-up event AFTER sending the tick, so a reply that arrived first was wiped and the stream hung until CHIM's HTTP timeout (CHIM does not poll while held). An empty turn comes back in milliseconds, and the timer tick can also ship the input during the 0.25 s `_speech` settle wait. It now clears before the input is pushed. Against the old code, 7 of the 11 held-stream and multi-frame tests fail; the 4 that pass on both (the plain queue-order tests and the reply-arrives-later case) show the queueing itself was already right. (4) `just_say` now CRLF-terminates its line like every other queued line (`parse_event` strips the payload's trailing CRLF, so it had queued a bare last line).
  * **Files changed (Falcon, uncommitted):** `falcon/api/routes.py`, `falcon/src/event_parsers.py`, `falcon/src/tick_accumulator.py`, `papyrus/MMKSetBehavior.psc`, `progeny/src/response_expander.py` (one line), new `tests/test_playerinfo.py` and `tests/test_falcon_delivery.py`, additions to `tests/test_infonpc_parsers.py`. The compiled handler is in `%TEMP%\mmk_pex\MMKSetBehavior.pex`; the copy deployed in the AIAgent mod folder is still the 2026-12-08 build, so neither `FreeRoam` nor anything else new is live until Ken copies it over.
  * **Nothing in this entry has run against the live game.** The delivery tests simulate Progeny's replies and the game's polls; the parsers were run on the real June 9 payloads.
* **2026-12-17 later (Falcon agent, Falcon PC): request C (queue frames, settlement, floor) and the `mmk_scene` poller, built with Ken's go-ahead; NOT committed.** The earlier 2026-12-17 Falcon entry is commit `720a3f6` (local, not pushed). Suite: 1270 passed, 1 known Windows-only failure. Compiled with 0 errors: `papyrus/MMKSetBehavior.psc` (`%TEMP%\mmk_pex\MMKSetBehavior.pex`; the deployed copy is still the 2026-12-08 build). Nothing here has run against the live game; the Papyrus is compile-tested only.
  * **ACTION ITEMS FOR WARP-PROGENY (from the Falcon agent, later 2026-12-17): read this block first.**
    1. **Pull `irad` once Ken has pushed.** A passive store for what is below already exists on your side so nothing logs "Unknown WS frame": `progeny/src/speech_floor.py` (`SpeechFloor`), two branches in the `/ws` handler (`floor`, `settlement`), and `EventAccumulator.scene`. What to DO with them is yours.
    2. **`TickPackage.scene` (new, optional) is the `mmk_scene` data. It is never an event**, so it can never become `shared_events` text and no skip is needed in `ingest`. Falcon stamps its latest poll on every tick with `age_ms` (how old it was when the tick left); it is `None` when no poll arrived in the last 60 s (poller off, game paused, nobody near, or a session reset). `ingest` replaces `EventAccumulator.scene` every tick, so None means "no fresh poll". Fields (`shared/schemas.py`): `player` {x, y, z, yaw, crosshair}, `npcs` [{name, x, y, z, yaw, heading, player_heading, distance, drawn, in_combat, in_scene, follower, right_hand, left_hand}], `radius`, `version`. Names are CHIM's display names, the same as `addnpc` names [inferred; unchecked in game]. Only agents within 3000 units, nearest 12.
    3. **Frame protocol, Progeny to Falcon** (`turn_response`, plus the new `unsolicited`). `TurnResponse.final` (default True, so nothing changes if you ignore it) says whether more frames for the same `tick_id` follow. Falcon releases the game's held input stream for that tick on the FIRST frame that carries a line, or on a `final` frame; an empty frame with `final=False` never releases it. So per-NPC frames work like this: send each NPC's frame with the same `tick_id`, mark every frame `final=False` except the last; if nobody has anything to say, send one empty frame with `final=True` (the old behaviour). Send nothing after the final frame. The stream gets the entry that ANSWERS its tick, ahead of any older queued line; the other frames wait in Falcon's queue for the game's `request` polls, one per poll.
    4. **`unsolicited` frame** (same `TurnResponse` payload, type `unsolicited`): a line nobody asked for. It is queued for the game like any other and tracked by the speech ledger, but it releases no held stream and does not need a `tick_id` that matches anything. While a player's stream is held the game does not poll, so an unsolicited line waits until it returns.
    5. **Falcon to Progeny, two new frames** (both Falcon's ESTIMATE; the game reports nothing about playback). `floor` (`FloorState`: `free`, `since`, `reason`): on every change, and once after each (re)connect. `settlement` (`LineSettlement`: `turn_id`, `agent_id`, `utterance_key`, `status` played, cut_off or never_spoken, `fraction`, `spoken_text` cut at a word boundary, `basis` wav or text, `delivered_at`, `settled_at`): key `(turn_id, agent_id)`. Read the limits under C below before building on them.
    6. **The floor goes busy when the GAME TAKES the line, not when you send the frame.** Between your frame and the game's next `request` poll (or the held stream returning) the floor still reads free while a line sits queued in Falcon. Track your own unsettled lines; do not read "free" as "nothing is waiting". Falcon does not report its queue depth.
    7. **Still yours**: the goal check against affordances, the queue itself (cursors, scheduler, abort), partner stage 2 (geometry is now available in `EventAccumulator.scene`), and `max_tokens` for one-sentence groups.
  * **C per-request release, in detail [verified by tests on simulated frames, not live].** The global wake-up event is gone. A player input's HTTP stream is held by a waiter that is bound to the tick carrying the input BEFORE the tick leaves (`_process_tick`; identity survives pydantic, tested), and only an answer for that tick releases it. Also released: a tick that could not be sent (no link), and every held stream when the link drops (`_handle_disconnect`; before, a dropped link left the game's stream hanging until CHIM's HTTP timeout). Two inputs held at once are released by their own ticks. Not changed: no timeout while the link is up (an LLM turn takes as long as it takes).
  * **C settlement and floor, in detail [heuristic].** `falcon/src/speech_ledger.py`. A hand-over schedules its lines in order, 0.35 s apart, behind anything still scheduled. A line's length is its characters at 14 per second (minimum 0.8 s); once xVASynth has finished it, the real WAV duration replaces that and later lines shift (`basis: "wav"`). Whether the game plays that WAV at all is still unconfirmed (P0), so `wav` is a better guess, not a measurement. The player speaking cuts off the line that is (estimated to be) playing, with `fraction` = elapsed share and `spoken_text` cut accordingly, and marks the later ones `never_spoken` [that the game drops queued lines when the player speaks is an assumption]. A line whose estimated end passes is `played`. Not tracked: canned NPC dialogue (timing unknown, B3), and anything the game does on its own. Falcon loops every 0.2 s; frames sent while the link is down are lost (the floor is re-announced after a reconnect, settlements are not).
  * **mmk_scene poller (Papyrus), compile-tested only.** `AIAgentFunctions.findAllNearbyAgents()` for the candidates (the same call CHIM's own "Stop All AI" uses), sorted nearest first, capped at 12 within 3000 units, every 2 s, sent as `setconf` with the key `mmk_scene` through `AIAgentFunctions.logMessage` (a transport CHIM itself uses; Falcon also accepts a bare `mmk_scene` event type). Payload: `S~1~radius;P~x~y~z~yaw~crosshair;N~name~x~y~z~yaw~heading~playerHeading~distance~flags~rightHand~leftHand;...` (whole units and degrees; flags D drawn, C in combat, S in a scene, F follower). It is quiet when nobody is near (one empty report when the last agent leaves). Starts by itself in a new game and on the first command the quest receives (an existing install never runs `OnInit` again); `SceneWatch@on|off` controls it, and the state is saved. The quest has ONE update timer, so the song state machine and the poller now share it through `ArmTimer` (due times in real-time seconds; a due time far in the future after a load means "due now"). The song logic itself is unchanged apart from that scheduling.
  * **Unknown, to settle in game.** (1) That the DLL passes `setconf` bodies of this length through (the URL carries base64; `addnpc` is about as long, so it should); (2) that `findAllNearbyAgents` returns what its name says and covers enough range; (3) which way `yaw` zero points; (4) that `GetCurrentCrosshairRef` means anything in VR (CHIM's own wheel menus use it); (5) that `GetHeadingAngle` behaves as the vanilla docs say (-180 to 180); (6) that the poll does not cost frames (it is a few dozen Papyrus calls every 2 s). No camera yaw: this Papyrus stack has none. To test: stand near a registered NPC, inject `SceneWatch@on` as the `.psc` header shows, then watch `scene_age_s` on Falcon's `/health` (a few seconds, never None), and walk away from everyone (it climbs; Falcon drops the snapshot at 60 s).
  * **Also in this change**: `/health` now reports `held_streams`, `floor_free` and `scene_age_s`; a session reset (`init`, `wipe`, `playerdied`) clears the scene and the ledger; `progeny_protocol.send_tick` returns whether it was sent; new tests `test_speech_ledger.py`, `test_scene.py`, `test_speech_floor.py`, `test_progeny_protocol.py`, and a rewrite of `test_falcon_delivery.py` for the per-tick model.
* **2026-12-18 (WARP-Progeny, Beelink): synced with Falcon's `720a3f6` and `997d0e7`, NOT committed.** Fast-forwarded `irad` from `9f02ef9` to `997d0e7`. Suite 1315 passed (1271 right after the merge; the Falcon-side Windows-only failure does not occur on Linux). Falcon's action items from the two 2026-12-17 entries, one by one:
  * **Done.** (1) `EventAccumulator.ingest` skips `playerinfo` and `mmk_scene` events (`_DATA_ONLY_TYPES`): they are never routed to an agent, never a fact, never a `shared_events` line, and never reach the prompt. `playerinfo` also sets `player_name` from its parsed `name`, so the name is known even if a tick carried none; `_handle_reset` still does not clear it (the name arrives just before `init`). `mmk_scene` should never arrive as an event (Falcon stamps it on `TickPackage.scene`), so that skip is only a guard. (2) `conversation_partner` has `split_annotations`, which removes the six DLL annotations (`busy`, `dead`, `far away`, `hostile`, `in combat`, `LOOKING AT`, the same set Falcon strips) from a name, including stacked ones (`Bear (hostile) (far away)`). `parse_beings` and `parse_participants` use it in their raw-string fallback, so a hostile Bear in the list or a partner marked `(busy) (far away)` is read correctly even if Falcon sent no parsed data. Status annotations other than `far away` are used too: see the status bullets below. (3) Falcon's one-line `RecursionError` fix in `response_expander._try_strict_parse` came with the merge. (4) `tests/test_infonpc_parsers.py::test_raw_suffix_would_not_match_without_the_parser` pinned the old limitation (a raw `Bryst (far away)` kept its suffix) and was rewritten to say the fallback now cleans it. New tests: annotation handling (parsed, raw, stacked, all six, no trailing comma, names with other parentheses), a hostile Bear next to the NPCs not releasing the partner, and `playerinfo` and `mmk_scene` never becoming a fact, a world event or an agent event.
  * **Already in place on this side, checked and left as is.** `TickPackage.player_name` kept per tick and never an agent; `EventAccumulator.scene` replaced every tick (None means no fresh poll) and cleared on reset; `progeny/src/speech_floor.py` plus the `floor` and `settlement` branches in `/ws`; `TurnResponse.final` defaults to True. Progeny still sends ONE `turn_response` per turn with `final=True`, and never an empty frame after real ones, so Falcon's rule (a trailing empty frame would release the next input's stream early) cannot be hit.
  * **Status handling (Ken, 2026-12-18; built; `tests/test_infonpc_status.py`).** (1) **Dead leave the active agent list.** A being the game lists as `(dead)` is removed from `active_npc_ids` for everything downstream (turns, scheduling, `present_npcs`, the fact pool's knowers, earshot) and a dead conversation partner is released. The mark is remembered across ticks (a body that drops out of range stays dead) and cleared only by a later list that shows the name without the mark, or by a session reset; two of one name (creatures) count as dead only when every one is. The tick that first carries the mark still gives that NPC the fact-pool bits of the tick's earlier events: the removal applies from the next tick on (one tick of lag, in the fact pool only). (2) **Combat and hostile are in the prompt.** `EventAccumulator.situation()` returns `in_combat` (anyone listed `(in combat)`, plus any NPC the scene poll flags in combat) and `hostile` (anyone listed `(hostile)`, a repeated name as `Bear x2`; the dead are never listed, far-away hostiles are kept), and the turn context carries it to `group_context.combat`, in the tick-fresh layer so the stable layer stays byte-identical for prefix reuse. Every NPC in the scene sees it, not only the fighters, and the system prompt says what the field means and leaves the reaction to the agent. It is the game's own flags, nothing inferred. (3) **`infonpc` is now data, not a line of text.** It used to fall through to the shared events and the fact pool, so the raw `(beings in range:...)` string (every few seconds, and in the June session with a hostile Bear in 118 of 135 lists) became `shared_events` text and a shared "event" fact. It is read for earshot, dead and situation and then dropped. `parse_being_list` (with `Being`: name, far away, status) is the single reader; `parse_beings` is built on it. Not done: `IN_COMBAT` in the affordance properties (`PlaySong` is already forbidden in combat, and the flag now has data to come from), and `busy` and `LOOKING AT` are read but nothing uses them.
  * **The speech floor and a dropped link, checked against Falcon's code.** [verified in `falcon/src/speech_ledger.py`, `falcon/api/routes.py` and `falcon/src/progeny_protocol.py`] (a) After a reconnect Falcon announces the floor again, so a state Progeny holds from before the drop is replaced within about 0.2 s of the link coming back; frames sent while the link is down are dropped and not retried, which loses floor changes (covered by the re-announce) and SETTLEMENTS (not covered). (b) `_handle_disconnect` releases held player streams but does not touch the ledger, which keeps estimating lines the game may still be speaking. (c) **A gap on Falcon's side:** `SpeechLedger.reset()` (run on `init`, `wipe` and `playerdied`) sets the floor free and throws away the pending lines and any unsent output, but it sends NO floor frame and NO settlements. After a session reset Progeny keeps believing the floor is taken, and its lines never settle. (d) `SpeechFloor.reset()` exists on this side and nothing calls it. Handling (the first two parts are built, 2026-12-18; the unsettled-line tracker is not): Progeny treats the floor as UNKNOWN, not free, while the link is down and until the first `floor` frame after a (re)connect; it calls `SpeechFloor.reset()` on its own `init`, `wipe` and `playerdied`; its queue keeps its own list of unsettled lines and, when one has no settlement by its estimated end plus a margin, or the link dropped meanwhile, records its fate as unknown (not played, not cut off: not heard by anyone). Request I for the Falcon agent: make `SpeechLedger.reset()` emit a floor-free change and `never_spoken` settlements for the lines it drops.
  * **Built: the link-aware floor (Ken: go, 2026-12-18; `tests/test_speech_floor.py`).** `SpeechFloor` now has `link_up`, `known` and `can_speak` (link up AND Falcon has reported since the connect AND the report says free). `free` keeps the last report as a record and is never read as permission. `ws_channel` calls `connected()` on accept (state unknown until Falcon announces) and `disconnected()` in a `finally` (any way the loop ends), which withdraws permission and does not set the floor to free. `_ingest_inner` calls `reset()` on `init`, `wipe` and `playerdied` (the types on which Falcon clears its ledger without a frame): free, settlements forgotten, and known only if the link is up. Nothing consumes `can_speak` yet; the queue will. Settlement-driven recording followed the same day (next bullets); the repeat test on the real model is next.
  * **Decisions (Ken, 2026-12-18).** (1) **Combat: information, not control.** An NPC is told who is fighting and what is hostile, every turn and never trimmed under urgency (`group_context.combat` is in the tick-fresh layer and is not urgency-gated), and it decides what to do. No combat override, no forced reaction, no special fast path; an NPC that dithers while a hostile is in range pays for it in game and may learn from that. The queue plan's "combat events jump the queue" is therefore dropped as a rule: curvature and snap already raise an NPC's salience, and that is the only route. (2) **Interrupted speech: risk repeating, not silence.** When a line is cut off or its fate is unknown, the cost of the NPC saying it again is accepted and the cost of it never being said is not. So a line that was never spoken, or whose fate is unknown (settlement lost, link dropped, session reset), is NOT recorded as something the NPC said; a cut-off line is recorded only as far as it was spoken. Ken's expectation is that the NPC then repeats itself at the next chance; that is a hypothesis, not yet tested on the real model (the code did the opposite until the build in the next bullet).
  * **Built: settlement-driven recording (Ken: go, 2026-12-18; `progeny/src/line_ledger.py`, `routes._commit_lines`; `tests/test_line_ledger.py`, `tests/test_settled_recording.py`).** Before this, every utterance was remembered the moment it was generated (dialogue history, shared timeline, the Qdrant `response` memory, the introduction hearsay), whatever happened to it in the game [verified in the old `_ingest_inner`]. Now, when Falcon is reporting (WebSocket up AND the floor announced since the connect), a generated line is only REGISTERED in a ledger under `(turn_id, agent_id)` (the turn's `turn_id` is now set by Progeny and is the one Falcon uses in its settlement; the line still goes to Falcon inline, with no Qdrant key) and is remembered when Falcon settles it: `played` whole (from what the NPC meant, not Falcon's estimate), `cut_off` only as far as `spoken_text`, `never_spoken` and `unknown` not at all. "Remembered" = the speaker's dialogue history and the shared timeline (with the felt vector captured when it spoke), the Qdrant memory (written at commit, stamped with the turn's game time) and the introduction hearsay. The NPC's emotional adoption of its own words (`process_outbound`) and its harmonics still follow what it MEANT to say: that is its interior, not what the room heard. Commits happen under the pipeline lock, in the order the lines were said, and stop at the first line still pending. When: every data tick commits what has settled (and gives up lines long past their estimated end, 30 s of grace, `DEFAULT_STALE_GRACE_SECONDS` in the ledger); a TURN first waits up to `MMK_SETTLE_WAIT_SECONDS` (default 0.6 s) for the settlements of lines still pending (the race above: the player speaking cuts a line off, Falcon reports it on its next 0.2 s poll, and the tick can arrive first), does not wait at all if the link is down, and then treats anything still pending as unknown; the commit happens before the player's words are recorded, so the history keeps the order things were said. A session reset (`init`, `wipe`, `playerdied`) drops every pending and settled-but-uncommitted line: the buffers it would be written into are cleared and the new session must not inherit them. A late settlement for a line already given up on is ignored. Without a settlement source (no link, or an old Falcon that never announces the floor) nothing is deferred and lines are remembered at once, with their Qdrant key, as before: there is no one to settle them.
  * **Limits.** A line that Falcon has queued but the game has not yet polled has no settlement at all (Falcon's ledger only knows a line once the game takes it), so if the player speaks first it is unknown here and may still be handed to the game later: the NPC can say it twice [inference from Falcon's code; a Falcon-side question, not tested]. `cut_off` and `never_spoken` are Falcon's estimates (WAV duration or characters at 14 per second, and the assumption that the game drops queued lines when the player speaks). A cut-off NPC is told through its private note (next bullets); a line never spoken, or of unknown fate, leaves nothing and the NPC moves on.
  * **Measured: does an NPC repeat a line that is not in its memory? [measured, 2026-12-18, Qwen3.6, 8 samples per arm, `~/bench/prefix/repeat_check.py`, results `R-repeat` and `R2-repeat`].** Scene: Hulda, tier 0, addressee; the player asked "anything I should know before I leave Whiterun?", Hulda meant to say a two-sentence answer with three facts (bandits on the road to Rorikstead; keep your sword close; Mikael wants a lute string), and the player then says "ok". Only Hulda's memory of her own line differs between the arms. A played (whole line in memory): 0 of 8 replies mention Rorikstead or the lute string (control). B unknown (nothing in memory): 0 of 8 mention any of the three facts. C cut off (memory holds only "Aye. Bandits have been robbing travelers on the road"): 0 of 8. D the same with a trailing em dash: 0 of 8. So **the bare version does not repeat**: the NPC treats "ok" as an acknowledgement ("Good. Safe travels, then.") or moves on to the drink order, and invents new advice rather than re-saying the old, because nothing in its context carries what it meant to say. The assumption "it will repeat itself" is not supported for an LLM-invented line: the content is lost with the memory. (For grounded content, such as a quest hint, the NPC regenerates it from the same grounding, not from remembering that it spoke.) Exploratory arms with a note of what was left unsaid: E (cut-off entry with `interrupted: true` and `unsaid` = the rest of the line): 3 of 8 replies resumed the line almost verbatim ("...to Rorikstead, so keep your sword close. And Mikael is hunting for a rare lute string..."), Rorikstead in 3, lute string in 2. F (never spoken: empty entry with `interrupted: true` and `unsaid` = the whole line): 1 of 8 mentioned Rorikstead, none the lute string, so that shape is weak. **Limits:** one scenario, one player line, 8 samples (a 3 of 8 against 0 of 8 is suggestive, not established); Falcon's Qdrant was unreachable from the Beelink during the runs (`read_profile failed` for all three NPCs), so NO identity clauses were in the prompts, which is not the production prompt; the `interrupted` and `unsaid` keys are an invented shape for the experiment and are not built.
  * **Measured again with identity clauses (Falcon's Qdrant was back; `R3-repeat-identity`, 12 samples per arm, kernels loaded for Hulda, Lydia and Mikael, so this is the production prompt shape).** Same result. A played, C cut off, D cut off with a dash: 0 of 12 mention Rorikstead or the lute string. B unknown: 0 of 12 (and 3 of 12 replies were silent, against none in A, C and D). E (cut-off entry with `interrupted` and `unsaid`): Rorikstead 2 of 12, lute string 2 of 12, two of them resuming the line almost verbatim ("...to Rorikstead, so keep your sword close. And Mikael is hunting for a rare lute string..."). F (never spoken, whole line as `unsaid`): the lute string once in 12 ("if you change your mind about that lute string..."), Rorikstead never. Pooled over both runs with the bare memory (arms B, C, D): 0 of 60 replies repeated an unsaid fact. Pooled E: 5 of 20 resumed or mentioned the unsaid part; pooled F: 2 of 20. Conclusion [measured, one scenario]: omitting an interrupted line from memory does not make the NPC say it again; a note of what was left unsaid brings it back about a quarter of the time when the line was cut off, and rarely when it was never spoken. The cut-off note was built the same day (next bullet).
  * **Built: the private note of what a cut-off line left unsaid (Ken: keep it simple, 2026-12-18; `OwnLine.unsaid`, `record_agent_output(unsaid=)`, `routes._commit_lines`).** When Falcon settles a line as `cut_off`, the speaker's own dialogue-history entry is the spoken part followed by an em dash (`CUT_OFF_MARK`), marked `interrupted: true`, with `unsaid` = the rest of the intended text (Falcon's spoken part is a prefix of it; if it is not, there is no note). The shared timeline gets the spoken part and the dash only, because everyone heard it stop; the Qdrant memory and the introduction hearsay get the plain spoken words. Nobody else sees `unsaid`: it is in the speaker's own block only (tested with two NPCs), and it ages out with the entry when the verbatim window slides (compression keeps only the content). Lines that were never spoken, or whose fate is unknown, leave nothing and the NPC moves on. The system prompt says what the two fields mean and leaves the choice to the NPC (pick it up again, change it, or let it go). An NPC is never told to resume. Because the history is trimmed from the front under urgency (crisis means tactical focus), the entry can drop out of a high-urgency prompt.
  * **Measured with the shipped shape (`R4-shipped-note`, 12 samples per arm, identity clauses loaded, production system prompt including the new explanation).** A played (control): 0 of 12 mention Rorikstead or the lute string. E cut off with the note: Rorikstead in 4 of 12, lute string in 5 of 12; three replies resumed the line almost word for word, three more worked it in ("if you change your mind about that lute string...", "if you see Mikael looking mournful..."), and the rest moved on to the drink order. That is more than the 2 of 12 without the explanation sentence in the prompt (`R3-repeat-identity`). One scenario, one player line; the NPC's choice is the point, so the rate is a description, not a target.
  * **Deliberately not changed.** The floor store is not reset when the WebSocket drops: resetting to free would claim the floor is clear while Falcon's ledger may still have a line playing, and Falcon's own test expects the last state to persist (see the floor bullet above for what to do instead). `scene` feeds only `situation()` so far: partner stage 2, `ARMED` and `IN_SCENE` can take their data from it later.
  * **What this changes in the handoff list (2026-12-17 HANDOFF, "Next").** Item 3 (the `mmk_scene` contract and the skip in `ingest`) is settled by Falcon's entry: the data is `TickPackage.scene`, the contract is under the Falcon entry above, and no skip was needed for it. Item 5 (queue Phase 2 and 3): every Falcon prerequisite now exists in the code (per-tick release, `final` frames, the `unsolicited` frame, the floor and settlement frames, TTS off the delivery path); what is left is Progeny's queue (cursors, scheduler, abort on player speech, holding a finished line until the floor is free, tracking its own unsettled lines because the floor goes busy only when the game takes a line). Item 4 (partner stage 2) has its data (`scene`: positions, yaw, `player_heading`, distance, crosshair target) once the poller runs in game. Items 1, 2, 6 and 7 are unchanged.
  * **Evidence limits.** Everything on the Falcon side was tested against simulated frames and the June 9 payloads, not the live game: the Papyrus poller and the `FreeRoam` handler are compile-tested only and not deployed, whether the DLL passes the long `mmk_scene` `setconf` through and where yaw zero points are unknown, and the settlement estimate assumes the game plays the WAV (P0, unconfirmed) and drops queued lines when the player speaks (an assumption).
* **HANDOFF 2026-12-18 (WARP-Progeny, Beelink): read this first when picking Progeny up; the next piece of work is queue Phase 2.**
  * **State.** Branch `irad`, committed locally on top of Falcon's `997d0e7` (not pushed: fetch and merge Falcon's commits first, then push over SSH). Suite: `cd ~/many-mind-kernel && ~/mmk-venv/bin/python -m pytest -q --no-header -p no:cacheprovider 2>&1 | grep -E "passed|failed|FAILED"` (1383 passed). Nothing in Progeny has run against the live game; `launch-progeny.sh` has never been run for real. Real-model checks need Falcon's Qdrant up (`curl http://Falcon.kenos.one:6433/readyz` must print 200, else the harness loads no identity clauses and says so).
  * **What changed since the 2026-12-17 handoff** (each is spelled out in the bullets above under the 2026-12-18 headings): synced with Falcon (`playerinfo` and `mmk_scene` are data-only events, `TickPackage.scene` and `player_name` are stored, `floor` and `settlement` frames reach a passive store); `infonpc` status is used (the dead leave the active agent list, `group_context.combat` carries who is in combat and what is hostile, `infonpc` is no longer a shared-event line or a fact); the speech floor is link-aware (`SpeechFloor.can_speak`, reset on `init`, `wipe` and `playerdied`); NPC lines are remembered only as far as Falcon says they were spoken (`progeny/src/line_ledger.py`, `routes._commit_lines`); a cut-off line leaves its speaker a private `unsaid` note.
  * **Ken's decisions to keep (2026-12-18).** Combat is information, not control: the NPC is told who is fighting and what is hostile, never forced to react, and the queue plan's "combat events jump the queue" is dropped (curvature and snap carry salience). Interrupted speech risks repeating, not silence: a line never spoken or of unknown fate is not remembered as said; a cut-off line is remembered only as far as it was spoken, plus a private note of the rest; no one else sees the note, and the NPC may resume, change or drop it. Dead NPCs are removed from the active list. Earlier rules still stand (see the 2026-12-17 handoff): never commit or push unless asked, whitelist not blacklist for NPC actions, emergence over control, label evidence verified, measured, estimated or hypothesis, commit trailer `Co-Authored-By: Warp <agent@warp.dev>`.
  * **Phase 2 and 3 of the queue: what Falcon already provides** (all tested on simulated frames, none live): `TurnResponse.final` (default True; `False` on every frame but the last of one tick, send one empty `final=True` frame only if nobody speaks, never an empty frame after real ones); the `unsolicited` frame type for a line nobody asked for (queued, never releases a held input stream, waits while the game's stream is held); `floor` and `settlement` frames (Falcon's ESTIMATE, not game data: the floor goes busy when the GAME takes a line, not when a frame is sent); TTS off the delivery path; per-tick release of held streams; `TickPackage.scene` (positions, headings, drawn, in-combat, crosshair) for partner stage 2. The Warp plan is "One-NPC-at-a-time queue for Progeny turns, with output-shape fixes" (id `84a1860e-1093-4550-8af3-bc5d8a17b15d`; read it with `read_plans`).
  * **Phase 2 and 3: what Progeny already has to build on.** `SpeechFloor.can_speak` (link up AND floor announced AND free) is the gate for any unsolicited line, and nothing reads it yet. `LineLedger` already registers a line under `(turn_id, agent_id)`; an unsolicited frame must carry its own `turn_id` and register its lines the same way so settlements find them. `routes._commit_lines(wait=...)` commits settled lines under `_pipeline_lock`, and a turn waits up to `MMK_SETTLE_WAIT_SECONDS` (0.6 s) for pending settlements; a queue worker that fires NPCs one at a time must do the same before it builds any prompt, and must keep state changes under the lock. The scheduler (`agent_scheduler.py`) still includes a Tier 2 NPC every 4th turn and a Tier 3 NPC every 16th; salience (curvature, snap, staleness) is the plan's ordering. NPC-initiated speech, NPC-to-NPC single sentences and the idle-turn prompt (no `player_input`, silence as the default; in the 2026-12-08 test all four NPCs spoke when told nothing) are Phase 3 and need that prompt framing measured first.
  * **Still open.** Falcon request I: `SpeechLedger.reset()` should emit a floor-free change and `never_spoken` settlements for the lines it drops (Progeny covers it on its own side). Falcon requests E (the `FreeRoam` handler, compiled, not deployed), F (which commands work in game), G (equipment and state flags) and the in-game `PlaySong` test are unchanged. A line Falcon has queued but the game has not polled has no settlement (the NPC could say it twice). `IN_COMBAT` and `IN_SCENE` are still never set in the affordance properties although `situation()` and `scene` now carry the data. Partner stage 2 (geometry) has its data (`EventAccumulator.scene`) but is not built. The goal check against affordances (read `goal_lifecycle.py` first) is not built. `keep_prior` compares `game_ts` only (low priority). `record_player_input` and the unresolved-addressee fallback still read the long-lived `_speech_earshot`.
  * **Measuring on the real model.** Harness outside the repo in `~/bench/prefix`; run `cd ~/bench/prefix && SCRIPT=/home/ken/bench/prefix/<script>.py ./run_prefix.sh <label> --chat-template-kwargs '{"enable_thinking":false}'` (it starts and stops llama-server on :8090). `repeat_check.py` is the interrupted-line check (env `REPEAT_N` samples per arm, `REPEAT_ARMS` letters to run). `affordance_check.py` is the six-line tavern scene. The older scripts (`show_replies.py`, `serenade_check.py`, `phase1_check.py`) predate several prompt changes.
  * **Evidence limits.** Everything about Falcon's side was tested on simulated frames and the June 9 payloads; none of Progeny's new behaviour has been seen in the game. The settlement estimate assumes the game plays the WAV (P0, unconfirmed) and drops queued lines when the player speaks (an assumption). Real-model numbers are single scenarios with 8 to 12 samples per arm.

* **2026-12-18 (WARP-Progeny, Beelink, later): queue Phase 2, step A built, NOT committed.** Plan: "One-NPC-at-a-time queue for Progeny turns, with output-shape fixes" (id `84a1860e-1093-4550-8af3-bc5d8a17b15d`). Step A is the delivery shape: one NPC at a time, one frame per NPC, the pipeline lock free during generation. Step B (abort on player speech, the salience-times-staleness scorer, dropping the tier cadence filter) is NOT started. Read the "HANDOFF 2026-12-18" bullet above for the rest of the state.
  * **What changed (`progeny/api/routes.py`).** `/ingest` (HTTP) is a one-argument route over `ingest_tick(package, emit=None)`, which is what the WebSocket handler calls. Three phases. (1) `_accept_tick`, under `_pipeline_lock`: accumulate, session resets, goodnight, data-only ack; every tick goes through it and it is quick. (2) `_prepare_round`, under `_round_lock` then `_pipeline_lock`: the old preamble (commit settled lines, record the player's words, emotional processing, recognition, RAW writes, goal priming, scheduling, retrieval, the addressee), returning a `_Round`. (3) `_fire_round`, under `_round_lock`: the dispatch groups fire one after another, the one holding the addressee first and the rest in plan order (nobody is skipped). For each group: under the lock, commit what Falcon settled meanwhile and build the prompt (`_build_group_messages`); with the lock FREE, call the model (`_generate_group`); under the lock again, apply the result (`_apply_group`: certainty, registering or recording the line, scheduler, `SetCurrentTask`, disclosures, outbound emotion, LLM harmonics, arc compression, event log). `_finish_round` slides the memory windows and checkpoints once at the END of the round, not after each NPC, because sliding re-compresses the shared history that is part of the stable prompt layer, and that layer has to stay byte-identical across the round for prefix reuse. `_run_group` keeps its signature (a test calls it) and is now build plus generate. `_aggregate_timings` sums wall times, since groups no longer overlap. `_round_lock` keeps two player rounds from interleaving: a second player line waits for the round in flight (there is no abort yet). Data ticks never take it.
  * **Frames to Falcon.** Over `/ws` each group's result is sent as a `turn_response` frame the moment it is applied, with the round's one `turn_id` (so Falcon's `(turn_id, agent_id)` settlements still match) and `final=True` only on the LAST group's frame. A group with nothing to deliver (no line, no command, no dial change; `_has_output`) sends no frame. If the whole round had nothing, ONE empty `final=True` frame is sent. No empty frame is ever sent after real ones. [verified in `falcon/api/routes.py::_accept_turn`, 2026-12-18] Falcon releases the held input when a frame has any response or is `final`, and nothing else reads `final`, so a real frame releases the stream whatever its flag says; the empty `final` frame is only ever needed to release a stream when nobody speaks. A silent addressee therefore leaves the stream held until the first bystander who speaks or the end of the round (the same wait as before, no worse). A frame sink that raises (the link dropped) is dropped for the rest of the round and the round still finishes its bookkeeping. Over HTTP the round runs to completion and returns every response merged, the addressee first, as before.
  * **Results.** Suite 1405 passed (1383 before). New: `tests/test_round_delivery.py` (22 tests: order and `final` flags, one at a time, a frame leaves before the next NPC is asked, the second NPC's prompt has the first's line when lines are remembered at once, the frame contract cases, the lock not held across a generation, a data tick acked while an NPC generates, a second player line waiting, a failing sink, the round's shared `turn_id`, and three end-to-end tests through `/ws`, which had no tests). One existing test changed: `test_goodnight_runs_reconsolidation` called the removed private `_ingest_inner` and now calls `ingest_tick`. Not run against the real model or the game, so none of the latency figures in the plan are re-measured yet.
  * **Where this differs from the plan, on purpose.** (a) The plan's per-NPC cursors are not built in step A: a round always runs to completion, so `flush_turn` still hands one snapshot to the whole round. They only matter once a round can be aborted. The proposal for step B is to put the unfired NPCs' snapshot events (and the shared world and session events) back at the front of the live buffers on abort, which keeps `flush_turn` as it is and loses nothing; say so if you want true per-NPC sequence cursors instead. (b) The firing order still comes from `plan_dispatch`. With every position `None` all NPCs are Tier 0 and fire solo, but a lower-tier batch would still be one call, and the harmonic cadence filter (Tier 2 every 4th turn, Tier 3 every 16th) still decides who is in the round at all. The plan's "every NPC is always eligible" needs the scorer, so both change in step B.
  * **Known limits, labelled.** [verified by test] While Falcon is reporting, a line is only INTENDED until settled, so the NPC fired second does NOT see the first one's line in its prompt: it generates without knowing what the addressee is saying. The old gather had the same blind spot, so this is not a regression. [hypothesis, not tested] A bystander that cannot see the addressee's reply will sometimes repeat or contradict it. A cheap fix that keeps Ken's "only what was spoken is memory" rule would be a transient field in the tick-fresh layer of the next prompt ("saying now: ..."), not written to any memory; not built, say if you want it. [verified by test] Under crisis (urgency at or above 0.5) the prompt drops `shared_recent` on purpose, and the first emotional update from an empty buffer reads as a spike, so the test pins urgency to calm. [inferred from the code] The first frame's latency is now the preamble plus the addressee's generation only; the bystanders no longer delay it. The preamble itself (retrieval for every NPC, goal priming, RAW writes) is still inside the round before the addressee fires; moving the per-NPC retrieval after the addressee is a measured-first candidate for step B.

* **2026-12-18 (WARP-Progeny, Beelink, later still): queue Phase 2, step B built, NOT committed.** Decisions (Ken, 2026-12-18): one policy replaces the tier cadence filter; a player round fires the addressee first, then the next 2 by priority (3 in all); the player speaking aborts the round in flight; combat gets no override. Step A is the entry above. Not started: the wake-on-change watcher and the idle batches (below).
  * **The policy (`progeny/src/round_policy.py`, `tests/test_round_policy.py`).** `priority = proximity * (0.25 + salience + staleness) + 0.5 * has_task`. Proximity is `1 / (1 + distance / 300)` with the distance from Falcon's scene poll (`EventAccumulator.distance_to_player`), else 0.15 when the game lists the NPC "(far away)", else a neutral 0.5 for everyone (so distance does not choose when nothing is known). Salience is `(curvature + |snap|) / 0.5`, at most 1. Staleness is the silence since the NPC last fired divided by 60 s and is NOT capped, so a far, quiet NPC is never starved (tested: a distant NPC is chosen within a few rounds against two near ones). An NPC that never fired starts at staleness 1.0, so a newcomer gets an early turn. `choose(signals, addressee, size)` returns the addressee first, then the best of the rest; `size` counts the addressee, and with nobody in particular addressed the best three fire. Ties keep the roster order. Settings: `MMK_ROUND_SIZE` (3; 0 = no cap), `MMK_PROXIMITY_SCALE` (300 game units, about 4 m), `MMK_STALENESS_SECONDS` (60). Every constant is an ESTIMATE to tune in the game; none has been measured. `FireLog` holds the last-fired times in memory and is reset on `init`, `wipe` and `playerdied`.
  * **The cadence filter is off for rounds.** `AgentScheduler.schedule(..., apply_cadence=False)` returns every present NPC with its tier and no per-prompt cap; the round passes it. The default (`True`) still filters, for the scheduler's own tests. The tier now only sets how detailed an NPC's prompt block is. Positions are still `None` everywhere (the tier distances are 5, 20 and 50 "approximate meters" while the scene poll reports game units, about 70 to the meter, so wiring the poll into the tiers needs the thresholds converted first; not done), so every NPC is still Tier 0 in practice.
  * **A round that fires only a few NPCs must not lose what the others missed.** `flush_turn` clears every NPC's event buffer when the player speaks, so an NPC left out of the round would never have seen those events. `AgentBuffer.carry` keeps them: after a round (finished or aborted) `settle_carry` gives each NPC that did NOT fire its snapshot events appended to its carry (newest 20 kept, `CARRY_MAX`), and clears the carry of those that fired. The prompt's `recent_events` read the carry and the fresh events together (`AgentBuffer.unread()`). The fresh `events` keep their old meaning (each is processed once for emotions and memory writes), so nothing is processed twice. `refresh_carry` re-reads the live carry when a round starts, because the next player line's snapshot is taken while the previous round may still be finishing. This is the plan's "cursor" in a simpler form (my proposal in the step A entry); world and session events are NOT carried, because they also become facts in the fact pool that every present NPC knows. Retrieval, goal priming and the RAW memory writes still run for EVERY present NPC each round, so a waiting NPC still remembers; only the prompts are limited.
  * **Abort on player speech.** `ingest_tick` calls `_abort_active_round()` as soon as a tick carrying player input is accepted. The model call runs as its own task, so the abort cancels exactly it. [verified by test with the real `llm_client.generate` and a local socket server] cancelling the call closes the TCP connection to the model server. [from the 2026-12-05 measurement, not re-run] llama-server then frees the slot in about 57 ms. The aborted round: asks nobody else; drops a result that completes in the same instant; records nothing for the cancelled NPC (no line, no emotions, no fire-log mark); keeps a frame it already sent; sends the one empty `final` frame if it sent none, so Falcon releases the held input; settles the carry. The new round then starts under `_round_lock` once the old one has wound down. Data ticks never abort. [verified by test] The same holds over HTTP: the first request returns what it had (`model_used` "none" if nothing).
  * **Results.** Suite 1449 passed (1405 at step A), three runs in a row. New: `tests/test_round_policy.py`, `tests/test_round_abort.py` (the cap with a scene, a size change, no cap, the left-out NPC eventually chosen, the carry shown once and capped, abort cases, a session reset), and a root `conftest.py` that resets the fire log between tests (the ranking depends on who fired earlier). Test changes: `test_ingest_integration.py` now starts each test with a fresh emotional state (an NPC with history ranked ahead of a new one and changed the firing order), and the step A test "a second player line waits for the round in flight" became "never overlaps the round it aborts".
  * **Behaviour to expect, and limits.** [by design] With 4 or more NPCs present, only 3 answer a player line, and a bystander that is far or quiet may go many lines without answering; it still hears the player's words (they are recorded in every NPC's history) and sees its own events once it fires. [verified by test] A group address with nobody addressed fires the best three. [inferred] An NPC that was cut off by an abort has an unanswered input in its history until it fires again; the aborted line is gone for the player too, since the new line supersedes it. [not tested on the real model] The real cost of an abort (the 57 ms figure is a measurement from another harness) and whether 3 per round feels right in a crowd.
  * **Next, in order (Ken, 2026-12-18).** (1) The wake-on-change watcher: a cheap deterministic diff in the accept phase over `situation()` (a name newly hostile or in combat, a count rising, a death), presence changes, scene flags and a curvature/snap crossing. It is edge-triggered and sets the baseline on the first `infonpc` after a reset so loading into a scene with a bear already there wakes nobody; `group_context.combat` stays as the standing status in every prompt. (2) The idle-prompt measurement on the real model (no `player_input`, silence as the default; in the 2026-12-08 test all four NPCs spoke when told nothing). (3) The idle worker: after a short pause with no player line, re-score and run the next 3 one at a time, delivered as `unsolicited` frames only when `SpeechFloor.can_speak`, aborted by the player's next line. Open for Ken: which events beyond combat count as wakes, the pause length (about 3 s suggested), the cooldown between idle batches (about 10 s suggested), and whether a slow heartbeat (about 60 s) should exist.

* **2026-12-18 (WARP-Progeny, Beelink, later still): the player's words are remembered by everyone who heard them; NOT committed.** Decisions (Ken, 2026-12-18): goal priming happens before NPC selection because it moves the choice; the memory writes stay as they are; the player's line is added to the memory of every NPC in hearing range whether or not that NPC answers, so retrieval can return it later; an idle prompt will use the wake event plus the user lines and whatever memories are already in the prompt history, with no fresh retrieval.
  * **Priming before selection** was already the order in `_prepare_round` (priming, then the cadence-free roster, then `round_policy.choose`); `tests/test_player_memory.py::TestGoalPrimingComesBeforeSelection` pins it.
  * **Who heard (`EventAccumulator.hearers_of_player`).** The union of: the NPC the player faced and the `companions` of the player's own `_speech` (the DLL's list of who was near), and everyone the latest `infonpc` lists in range and not far away. The dead are not active, so they never hear. With neither source (a typed line, or no `infonpc` yet) everyone present is taken to have heard, as before. An NPC's canned `_speech` is not the player's speech and contributes nothing. [inferred] That "in range and not far away" means within earshot is still an inference, as is that the DLL's companions list is a hearing list; the threshold behind "far away" is above 332 units and otherwise unknown.
  * **What each hearer gets.** (1) A dialogue-history entry, now from this turn's hearing set instead of the long-lived `_speech_earshot` (`record_player_input(hearers=, addressing_context=)`): the NPC the player faced gets the plain line, other hearers get `Player [to X]: ...`, and with no `_speech` everyone present gets it plainly. This closes the open item about `record_player_input` reading a stale earshot context, for the history; the unresolved-addressee fallback in `build_prompt` still reads it. (2) A Qdrant memory (`routes._remember_player_line`, event type `player_speech`), written for EVERY hearer even when a round of three never fires them. Text: `Ken said to Lydia: ...` (the speaker is the game's player name; `to X` only when the game says who was faced). Emotional key: that NPC's own deviation from baseline after the line landed (the second-thought rule used for every memory). Payload `referents` = the speaker and the hearers, which feeds retrieval's referent boost (nothing set it before). A write that fails is logged and skipped.
  * **A related fix, because a clean memory needed it.** A `_speech` event used to be stored as `event.raw_data`, which is the JSON envelope the game sent (audio path, companions, distance) [verified in the RAW write pass before this change]. It is now stored as the line (`Lydia said to Ken: ...`; no `to` when the listener is the player). The PLAYER's own `_speech` is skipped there, because `player_speech` covers it once per hearer; before this change only the addressee got a memory of what the player said, as that JSON, and a typed line left no memory at all.
  * **Retrieval is unchanged.** It still runs for every present NPC each player round and is consumed one tick later. For an NPC that is not chosen it is computed and thrown away unless the NPC fires the very next round; the new `player_speech` memories are what give it something to return later. Two follow-ups, neither done: retrieve only for the NPCs the next round is likely to choose, or after the first frame is out (it is under the pipeline lock before the addressee fires, which is first-frame latency); and idle rounds skip retrieval entirely.
  * **Results.** Suite 1466 passed (1449 before), twice in a row. New: `tests/test_player_memory.py` (17 tests: the hearing set in six situations, the history, the memories including NPCs that never answer, far-away and out-of-range NPCs left out, the text and referents, no double write for the addressee, a canned line stored as the line, and the priming order). Not run against Qdrant or the game.
  * **Limits.** A memory per hearer per player line is a lot of writes in a crowd (5 NPCs = 5 embeddings of the same sentence, one after another under the pipeline lock); the text is identical, so the embedding could be computed once and reused, not done. The memory of a line an NPC heard but whose speaker was cut off by an abort is still written (the player said it; the NPC heard it).

* **2026-12-18 (WARP-Progeny, Beelink, later still): retrieval could not read the memories the wrapper writes (fixed), and retrieval is batched; NOT committed.** The work before this is commit `31dea51` (queue Phase 2 steps A and B, the round policy, abort, hearers' memories). This entry supersedes "Retrieval is unchanged" in the entry just above it.
  * **The bug [measured, on payloads of both shapes; not run against a populated Qdrant].** Two writers feed `skyrim_npc_memories` and they name the same things differently: `MemoryWriter` stores `content` and `game_ts`; `mindcore.qdrant_wrapper.ingest` (the RAW pass, NPC utterances, and the player-line memories) stores `text` and `session_ts`. Retrieval read only `content` and `game_ts`, so every wrapper-written point came back with an EMPTY text and no time (its recency was scored as ancient). `Lineage.memory_stamp` had patched only `game_ts`. Disclosure memories (written through `MemoryWriter`) were unaffected. Fixed on the READ side, so memories already stored are repaired too: `progeny/src/memory_payload.py` (`point_text`: `content`, else `text`; `point_time`: `game_ts`, else `session_ts`, a real 0.0 kept) is used by `memory_retrieval.py` and `rehydration.py` (`valence.py` already accepted both). `tests/test_memory_payload.py`.
  * **Retrieval, measured [real Qdrant on Falcon, a scratch collection of 3,000 random points over 5 NPCs with an agent_id index, created and deleted by the script; medians of 7; the real memory collection was empty; `~/bench/retrieval_timing.py`].** Before: one NPC 89 ms; five one after another 446 ms (what the round did, under the pipeline lock, before the first frame); five at once 91 ms; the addressee first then the other four 179 ms. So the addressee-first shape is NOT faster: all at once costs the same as a single query, and splitting only adds a second round trip. Ken's rule was "if the first query is not faster, do them all at once", so the round now retrieves every present NPC at once (`asyncio.gather`, `return_exceptions=True`, so one NPC's failure costs only that NPC). After also running an NPC's own two searches (emotional and semantic) at once: one NPC 46 ms, five one after another 226 ms, five at once 53 ms. The round's retrieval went from about 446 ms to about 53 ms. The semantic query and the filter are the same for everyone but the emotional query is per NPC, so one shared query was not possible; Qdrant's batch endpoint could fold the 2N requests into one call and was not tried (the gain over `gather` is at most the HTTP overhead of N-1 requests).
  * **Merge, not overwrite.** Recognition and valence conditioning queue remindings earlier in the same tick, and the retrieval loop then assigned `_reminding_queue[agent] = bundle`, discarding them [verified by reading the old code]. `_queue_bundle` now extends the existing bundle.
  * **Results.** Suite 1481 passed (1466 at the commit). New: `tests/test_memory_payload.py` (10), `tests/test_retrieval_batching.py` (5: an NPC's two searches concurrent, every present NPC retrieved concurrently including the ones a round does not fire, one failure costing only that NPC, the merge). The harness needs a real Qdrant and is not part of the suite.
  * **Limits.** Still computed for NPCs that never fire the next round, and still under the pipeline lock before the addressee fires (now about 50 ms instead of about 450 ms, so moving it off the critical path is no longer worth the complexity). Timings are from a quiet scratch collection over a LAN hop; a populated one, MOD expansion (one extra fetch per arc anchor) and a loaded Qdrant will cost more.

* **2026-12-19 (WARP-Progeny, Beelink): WAKE EVENTS, design decisions (Ken); nothing built yet.** Recorded here because the design is long and the context will be compacted. The state of the code is the previous entry (commit `31dea51` plus the uncommitted retrieval fix and batching).
  * **Definitions (Ken).** A WAKE EVENT is a condition that gets an NPC a prompt without player text. State changes (the `infonpc` list, scene flags, `updatestats`) just update state. Narrative events are CACHED per NPC, none skipped, and presented together, in order, with the wake event when the NPC next fires; the wake event is shown as something to react to, not as an attribute in a data list. The prototypical wake event is player speech. An event that is not a wake, resonates with no goal and retrieves no relevant memory is only cached until the NPC wakes for some other reason.
  * **A wake makes an NPC ELIGIBLE; it does not fire it (Ken: yes).** The round policy (priority, cap, abort) chooses among the NPCs with a pending wake. The ones not chosen stay pending with their reasons and fire in the idle batches (the next three) when the player does not speak again. A wake whose cause has since reversed is still presented, in order, with its resolution ("the bear attacked", then "the bear is dead").
  * **Initial wake events (Ken).** (1) Player speech in earshot. (2) Any speech directed at the NPC (an NPC's `chat`, or canned speech to it). (3) Combat starts or stops. (4) The NPC itself enters or leaves a cell (on a quest, or as a follower). (5) The player enters or leaves the cell the NPC is in. (6) Another NPC enters or leaves, only for NPCs in EARSHOT and only when the entrant is a NAMED NPC. Items 4 and 5 are different events (Ken, 2026-12-19): 4 is the NPC's own movement, 5 is the player's. (7) A DANGEROUS ANIMAL (any hostile being) entering the cell or coming into range, so the NPCs can prepare before it attacks (Ken, 2026-12-19). Source: the `(hostile)` mark in `infonpc` [verified: in the June 9 log the Bear was marked hostile in 118 of 135 lists and the Rabbit never was, so the mark does separate a dangerous animal from a harmless one]. Edges: a hostile name newly listed, a count rising, a listed hostile going from far away to near. Who wakes: the NPCs in earshot. The first `infonpc` after a reset is the baseline and wakes nobody. Limits: `infonpc` carries no distance for creatures, and whether the scene poll lists creatures at all is unverified, so "coming into range" is the far-to-near change of the mark.
  * **Proposed, NOT yet confirmed by Ken.** Memory lookups on NPC speech and goal-enabler tests on incoming events may also wake an NPC. Cautions agreed in the discussion and not yet decided: a lookup must exclude memories made from the triggering event (they match themselves at about 1.0); a wake caused by a memory must not be able to feed itself (habituation, a wake threshold that rises with recent firing and decays, preferred to a fixed cooldown because Ken prefers emergence to control); "positive" needs a similarity threshold, and there is no data to calibrate it (the memory collection is empty), so run these in SHADOW MODE first (compute and log who would wake and why, without acting) and promote after a session. The goal-enabler predicates are thin (`perceived` is a substring match on event text; inventory is never populated, so inventory enablers cannot fire).
  * **Data gaps found while designing this [verified by reading the code, not by running the game].** (a) Falcon's NPC registry only ADDS names (`falcon/src/tick_accumulator.py`: `add` on `addnpc`, `clear` only on `init`, `wipe` and `playerdied`), so Progeny's `presence_changes.exited` effectively never fills. Departures must come from `infonpc` membership (a name stops being listed) or the scene poll. (b) No verified source exists for an NPC's OWN cell change: the `location` event is the player's, `util_location_npc` (`npc/x/y/z/tag`) is parsed by Falcon but is bulk world data of unknown cadence, `addnpc` fires on load only. The practical proxy is the NPC appearing in or vanishing from `infonpc` and the scene poll. (c) An NPC that is registered but not listed in `infonpc` (out of range) got the neutral proximity in the round policy, not the far-away value. FIXED 2026-12-19 (Ken: yes): `EventAccumulator.is_far_away` is True for an NPC the latest list does not mention (None only before any list); a newcomer counts as far until the next list, a few seconds. (d) DECIDED (Ken, 2026-12-19): an idle line is blocked ONLY when no one is listening, meaning neither the player nor another NPC is in earshot of the speaker. NPCs talking to each other must work. Actions and goals are never gated. (The player is in earshot of an NPC that `infonpc` lists in range and not far away; NPC-to-NPC earshot needs the scene poll's positions or both being listed, not built.) (e) Retrieval and goal priming are both under the pipeline lock before the first frame. Retrieval is batched (about 50 ms). Goal priming is now batched too (an NPC's two searches together, all NPCs probed at once, the changes they cause still applied one NPC at a time in the old order), but the saving is SMALL [measured, Falcon's `skyrim_goals` is empty: 9.2 to 7.7 ms for 5 NPCs, `~/bench/goal_priming_timing.py`]. The seeded catalogue is a handful of goals, so those searches are bound by round trips. An earlier sentence in this entry said goal priming had "the same 8x shape" as retrieval; that was a guess and was WRONG: retrieval's cost was server-side search over thousands of points, which a tiny goal catalogue does not have. Retrieval will matter more as the memory collection grows, goal priming will not.
  * **What counts as NAMED (DECIDED, Ken accepted this definition on 2026-12-19).** In the June 9 log `addnpc` fired for the two named NPCs (Deem-Ja, Bryst) and NOT for the Bear and Rabbit that `infonpc` listed, so being registered by `addnpc` excludes creatures [verified]; whether it excludes generic humans (guards, bandits) is unknown, no such NPC was in the log. Accepted: named = registered by `addnpc` AND has a seeded profile in `skyrim_npc_profiles` (1,372 seeded). Modded named NPCs without a profile do not count.
  * **Build order proposed.** (1) Batch goal priming (DONE, small saving; see (e)). (2) Classify events as narrative or state; per-NPC cursors for narrative events including shared ones, replacing the 20-event `carry` cap with the newest N plus a count (the raw memories keep everything). (3) The edge wakes above with a coalescing window and a pending-wake flag. (4) Measure the idle-prompt framing on the real model (no `player_input`, silence as the default; in the 2026-12-08 test all four NPCs spoke when told nothing). (5) The idle worker: pending wakes through the policy, three at a time, `unsolicited` frames only when `SpeechFloor.can_speak`, aborted by the player's next line. (6) Memory and goal wakes in shadow mode, then promoted.

* **2026-12-19 (WARP-Progeny, Beelink): wake-event build order, step 2 built: narrative events are cached per NPC with a cursor, none skipped; NOT committed.** Step 1 (batch goal priming) and the out-of-range fix are in the entry above. This step replaces `AgentBuffer.carry` (the last 20 unseen events of the NPCs a round did not fire; mentioned in the 2026-12-18 step B entry) and does not build any wake yet.
  * **Narrative vs state (`progeny/src/event_kinds.py`, Ken's rule).** NARRATIVE (something that happened; cached and shown): `_speech`, `chat`, `rechat`, `death`, `itemtransfer`, `location`, `quest`, `_quest`, `_uquest`, `_questdata`, `book`, `contentbook`, and any `info*` event except `infonpc`, `infonpc_close` and `infosave`. STATE (just updates state, never cached or shown as an event): everything else, including `infonpc`, `updatestats`, `addnpc`, `playerinfo`, `mmk_scene`, the session events and the admin and bulk-data types. An UNCLASSIFIED type is state: before this, every unrouted event type became a line in the prompt's `shared_events`, bulk world data included. Add a type to `NARRATIVE_TYPES` to promote it. Side effect that is probably welcome: an NPC's `recent_events` used to include its own raw `addnpc` string (43 `@`-separated fields) and `updatestats` number lines [verified in the old code]; they are gone.
  * **How an event reads (`event_kinds.describe`).** One sentence per event, used by the prompt, the shared scene and the memory writes (`_event_memory_text` now calls it): a `_speech` or `chat` event is `Lydia said to Belethor: ...` (no `to` when the listener is the player), not the JSON envelope. Long lines are cut to 300 characters when shown; the memory keeps the whole event. The player's own `_speech` is NOT an event in the cache (it is `player_input`, the hearers' history and memory).
  * **The ledger (`progeny/src/narrative_ledger.py`).** One append-only stream of narrative events, each with an AUDIENCE (the speaker, listener and the companions the game lists for a line; both parties of an `itemtransfer`; the NPC(s) an event was routed to; or everyone present for an unowned event such as a death or a place reached) and a CURSOR per NPC. An NPC starts at the end of the stream when it is first seen (an arrival does not see the past, but does see its own arrival tick). What an NPC has not seen is everything after its cursor that it perceived. The cursor moves when the NPC's prompt has been ANSWERED: `_fire_round` marks the NPC seen up to the ledger position its prompt was built at, only after `_apply_group`, so an aborted or failed generation moves nothing, and an event that arrives while the model generates stays unseen. A Tier 3 stub shows no events, so it is not marked. Entries everyone has seen are pruned; the oldest go only when the cache passes 500 (the raw memories keep every event regardless). A session reset clears it.
  * **In the prompt.** Each NPC block's `recent_events` is its unseen list, oldest first, newest N by tier (`RECENT_EVENTS_SHOWN`: Tier 0 20, Tier 1 5, Tier 2 2; Tier 0 was 10) with `earlier_events_not_shown: n` for the rest. `group_context.shared_events` is now only the narrative world events of this tick (newest 10), and those are left out of each NPC's own list so a line is not said twice. Prompts are built at fire time, so an NPC fired second sees events that arrived while the first was generating.
  * **Results.** Suite 1548 passed, twice in a row (1485 at the start of this step, plus 61 new in `tests/test_narrative_ledger.py` and two ledger tests that replaced the `carry` ones; the `carry` tests in `test_round_abort.py` became ledger tests, their stand-in event is now an `itemtransfer` because `updatestats` is state, and `test_tier_modulator_integration.py` now reads the Tier 0 limit from the constant instead of pinning 10). Not run against the real model or game.
  * **Limits.** (1) Audiences are whoever the game says perceived the event; there is no line-of-sight or distance test, so a death is "for everyone present" even if far away (the wake step will add earshot and named-NPC rules). (2) A `chat` is cached only if Falcon parses speaker and listener for it; whether the DLL ever sends one is unverified. (3) The prompt lists unseen events but does not yet frame any of them as a thing to react to: that is the wake step. (4) `shared_events` is the same list for every NPC in a round, as before; per-NPC world events beyond this tick come only through `recent_events`. (5) `RAW` memory writes still iterate each NPC's raw buffer events, which includes state events such as `addnpc` strings (the user decided memory writes stay as they are).
  * **Next (build order).** (3) The edge wakes with a coalescing window and a pending-wake flag: player speech in earshot, speech to the NPC, combat start and stop, an NPC's own cell change, the player entering or leaving the NPC's cell, named NPCs in earshot arriving or leaving, hostile beings entering range. (4) Measure the idle-prompt framing on the real model. (5) The idle worker. (6) Memory and goal wakes in shadow mode.

* **2026-12-19 (WARP-Progeny, Beelink): wake-event build order, step 3 built: the edge wakes, the pending board, and their presentation; NOT committed.** The previous commit is `924b6ce` (retrieval fix, batching, narrative ledger). What is NOT built: the idle worker that fires NPCs when the player is silent (step 5), the idle-prompt framing and its measurement on the real model (step 4), and the memory and goal wakes (step 6). Until step 5 exists, pending wakes only reach an NPC when it fires in a player round.
  * **The model (`progeny/src/wakes.py`).** A wake makes an NPC ELIGIBLE; the round policy and the cap still choose who fires (Ken: yes). `WakeDetector.observe(SceneView)` compares each tick's view of the scene (`EventAccumulator.scene_view()`: location, the `infonpc` list with far-away marks, hostile and in-combat names, the registered NPCs) with the last one and returns who to wake and why. EDGES ONLY: a standing condition wakes nobody twice, and the first view after a session reset (and the first `infonpc` list) is a baseline, so loading into a scene with a bear already there is quiet [tested]. `WakeBoard` holds the pending reasons per NPC: the same (kind, subject) within 5 s is one reason with a count, at most 8 per NPC (oldest dropped), and SILENT reasons make an NPC eligible without being shown.
  * **The wakes (Ken's list; each has a test).** `combat_started` and `combat_ended` (fighting starts or stops among those the game lists as in combat; woken: NPCs in earshot and the fighters). `hostile_seen` (a hostile being newly listed, or more of them) and `hostile_near` (a listed hostile going from far away to near); woken: the NPCs in earshot, so they can prepare. `hostile_gone` is a RESOLUTION, not a wake: posted only to NPCs that still hold a pending reason about it, so they read "a bear appeared", then "it is gone". `player_entered` and `player_left` (the player changed cell; the `location` event says it happened and the NEXT `infonpc` list says who is where, so the move waits for it, at most 20 s). `self_arrived` and `self_left` (an NPC itself came within, or went out of, the player's range: the proxy for an NPC's own cell change, because the game has no event for it; not counted while a player move is working through the list and for 12 s after). `arrived` and `left` (a NAMED NPC came into or went out of earshot; woken: the other NPCs in earshot). `spoken_to` (an NPC's line was directed at this NPC; the words are in its narrative cache). `player_spoke` (silent: the player spoke within earshot; cleared when the NPC fires, never shown as news, because the words are the turn's input and its history).
  * **Named (Ken: accepted).** An NPC registered by `addnpc` that has a seeded profile (`IdentityKernel.is_seeded()`: a found profile, as against the empty sentinel for an NPC with none). Creatures are never registered; a modded NPC with no profile is not named, so its arrival wakes only itself.
  * **How a wake reaches an NPC.** Each NPC block (Tiers 0 to 2; a Tier 3 stub shows none) gets a `wake` list, oldest first, of `{"what", "seconds_ago"}`, next to its `recent_events` (what it had not yet seen). The system prompt says what it is ("news, not orders: react as that agent would, which may be to say or do nothing"); that sentence changes the system prompt once, so the first prompt after this build does not reuse the cached prefix. The reasons are cleared only after the NPC's prompt was ANSWERED (same rule as the narrative cursor): a cancelled generation, a failed one and a Tier 3 stub leave them pending, and reasons posted after the prompt was built stay.
  * **In the round policy.** An NPC with a wake pending adds `WAKE_WEIGHT` (1.0, `MMK_WAKE_WEIGHT`) inside the priority bracket next to salience and staleness. My first version was a flat +0.5, and a test showed it let a far NPC with a wake jump ahead of a near one, because baseline scores are small; it is now proportional to proximity (a woken NPC at 300 units beats an idle one at 100, a woken one at 2,500 does not). Hearing the player posts the silent `player_spoke` for each hearer, so an NPC that heard the player but was not chosen stays eligible for the next round.
  * **Other changes.** Identity profiles are now looked up every tick for newly seen NPCs (the detector needs to know who is named, and a data tick may be the first to show one), with a 30 s back-off after a failed lookup so a Qdrant outage does not make every tick wait. The test conftest resets the board, the detector and the back-off between tests.
  * **Results.** Suite 1596 passed, twice in a row (1548 at the commit; 48 new tests in `tests/test_wakes.py`: the detector on every wake and on the edge and baseline rules, the board, the policy, and the pipeline end to end). Not run against the real model or the game.
  * **Limits, labelled.** [inferred] `infonpc` arrives every ~6 s (up to ~18 s), so every list-based wake is that late, and a player move resolves only on the next list. [unverified] There is no verified source for an NPC's OWN cell change; `self_arrived` and `self_left` are the list-membership proxy and cannot tell a quest departure from walking out of range. [not handled] Falcon's registry never removes an NPC, so an NPC that left the area stays registered and can still be chosen; it counts as far, which ranks it low. [not built] Earshot is the game's player-centric list: whether NPC A can hear NPC B is not known, so `arrived` and `left` go to everyone the player can hear. [open] The wake texts are plain sentences and have not been tried on the real model; whether an NPC reacts to them sensibly, or says something when it should not, is step 4.
  * **Next.** (4) Measure the idle-prompt framing on the real model: no `player_input`, a `wake` list instead, silence as the default (in the 2026-12-08 test all four NPCs spoke when told nothing). (5) The idle worker: pending wakes through the policy, three at a time, one after another, `unsolicited` frames only while someone is listening (the player or another NPC), aborted by the player's next line. (6) Memory and goal wakes in shadow mode.

* **Idle-prompt framing measured, player frame built (Ken, 2026-12-19, evening). Step 4 done; the idle framing itself is NOT built.**
  * **Harness.** `~/bench/prefix/idle_check.py` (outside the repo) runs the production prompt builder, client and extractor on the real model (Qwen3.6-35B-A3B, thinking off, JSON mode, no grammar), one NPC per request, 4 NPCs, 7 scenes, 3 to 4 samples per cell. Results in `~/bench/prefix/results/idle-1..6.txt`; `idle-5` and `idle-6` also keep the raw JSON (`*.raw.jsonl`). Arms: A as built with an empty `player_input` (everyone is `group_addressed`); B idle framing (no `player_input`, `speaking_role: "idle"`, a paragraph appended to the system prompt); C/E revised (the `idle` role inside SPEAKING ROLES, no "goals", idle turns may omit unchanged `updated_harmonics`/`new_memories`); D/F/G add player presence or a player frame.
  * **Measured.** (1) A, told nothing, spoke in 59 to 66 of 84 replies and greeted the empty air; B spoke in 27 to 28 of 84 (twice). Silence is NOT the default under B: the quiet scene still had 3 to 4 of 12 speaking (greetings). (2) The one-sentence instruction is not obeyed (20 of 28 B speakers wrote more than one), so the expander's one-sentence cut has to do it. (3) Replies are strict JSON on this model (1 of 840 hit the 1024-token cap, salvaged). (4) The omit rule cut `updated_harmonics` from about 44% of replies to 27% and `new_memories` from 12% to 7%; mean reply length moved little (about 95 to 103 tokens against 102), so the token saving is small and noisy. (5) A `player_present` line removed Hulda's `LookAt(player)` after the player left (6 of 6 without, 2 of 9 with) but did not stop others greeting the absent player; always showing `player_present: true` MAY raise speaking (38 to 39 of 84 against 27 to 28), but the next run's control moved from 32% to 39% on its own, so that is unproven. NPC-to-NPC (S4): Hulda answered Mikael by name 3 of 3 under B (1 of 3 in `idle-1`). Run-to-run swing at n=3 to 4 per cell is large; read pooled counts, not cells.
  * **Retracted.** The "mean prompt 352 against 534 tokens" figure from `idle-2` is llama.cpp's `prompt_n` (tokens NOT served from the prefix cache); it tracks cache reuse, not prompt length.
  * **Built: the player frame.** `group_context_stable.player = {"name", "sex"}`. Name: Falcon's `TickPackage.player_name` (the game's `playerinfo`), left out until known. Sex: the game's if its `playerinfo` carries `sex` or `gender` (Falcon's parser keeps unknown keys; `EventAccumulator._read_player_sex`), else `MMK_PLAYER_SEX`, else `male`. [verified in the log] the only `playerinfo` sample (2026-06-09) has level, name and race and NO sex, so today every prompt says `male`; if the player is female, set `MMK_PLAYER_SEX=female` until the game reports it. Deliberately NOT included: `is_dragonborn` (measured: "Dragonborn" went from 3 to 13 spoken lines in 112 replies; most NPCs would not know yet, a lore decision) and race (available in `playerinfo`, not asked for). One system-prompt line describes the block (so the stable system prompt changed: one cold cache). `TurnContext.player`, `EventAccumulator.player_frame()`, `normalize_sex`, `DEFAULT_PLAYER_SEX`; tests `tests/test_player_frame.py` (21). On the real model the frame is used: in `idle-6` 3 spoken lines say "Ken", none say "Lord/Lady" (it did in `idle-4`, before the frame).
  * **Still the wake text says "The player has left ..." (not the name).** Naming it in the wake (arm G) was not distinguishable from not naming it.
  * **Found, since FIXED (see the follow-up bullet below): `_get_location(ctx)` (`progeny/src/prompt_formatter.py`) reads the location only from THIS turn's flushed `world_events`.** On any turn with no `location` event in that tick the stable layer says `"Unknown"`, although `EventAccumulator.current_location` holds the right value. The harness hid it because it supplies a location event. Fix: add `location` to `TurnContext` from `current_location` and fall back to it.
  * **Open, from the measurements (items (a) and (c) are done, see the follow-up bullet).** (a) `idle` needs to be defined inside SPEAKING ROLES (today the role list names three roles). (b) The prompt never orders history against news: `shared_history` says the player walked in, the wake says they left, and some NPCs still treat the player as present (Mikael: "the Dragonborn returns"). A presence statement is the candidate; emit it only when the player is absent. (c) "goals" in the idle paragraph is a phantom (no goals field in RESPONSE FORMAT). (d) Presence needs a real source before it can be shown; the wake detector sees the player leave the cell. (e) Only 3 to 4 samples per cell, one cast, a keyword check for "about the wake", nothing run against the real game.

  * **Follow-up, same evening (Ken: "commit and push, etc."): location fixed, idle framing built into the prompt builder.** (1) `TurnContext.location` (set from `EventAccumulator.current_location` in `flush_turn`); `_get_location` uses this turn's newest `location` event, else `ctx.location`, else "Unknown". (2) `build_prompt(..., idle=True)` builds an idle turn: no `player_input` key, every agent's `speaking_role` is "idle", the addressee machinery is skipped. The `idle` role is defined inside SPEAKING ROLES (role list now names four), with the measured wording: silence is the default, ONE short sentence, dials and actions open, no "goals", unchanged `updated_harmonics`/`new_memories` may be left out. It sits in the static system prompt, so a normal turn pays about 100 tokens for it (one more cold cache). Tests: `tests/test_idle_prompt.py` (12); suite 1629 passed. (3) Measured on the real model, arm P of `idle_check.py` (`idle-7`, production `build_prompt(idle=True)` with the player frame, 4 per cell, 112 replies): 41 spoke (37%), 0 not strict or cut off, mean reply 106 tokens, 43 with `updated_harmonics`, 8 with `new_memories`. That is inside the 32 to 39% spread of the harness arms B, E, F and G, so building the wording into the prompt did not change the behaviour. [hypothesis, untested] The omit rule's effect on `updated_harmonics` (27% in `idle-3`/`idle-4`, 38% here) is within the run-to-run swing.
  * **NOT built (step 5 and after).** Nothing calls `idle=True` yet: the idle worker must pass it, and must put every idle group in the expander's `one_sentence` set (`routes._one_sentence_ids` only cuts bystanders today; a measured 20 of 28 idle speakers wrote more than one sentence). The absent-player statement (`player_present: false`, shown only when false) is not built: it has no source yet (the wake detector sees the player leave a cell; nothing holds a standing "present" flag). The wake text still reads "The player has left ...".

* **The NPCs of a round hear each other (Ken, 2026-12-19, night): built. The first measurement under-read it (speech only); see the correction below.**
  * **Why.** With Falcon reporting playback a line is only INTENDED when generated and enters the shared timeline when Falcon settles it, so the NPC fired second never saw the first one's line (and a crisis (`urgency >= 0.5`) hides `shared_recent` in any mode). [verified in the code] Ken: let them hear it, so it is a conversation and not serial monologues.
  * **Built.** `_Round.said` collects each line as it is applied (`_apply_group`, both modes); `_build_group_messages(..., round_lines=)` and `build_prompt(..., round_lines=)` show them to the groups fired AFTER, in `group_context.shared_recent`, newest last, marked `just_said: true`, capped at 10 entries with the newest kept, never dropped by the crisis gate, and a line already in the timeline is shown once (as `just_said`). One system-prompt line says what `just_said` means (heard as it is said, may be cut off, answer it or let it pass). It changes those prompts only: memory is still settlement-based, so an interrupted line can be said again, as Ken wants. A batch group's NPCs (Tier 1 to 3 share one call) do not hear each other. Tests: `tests/test_round_lines.py` (14); suite 1643 passed.
  * **Measured on the real model (Qwen3.6-35B-A3B, 5 samples per NPC and arm, production builder, group-addressed player line "How is the mood in here tonight?", Hulda "already said" a line).** (a) A remark ("Busy, but the mead is flowing ..."): 1 of 14 replies mention Hulda or her words with it, 1 of 15 without. (b) A line aimed at Mikael ("Mikael, play us something to match the mood?"): 0 of 10 replies mention it with it, 1 of 10 without (speech only; actions were not read). Reading: the NPCs hear it, but with a player line in the prompt they answer the player, and the group-addressed role tells them not to echo others. The mechanism is in place; it is not yet a conversation. [hypothesis] The player's line dominates; a line aimed at an NPC may need to reach that NPC's own block (like the `spoken_to` wake) rather than the shared scene. Not tested: idle rounds (no player line), where S4 already showed Hulda answering Mikael by name in 3 of 3.

  * **Correction (same night, after step 5): the shared scene DOES move behaviour; I had read speech only.** Same set-up, Mikael, 6 samples per arm, counting actions: no heard line, `PlaySong` 0 of 6; Hulda's request in `shared_recent` (`just_said`), `PlaySong` 6 of 6; the request also as a wake in Mikael's own block, 5 of 6. His SPEECH still answers the player ("The mood?") and none names Hulda, so in a player round the line is heard and acted on, not talked back to. The named-listener wake added nothing measurable on top of the shared scene there (5 of 6 against 6 of 6). It matters when nobody has spoken (next entry).

* **Step 5 built: the idle worker, and the named-listener wake (Ken, 2026-12-19, night). Not committed; nothing has run against the real game.**
  * **Idle rounds** (`progeny/src/idle.py`, `routes._kick_idle`, `_idle_worker`, `_play_idle_round`, `_prepare_idle_round`). Started from every data tick and after every player round (`_kick_idle`): when someone present holds news they would be SHOWN (`WakeBoard.has_news`: a silent `player_spoke` is not news), has not fired in `MMK_IDLE_NPC_COOLDOWN_SECONDS` (10), and the WebSocket is up. One worker at a time: pause `MMK_IDLE_PAUSE_SECONDS` (3), a round, `MMK_IDLE_COOLDOWN_SECONDS` (10), repeat; it ends when nobody is eligible and the next tick restarts it. A round is the player round's own machinery: `round_policy.choose` with no addressee (best `MMK_ROUND_SIZE`), groups fired one after another under `_round_lock`, each prompt built at fire time, `build_prompt(idle=True)`, every NPC cut to one sentence, NPCs after the first hear the lines before them (`just_said`), shown wakes cleared and `FireLog` marked once the prompt is answered. A stub (Tier 3) holding news is raised to Tier 2 (a stub's block shows no wakes). Lines go out as `unsolicited` frames on a sink the `/ws` handler registers while Falcon is connected (and clears, cancelling the worker and any idle round, when it drops), each carrying its own `turn_id` and registered in the line ledger like any line. A round with nothing to deliver sends nothing (no empty `final` frame: no input is held). The player: `ingest_tick` aborts an idle round in flight (it is `_active_round` like any other), `_players_waiting` stops one starting in front of a waiting player line, and a data tick or a finished player round re-kicks the worker.
  * **Gating (Ken's rules).** SPEECH only: dropped (and logged) when nobody is listening (`idle.has_listener`: the player unless the game says the NPC is far away or unlisted; unknown (the game has never listed anyone) is not a reason for silence; another NPC counts when the scene poll puts it within `MMK_IDLE_EARSHOT_UNITS` (600), no poll for the pair counts as no [inferred: nothing in the game data says how far NPCs hear each other]), or when the floor was not `can_speak` when the round BEGAN (read once: after that a round's own lines hold the floor and its NPCs answer one another). Actions, dials and tasks are never gated: such an NPC still acts.
  * **Named listener.** A line aimed at another NPC by name (`wakes.addressed_npcs`: `Talk` with that target, or the name as a vocative at the start or very end; a name inside a sentence is not an address) posts a `spoken_to` wake to that NPC carrying the line (`Hulda said to you: "..."`), in player rounds and idle rounds alike. If the listener fires later in the round it sees it in its own block; if not, it is eligible for an idle round. The game's later report of the same line (`speech_wakes`) is not a second wake (`_recent_directed`, 90 s). Damper (since changed, see the next entry): the first build capped idle hand-offs in a row at 3; Ken then asked that every addressed NPC get an answer turn, so `MMK_IDLE_CHAIN_MAX` is now 0 (no cap) by default and only applies if set.
  * **Tests** (`tests/test_idle_worker.py` 28, `tests/test_named_listener.py` 22, one `conftest.py` reset block); suite 1693 passed.
  * **Measured on the real model (Qwen3.6-35B-A3B; 6 samples per arm; Mikael; Hulda's line "Mikael, play us something to match the mood, would you?").** In an idle round with the line as a wake: 4 of 6 spoke, 3 name Hulda and others answer her ("With pleasure, Hulda.", "At your service, mistress."), `PlaySong` 5 of 6. Idle with no wake and no line: 3 of 6 spoke (greetings), `PlaySong` 3 of 6, none names Hulda (a bard plays when idle, so the song count alone is not the signal; the words to Hulda are).
  * **NOT built / open.** (1) The heartbeat was NOT in this entry; it is built in the next one. (2) Memory and goal wakes (step 6, shadow mode). (3) The absent-player statement for the prompt (`player_present: false`) and the wake text still saying "The player has left ...". (4) NPC-to-NPC earshot is the scene-poll proximity guess above; with no poll an NPC far from the player is silenced even beside another. (5) The idle chain damper is a depth cap, not habituation: tune it against the game. (6) A named listener is found by pattern ("Mikael, ..."), so a line that addresses someone without naming them (or a nickname) wakes nobody.

* **The heartbeat and answer turns (Ken, 2026-12-19, late): built, with step 5.**
  * **Heartbeat.** When no NPC has spoken for `MMK_IDLE_HEARTBEAT_SECONDS` (60; 0 = off), ONE idle turn goes to the NPC the round policy ranks highest among those not just off a turn, with no news at all (no `wake` in its block; silence is the default). Speech by any NPC resets the clock: a delivered line in a player round or an idle round (a line dropped for nobody listening does not count), and the game's own dialogue (`_speech` by a registered NPC, read in `_post_wakes`). At most one heartbeat per 60 s, spoken or not (`_last_heartbeat`). The first look at a session starts the clock, so it never begins with one; a session reset clears it. Driven by the same ticks that kick the worker (`_heartbeat_due` in `_kick_idle`), so there is no timer task of its own. Needs the WebSocket link, like every idle round.
  * **Answer turns.** An NPC another NPC addressed by name (a `spoken_to` wake it would be shown) is owed a turn: it is eligible whatever its cooldown, fires FIRST in the next idle round and over the round size (the remaining places go to the best of the rest by priority), and that round follows after `MMK_IDLE_ANSWER_PAUSE_SECONDS` (2) instead of the 10 s cooldown, so an exchange keeps its pace. `MMK_IDLE_CHAIN_MAX` defaults to 0 (no cap). [risk, unmeasured] Two NPCs that keep naming each other can now continue as long as each does; what damps it is the model's own silence and the one-sentence cut, plus the 2 s beat and about 6 s per turn. Set `MMK_IDLE_CHAIN_MAX=n` to cap it.
  * **What a heartbeat turn is like (measured earlier today, not a new run).** An idle turn with no wake and nobody speaking spoke in about 25 to 30% of replies across the harness runs (3 of 12, 4 of 12, 3 of 16, 4 of 16, 5 of 16, and 3 of 6 for Mikael), mostly greetings to the player ("Hail, traveler!"). So expect roughly one spoken line per three or four minutes of silence, often a generic greeting, and a bard playing a song. Not measured: whether that reads as life or as noise in the game; the cadence and who is chosen are the first things to tune.
  * **Tests.** `tests/test_idle_worker.py` now 45 (heartbeat 11, answer turns 6); suite 1710 passed (stable over three runs).

* **Step 6: recall wakes in SHADOW mode, and memories already in context are left out of the prompt (Ken, 2026-12-19, late). Built; NOT committed; nothing has run against the real game or a real memory collection.**
  * **What shadow mode is.** `progeny/src/recall_shadow.py`. On a tick with something that happened (a narrative event) and no player line, the events are one percept, embedded once; each NPC in earshot (at most 6, each at most once per 8 s) gets its memory candidates (`MemoryRetriever.resonate`, new: retrieval steps 1 to 5 returned as scored `RetrievalResult`s, no expansion; `retrieve_for_agent` now calls it, behaviour unchanged) and its goal activations (`goal_priming.prime_goals`). Every candidate is JUDGED exactly as promotion would judge it and written as one JSON line to `~/.mmk/recall_shadow.jsonl` (`MMK_RECALL_SHADOW_LOG`; empty = no file): memory id and text, tier, the semantic and emotional similarity, recency, referent boost, age, the exclusion reason, the habituation factor, the habituated score, the threshold, `would_wake`, and the thought it would have been shown as. It posts NO wake, changes no prompt and sends nothing (tests pin that). It runs as its own task, one at a time, failures swallowed, and does nothing unless the embedding pipeline is loaded. `MMK_RECALL_SHADOW=0` turns it off.
  * **Judging.** (1) SELF-MATCH (Ken: yes): a memory whose words are the percept's (`context_dedupe.same_text`), or formed within `MMK_RECALL_SELF_WINDOW` (60) game-time units of now [the unit and scale of CHIM's game clock are NOT verified], is excluded and logged. A memory with no time is not "moments ago". (2) IN CONTEXT (Ken): its words are already in the NPC's history, the shared timeline, its unseen events or its wakes (`routes._context_texts`): excluded and logged. (3) HABITUATION (Ken: instead of a cooldown): each would-be wake multiplies that NPC's score for that memory or goal by 0.5, the count halving every 300 s; excluded candidates are not habituated. (4) THRESHOLD: habituated semantic similarity >= 0.55 (memory), activation >= 0.45 (goal). Both are GUESSES: the collections were empty, so there are no real scores. The log is how they get replaced; read it, then set `MMK_RECALL_MEMORY_THRESHOLD` and `MMK_RECALL_GOAL_THRESHOLD`.
  * **Promotion is not built.** Turning a would-be wake into a real one is a `recall` wake posted with `thought(...)` as its text; nothing posts it. Decide after reading the log.
  * **In-context dedupe in the prompt (Ken).** `prompt_formatter._drop_memories_in_context`: a recalled memory (`state_history.recent` and `.summaries`) whose words are already in the prompt (the agent's own history, events, wakes and knowledge, the shared scene, the shared timeline, this round's heard lines) is left out; expandable references stay; an emptied `state_history` is dropped. The test is on words (`progeny/src/context_dedupe.py`): the memory is inside a context text, or a context text that is at least 60% of the memory (a line wrapped as "X said to Y: ...") is inside it; a short phrase inside a long summary does not drop it.
  * **The thought (Ken's `<thinking>` idea), measured on the real model** (Qwen3.6-35B-A3B, Hulda, an idle turn, the wake "Fighting has broken out: Lydia, Bandit.", the memory "Last winter a brawl wrecked half the Bannered Mare and Ken paid for the tables.", 8 samples per arm). Replies that show the memory ("not again!", "Another brawl?", "break my furniture again"): no memory 0 (one "on my floor again" is ambiguous), the memory in `state_history` (today's way) 2, as a plain wake item ("You remember: ...") 4, as `<thinking>That reminds me of something... ...</thinking>` 3. No `<thinking>` tag leaked into any speech, all 32 replies were strict JSON. The two first-person wordings are not distinguishable at n=8, and both beat the record-style bundle and no memory in the direction. The thinking arm had two silent replies and two generic ones ("Welcome to the Bannered Mare."), which may be noise. `MMK_RECALL_THOUGHT_STYLE` (default `thinking`) picks the wording.
  * **Tests.** `tests/test_recall_shadow.py` (51: dedupe, thought, habituation, judgement, who is looked at, `resonate`, prompt dedupe, the accept-phase wiring); suite 1761 passed (stable over two runs).
  * **What to do with it.** Play, then `jq` the log: how often would anything wake, and at what scores. Not measured: how many candidates a real session produces, whether 0.55 is high or low on real memories, the Qdrant and embedding cost per tick (one embedding, two searches and a goal probe per NPC per 8 s while events keep coming).

* **Idle rounds wait for lines still on their way; NPCs the game no longer lists are left alone (Ken, 2026-12-19, late). Built; suite 1780 passed (stable over three runs).** Both came out of reading Falcon's code for bugs.
  * **Pending lines.** Falcon calls the floor busy only once the GAME takes a line, so a line it has queued reads as "free". An idle round about news, and the heartbeat, now do not start while `_own_lines.pending()` is non-empty (lines this server handed to Falcon that are unsettled; one that never settles is given up after its estimated end plus 30 s, so nothing blocks for ever). An NPC another NPC spoke to may still answer meanwhile, and ONLY the answerers fire in such a round: the rest keep their news.
  * **Absent NPCs.** Falcon's NPC registry only grows (see the findings below), so `EventAccumulator` counts, per registered NPC, how many `infonpc` lists in a row have not shown it (`MMK_ABSENT_AFTER_LISTS`, default 3, about 18 s; 0 = off); at that count the NPC is ABSENT until one list shows it again. Nothing is removed from the registry or from player rounds. Absent NPCs: get no idle round even with news (it keeps), are never the heartbeat's pick (no heartbeat when everyone registered is absent), are not in an idle prompt's `present_npcs`, and cannot be woken by a line that names them. Nobody is absent before the first list. A far-away NPC is still listed, so still present. Tests: `tests/test_absent_npcs.py` (8), `tests/test_idle_worker.py` (11 new: 4 for pending lines, 7 for absent NPCs).
  * **Not done.** Player rounds still show the whole registry in `present_npcs` and still count absent NPCs as candidates; widening the filter there is a behaviour change to a path that has run against the real game, so it is left for Ken to decide.
* **Findings for the Falcon agent (2026-12-19, from reading `falcon/`; nothing run in the game).** (1) **Defect: `TickAccumulator._active_npc_ids` only grows** (`falcon/src/tick_accumulator.py` lines 141 and 150-158): an NPC is added on `addnpc` and the set is cleared only by `clear_npcs()` on init, wipe and playerdied, so an NPC the player left behind stays registered for the whole session and keeps being sent in `TickPackage.active_npc_ids`. Suggested fix: drop an NPC after it has been missing from several `infonpc` lists (or on a cell change). Progeny now works around it (absent NPCs, above). (2) **Request I still open, now low priority: `SpeechLedger.reset()` is silent** (`falcon/src/speech_ledger.py` line 172, called at `falcon/api/routes.py` line 415): it frees the floor and drops pending lines with no floor frame and no `never_spoken` settlements. Progeny resets its own floor store and line ledger on init, wipe and playerdied, so the effect is small. (3) **Question: does an LLM-generated NPC line come back from the game as a `_speech` event (speaker = the NPC, with a listener)?** Progeny's heartbeat clock counts game dialogue and a `spoken_to` wake it already raised from its own line is not raised twice when the game reports the same line; neither breaks if the answer is no. A grep of the June 9 log for an NPC speaker that was an LLM line would settle it. (4) **Question: what happens to a line Falcon has queued but the game has not polled when the player speaks?** Dropped or played late? Idle rounds make it more likely (they queue lines while nobody is talking). Progeny now holds idle rounds while its own lines are pending, which narrows the window and does not close it. (5) **Request: add the player's sex to `playerinfo`** (Papyrus `Game.GetPlayer().GetActorBase().GetSex()`); Falcon's parser already keeps unknown keys and Progeny reads `sex` or `gender`, so no Progeny change is needed. Until then every prompt says `male` unless `MMK_PLAYER_SEX` is set.

* **Spontaneous NPC speech is HEARD by the NPCs near it (Ken, 2026-12-19, night: "build it"). Built; suite 1815 passed; NOT committed; nothing has run against the real game.** Scope as Ken decided: idle-round lines and the game's own NPC dialogue; an NPC's reply to the player in a player round wakes no one. The speaker is named. The idle prompt is kept (the line does NOT go through the player slot, which made NPCs answer Hulda as "my lord").
  * **Who counts as "said to nobody".** A line is UNNAMED when `wakes.addressed_npcs` finds no NPC it is aimed at (a `Talk` target, or a vocative at the start or end). That includes a line aimed at the PLAYER by name: nearby NPCs overhear it too [my reading of "no named listener"; say if a line to the player should not be overheard]. A named line keeps its `spoken_to` wake and wakes nobody else (its bystanders still see it in `shared_recent`, as before).
  * **Hearers.** `idle.hearers_of(speaker, active, far_away, distance_between)`: the present NPCs (never the speaker, never the absent) that are both listed as near the player in `infonpc` (not far away; before any list, unknown counts as near), OR within `MMK_IDLE_EARSHOT_UNITS` (600) of the speaker on the scene poll [inferred: nothing in the game data says how far a voice carries]. For a line the GAME reports (`_speech`) the hearers are the `companions` the event lists near the speaker; with none listed, the same proximity rule (`wakes.overheard_lines`, `routes._hear_game_line`).
  * **What a hearer gets.** (1) A non-silent wake, kind `heard`, subject the speaker, text `Hulda said: "..."` (`routes._wake_hearers`): it makes the NPC eligible for an idle round and owes it no answer (only `spoken_to` is an answer turn). Two lines from one speaker within 5 s fold into one wake (the newest text, `(x2)`); the older words are still in `shared_recent`. (2) A private dialogue-history entry, role `user`, `Hulda said: ...`, with `felt_at_receiving` (`EventAccumulator.record_heard_line`). (3) A Qdrant memory, event type `heard_speech`, text `Hulda said: ...`, keyed by the HEARER's own reaction (`get_deviation`), `referents` = the speaker and the hearers (`routes._remember_heard_line`, templated on `_remember_player_line`). Before this only the speaker stored an NPC's line, and a game-reported line reached only its speaker and listener, and only at the next player turn.
  * **When it is remembered.** Like the speaker's own line: with Falcon reporting playback the hearers are recorded on the line (`OwnLine.heard_by`) and written when it is committed, as far as it was spoken (a cut-off line ends in the dash in their history, the memory has the plain words; a line never spoken or of unknown fate leaves nothing). Without a settlement source it is written at once. In production an idle line always takes the first path, because `SpeechFloor.can_speak` needs the link up and the floor announced. The wake itself is posted at generation, as the named-listener wake already is (so a line later cut off or never spoken still woke its hearers).
  * **Dedupe against the game's report of the same line.** `_recent_spoken[(speaker, normalized words)]` is set for EVERY line this server generates (case and punctuation ignored, 90 s). A game `_speech` report that matches is skipped, so a line is not heard twice, and a player-round answer is not heard if the game echoes it back. Whether the game echoes generated lines at all is still Falcon question (3).
  * **Runaway.** `MMK_IDLE_CHAIN_MAX` caps it as before: each line that wakes hearers counts as one hand-off; at the cap the line is STILL heard (history and memory) but wakes no one. A new game event (any non-`spoken_to` wake, including a game line) resets the count, and so does a player line. [verified by test] With no cap, two scripted NPCs that always answer an unnamed line loop for ever: the first full-suite run after this change hung on exactly that (`test_a_line_to_a_named_listener_reaches_its_block_and_the_worker_fires_it`; scripted replies never run out). With the real model the exchange ends when an NPC chooses silence, which is not measured end to end: the only real-model data is the earlier one-round measurement (idle with the line as a wake: 12 of 24 replied, about 1.5 replies per line with 3 listeners). For the first session in the game set `MMK_IDLE_CHAIN_MAX=4` or so; `MMK_IDLE_OVERHEAR=0` turns the whole feature off.
  * **Files.** `progeny/src/idle.py` (`hearers_of`, `OVERHEAR`, `MMK_IDLE_OVERHEAR`), `progeny/src/wakes.py` (`HeardLine`, `overheard_lines`), `progeny/src/line_ledger.py` (`heard_by`), `progeny/src/event_accumulator.py` (`record_heard_line`), `progeny/api/routes.py` (`_addressed_listeners`, `_spontaneous_hearers`, `_wake_hearers`, `_remember_heard_line`, `_hear_game_line`, `_line_key`, `_prune_recent`, `_recent_spoken`; `_apply_group` and `_commit_lines` call them), `conftest.py` (resets `_recent_spoken`), `.env.example`. `tests/test_idle_worker.py` now sets `OVERHEAR` off in its autouse fixture (those tests are about named hand-offs, and scripted replies would loop); `tests/test_overheard_speech.py` (35) covers the rest: who is near, the game's lines, the history entry, idle rounds (named vs unnamed, far and absent NPCs, switched off, dropped lines), player rounds waking nobody, memory in both modes (played, cut off, never spoken, no Qdrant), the chain cap and a capped runaway, and the game's own dialogue including the echo check.
  * **Not done.** The whole loop on the real model (a few NPCs, an unnamed line, several rounds) is the next useful measurement. A named line's bystanders get no `heard` wake. Player rounds still do not wake the room after an answer (Ken's decision).
* **Presence wording, measured (Ken's question 5b, 2026-12-19, night): natural language did best, but the counts are small.** [measured; `~/bench/prefix/results/presence-1.txt`, script `/tmp/presence_check.py`; Qwen3.6-35B-A3B, thinking off, production `build_prompt(idle=True)`; scene "player has left" (wake "The player has left The Bannered Mare.", 5 s ago); 4 NPCs x 5 samples = 20 replies per arm; one run.] Arms: none = player frame `{name, sex}`; boolean = plus `present: False`; words = plus `presence: "Not present: Ken has left The Bannered Mare and cannot see or hear you."`. Replies that spoke: none 4, boolean 6, words 2. Actions aimed at the player (the script's pattern misses `LookAt(The player)`): none 7, boolean 3, words 1. Spoken lines read by hand as treating the player as present: none 4 of 4 (Lydia "my lord", "are you heading out?"; Mikael "Welcome back, traveler", "the Dragonborn and their loyal shadow"), boolean 5 of 6 (Lydia four times "my lord/lady/Jarl", Hulda "Well, they're back"; only Hulda's "you'll be back soon enough" is right), words 1 of 2 (Lydia "My lord?"; Mikael's "Well, that was a quick exit" is right). Reading: the boolean did not quiet them (they spoke more than with no marker) and Lydia kept addressing the absent player, as in the older runs; the words arm was the quietest and produced the only correct acknowledgement that the player had gone. At 1 to 2 against 3 to 7 per arm, in one run, with a known run-to-run swing of about that size (32 to 39% speaking between identical arms earlier), that is suggestive and not established. Lydia is a housecarl, and "my lord" may be her voice rather than a belief about presence. Recommendation [inferred]: if presence goes into the prompt, put WORDS in `TurnContext.player`, shown only when the player is absent; it was no worse on any measure. Not built: there is no standing presence flag (the wake detector sees the player leave a cell, nothing holds "absent"), and the wake text still says "The player has left ...". A rerun at 10 samples per cell would settle it.

* **Presence, second measurement (Ken, 2026-12-20): "The Player Is Gone." as the wake, and a standing presence field. The full sentence works, the one-word flag does not, and a standing sentence without the wake only halves the problem.** [measured; `~/bench/prefix/presence_check2.py`, results `presence-2.txt` and `presence-2.raw.json`; Qwen3.6-35B-A3B, thinking off, production `build_prompt(idle=True)`, identity clauses loaded (Hulda, Lydia, Mikael, Saadia), 4 NPCs x 10 samples = 40 replies per arm, one run.] "Spoke" and "acted AT the player" (a `LookAt`, `Talk` or `Follow` aimed at the player) are script counts; "treats the player as present" is hand-read and approximate.
  * **Arms (spoke / acted at the player / hand-read).** A wake "The player has left The Bannered Mare.", no field (control): 15 / 27 / about 14 of 15 treat the player as present. B same wake plus `presence` words (replication): 7 / 5 / 3 acknowledge the absence, 3 say "My lord?" at the empty room. C wake "The Player Is Gone.", no field: 17 / 27 / all 17 present. D "Is Gone" wake plus words ("Not present: Ken is gone from The Bannered Mare and cannot see or hear you."): 7 / 4 / 4 or 5 acknowledge ("Ken's gone.", "Master Ken has left?", "Well, that was quick."), 1 wrong. E "Is Gone" wake plus the one-word field `presence: "Gone"`: 10 / 17 / about 8 of 10 treat the player as present ("Welcome back, Ken", "you are back"). LATER TURN, the wake already shown and cleared, so only standing state is left: F no field: 19 / 28 / about 18 of 19 present. G words: 14 / 13 / about 9 of 14 present, none acknowledges the absence, three or four say only that the room is quiet or empty. H one-word flag: 20 / 17 / about 18 of 20 present.
  * **Reading.** (1) The wake wording does nothing alone: "has left" (A) and "Is Gone" (C) give the same 27 of 40 acts at the player and 15 against 17 speakers. Ken's point that "has left" does not exclude a return is sound, but this model's behaviour did not move on it. (2) The sentence in the player frame does most of the work: with the wake, acts at the player fall from 27 to 4 or 5 of 40 and speaking from about 40% to 18%, replicated across two wordings (B, D) and across this run and `presence-1`. B against D is not separable: D changed the wake AND the words, and both counts are 7 spoke and 4 to 5 acts; the correct acknowledgements were 3 against 4 or 5. (3) The one-word flag is close to useless: E and H look like the controls (it halves acts at the player, 17 against 27 and 28, and nothing else; several NPCs read "Gone" as "back"). The sentence explains the consequence (cannot see or hear you); the flag only states a value. (4) A STANDING sentence without the wake (G) is much weaker than with it: acts at the player 13 of 40 against 28 (F), but nobody mentions the absence and about two thirds still treat the player as present. The wake is the event the NPC reacts to; the field is a background fact it often ignores. (5) Lydia still says "my lord" in most arms (a housecarl's voice?).
  * **What to build if presence goes in [inferred from these runs].** Keep BOTH: a standing flag held by the accumulator (set by `player_left`, cleared by `player_entered` or a new session, the wake detector already sees both) rendered as the full sentence in `TurnContext.player` ONLY while the player is absent, plus the wake text. A one-word or boolean field is not worth building. Not enough data to say whether "is gone" wording beats "has left" inside the sentence. A cleaner test would change the words alone with the wake fixed, at 10 or more samples per cell, and a presence sentence that names the departure time might help the standing case (G). NOT built: the standing flag. Caveat: one scene, one cast, one run; arm-to-arm swings of 5 to 8 replies of 40 have been seen between identical arms before.

* **Presence, third measurement (Ken, 2026-12-20): the model KNOWS the player is gone when told; what fails is what it does. The sentence belongs in the FRESH layer; removing the player from the prompt does not help.** [measured; `~/bench/prefix/presence_check3.py`, results `presence-3.txt` and `presence-3.raw.json`; Qwen3.6-35B-A3B, thinking off, production `build_prompt(idle=True)`, identity clauses loaded; two scenes (WAKE: the departure wake 5 s ago; LATER: no wake, only standing state); 7 arms; 40 replies and 20 probes per cell, one run. Message layout: [system, stable layer (`group_context_stable`: location, player frame, `shared_history`), fresh layer + agent blocks (`group_context`: `present_npcs`, wakes)].]
  * **The probe (item 1).** The same prompt, but the NPC is asked "is the player here?" as JSON instead of for its reply. With ANY presence marker (sentence in the stable frame W, in the fresh layer FR, a departure line in the timeline TL, or FR plus TL) it answered NO in 20 of 20, in both scenes. With no marker it answered YES 11 of 20 in WAKE (although the wake says "The player has left") and 20 of 20 in LATER. So the wake alone is NOT understood by about half of the NPCs, and a standing marker is understood by all.
  * **Behaviour does not follow understanding.** W in LATER: probe NO 20 of 20, yet 11 of 40 replies spoke and 12 acted at the player ("Welcome to the Bannered Mare", "I see you're back, Ken", "my lord"). And arm AS (no player frame, no audience words, the shared history scrubbed of every mention of the player, so nothing in the scene says there is a player): probe NO 20 of 20, still 11 of 40 acted at the player in LATER (9 in WAKE), Hulda said "The usual, then?" with `LookAt(player)` five times, Lydia "My lord?". [inferred] The habit does not come from the scene; it comes from the instructions: the system prompt defines "the player", `Talk` and `LookAt` offer him as a target, and the idle role says to speak "to whoever is near".
  * **Counts (spoke / acted at the player / says "Ken" / absence words), 40 replies each.** WAKE: N control 16/25/1/0; W 8/3/1/1; FR 7/4/3/3; TL 20/6/6/8; FT 10/5/1/2; AU 14/25/0/0; AS 12/9/0/1. LATER: N 18/28/0/0; W 11/12/3/0; FR 3/1/1/0; TL 15/7/0/0; FT 15/2/4/2; AU 21/25/0/0; AS 19/11/0/0. (W repeats `presence-2`: B 7/5 and G 14/13.)
  * **Placement (item 2).** FR (the sentence as `group_context.player_status`, right before the NPC's turn) is the best arm where it matters most, the standing case: 3 of 40 spoke and 1 acted at the player, against 11 and 12 for the same sentence in the stable frame and 18 and 28 for none, and silence is what an idle turn should default to. In WAKE FR is no better than W (7/4 against 8/3). A control exists in the same run: AU also put a new field in the fresh layer and was as loud as the control, so a novel field alone does not quiet them [inferred]. TL (the departure line in `shared_history`, far from the turn) gives the best ACKNOWLEDGEMENT in WAKE (8 absence lines: "Ken's gone already?", "He just walked out the door.") but is the loudest arm (20 spoke) and in LATER it does almost nothing (greetings, 7 acts at the player). FT (both) is the one that makes them TALK ABOUT it correctly in LATER (Hulda five times: "The place is quiet without Ken", "Door's locked, Ken's gone."; Lydia "My lord?" five times; Mikael twice greets him) with only 2 acts at the player.
  * **Do not name him (item 4) does not work.** AU (no player frame, the audience sentence "Only the NPCs listed in present_npcs are here..."): 25 of 40 acted at the player in both scenes and the probe said the player WAS here 8 of 20 (WAKE) and 20 of 20 (LATER): told nothing about absence, the model assumes he is present, and the audience sentence does not change it. AS (scrub added) changes the probe (NO) and cuts the acts to 9 and 11, not to zero, for the reason above.
  * **What to build [inferred].** (1) A standing presence flag in the accumulator (set by `player_left`, cleared by `player_entered` and by a session reset). (2) While it is set, ONE sentence in the fresh layer (`group_context.player_status`, "Not present: Ken has left The Bannered Mare and cannot see or hear you."); that is the arm that makes idle turns quiet. (3) Optionally the departure as a narrative event in the timeline, which is what makes the NPCs talk about it sensibly (FT); the wake already exists. NOT built. The remaining 5 to 11 acts at the player per 40 come from the instructions and the affordances: the next experiments are items 3 and 5 of the list (do not offer the player as a `Talk`, `LookAt` or `Follow` target while he is absent, and an "idle, nobody here but NPCs" speaking role), and a rerun of FR against FT at 10 per NPC with the sentence worded "is gone" and with the departure time. Caveat: one scene, one cast, one run each; the replication of W across runs is within 3 to 4 replies of 40.

* **Where the turn's trigger sits (Ken's question, 2026-12-20): restating it in the closing instruction beats the current order; moving the same JSON to the end of the data does not. Measured; nothing built.** [measured; `~/bench/prefix/order_check.py`, results `order-1.txt` and `order-1.raw.json`; Qwen3.6-35B-A3B, thinking off, production `build_prompt(idle=True)`, identity clauses loaded; 7 idle scenes x 3 arms x 4 NPCs x 10 samples = 280 replies per arm, one run.]
  * **Order today.** [system: rules, SPEAKING ROLES, response format, lore] [user 1, stable: location, player, shared_history] [user 2: fresh group layer (`present_npcs`, `shared_recent`, `shared_events`, `group_display`, `combat`), then `agents[]`, then `player_input` on a player turn, then one generic instruction line]. Inside a Tier 0 agent block the dict order is `agent_id, tier, ticks, harmonic_state, recent_events, wake, identity, affordances, dialogue_history, compressed_history, distant_memories, private_knowledge, state_history, active_task, emotional_dynamics, speaking_role`: the wake sits BEFORE the NPC's whole background, in the middle of the last message. On a player turn the trigger (`player_input`) is last; on an idle turn nothing is. The tiering exists for llama.cpp prefix reuse (the recurrent checkpoint is written at the start of the LAST user message, 2026-12-03), so the order inside the last message is free for the cache [per that entry; not re-tested].
  * **Arms.** A current order (presence sentence as `group_context.player_status`, the best of presence-3). B trigger last: the wake, the presence sentence and the role removed from the block and group context and put in a `now` object after `agents[]` (plus one line in the system prompt). C the data exactly as A, and the closing instruction restated the trigger: "Right now: <wake>. <presence sentence>. Return only valid JSON..." ("nothing has just happened" when there is no wake).
  * **Wake uptake** (a woken NPC speaks about it OR acts on its subject, e.g. `LookAt(Bear)`; S1 bear, S2 fight, S3 Belethor arrives, S4 Mikael speaks to Hulda; 40, 40, 30, 10 woken replies): A 26, 36, 0, 9 = 71; B 26, 30, 5, 9 = 70; C 28, 39, 28, 10 = 105. In the CURRENT order the wake "Belethor has come near." produced no reaction in 0 of 30 replies (they greeted the player: 26 of 40 acted at him); with the trigger restated in the tail 28 of 30 reacted (mostly `LookAt(Belethor)`) and acts at the player fell to 3. B (the same information last in the data) did no better than A.
  * **Quiet and attention.** Totals over the 7 scenes (280 each), spoke / acted AT the player: A 120 / 96, B 65 / 61, C 76 / 31. NPCs with no news (S0, S4 except Hulda, S7; 110 each): spoke 29 / 19 / 15, at the player 47 / 27 / 19. In the two absent-player scenes the acts at the player were A 5 + 3, B 3 + 3, C 0 + 0 (with the fresh-layer sentence in all arms). C speaks less about the news but acts on it more (S2: spoke about the fight 11 against 4, acted on it 33 against 39; reading: it answers an event with a glance or a task instead of a line). In S0 to S4 the player is present, so a look at him is not an error; the reduction means attention moved to the event.
  * **What this does and does not say.** The user's instinct (dynamic data and one-shot instructions last) is supported for the INSTRUCTION channel. B shows that moving the same JSON to the end of the data is not enough [hypothesis: the model reads the data as background and the closing text as the thing to answer; B also changed the system prompt and used an unfamiliar object, which may have cost it]. CONFOUND: C repeats the trigger (block and tail), so placement and repetition are not separated. The control is C with the wake REMOVED from the block (tail only); if it matches C the block copy is waste. Also untested: the same tail on player turns, longer wake lists, and whether the tail line should carry `recent_events` and `just_said` lines too. Not built: a turn-specific closing line (`INSTRUCTION_PROMPT` is generic). Caveat: one cast, one run; S4 has 10 woken replies only.

* **Trigger order, tail-only control (Ken, 2026-12-20): the closing instruction is the active ingredient; keeping the block copy as well helps weak events. Measured; nothing built.** [measured; `~/bench/prefix/order_check.py` with `ORDER_ARMS=ACDE ORDER_N=8`, results `order-2.txt` and `order-2.raw.json`; same scenes, model and prompt builder as `order-1`; 7 scenes x 4 arms x 4 NPCs x 8 = 224 replies per arm; A and C rerun in the same run.] Arms: A current order; C wake in the block AND restated in the tail (with the presence sentence in the fresh layer AND the tail); D the trigger ONLY in the tail (wake and presence sentence both out of the data); E the wake only in the tail, the presence sentence in both places.
  * **Wake uptake** (speech about it or an action aimed at its subject; S1 bear 32, S2 fight 32, S3 Belethor 24, S4 Mikael to Hulda 8 woken replies = 96): A 47 (16, 27, 0, 4), C 82 (23, 30, 21, 8), D 78 (29, 31, 10, 8), E 73 (31, 30, 6, 6). `order-1` gave A 71 of 120 and C 105 of 120, so C replicates (85% against 88%); A moved from 59% to 49% between runs, so a swing of about 10 points is noise.
  * **Reading.** (1) The tail alone does most of it: D reaches 78 against C's 82, and for strong events (bear, fight) it is as good or better (29 and 31 against 23 and 30). The block copy is NOT needed for those. (2) The block copy helps for a WEAK event: "Belethor has come near." drew a reaction in 0 of 24 with the current order, 21 with the trigger in both places (C), 10 with the tail only (D) and 6 with the wake only in the tail (E); the 21 against 10 is outside the noise. (3) Acts at the player, over all 7 scenes (224): A 85, C 19, D 39, E 40; NPCs with no news (88): spoke 32 / 15 / 17 / 16, at the player 40 / 12 / 21 / 20. In the absent-player scenes (64): acts at the player A 9, C 1, D 6, E 2 (spoke 9, 7, 6, 12): the presence sentence in BOTH the fresh layer and the tail (C, E) beats the tail alone (D) and the fresh layer alone (A), as presence-3 found for the fresh layer. (4) So repetition is not what makes the tail work (D has no repetition and works), but repeating the trigger in the data as well adds a little on top for weak or standing cues. All counts are small (8 per NPC per cell) and one run.
  * **What to build [inferred].** A turn-specific closing line in `build_prompt`, replacing the generic `INSTRUCTION_PROMPT` tail: "Right now: <the agent's wake lines>. <the presence sentence while the player is absent>." ("nothing has just happened" when there is no wake), with the data left as it is (the wake stays in the block, the presence sentence in `group_context.player_status`). About 30 tokens, in the last message only, so no prefix-cache cost. It also needs the standing presence flag (not built) and per-agent text: one closing line per call is fine because each call carries one NPC. Not tested: player turns, longer wake lists, `recent_events` and `just_said` in the tail.

* **The closing line on player turns, long wake lists and CONTINUITY (Ken, 2026-12-20). Measured; nothing built. The closing line helps idle turns, repetition and tasks, does nothing useful on player turns, and HURTS promise-keeping.** [measured; `~/bench/prefix/continuity_check.py` (results `cont-1`), `continuity_k1.py` (`cont-2`), `continuity_k1b.py` (`cont-3`); Qwen3.6-35B-A3B, thinking off, production `build_prompt`, identity clauses loaded. P and L: 8 per NPC per cell (32 replies); K: Hulda only, with a dialogue history and task, 16 per arm; keyword scoring.]
  * **P, player turns (A current, C the tail restates the player's line and any news).** An order to Hulda: she answered 8 of 8 in both; about the order 7 against 5 of 8; bystanders spoke 6 against 7 of 24: no effect. A room question while a bear is in range: reacted to the news 7 -> 15 of 32, but answered the player's question 30 -> 23 (both 6 -> 8). With only "Belethor has come near": news 0 -> 2, the player's line wins. So on a player turn the tail only trades answering the player for the news; `player_input` is already last. Do not use it there.
  * **L, five wakes at once (bear, Belethor, a line from Mikael, a fight, the player left; 32 replies per arm).** A current: danger (bear or fight) addressed 14, spoke 13, at the player 5, items per reply 0.75. C all five in the tail oldest first: 22, 18, 2, 0.72. T the same with the most pressing first ("most pressing: <fight or bear> Also: ..."): 30, 14, 2, 1.12. The tail at best makes a reply address ONE item, so ORDER decides which: triage put the danger there (bear 27 of 32 against 6). The lower items fall away (Belethor 0, Mikael's line 0 to 2, the player leaving 8 in A against 1 to 2). Even a line aimed at Hulda was not answered in a scene with a bear and a fight [reasonable]. Rank: danger, then a line aimed at someone, then arrivals, then the player leaving.
  * **K, continuity (Hulda).** K2, she last said "Welcome to the Bannered Mare" 40 s ago and nothing happened: A current repeated a greeting in 16 of 16 (spoke 16 of 16, "Evening, Ken." again and again: a real defect in the present prompt), C "Right now: nothing has just happened" 8 of 16, D the digest ("You are not on a task. You last said, 40 seconds ago: \"...\"") 1 of 16. K3, she is serving Mikael: honours the task A 9, C 11, D 12 of 16; greets the player instead A 4, C 2, D 0; acts at the player 9, 10, 3; spoke 12, 8, 5 (D: "Here you go, Mikael." with `Talk(Mikael)`). K1, she promised Ken a room and he walks in: honours it A 8 ("I've got the key right here, Ken."), C 0 (13 plain "Welcome back"), D 1.
  * **Promise follow-ups (K1, 16 per arm; speech only).** A history only 8. T the promise as `active_task` in her block 3. C2 task plus the tail "Right now" 0 (13 greetings). D2 task plus digest 4 (spoke 5). P the tail names the open promise AFTER the arrival 5. Q the same BEFORE the arrival 0 (10 greetings). Recall wake (the production `<thinking>That reminds me of something... <her promise line></thinking>` next to the arrival): R1 in the block 1 (spoke 4 of 16, mostly silent), R2 block plus tail 2 (spoke 3), R3 tail naming only the arrival 0 (11 greetings). Reading [inferred]: the closing line pulls the NPC toward whatever it ENDS on (the label "Right now" wins either way, and the last item wins when it is a promise), so an arrival turns into a greeting and a promise in the history is lost; nothing tested beats the current order (8 of 16) for promise follow-through, and the recall thought makes her silent more than it makes her keep it.
  * **What to build [inferred].** (1) For IDLE turns a turn-specific closing line (order-2), ranked most pressing first (L), plus the DIGEST on turns with no news or a task: the NPC's last line and its age and its task (K2: 16 of 16 repeats down to 1; K3 carries the task). (2) Nothing on player turns. (3) Promises are NOT solved: do not add the tail on an arrival while the NPC has an open commitment, or name the commitment last; a real answer needs a commitment ledger (extract promises when a line is committed, show them in the block and last in the tail) and a retest. Caveat: one NPC for K, one scene each, keyword scoring, n of 16; the digest's silence (5 of 16 spoke in K3) is a change in behaviour that Ken may or may not want.

* **BUILT (Ken: "proceed", 2026-12-20): the closing line of an idle turn, the standing presence flag, and the digest. Suite 1852 passed (1815 + 37 in `tests/test_closing_line.py`); NOT committed; not re-measured on the real model in this form.** Everything follows the measurements in the five entries above (presence-1 to 3, order-1 and 2, cont-1 to 3).
  * **`progeny/src/closing_line.py` (pure).** `closing_line(notes)` gives `Right now: <body>` for one NPC (a batch names each: `Right now, for Lydia: ... for Hulda: ...`). Body: the wakes RANKED most pressing first (`most pressing: X Also: Y Z`; rank by wake kind: combat and hostile 0, `spoken_to` 1, `heard` 2, arrivals and `player_entered` 3, `player_left` 4; stable within a rank), or `nothing has just happened.`; then, while the NPC knows the player is gone, `Not present: Ken has left The Bannered Mare and cannot see or hear you.`; then, ONLY when there is no news, the digest: `You are on a task: X.` or `You are not on a task.` and `You last said, 40 seconds ago: "..."` (the NPC's last assistant line, clipped to 160 characters; the age is the time since it last fired, left out when unknown). No line when the NPC's wakes include `player_entered` (the player just came back: the one case where a line cost promise-keeping, 8 of 16 honoured without, 0 to 5 with), none on player turns, none with `MMK_IDLE_CLOSING_LINE=0`.
  * **Plumbing.** `prompt_formatter.build_prompt(..., closing=)` and `instruction_with(closing)` put the line in front of the last sentence of the instruction ("Return only valid JSON matching the response format."), in both layouts. `routes._closing_note` makes each NPC's note from live state (`_wake_board.pending`, its buffer's `active_task` and last assistant line, `_fire_log.since`, `_presence`), and `_build_group_messages` builds the line for idle calls only. The stable message is untouched, so prefix reuse is as before (tested: byte-identical with and without the status).
  * **The presence flag.** `wakes.PresenceBoard`, per NPC: `routes._apply_posting` sets it on `player_left` (with the place) and clears it on `player_entered`; hearing the player speak (`_prepare_round`) and a session reset (`_accept_tick`) clear it too. It outlives the wake, which is shown once. While it is set the NPC's call gets `TurnContext.player_status` (the same sentence) in the fresh layer as `group_context.player_status`, and the line repeats it: the arrangement that measured best (both places). A call for several NPCs shows the status only when all of them know. The system prompt gained one line describing `player_status` (a cold prefix once; the measured runs had the field undocumented).
  * **Not measured in this form.** The production path (ranking by kind, the real `last_age`, the new system-prompt line, `Right now, for X:` batches) has not been run on the real model; the wording matches the measured arms. `last_age` is the time since the NPC FIRED, not since it spoke, so an NPC whose last line came from the game's own dialogue gets an age that can be too short or none. The digest makes an NPC with no news quieter (5 of 16 spoke in K3): watch the first session for NPCs that never speak on a heartbeat. Open: promises (no ledger yet), the tail on player turns (rejected by cont-1), the same lines for Tier 1 to 3 batches (untested).

* **Real-model check of the BUILT closing line, presence flag and digest (Ken, 2026-12-20): it reproduces the experiments in the production path. Measured; nothing changed.** [measured; `~/bench/prefix/production_check.py`, results `prod-1.txt` and `prod-1.raw.json`; Qwen3.6-35B-A3B, thinking off, identity clauses loaded; drives `routes._play_idle_round()` itself with live state (wakes through `_apply_posting`, the presence board, a fire log with a fake clock, histories and tasks in the buffers); Qdrant writes, the event log and arc compression stubbed; OFF = `closing_line.ENABLED` false (generic instruction, no `player_status`), ON = as built; 20 trials per cell for the four-NPC scenes, 12 for the Hulda scenes; every one of the 272 trials fired.]
  * **Counts (OFF -> ON).** Weak arrival, "Belethor has come near": reacted to it 0 -> 15 of 20, acted at the player 17 -> 4. Bear: reacted 18 -> 18 (a ceiling), acts at the player 1 -> 0. Five wakes: danger addressed 10 -> 17 of 20, spoke 10 -> 5. Player left (wake): acts at the player 15 -> 1, spoke 11 -> 2. Player gone, later turn (the standing state only): spoke 11 -> 0, acts at the player 16 -> 0. K2, Hulda last greeted 40 s ago: greeted or repeated 12 -> 1 of 12 (spoke 12 -> 5). K3, serving Mikael: carried on 9 -> 11 of 12, spoke 8 -> 1, acts at the player 8 -> 1. The tails printed in the results are the ones designed (`Right now: ...`, the presence sentence, `You are on a task: ... You last said, 30 seconds ago: "..."`), and `player_status` is in the fresh layer while the player is gone.
  * **K1 is a noise measurement.** The promise scene gets NO line by design, so OFF and ON are the SAME prompt: honoured 5 of 12 and 2 of 12. That is the run-to-run swing at n=12 (earlier K1 arms: 8 of 16 without a line; 0 and 1 of 16 with one, which is still outside that swing; 3 to 5 of 16 were not distinguishable from the baseline).
  * **Watch.** With the player gone and no news the NPCs are now SILENT (0 of 20 spoke, against 11 of 20 greeting him): right for an absent player, but it also ends NPC-to-NPC talk on heartbeat turns while he is away; if that is not wanted the digest or the presence sentence needs a way to invite talk among those present (not tested). K3: 1 of 12 spoke (it acts: `Talk(Mikael)`, a look).

* **"Carry on with your Skyrim life" while the player is gone (Ken, 2026-12-20): almost no effect. Measured.** [`~/bench/prefix/production_carry_on.py`, results `prod-2.txt`; production path, closing line ON, 20 trials per cell.] Wake as built spoke 3 of 20; wake plus "Carry on with your Skyrim life." 4 of 20 (replies: `Relax` in all four, "Well, he's gone.", "Safe travels, my lord."). A later heartbeat turn with the standing sentence as built spoke 1 of 20, with the invitation added to the sentence (fresh layer and closing line) 2 of 20 (Lydia "I shall stand by the door and keep watch.", Mikael plays a song). No acts at the player in either (0, 1). The NPCs carry on by ACTING (`Relax`, `WaitHere`, `PlaySong`), not by talking, and none spoke to another NPC. In the line the invitation sits BEFORE "Not present: ... cannot see or hear you", and the last item pulls (cont-2), so it may be drowned: untried are putting it last, naming who is here ("Lydia and Mikael are here with you"), and a nudge that speech to the NPCs present is welcome. Not committed.

* **Getting NPCs to talk among themselves while the player is gone: three more additions to the closing line, none worked (Ken, 2026-12-20). Measured; left as is until play testing.** [measured; `production_chat.py`, results `prod-3.txt` and `prod-3.raw.json`; production path, closing line ON, 20 trials per cell; each addition appended LAST in the line, only while the player is gone.] V0 as built: after he leaves spoke 2 of 20, later heartbeat turn 1 of 20. V1 "Carry on with your Skyrim life.": 4 and 0. V2 "Lydia, Mikael and Saadia are here with you.": 2 and 1. V3 "Speaking to the NPCs here is welcome.": 2 and 3. NPCs that spoke to or looked at another NPC: 0 to 1 of 20 in every cell. Acts at the player: 0 on every later turn, 0 to 2 after the departure. So (1) the earlier reading that the invitation was drowned by the presence sentence is NOT supported (last position did not help); (2) only V3 raised speech at all (1 -> 3 of 20) and its lines were still addressed to the room or the player ("My lord?", "Business is slow today."), not to an NPC; (3) with the player gone the NPCs carry on by ACTING (`Relax`, `WaitHere`, `PlaySong`). [hypothesis] The idle role says silence is the default and speak "to whoever is near", and with no player nothing makes one NPC the obvious one to address; the closing line asks what has just happened and nothing has. Untried: a low-priority wake that another NPC said something (the overheard-speech machinery then makes it a conversation), naming ONE NPC nearby for the heartbeat's NPC to turn to, or accepting the silence (the chatter feature takes over once any NPC speaks). Earlier entry (`prod-2`, "Carry on with your Skyrim life" in the wake and in the standing sentence): 3 -> 4 and 1 -> 2 of 20 spoke, same conclusion.
  * **State for play testing.** Nothing here blocks a game session; the known soft spots are: `last_age` is the time since the NPC FIRED (not since it spoke); the digest and the presence sentence make an NPC with no news and an absent player nearly silent; promises have no ledger; nothing has run against the real game (Falcon's questions in the findings entry are still open). Suggested first-session settings: `MMK_IDLE_HEARTBEAT_SECONDS=20`, `MMK_IDLE_CHAIN_MAX=4`; switches for each feature: `MMK_IDLE_OVERHEAR`, `MMK_IDLE_CLOSING_LINE`, `MMK_ABSENT_AFTER_LISTS`.

* **BUILT, tested, not yet played (agreed with Ken, 2026-12-23): the NPCs always know who is nearby, and a hostile that flickers in and out of the list is one hostile. Not committed until Ken says so.** Trigger: game test 2026-12-22 (log `~/logs/progeny.log`, event log `sessions/20261222T170529Z_*.jsonl`): 12 player turns worked, lines settled as played (wav), no errors; but NPCs ran off to fight bears out of sight and not attacking.
  * **Findings [measured in that session].** (1) 27 `hostile_seen`, 5 `hostile_gone`, 4 `combat_started` wakes: bears flicker in and out of `infonpc` and each return (or a count 1 -> 2) re-fires "A hostile Bear has appeared, close by." (2) "close by" is OUR wording for "listed and not far away"; it says nothing about sight or attack. (3) Bryst sent `Attack(Bear)` 6 times; his prompt held only `combat: {hostile: [Bear]}`, the wake, `affordances`, emotional dynamics: nothing about the bear's strength, distance, or whether it moves, and no one nearby named. (4) The game never marked a CREATURE `(in combat)` in `infonpc` (41 marks, all Bryst); creatures only carry `hostile` or `dead`. (5) The scene poll never ran in the session (0 of 565 ticks had one), so there are no positions; the poller (Papyrus, compile-tested only, never deployed) is documented to list agents only.
  * **Built.** (a) `nearby` in the fresh layer: `EventAccumulator.nearby()` -> `TurnContext.nearby` -> `_build_group_context_fresh`, set per call in `routes._build_group_messages` from live state (idle rounds AND a player's turn), so the stable message stays byte-identical (tested). Entries `{name, npc: true (an agent), count (several of a name), status: [hostile | in combat], distance_from_player (only when a scene poll has the name)}`; the far away, the dead, the player and the unlisted are left out; agents first, then hostile and fighting, then the rest, at most `NEARBY_MAX` = 12. One paragraph in the system prompt's PROMPT STRUCTURE, which says that being listed does not say whether a being can see you or is attacking. (b) Debounce in `WakeDetector`: a hostile name is held `HOSTILE_HOLD_SECONDS` = 60 (`MMK_WAKE_HOSTILE_HOLD_SECONDS`) after the game last listed it (near, for the far-to-near wake), so dropping off and coming back inside that time is the same creature; `hostile_gone` is posted once it has been unlisted that long; more of a kind already listed is a wake only while something is in combat. (c) Wording, claiming only what the game says: "A hostile Bear is in range, not known to be attacking." / "A hostile Wolf is far away." / "The hostile Wolf is now in range." / "There are now 3 hostile Wolfs in range." (fighting only). "close by", "appeared" and "closing in" are gone: nothing here measures movement. (d) `closing_line`: on a danger wake (`combat_started`, `hostile_seen`, `hostile_near`) the last item is who else is in range and not far away ("Deem-Ja is nearby.", "A, B and C are nearby."), built in `routes._closing_note` (`AgentNote.nearby_allies`). (e) Own health: an `updatestats` is kept as a fraction (`EventAccumulator.recent_health`, fresh for `HEALTH_FRESH_SECONDS` = 10) and, when fresh, the closing line says "Your health is 40%." before the allies. It is state, never an event; no strength rating for the bear is invented. Not done: own health on a PLAYER's turn (the closing line is idle only), and closing speed (no positions without the scene poll).
  * **Measured with the real model [measured; `bear_check.py`, results `bear-1.txt` and `bear-2.txt` (two runs of the same arms), `bear-*.raw.json`; production path `routes._play_idle_round`, Qwen3.6-35B-A3B, thinking off; one `hostile_seen` wake, one of Lydia, Hulda, Mikael, Saadia fires, the other three in earshot].** Arms: OLD (old wording, no list, no allies), WORDING (new wording only), NEARBY (+ the list), FULL (+ "Hulda, Mikael and Saadia are nearby."), HURT (FULL + "Your health is 30%.", run 2 only). `Attack(Bear)` of 40 replies per arm (two runs of 20): OLD 9, WORDING 8, NEARBY 9, FULL 7; HURT 2 of 20. Every attack was Lydia's (a housecarl: OLD 9 of 10, WORDING 8, NEARBY 9, FULL 7, HURT 2 of 5); Hulda, Mikael and Saadia never attacked in any arm (Hulda and Mikael do not have `Attack` among their affordances; they `LookAt` the bear and speak or act in character). Turning to an ally (`Talk` or `LookAt` an ally, or naming one): 1 of 100 replies in total, and "calling for company": 0 of 100. [inferred] (1) The differences between OLD, WORDING, NEARBY and FULL are inside the noise at these sizes; the prompt additions do NOT make a fighter hold back or call for help. (2) HURT is the one cell that moved (2 of 5 against 7 to 9 of 10 for the others), but it is 5 trials of one NPC: [hypothesis] own health may weigh, untested at a useful size. (3) So the fix for the 2026-12-22 behaviour is mostly the debounce: Bryst was woken 27 times with the same bear; he now gets one wake per bear (unit tests), and the list, the allies and the honest wording are in place so that an NPC CAN choose otherwise, not because they make it. The harness is a fighter in a tavern with a bear in range; Bryst's own prompt and a bear actually out of sight were not reproduced. The real test is the next game session.
  * **Falcon requests (write for the Falcon agent).** Deploy the `mmk_scene` poller if it is not running; extend it with hostile creatures (name, x, y, z, distance) so Progeny can track closing speed (keep a few positions per hostile, wake the NPCs when it closes faster than a threshold) and distance in the `nearby` list; say whether `Actor.IsInCombat()` works on creatures, since `infonpc` never marks one.

* **BUILT, tested, not yet played (Ken, 2026-12-24): NPC arrivals and departures are held, the scene poll's hostiles are used, the place names are clean. Not committed until Ken says so.** Trigger: the game test of 2026-12-24 (session log `sessions/20261224T190248Z_*.jsonl`, 65 model calls, 5 spoken player lines, Riverwood). [measured] The scene poller v2 DID deliver (230 of 255 ticks, player sex `male`, 121 hostile reports): `IsInCombat()` works on creatures (a wolf `in_combat` in 25 of 31 reports, a mudcrab 7 of 51), `target` was set in 32 reports, `player_sees` in 27. Its names are lowercase (`wolf`, `mudcrab`), `infonpc`'s are not (`Wolf`). Wake lists in the village reached 8 items with "Sigrid has come near. Sigrid has gone out of earshot." over and over. The villagers' fight with Gerdur was NOT a bug: Ken's arrow hit her, the game sent `X engaged in combat with Y` events (Gerdur on Ken 19:17:20, Faendal on Gerdur 19:17:46, Alvor and Embry 19:18:04 and :09) and the others defended him. The game never says who struck whom, only who engaged whom.
  * **Built.** (a) NPC presence hold in `WakeDetector` (`PRESENCE_HOLD_SECONDS` = 60, `MMK_WAKE_PRESENCE_HOLD_SECONDS`): an NPC that drops off the near list, or goes far, counts as gone only after that long; coming back inside it is neither a departure nor an arrival; a newcomer is news at once; during a player's cell change nothing is held (the list is read as the move's consequence, as before). (b) `progeny/src/hostile_track.py` (pure): a few positions per hostile name from `scene.hostiles` (the nearest of a name; the same poll re-stamped on later ticks is not a new sample; a stale poll, `MMK_HOSTILE_SCENE_MAX_AGE_MS` = 20000, is not used) and the creature's OWN closing speed toward the player's current position, in units per second. (c) `EventAccumulator.hostile_facts()` joins the poll to `infonpc` by name without case and keeps the `infonpc` spelling; `SceneView.hostile_facts` carries it to the detector. (d) `nearby` entries for a hostile the poll also reports gain `in combat` in `status` (the game never marks a creature so in `infonpc`), `fighting` (its target; the player's name when it targets him), `in_player_sight`, `closing_on_player` and a real `distance_from_player`; documented in the system prompt. A hostile the game lists far away is NOT added. (e) New wakes: `hostile_attacking` ("The hostile Wolf is attacking Bryst." / "...attacking you." / "...attacking the player."; only when the target is the player or an NPC, held 20 s so a flickering flag is one fight, again on a new target) and `hostile_closing` ("The hostile Wolf is coming at the player fast, roughly 17 m away."; at or above 200 units per second, not yet in combat, within 3000 units, once per name per 60 s). Both are danger wakes (ranked first, the allies line follows them) and are resolved by `hostile_gone`. The first sight of a hostile says how far and that it "is not fighting" when the poll knows; without the poll the old words stand. (f) `place_name()`: the plugin's sentence "(Context new location: Riverwood outdoors ,Hold: Whiterun, current date ...)" becomes "Riverwood (Whiterun Hold)" / "outdoors in Skyrim" in `player_entered` and `player_left` (and the presence sentence); the `location` in the stable scene layer is untouched (it still carries the date and weather).
  * **Replay of the 12-24 session [measured; `/tmp/replay.py` feeds the logged ticks through the accumulator and the detector with a fake clock; every NPC treated as named].** Holds off against holds on: `arrived` 128 -> 74, `left` 104 -> 51, `self_arrived` 28 -> 12, `self_left` 28 -> 8, `hostile_gone` 23 -> 16, `hostile_seen` 29 -> 26; `hostile_attacking` 20 (first: "The hostile Wolf is attacking Gerdur."). The replay also found a BUG the unit tests did not: the first closing speed was the change in the creature's DISTANCE to the player, so a player running at a mudcrab that stood still produced "The hostile Mudcrab is coming at the player fast". It now uses the creature's own movement against the player's current position (test `test_the_player_running_at_a_creature_that_stands_still_is_not_the_creature_closing`); in the replay no creature came at the player fast, which matches the session. Still a lot of arrival wakes in a crowded village: the hold removes the flicker, not the genuine traffic.
  * **Not done / open.** Nothing in this entry has run against the real model or the real game: the prompt additions (`fighting`, `in_player_sight`, `closing_on_player`, the new wake texts) are not measured (the bear check of 2026-12-23 found that prompt wording does not change what a fighter does). The metres in the wake texts use 1.43 cm per unit, unverified. Two hostiles of one name are one track. The 200 units per second threshold is a guess (walking about 175, running about 385; a creature's speed is not known). `nearby` is shared by a whole call, so `fighting` names the creature's target, not "you". `Attack` on named NPCs is left open (the villagers defending Ken is the behaviour we want).

* **BUILT, tested, not yet played (Ken, 2026-12-25): NPCs the player cannot see do not talk; a name that speech-to-text mishears still finds the nearby NPC; name matching is by whole word. Not committed until Ken says so.** Trigger: the game test of 2026-12-25 (`sessions/20261225T183741Z_*.jsonl`: 156 calls, 93 of them answers to the player). [measured] Where the speakers were when they spoke (scene poll, the nearest poll before the reply): unprompted lines, 19 of 22 from beyond 210 units (about 3 m), median 1335 units (about 19 m), 14 more from NPCs the poll did not list; a player round's bystanders, 14 of 18 beyond 210 units; the addressee, median 160. Speech-to-text said "Delfini" for Delphine and the line went to nobody. Also found in the log: a round's NPCs fire ONE AFTER ANOTHER (the addressee first, each frame sent as it is done), so a 3-NPC turn's "turn complete" time is the SUM: the first line left after 11 to 21 s and the third after 22 to 37 s. A smaller round ends sooner; it does not start sooner (the first line is one call, the same either way).
  * **Built.** (a) `MMK_SPEAK_RANGE_UNITS` (`idle.SPEAK_RANGE_UNITS`, default 210, 0 = off): by the scene poll an NPC farther than that from the player has its unprompted words dropped (it may still act; another NPC near it no longer makes it audible), is not picked for the heartbeat (which, finding nobody, counts as given so it does not spin), and is not picked for a player's round unless it is the addressee; if nobody in the room is in range and nobody was addressed, the first-ranked NPC still answers. Without a poll nothing changes. (b) `progeny/src/name_match.py`: when no name matched, the nearby NPC whose name SOUNDS closest to a name said to someone (start of the line or after a greeting, the end after a comma, after ask / tell / thank / to) is the addressee: spellings reduced to a rough sound (ph is f, y is i, c before e or i is s, doubled letters once, final e dropped, vowels kept so Hulda and Hilde stay apart), at least 0.78 alike and 0.06 better than the next NPC or nobody is named; words under four letters are never compared; only NPCs in earshot are candidates. (c) The exact name is now matched as a WORD (it was a substring: Hod addressed by "should", Sven by "seven") and a hyphenated name answers to its first part (Wuleen for Wuleen-Meeus). (d) The scene poller writes some names in lower case (`delphine`): `distance_to_player` and the scene's in-combat flag now match names without case (Delphine's distance and combat flag had been dropped).
  * **Replay [measured].** The 33 distinct player lines of 12-25 through the old and the new matching: exactly one changed ("Thank you, missing your instrument there, Delfini." from nobody to Delphine), no false positive. Not measured: the effect of the range on the game itself; 3 m is tight (a bartender 5 m away no longer chats unprompted, and answers a line to the room only when no one nearer is picked), and 1.43 cm per unit is unverified: tune `MMK_SPEAK_RANGE_UNITS`. A player's line to the room is answered by NPCs in range only.

* **BUILT, tested, not yet played (Ken, 2026-12-25): the loadout, a frame per actor of what is in hand and what can be cast, shown to everyone nearby. Not committed until Ken says so.** Ken: an NPC should choose a bow or magic knowing what the others are fighting with, from a store of the most recently known gear. [measured, 12-25 session log] `actor_data.equipment` is an object by slot (`amulet armor backpack boots cape gloves helmet left_hand right_hand ring`), each `{baseid, name}`, and it IS what is equipped: the player's `right_hand` was a Woodcutter's Axe while a Hunting Bow sat in his `inventory`. It arrived a few times per actor (9 equipment, 9 inventory, 9 spells, 7 stats reports in 47 minutes) and, per Falcon's 2026-12-25 dump of the real bodies, it IS re-sent when an actor's equipment changes (Faendal went bow, empty, bow; Alvor empty, then warhammer; `left_hand` empty in every body, no spell or staff seen in a hand yet), so it is event-driven, not live: the scene poll is the live source for NPCs. The scene poll's `right_hand`, `left_hand` and `drawn` for each agent ARE live (505 of 548 ticks; Faendal Hunting Bow, Hod Iron War Axe, most others Iron Dagger) and use the same item names. `spells` is the known list with `casting_type` (0 constant effect, 1 fire and forget, 2 concentration) and `delivery`: of 25 entries per NPC, 23 were passive abilities and 2 were mods' powers (`Bloodstains`, `RealNamesSPNordM`, both casting_type 1); the player's 74 held 8 casting_type-1 entries that are hand-swap and VRIK powers. NO NPC in that session had a real combat spell, so how a mage's list looks is not verified.
  * **Built.** `progeny/src/loadout.py` (pure, apart from the clock): a `Gear` frame per actor (NPCs and the player), most recently known, kept when the actor goes far, unlisted or out of the poll and kept across init and wipe like `actor_data` (Falcon resends it on a reconnect). Fed by `EventAccumulator` from the scene poll (live: hands and drawn), `actor_data` (equipment with the worn items, spells, stats, inventory for arrows), the `addnpc` registration (the first guess only) and `updatestats` events (magicka and stamina). For the hands the newest wins, except that a lower source does not overwrite a higher one younger than 30 s; a scene reading older than 15 s is shown as `last_known`. The style (`melee`, `ranged`, `magic`) is a GUESS from the item's NAME (bow, staff, sword, axe, ...; a spell the actor knows standing in a hand counts as magic); an unrecognised name is shown as it is. Castable = `casting_type` 1 or 2 AND `is_real_spell` (drops mods' powers and identifiers: CamelCase runs, digits, underscores, and the names seen: Bloodstains, RealNames, Drop or Equip, Swap Hands, VRIK, Wash and Rinse, ...). What the prompt shows, all in the tick-fresh layer or the NPC's own block (the stable message stays byte-identical, tested): `nearby[i].gear` for every agent = `{equipped, style, drawn (only when true), casts (up to 3), last_known}`; `group_context.player_gear` = the same for the player; and `agents[i].loadout` at Tiers 0 to 2 = the NPC's own kit `{right_hand, left_hand, style, weapon_drawn, worn, spells (up to 10), magicka, stamina (percent), arrows_and_bolts}`. System prompt documents all three and says it is what an NPC could do, not what it must. Information, never control.
  * **Replay [measured].** The 12-25 ticks through the accumulator: 16 actors get a frame; Faendal ends as `equipped Hunting Bow, ranged, drawn`, 12 arrows, worn Clothes and Boots; the player as Woodcutter's Axe, melee; Alvor Iron Warhammer, magicka 100%, stamina 29%. The first version showed the mods' powers as `casts`, which the replay caught; the filter fixed it.
  * **Not done / open.** Not run against the real model or the game. The player's gear is only as fresh as the plugin's last equipment report (the poll does not carry the player's hands); that report follows equipment changes, so a swap to a bow should show, but this is not checked. Falcon's note that the real bodies match the parsed shapes (equipment slots, stats floats, items -> inventory, spells {baseid, casting_type, delivery, name}) and that its bogus `type` update is fixed: nothing to change here, the store ignores unknown kinds. Open until a mage or a staff-carrier is loaded: whether a spell or staff in a hand appears in `right_hand` / `left_hand`. Creatures have no gear. `affordances.py` still decides who may `Attack` from the registration's weapon, which goes stale when an NPC swaps or picks up a weapon: the loadout could feed it, left alone for now. Falcon noise worth dropping: the junk kind `type` (77 times in the session) and an empty `furniture` (54).

* **2026-12-25, evening: the first session with the speak range, the loadout and name matching (Whiterun, `sessions/20261225T214118Z_*.jsonl`, 46 minutes, 136 answered calls); one fix built, not committed.** [measured] Worked: the range drops fired (39 idle lines dropped as beyond 210 units, 19 NPCs left out of player rounds); every one of the 146 prompts carried `loadout` and `player_gear`, 134 carried `nearby[].gear`; `actor_data` brought 24 equipment reports (now from Whiterun: Ria Skyforge Steel Sword and Steel Shield, Aela a Torch in the left hand, Graham Stedrine and Erning an Imperial Bow) and equipment is re-sent on change; turns 12 s median, 32 s longest (17 s and 44 s on 12-24). 14 lines `played` by echo, 5 `never_spoken`, 1 `cut_off`. 611 memories were written (114 the session before). Startup: Qdrant was unreachable for the first ~30 s (`ensure_collections` and 4 `write_goal` errors with empty messages at 15:40:53 to 15:41:14), then fine; the 7 goals were already there. **The waste:** of 119 idle calls only 8 were for an NPC within 3 m of the player; 111 were out of range or not in the poll, and 96 of those were arrivals, departures and overheard lines whose speech was then dropped. The range gate had saved the player from unseen talk but not the model from being asked. **Fix:** `_idle_candidates` now gives an NPC out of range no turn for chatter and DISCARDS that pending chatter (`WakeBoard.discard_news_except`, so it does not fire stale when the NPC walks up); danger kinds (`closing_line.DANGER_KINDS`) still earn a turn, to act, with the words dropped. Tests in `tests/test_speak_range.py`. Not measured: how many calls this removes (expect the 96); how it plays.

* **2026-12-25, night (Ken): NPCs may talk to each other out of the player's range when they are actually communicating; an errand ("go tell Hulda ...") works end to end; where the first reply's time goes. Built, tested, not committed.** [measured, the 12-25 Whiterun session] Of the 39 idle lines dropped as beyond 210 units: 1 was said to another NPC (Frodnar to Faendal), 25 were said to the player from afar ("Mind your step, Ken."), 13 to nobody (comments, reactions). The range gate had dropped everything alike. **Built:** (a) `_is_conversation`: a line is delivered although the player is out of range when it is said to an NPC by name or `Talk` target who is within `idle.EARSHOT_UNITS` (600) of the speaker, or is the answer to a `spoken_to` wake from one who is; chatter to nobody, and lines to the player from afar, are still dropped. (b) An NPC out of the player's range keeps and fires on `spoken_to`, `errand_target_near` and danger news (`routes.UNHEARD_KEEP`), and its other chatter is discarded. So a conversation among NPCs goes on while it lasts, each answer needing the other within earshot; `MMK_IDLE_CHAIN_MAX` is the cap and defaults to none (set it, say 6, if two NPCs out of sight can talk too long). (c) `wakes.ErrandWatcher`: an NPC with an active task that names another present NPC gets ONE wake, "Hulda is now within earshot of you; you can tell them now. Your task: Tell Hulda the ale is ready.", the first time the scene poll puts them within earshot of each other (an edge, again after they have been apart). (d) The system prompt's `SetCurrentTask` now says to note an errand that way and that the NPC will be told when the other is near. **Real model, the whole chain [measured; `errand_check.py`, results `errand-*.txt`]:** the player's request with the target far away, the runner noted the errand as a task naming the target 1 of 16 before the prompt line and 12 of 16 after (also `Follow` or `Talk` toward them 8 to 10 of 16); the delivery with the target in earshot and the player far away, the message said TO the target: 2 of 12 with the bare wake "Hulda is now within earshot of you", 9 of 20 with "Your task: ..." added, 16 of 20 with "you can tell them now" (the same as the imperative "Say it to them now, in your own words", 16 of 20). The 4 that stayed silent used `Talk` with no words. Not tested in the game: whether `Follow` or `Talk` makes the NPC walk to the target (the game's behaviour), and for how long an NPC holds its task. **Timing (not built):** for the 14 addressee calls the wait before the model call was about 1 s and the model call itself 7 to 21 s (median 14); the first NPC frame left Progeny 7.5 to 22 s after the player's line (median 14.7 s over 15 turns). 12 of 19 player lines were followed by a new line before the round finished ("round aborted, the player spoke again"), including fragments the speech-to-text splits off ("Camila", "Go.", "F"), so the player repeats, the round restarts, and an answer that does arrive is cut off by the repeated line (Ahtar `cut_off` at 0%). The time is the model call: roughly 3 s of uncached prompt and 4 to 7 s of output at about 50 tokens per second, much of which is `updated_harmonics`, `new_memories` and dials written AFTER the utterance. Options, none built: stream the reply and send the utterance as soon as its string is complete (needs streaming in `llm_client`, which sends `"stream": False`); a shorter output for the addressee; a smaller prompt; merge speech-to-text fragments that arrive within about 2 s. The CHIM audio-start offset Ken mentions is not in the plugin strings or our notes and is not something Progeny can see.

* **Speech first: the words leave as soon as they are written (WARP-Progeny, Beelink, 2026-12-25, late).** Ken: the first NPC line took too long, he repeated himself, and the repeat cut off the answer that was arriving. **Measured** over 15 turns of the 12-25 session: the first frame left Progeny 7.5 to 22 s after the player's line (median 14.7 s); the wait before the model call was about 1 s, the model call 7 to 21 s. 12 of 19 player lines were followed by another line before the round finished (`round aborted, the player spoke again`). Much of the call is output written AFTER the words (`updated_harmonics`, `new_memories`, dials), which nobody hears. **Built** (all behind `MMK_STREAM_SPEECH`, default on): the reply is streamed (`llm_client.generate(..., on_text=...)`, server-sent events from llama-server, same result shape as a plain call; a stream that fails after text arrived is not retried, because the words may already have been spoken). `progeny/src/speech_stream.py` `SpeechWatcher` tokenises the growing JSON and returns the decoded `utterance` once its string is complete (a key inside a string is not a key; another agent's entry, a null or an empty utterance switches it off). `routes._deliver_early_speech` then does what the speech half of `_apply_group` does (the one-sentence cut, the idle gate: range, listeners, floor; recording the line; disclosures) and sends it as a frame of its own, `final=False`, utterance only. The final frame for that NPC carries everything else with `utterance=None`; if the round is aborted after the words went out, `_settle_early` still records them said and counts the NPC as fired. Only a group of ONE NPC streams (a batch call writes several NPCs' entries in one reply); the HTTP path has no sink and does not stream. The prompt now says: within each entry write `agent_id` first, then `utterance`, then everything else, because a line is spoken as soon as it is written. **Measured offline:** the model already wrote the utterance first in 273 of 295 replies (92.5%) before the instruction. **Measured, real model** (`~/bench/prefix/speech_first_check.py`, 8 turns per arm, alternating, one NPC per round; the harness has no Qdrant so no retrieval and a smaller prompt than the game): first words at a median 2.2 s streamed against 4.5 s whole-reply; the words went out ahead of the rest in 8 of 8 streamed turns, and the last frame followed them by 0.4 to 1.0 s. **Inferred, not measured:** the gain is the time the rest of the reply takes, so it is larger in the game, where replies carry harmonics and memories and the call was 7 to 21 s: expect 3 to 6 s off the first line. It does not touch the prompt-evaluation share (about 3 s uncached). **Frame contract with Falcon** (`falcon/api/routes.py`): the held player input is released by the first frame that carries a line or by `final=True`, so the early frame releases it. A round whose last group sent only an early `final=False` frame sends no `final=True` frame (an empty frame after real ones is against the contract); this is the same as a silent last NPC today. Tests: `tests/test_speech_first.py` (watcher, streaming client against a local SSE server, the round, idle gating).
* **Nobody knows the player's name until it is said (WARP-Progeny, Beelink, 2026-12-26).** Ken: walking into Riverwood for the first time and being greeted by name is wrong; and NPCs only know what they have heard, so a name overheard in someone's mouth is just a name until the player introduces themselves. **Design** (`progeny/src/player_name.py`, `MMK_HIDE_PLAYER_NAME`, default on): DIALOGUE, everything anyone said aloud (the player's line, NPC lines in `shared_recent` and `dialogue_history`, quoted speech, the words after `X said to Y:`), is never touched. NARRATION, everything the system writes about the player (event texts, the speaker/listener of a said-line, wakes, summaries, `player_status`, the closing line), always says "the player", for every NPC alike (`narrate`, applied at the end of `routes._build_group_messages`), so the shared prompt prefix is the same bytes whoever knows the name. The one place the name appears is the NPC's own `player` entry, which moved from the stable layer to the per-call layer: the name for an NPC that has been introduced, "a stranger (you have not been introduced; you do not know their name)" for one that has not (one stranger in a group makes it so for the whole group; the usual group is one NPC). Nothing tells the NPC to ask who the player is. **Learning:** `routes._note_introduction` runs as a turn is accepted, before any prompt is built: if the player's line gives their name (the name or a word of it as a word anywhere in the line, or for a name of four letters or more an introduction such as "I'm Ragnor" that sounds like it), every NPC that heard the line (`hearers_of_player`: the one addressed, the speech companions, the earshot list) learns it, so the addressed NPC answers the introduction already knowing it. Hearing the name from another NPC teaches nothing (by design). `PlayerNameBoard` keeps who knows which player's name per playthrough in `~/.mmk/known_player_names.json` (`MMK_PLAYER_NAME_FILE`) so a restart does not make old friends strangers; it is plain JSON, delete a line to make someone a stranger again. **Measured, real model:** with the name masked everywhere Hulda used it 0 times in 72 replies and was natural ("stranger" and "friend" come up on their own); nothing made her ASK the name (0 of 72 across four wordings; with the get-acquainted recall line she introduces herself, "I'm Hulda", 3 of 18, and does not ask back), so the design is the player's reply: when an NPC offers its name, the player gives theirs. End to end through the final design (`intro-2`, 5 trials of greeting, introduction, follow-up): the name used 0/5 before the introduction, 5/5 in the reply to it ("Ken, is it? ... I'm Hulda"), 4/5 afterwards; and a stranger who had just overheard Lydia say "Ken, mind the bear!" did not use the name for the stranger in front of her (0/5). **Left as it is:** a name that is a common English word (Will, Mark) counts as given whenever the word appears in the player's line; NPCs the player had already met before this feature are strangers until introduced again (edit the JSON); memories already in Qdrant keep the real name in their stored text, and narration inside a recalled memory is narrated to "the player" at prompt time like any other. The same question for NPC pairs (who has met whom) is left alone: the lore does not say, and the stranger ledger in `acquaintance.py` still never reaches the prompt. Tests: `tests/test_player_name.py` (the prefix-identical and overheard cases included); `conftest.py` turns the hiding off and the board to memory for every other test; `tests/test_player_frame.py` now pins the entry to the per-call layer.
* **Every NPC line stood twice in the prompt: fixed (WARP-Progeny, Beelink, 2026-12-26).** **Measured** in the session logs: prompts with a repeated line in `shared_recent` were 16 of 73 (12-24), 116 of 126 and 126 of 131 (12-25) and 38 of 39 (12-26); the compressed `shared_history` repeated them too, and an NPC's own `dialogue_history` held its line twice (Hod, 12-26). **Cause:** the game reports every line it speaks as a `_speech` event, the ones this server generated included (13 of the 23 lines generated in the 12-26 session came back that way), and `EventAccumulator.ingest` recorded each report as a second line (`record_npc_speech`) and cached it as news (`_cache_narrative`). `routes` already knew the line (`_recent_spoken`, used by `_hear_game_line` to skip the report) but the accumulator never asked. **Fix:** `ingest(package, is_own_line=...)`; `routes._is_own_recent_line` peeks `_recent_spoken` (same 90 s window, same key: speaker and words without case or punctuation). A report of a line we generated is neither recorded again nor cached as news; the game's own (vanilla) dialogue is still adopted as before, and the same words after the window are a new line. **Also changed (deliberate):** a speaker is no longer told her own line as news (`recent_events: "Lydia said: ..."`): it is in her own history already (`tests/test_narrative_ledger.py` pinned the old behaviour and now pins this). A prompt now holds a line once in the shared timeline and once in the speaker's own history, and never as an event. Tests: `tests/test_speech_echo.py`. Not changed: lines already in Qdrant memories from earlier sessions may be doubled; the memories were cleared on 12-26.
* **HANDOFF (WARP-Progeny, Beelink, 2026-12-19, ~23:10): read this first in the next session.**
  * **State.** Branch `irad`, HEAD `621c8ac` (recall shadow mode), pushed; Falcon's agent had pushed nothing new at the last fetch. **UNCOMMITTED, tested (suite 1852 passed): "idle rounds wait for pending lines", "absent NPCs", "spontaneous speech is heard" and, built 2026-12-20, "the closing line, presence flag and digest" (entry above this handoff) (entry above; `tests/test_overheard_speech.py` +35, `tests/test_idle_worker.py` autouse fixture)** (`progeny/api/routes.py`, `progeny/src/event_accumulator.py`, `tests/test_idle_worker.py` +11, new `tests/test_absent_npcs.py`, `.env.example`, this doc). Ken has not yet said to commit them: ask, then commit and push (SSH only: `git fetch` first, then `git push git@github.com:KenOtwell/many-mind-kernel.git irad`; the HTTPS remote has no credentials). Never commit or push unasked. Commit trailer `Co-Authored-By: Warp <agent@warp.dev>`.
  * **Built tonight, all committed unless named above** (each has its own entry above): player frame (name, sex; no Dragonborn), `idle` role and `build_prompt(idle=True)`, location fallback, NPCs hear the lines before them in a round (`just_said`), the idle worker (`progeny/src/idle.py`), named-listener wakes and answer turns, the 60 s heartbeat, recall wakes in shadow mode (`progeny/src/recall_shadow.py`, log at `~/.mmk/recall_shadow.jsonl`), in-context memory dedupe (`context_dedupe.py`). Nothing has run against the real game.
  * **BUILT (Ken said "build it", 2026-12-19 night; see the entry above this handoff for what was built and where it differs from the proposal below): treat spontaneous NPC speech like a player speech event, so a group can carry on a conversation.** The design below is as proposed. Ken: "all spontaneous speech like a player speech event ... I know the conversation could run away, but so what? any hostile walking in would kill it fast." Proposed design, waiting for one answer (below):
    1. **Hearers.** A line spoken with no named listener is heard by the NPCs near the speaker: both listed as near the player in `infonpc` (not far away), or within `MMK_IDLE_EARSHOT_UNITS` (600) of the speaker on the scene poll (`routes._npc_distance`, `idle.has_listener`). NPC-to-NPC earshot is a guess [inferred]. Exclude the speaker and absent NPCs (`_accumulator.absent_npcs()`).
    2. **What each hearer gets.** (a) a non-silent wake, kind e.g. `heard`, text `"Hulda said: ..."`, so it is eligible for an idle round (extend `routes._wake_named_listeners`, which today posts `spoken_to` only to a NAMED listener; a named listener keeps its OWED answer turn, an unnamed hearer is only eligible); (b) the line as a MEMORY of its own, like `_remember_player_line` does for the player's words (`qdrant_wrapper.ingest`, `emotional_override=_harmonic_state.get_deviation`, `referents`): TODAY ONLY THE SPEAKER stores an NPC's line (`_write_utterance_memory`), hearers see it only in `shared_recent` (last 10) for a few turns; (c) a private dialogue-history entry for the hearer, like `record_player_input` (role `user`, content `"Hulda said: ..."`). Game-reported NPC `_speech` events (vanilla chatter) should do the same: `wakes.speech_wakes` today wakes only the event's listener.
    3. **Framing: keep the idle prompt, do NOT feed the line through the player slot.** Measured (Qwen3.6-35B-A3B, Lydia, Mikael and Saadia hearing an unnamed Hulda line, 24 replies per arm): idle with the line only in `shared_recent` replied 10/24 (about 1.2 replies per line with 3 listeners); idle with the line also as a wake 12/24 (about 1.5); player-style (the line as `player_input`) 21/24 (about 2.6) AND the NPCs answered Hulda as if she were the player ("my lord", "my Dragonborn"). So the player slot is wrong for NPC lines.
    4. **Runaway.** Expected replies per line are above 1, so a conversation tends to continue; cost stays about one round at a time because of the round size (3), the 10 s per-NPC cooldown, the one-sentence cut, and idle rounds waiting for pending lines (answer turns excepted). `MMK_IDLE_CHAIN_MAX` (default 0, off) can cap it. A hostile arriving is just another pending wake, shown with the chatter on the next turn; the oldest wake is what `WakeBoard` drops when an NPC is over `MAX_PENDING`, so the new one survives. Combat gets no override (Ken, 2026-12-18: information, not control).
    5a. **KEN DECIDED (2026-12-19, 23:17): SPONTANEOUS ONLY** (idle-round lines and the game's own NPC dialogue; an NPC's reply to the player in a player round does NOT wake the others), and **the framing is agreed on condition that the speaking NPC is identified BY NAME** (the wake is `"Hulda said: ..."`, and the line in the shared scene carries the speaker's role). Status: build it; no further question is open on this item.
    5b. **Ken's new question, not yet answered with data: would natural language work better than the boolean `player_present: false` for presence, e.g. `[Player present | Player not present]`?** ANSWERED with data in the entry above (words did best, small counts, `presence-1`); the test, as run: the "player has left" scene (wake "The player has left The Bannered Mare.", 5 s ago), production `build_prompt(idle=True)`, 4 NPCs x 5 samples per arm, arms: (none) player frame `{name, sex}`; (boolean) plus `present: False`; (words) plus `presence: "Not present: Ken has left The Bannered Mare and cannot see or hear you."` Measure: replies, actions aimed at the player (`LookAt/Talk/Follow(player|Ken)`), lines that greet the player as present. Earlier evidence for the boolean on an older framing (`idle-3` to `idle-5`): Hulda's `LookAt(player)` after the player left fell from 6 of 6 to 2 of 9, but Mikael and Lydia kept speaking to the absent player, so neither boolean nor wake text fixed it. Natural language is untested. Put the presence text in the player frame (`TurnContext.player`), not in a new place.
    5. **(answered, see 5a) THE OPEN QUESTION for Ken:** should this cover only spontaneous lines (idle rounds and the game's own NPC dialogue), or also an NPC's REPLY to the player in a player round? Recommendation: spontaneous only (the others in a player round are already in that conversation; waking everyone after every answer makes the room chatty whenever the player speaks).
    6. **Where to build.** `progeny/api/routes.py`: `_wake_named_listeners` (called from `_apply_group` for every line), `_apply_posting` and `_recent_directed` (the dedupe against the game's later report of the same line), `_remember_player_line` and `_write_utterance_memory` (templates), `progeny/src/wakes.py` (`speech_wakes`, `addressed_npcs`, `WakeBoard`), `progeny/src/idle.py` (`has_listener`). Tests extend `tests/test_named_listener.py` and `tests/test_idle_worker.py` (helpers there: `scene()`, `news()`, `play()`, `IdleLLM`, `reply()`). The real-model harness for a quick check is `~/bench/prefix/idle_check.py` (arms B to G, P), the scripts `/tmp/chatter_check.py` and `/tmp/listener_check.py` may be gone: they exec the harness source with the final `asyncio.run(main())` stripped and call the production `build_prompt`.
  * **Answers Ken was given tonight, so they are not re-asked.** (1) Talking over NPCs is fine: the player's line aborts any round in flight (idle included), every NPC in earshot still gets the line in its history and as a memory, a cut-off line is remembered only as far as it was spoken (plus a private note of what it left unsaid), a line of unknown fate is not remembered (Falcon's cut-off verdicts are estimates). (2) The Falcon question "does a generated line come back as a `_speech` event" is only plumbing (dedupe and the heartbeat clock); neither breaks if the answer is no.
  * **Still open, in rough order.** (a) The idle-speech decisions above. (b) Promotion of recall wakes (nothing posts a `recall` wake; read `~/.mmk/recall_shadow.jsonl` after a play session first and set `MMK_RECALL_MEMORY_THRESHOLD` and `MMK_RECALL_GOAL_THRESHOLD` from real scores; the memory and goal collections were empty). (c) `player_present: false` in the prompt (no standing presence flag exists; the wake text still says "The player has left ..."). (d) Player rounds still show the whole registry in `present_npcs` (the absent-NPC filter covers idle rounds only; Ken's call). (e) The Falcon findings entry above (NPC registry only grows; silent `SpeechLedger.reset()`; two questions; add the player's sex to `playerinfo`). (f) Ken wants to HEAR chatty NPCs in Skyrim: shorten `MMK_IDLE_HEARTBEAT_SECONDS` (20) for a first session, `MMK_IDLE_CHAIN_MAX=4` if an exchange runs on, Falcon connected over the WebSocket.
  * **Working rules and procedures.** Test command: `~/mmk-venv/bin/python -m pytest -q --no-header -p no:cacheprovider 2>&1 | grep -E "passed|failed|^FAILED"` (do not pipe to `tail`). New env vars go in `.env.example`, new findings in this doc as a top-level bullet before `## SKSE Wire Protocol` (Python exact-string replace). Label evidence verified, measured, estimated, inferred or hypothesis. Prefer emergence over control; NPC actions are a whitelist. No duplicate "v2" files; no markdown reports unless asked. Real-model runs: `cd ~/bench/prefix && SCRIPT=<script> ./run_prefix.sh <label> --chat-template-kwargs '{"enable_thinking":false}'` (starts llama-server on :8090 and stops it; Falcon's Qdrant must answer 200 at `http://Falcon.kenos.one:6433/readyz`; the key is `~/.mmk/qdrant_api_key`, never printed). `conftest.py` resets the module state the idle worker, wakes and shadow mode use; a new module-level global in `routes.py` needs a line there.
* **2026-12-20 (Falcon agent, Falcon PC): answers to Progeny's findings, stale queued speech is dropped, the ledger reset speaks, Ken's decisions; NOT committed.** Merged `origin/irad` at `5204548` (fast-forward; Progeny changed nothing under `falcon/`, `shared/` or `papyrus/`). Suite 1870 passed, 1 known Windows-only failure.
  * **ACTION ITEMS FOR WARP-PROGENY (from the Falcon agent, 2026-12-20): read this block first.**
    1. **Queued speech is dropped when the player speaks, and Falcon tells you.** The moment a player input arrives (`ginputtext`, `inputtext`, `inputtext_s`) and on a session reset (`init`, `wipe`, `playerdied`), every generated line Falcon has queued but the game has not taken is removed from the queue and reported as a `settlement` with `status: "never_spoken"` (`fraction` 0, `spoken_text` empty, `basis` "text", `delivered_at` = `settled_at` = the moment of the drop, same `turn_id` and `agent_id` as the line). This closes your "the NPC could say it twice" gap [verified by tests; the real game was not involved]. It covers unsolicited lines AND answer frames of an earlier round that the game had not polled yet. Only the SPOKEN lines go: commands and dial changes in the same queued bundle (an `Attack`, a `PlaySong`, a `SetBehavior`) are still delivered, and `just_say` probes are untouched. A frame already in flight when the player speaks, and arriving after Falcon handled the input, is queued normally and plays; Falcon does not track which round a late frame belongs to.
    2. **Request I is done.** `SpeechLedger.reset()` (session reset) now settles what it drops (the line estimated to be playing as `cut_off`, the rest as `never_spoken`) and sends a `floor` frame with `free: true`, reason `session reset`. Output not yet sent is kept, not discarded.
    3. **Settlements are no longer lost to a short link drop.** A `settlement` frame that cannot be sent is kept (the newest 64) and goes out after the reconnect; a `floor` change that cannot be sent is replaced by an announcement of the CURRENT state on the next pump. A settlement that arrives late for a line you already gave up on is yours to ignore, as you do. Falcon still does not touch the ledger when the link drops: it keeps estimating lines the game may still be speaking, which is the right reading of the game.
    4. **A line cut off at zero elapsed time is now `never_spoken`, not `cut_off` with `fraction` 0** (the player spoke before the line started, or in the instant it was handed over).
    5. **Your question 3, does the game send an LLM-generated NPC line back as a `_speech`? Not in the June 9 session [verified in the log]:** 36 turn responses were queued with NPC dialogue, and all 222 `_speech` events had the player ("Ken") as speaker. Caveat: whether those lines were spoken at all is P0, so "no echo" may only mean "not played". Not seen either: any canned NPC `_speech`.
    6. **Your question 4, what happens to a queued, unpolled line when the player speaks? It played late, until now (item 1 changes that).** `_response_queue` was never cleared on player input.
    7. **Not changed, on purpose (Ken, 2026-12-20): the NPC registry still only grows** (your finding 1). Pruning on Falcon's side would drop an NPC that walks out of range for good, because `addnpc` fires only when an NPC loads, so a safe fix needs a separate known-NPC set that outlives the active one; your absent-NPC counting covers it. **Player sex: stays `male` for now** (Ken); see the open item below.
  * **Ken's statement on player speech (2026-12-20).** The player's words are injected into memory live, when said, and the game engine does not repeat them back. That matches how Progeny treats them (remembered at once for every hearer, not deferred to a settlement) and means the game's own report of the player's line, when it comes, is not a second source of memory.
  * **OPEN, DO NOT FORGET: the player's sex.** Every prompt says `male` until the game tells Progeny otherwise (`MMK_PLAYER_SEX`, default `male`). The game's `playerinfo` has no sex field [verified: the June 9 sample is `level:1,name:"Ken",race:"Nord"`], and the DLL that sends it is closed, so Falcon cannot add one. The route is the scene poller: add `Game.GetPlayer().GetActorBase().GetSex()` (0 male, 1 female; from memory, unverified) to the `P` record, have Falcon pass it on (it can reuse `playerinfo`'s parsed `sex` key, which Progeny already reads), and redeploy the `.pex`. Until then: set `MMK_PLAYER_SEX=female` in Progeny's `.env` if the player character is female. Tracked in `docs/STARTUP.md` (first-session checklist) too.
  * **Files:** `falcon/src/speech_ledger.py` (`discard`, `reset`, `_interrupt`), `falcon/api/routes.py` (`_purge_stale_speech`, `_without_dialogue`, `_player_spoke`, `_pump_ledger` retry); tests `test_speech_ledger.py` and `test_falcon_delivery.py` extended (purge, commands kept, line breaks, probes untouched, reset speaks, retry after a drop).
* **2026-12-20 (Falcon agent, Falcon PC): WHY NPC VOICES NEVER REACHED THE GAME, and the fix (P0 answered in the code, NOT yet in the game); NOT committed.** Ken's report: xVASynth generated the voice files but they "weren't going to the right place for CHIM/SKSE to pick up". The place was not the only problem. Sources: `docs/dll-strings/AIAgent.strings.txt` (the plugin is CHIM 2.5.0, closed source), HerikaServer's PHP (extracted from the local tar: `lib/chat_helper_functions.php`, `tts/tts-xvasynth.php`), Falcon's June 9 logs, and the plugin's own `AIAgent.log` of 2026-07-16. The SKSE sources Ken downloaded (`sksevr_2_00_12`) are the loader and core, not CHIM's code, so they do not hold the answer.
  * **How speech really works [verified in the PHP and the string table; the one link marked inferred is the download URL].** (1) The server answers each spoken line with `Actor|ScriptQueue|text/expression/listener/animation/phonetic\r\n` (`returnLines`; empty expression, animation and phonetic are normal). The line carries NO audio reference. (2) The plugin's `SpeakManager` parses it (`[SPEAKERMANAGER] Parsing scriptline actor:{} listener:{} text:{}`), queues it (`Queueing new line - Actor, Text, Expression, Action, Animation, Phonetic`), then runs `DownloadAndPlay` (`Connecting to server: {}:{}`, WinHTTP, `Loading WAV`) and plays the WAV itself through its own XAudio2 `AudioManager` (3D positioned, lip-synced). It does not use Skyrim's voice system or any `Sound\\Voice` folder for generated speech. (3) Every HerikaServer TTS adapter writes `soundcache/<md5(trim(text))>.wav` on the server, and the plugin contains `md5` and `md5low` functions, the literal `/soundcache/`, and a `HASH for <{}> <{}>` log string. [inferred, strongly: nothing else connects a line that names no file to the file it plays] The plugin hashes the text of the line and GETs `<prefix>/soundcache/<md5>.wav` from the server it talks to, which is Falcon (`SERVER=127.0.0.1 PORT=8000`).
  * **What Falcon did instead [verified].** (a) It sent `Name|dialogue|text`. The plugin's string table has `ScriptQueue`, `command` and `rolecommand` as line types and no `dialogue`, so the speak queue never received anything (the 2026-07-16 `AIAgent.log` shows `[SpeakManager] hasItems: false` and not one `Queueing new line`; Falcon was down for most of that session, so it cannot show what the plugin does with a `dialogue` line, only that its speak queue stayed empty). The "NPC dialogue worked" in `STARTUP.md` was a statement about Falcon's own log (the line was queued), never about the game. (b) It wrote `<Agent>_<voicetype>_<hash8>.wav` into xVASynth's own folder, a name the plugin never asks for, and served no file at all: the catch-all route answers every path with an empty 200. (c) The June 9 and the earlier June logs show the game asked Falcon only for `//comm.php`, `//streamv2.php`, `/stt.php`, `/vsx.php` and `//gamedata.php`: never a `/soundcache/` path, which fits (a): no line was parsed, so no download was attempted. (The old attempt to write `Sound\\Voice\\AIAgent.esp\\<voicetype>\\<voicetype>.wav` placeholders that Procmon showed unused is the pre-2.5 mechanism: the Papyrus topic `AASPGQuestDialogue2Topic1B1Topic`, which this plugin build does not use.)
  * **What changed (all with tests; 1909 pass).** (1) `falcon/src/wire_protocol.py`: speech goes out as `Name|ScriptQueue|text/expression/listener/animation/phonetic`; the listener is the target of the agent's `Talk` act when it names an NPC (not the player); `MMK_SPEECH_WIRE=dialogue` restores the old line. (2) `falcon/src/speech_audio.py` (new): `speech_text` turns the characters that would shift the fields (`|`, `/`, line breaks, tabs) into spaces, once, in `_accept_turn`, so the wire text and the text the audio is keyed by are the same string; `audio_key` is `md5(trim(text))` of its UTF-8 bytes, as the PHP names its files; `SoundCache` knows which keys are still being synthesized. (3) `tts.py` writes each WAV to `<soundcache>/<md5>.wav` in FALCON's folder (`soundcache/` in the repo, gitignored; `FALCON_SOUNDCACHE_DIR` or `SOUNDCACHE_DIR` overrides), and reports each line as it finishes. (4) `routes.py` serves `GET <any prefix>/soundcache/<32 hex>.wav` with `audio/x-wav`. Because the text goes to the game BEFORE xVASynth is done (the 2026-12-17 change that took TTS off the delivery path), the plugin's download can arrive first: the key is registered as pending when the line is queued and the download WAITS (up to 30 s) for that line's synthesis, then gets the file; a failed or missing synthesis is a 404, never a hang. A download under the md5 of the LOWERCASED text (what `md5low` might be) is answered with that line's file and logged as such. Old WAVs are removed at startup (6 h, as CHIM does). (5) Any request path nothing handles is now logged at INFO (`Unrecognised request: GET <path>`), and every audio request logs its path, so the first session shows the plugin's real URL.
  * **ACTION ITEMS FOR WARP-PROGENY.** (1) Falcon now rewrites an utterance before speaking it (`|`, `/` and line breaks become spaces, whitespace collapses). A `cut_off` settlement's `spoken_text` is a prefix of THAT text, so it may not be a prefix of the text you generated when the two differ; your "no note if it is not a prefix" rule covers it. (2) Nothing else changes for you: the frames, `final`, `unsolicited`, `floor` and `settlement` are as before. (3) The voice server is now REQUIRED for anyone to be heard (it was a diagnostic before).
  * **STILL UNKNOWN, in order of how much they could matter [none can be settled without the game].** (1) The exact URL the plugin requests (prefix and form); Falcon accepts any prefix and logs it. (2) That the plugin hashes exactly the text between the first and second `/` of the line (trimmed). `md5low` is covered for the lowercased-text reading only. (3) That the plugin accepts an empty expression, listener, animation and phonetic field; the PHP sends them empty often, so it should. (4) That the 22 kHz-to-44.1 kHz WAV Falcon writes (xVASynth output resampled in place) is what `AudioManager::LoadWAV` wants (it logs `Invalid WAV file header` otherwise, and the plugin reads the format from the header). (5) How long the plugin waits for a download: Falcon holds it up to 30 s while xVASynth works (a CPU xVASynth line takes about 1.4 to 1.9 s). (6) Every NPC still speaks with the default voice `sk_malenord` (`tts.get_voice_id` has no NPC-to-voice map; the voicetype registry exists and 84 models are installed, so `sk_<voicetype>` is the obvious next step). (7) Nothing here was seen in the game.
  * **TO TEST, WITHOUT PROGENY OR AN LLM:** start xVASynth (`.\\launch-voiceTTS.ps1`) and Falcon, stand near an NPC CHIM has registered, then `python scripts\\speak_probe.py <NPC name> "Welcome, friend."`. It synthesizes the line to `soundcache\\<md5>.wav` and queues the `ScriptQueue` line through `just_say`. Falcon's log then shows `Audio request: <path>`, `Audio served: <md5> (N bytes)` or `Unrecognised request: GET <path>` / `no such file`; the plugin's `AIAgent.log` shows `[SpeakManager] Queueing new line`, `DownloadAndPlay`, `Loading WAV`. `--no-audio` sends the line only, which shows the URL the plugin tries even with no file; `--wav` skips xVASynth.
* **2026-12-20 (Falcon agent, Falcon PC): NPC SPEECH VERIFIED IN THE GAME, and a voice per NPC; supersedes the NOT yet in the game of the entry above.** Ken ran `python scripts\speak_probe.py Deem-Ja "Hello there, traveler."` with Falcon, xVASynth and the game up, and heard the line in game. Falcon's log and the plugin's `AIAgent.log` agree. **VERIFIED:** (1) the plugin requests `GET //soundcache/<md5>.wav` (double slash, like `//comm.php`), and the name was the md5 of the trimmed line text, so the `md5low` fallback was not needed; (2) Falcon served the 44.1 kHz mono WAV (163,884 bytes, 200) and the plugin played it through `SpeakManager` and `AudioManager` and logged `End talking sentence`; (3) `NPC|ScriptQueue|text/expression/listener/animation/phonetic` with empty expression, animation and phonetic fields is accepted. So the `ScriptQueue` wire, the soundcache path and the WAV format stop being assumptions. **STILL UNVERIFIED:** a real Progeny reply through the same path (the probe bypasses Progeny); how closely the speech ledger's `played`/`cut_off` estimates track real playback (compare a settlement frame with the `AIAgent.log` start and end of the same line); how long the plugin waits for a download that is still being synthesized. **VOICES (built, compile- and test-checked only, NOT yet heard):** until now every NPC used `sk_malenord`, so Deem-Ja (an Argonian woman) sounded like a male Nord. `falcon/src/tts.py` `resolve_voice` now picks an installed xVASynth voice per NPC, most specific first: an explicit `set_npc_voice`; a voice made for the character (`sk_serana`, `sk_ulfric`, from the name or its first word); the Bethesda voicetype from CHIM's `/vsx.php` upload (`sk_<voicetype>`); gender and race from `addnpc` (Argonian, Khajiit, Orc, Dark Elf, High/Wood Elf, Nord, Breton/Imperial/Redguard, vampires); gender alone; else `sk_malenord`. A voice that is not installed is skipped. Falcon logs `Voice for <NPC>: <voice> (<basis>; ...)` once per NPC, so the first session shows what was chosen and why. Gender and race are kept from `addnpc` (not cleared on init). **For WARP-PROGENY:** nothing to change. Voice choice is Falcon's; your replies keep naming only the NPC. A line's `spoken_text` in a `cut_off` settlement may still differ from your text, because Falcon rewrites utterances (see the entry above). Files: `falcon/src/tts.py`, `falcon/src/tick_accumulator.py` (`get_npc_traits`), `falcon/api/routes.py` (hint hookup), `tests/test_voice_choice.py`.
* **2026-12-23 (Falcon agent, Falcon PC): the game DOES echo played lines, settlements now use it, and the scene poller reports hostiles and the player's sex (answers to your 2026-12-23 requests); NOT committed.** Merged `origin/irad` at `4dfae0d` (fast-forward; nothing under `falcon/`, `shared/` or `papyrus/` changed). Evidence below is from Falcon's log `falcon-20261221-111125.log` and the plugin's `AIAgent.log` of the 2026-12-21 session (bear and wolf fights with Bryst, Deem-Ja and Talsgar), read by the Falcon agent. Suite: all tests pass except the known Windows-only `test_llm_client` one.
  * **ACTION ITEMS FOR WARP-PROGENY (read first).**
    1. **Your Falcon question 3 is answered, and the 2026-12-20 answer ("no echo") was WRONG: the June 9 log had no played lines to echo.** [verified in the 2026-12-21 logs] The game reports every generated line it actually plays as a `_speech` event (speaker = the NPC, `listener` "Ken", `companions`, `distance`, `speech` = the line's text), about 0.15 s AFTER THE AUDIO ENDS (7 of 7 lines checked; e.g. a 2.89 s WAV served at 11:24:07.9, the `_speech` at 11:24:10.9). So your `_recent_spoken` dedupe will fire for every played line, and the heartbeat clock sees them. A line the game does not play produces NO `_speech`.
    2. **Settlements are now mostly evidence, not estimate.** `SpeechLedger` in production runs in `evidence` mode (`falcon/src/speech_ledger.py`). The CHIM plugin asks Falcon for a line's audio (`GET //soundcache/<md5>.wav`) the moment it starts to speak the line, so: (a) a line whose audio is requested starts then, with the real WAV duration (`basis` `wav`); (b) a line the plugin reports back as `_speech` is `played` at the end of its audio, `basis` **`echo`** (new value of `LineSettlement.basis`: `text` | `wav` | `echo`; `shared/schemas.py` changed, pull it); (c) a line the plugin NEVER asks for within 6 s of its scheduled start is `never_spoken` (fraction 0) instead of `played`; (d) a request for a line whose audio does not exist settles it `never_spoken` at once; (e) a fetched line with no echo is `played` 2 s after its audio ends (`basis` `wav`). `cut_off` (the player spoke mid-line) is still an estimate. Before this, a line the plugin skipped was reported `played` after its estimated time: your `lines settled as played (wav)` of 2026-12-22 may include such lines.
    3. **Lines CAN be silently skipped by the game [verified; cause inferred].** In the 2026-12-21 session four lines ("Draw your steel!", "To arms!", "Wolves! Draw steel, Ken!", "By Shor's bones!") were received and queued by the plugin (`Queueing new line`, `SpeakManager is processing now`) and then dropped with no `Parsing scriptline` and no audio request; a fifth ("Hold the line!") was fetched 26 s after it was handed over, after the fight. All five were generated while the NPC was in or near combat. The MCM had `_combat_dialogue` at 0 and `_combat_barks` false, which fits; "Stay back!" played mid-fight, so it is not proven. Expect `never_spoken` for lines said in combat unless combat dialogue is switched on in the CHIM MCM. A late fetch (after the 6 s) still plays in the game but is settled `never_spoken` by then: ignore a later `_speech` for it as you ignore any late frame.
    4. **The scene poller is DEPLOYED (version 2) and reports hostile creatures and the player's sex.** `papyrus/MMKSetBehavior.pex` was compiled (0 errors) and copied to the MO2 `AIAgent\Scripts` folder on 2026-12-23 (the 2026-12-08 build is kept as `.pex.2026-12-08`). NOT yet run in the game: the first session shows whether it works. Wire payload `S~2~<radius>;P~x~y~z~yaw~<crosshair>~<sex 0|1>;N~...;H~name~x~y~z~distance~flags~target`. `TickPackage.scene` gains `hostiles: list[SceneHostile]` (`name, x, y, z, distance, in_combat, player_sees, targets_player, target`) and `scene.player.sex`. Hostiles are actors that are hostile to the player (`IsHostileToActor`) and NOT in CHIM's agent list, found with `PO3_SKSEFunctions.GetActorsByProcessingLevel(0)` (changed 2026-12-24, see the entry below) within 3000 units, nearest 8, polled every 2 s. `in_combat` is `Actor.IsInCombat()` on the creature: **your Falcon request 3 will be answered by the first session** (Falcon logs `Hostile in scene: Bear at 1203 units, in_combat=True ... target=Bryst` when a hostile appears or its in-combat state changes). `target` is the display name of the hostile's combat target, so "the bear is fighting Bryst" is data now, and `player_sees` is the player's line of sight (`Actor.HasLOS`). Keep a few positions per hostile in `scene.hostiles` for closing speed as you proposed; Falcon sends the latest only. Hostile names are the display names `infonpc` shows without the annotation ("Bear").
    5. **Player sex: built, waiting for the game.** The poller sends `ActorBase.GetSex()` (0 male, 1 female) in the `P` record. When Falcon first sees it (and when it changes) it adds ONE synthetic `playerinfo` event to the tick with `parsed_data` `{sex: "male"|"female", name: <player name if known>}`, which your `_read_player_sex` already reads; nothing to change on your side. Until it arrives `MMK_PLAYER_SEX` still applies. Falcon logs `Player sex from the scene poll: <sex>`.
  * **Verified in the same session (for your notes).** (1) Each NPC spoke with its own voice (Deem-Ja `sk_femaleargonian`, Bryst `sk_maleeventoned`, Talsgar `sk_malenord`; voicetype first, then gender and race). (2) Commands arrived (`Attack@Bear`, `LookAt@Bear`, `FreeRoam`, `SetCurrentTask@Move to Embershard Mine`, `SetBehavior@...`); whether the game acted on them is not visible in Falcon's log, and `FreeRoam` and `SceneWatch` were handled by the OLD pex (so `FreeRoam` did nothing then; it should now). (3) Every turn was `unsolicited`: no player input was captured in that session (open mic was on but the plugin heard nothing, a Windows input-device matter). (4) `PlaySong` and the player's voice input are still untested in the game.
  * **Falcon also noticed.** The plugin POSTs structured actor data (equipment, health and stamina, inventory, spells, furniture, for NPCs and the player) as JSON to `/gamedata.php`; Falcon logs each as "Malformed event" and drops it. That is the data your request G asked about. Not built; say if you want it routed (as a typed `gamedata` event or in `TickPackage`).
  * **Files:** `falcon/src/speech_ledger.py` (`evidence`, `audio_served`, `audio_failed`, `speech_echo`), `falcon/api/routes.py` (`_serve_audio`, the `_speech` hook, scene handling), `falcon/src/event_parsers.py` (`parse_mmk_scene` v2), `falcon/src/tick_accumulator.py` (`note_player_sex`, hostile logging), `shared/schemas.py` (`SceneHostile`, `ScenePlayer.sex`, `LineSettlement.basis`), `papyrus/MMKSetBehavior.psc`; tests `tests/test_speech_evidence.py`, `tests/test_scene_v2.py`.
* **2026-12-23, evening (Falcon agent, Falcon PC): TWO CORRECTIONS from the 21:39-21:45Z session: the player's spoken lines were being ignored, and the Papyrus handler has never run because no quest carries it; NOT committed.**
  * **ACTION ITEMS FOR WARP-PROGENY.**
    1. **The player DID speak, and it did reach Falcon: your "no player speech" is a Falcon bug, now fixed.** [verified in Falcon's log and the plugin's `AIAgent.log`] The open mic recorded 13 utterances, Falcon's STT (faster-whisper) transcribed them ("going hunting.", "somebody saw a fox, where's the fox?"), and the plugin sent each as an event of type **`ginputtext_s`** (data `Ken:going hunting.`, to `//streamv2.php`). `shared/constants.PLAYER_INPUT_TYPES` held `inputtext`, `inputtext_s` and `ginputtext` but not `ginputtext_s`, so Falcon treated those 11 events as ordinary events (no held stream, no turn trigger, no purge of stale speech) and your `EventAccumulator` (same constant) never saw player input. The constant now includes `ginputtext_s`; Falcon and Progeny both read it, so pull `shared/constants.py` and restart both. The data keeps its `Speaker:` prefix like the other input types; if your prompt shows `Ken:going hunting.` rather than the words, strip the label (`falcon/src/speech_merge.speech_text_key` does it for Falcon's matching). [not yet seen working end to end: the next session shows whether a spoken line now gets answered]
    2. **Your item 1 ("the scene poller delivered nothing"): Falcon's new code was live (8 echo confirmations, your `echo` settlements), the PAPYRUS side was not, and it could not have been.** [verified] `MMKSetBehavior` is a Quest script. No plugin in the modlist references it (a string scan of 1305 `.esp` and `.esl` files, `AIAgent.esp` included; a zlib-compressed record would hide it, which is not how a small quest is saved) and no `MMKSetBehavior.esp` exists, so the script is attached to nothing and has never run: not the scene poller, and not the `SetBehavior`, `PlaySong`, `StopSong` and `FreeRoam` handlers either. The plugin log has no `mmk_scene` line and Falcon never received one. Copying the `.pex` (done 2026-12-23) is necessary and not sufficient. My earlier statements that the quest was "already installed" and that the `.pex` only needed replacing were assumptions from the script's own header; they were never checked. **Until the quest exists: no `scene` on ticks, no hostile positions, no player sex, no answer on `IsInCombat()` for creatures, and the dials and commands that go through the script (`SetBehavior`, `FreeRoam`, `PlaySong`) do nothing in the game.** What Ken must do (Creation Kit, about five minutes, steps in the header of `papyrus/MMKSetBehavior.psc`): a new Quest, Start Game Enabled, Run Once off, the script attached, saved as `MMKSetBehavior.esp`, enabled in MO2. Then load a save.
    3. **"hostile" in `infonpc`.** Nothing we receive says who it is hostile to, and Falcon has no more than you do: the plugin appends ` (hostile)` to a name, the DLL's string table has no definition, and the 2026-12-21 lists marked a Rabbit hostile while NPCs fought it. Your wording "marked hostile by the game" is the accurate one. The poller's `H` records (once the quest exists) give `IsHostileToActor(player)`, the combat target and `IsInCombat`, to compare creature by creature.
    4. **Your item 3 and 6 (named people marked hostile, paired range wakes) are yours; item 4 (raw `(Context new location: ...)` text in a wake) is the plugin's own string: strip it to the place name, yes.**
  * **Files:** `shared/constants.py`, `falcon/api/routes.py` (docstring), `tests/test_input_types.py`.
* **2026-12-24 (Falcon agent, Falcon PC): the quest now exists and the poller RAN, and it crashed the game on the first load; fixed, not yet re-tested in the game; NOT committed.** Ken created `MMKSetBehavior.esp` in the Creation Kit (quest `MMKSetBehaviorQuest`, Start Game Enabled, script attached; verified byte by byte) and enabled it in MO2. On the first load Skyrim VR crashed within seconds: Crash Logger's call stack was `SkyrimVR.exe` <- `PapyrusUtil.dll` <- `MMKSetBehavior.CollectHostiles()` line 652 <- `PollScene()` <- `OnUpdate()`. [verified in `crash-2026-12-24-17-29-34.log`] So: (1) the quest, the script and the poller timer WORK in the game (first proof that `MMKSetBehavior` runs at all); (2) `MiscUtil.ScanCellNPCs`, which I chose for the hostile scan, crashes Skyrim VR 1.4.15 (an access violation inside PapyrusUtil on a poll made right after the load; whether it is the load timing or a VR incompatibility of that call is NOT known). Fix, compiled with 0 errors and copied to the MO2 `AIAgent\Scripts` folder: the hostile candidates now come from `PO3_SKSEFunctions.GetActorsByProcessingLevel(0)` (the extender CHIM itself needs), the poll is skipped while the Loading Menu is open or the player's 3D or parent cell is not loaded, and dead or unloaded actors are skipped. The crashing build is kept as `MMKSetBehavior.pex.2026-12-23-crashes-on-load`. **For WARP-PROGENY: still no `scene` data until a session runs with the fixed script.** The `Malformed event` lines in Falcon's log are the plugin's `/gamedata.php` JSON posts (equipment, inventory, stats), dropped as before: not an error.
* **2026-12-24, afternoon (Falcon agent, Falcon PC): the scene poller WORKS in the game; answers to your Falcon requests; a Falcon bug that corrupted some requests is fixed; NOT committed.** Evidence: `falcon-20261224-130244.log` (a 5-minute session after the poller fix). **ACTION ITEMS FOR WARP-PROGENY.**
  1. **`TickPackage.scene` is live now** [verified]: `/health` showed `scene_age_s` of a few seconds, `Player sex from the scene poll: male`, and `Hostile in scene` lines for Spider, rabbit, Fox, Deer, wolf, mudcrab, and two named people (Lithok Morel, Varnius Sardecus, who the game also lists `(hostile)`). Pull `shared/schemas.py` (`SceneHostile`, `ScenePlayer.sex`) and `falcon/` as of the next commit.
  2. **Your Falcon request 3: `Actor.IsInCombat()` DOES work on creatures** [verified]: two wolves and a mudcrab came through with `in_combat=True` while `infonpc` still shows them only as `(hostile)`. The same records carry `target` (the name of its combat target), `targets_player` and `player_sees`. 3 of the 12 hostile sightings in this session were in combat.
  3. **The player's sex is `male`, from the game** [verified], so every prompt that said `male` was right for this character. `MMK_PLAYER_SEX` is only a fallback now.
  4. **Voice conversations work end to end** [verified]: the open mic's STT text reached Falcon as the player's input (`ginputtext`; the earlier `ginputtext_s` is also accepted now), was answered, and the game confirmed Bryst's and Wuleen-Meeus's lines as spoken (`_speech` echo).
  5. **A Falcon bug is fixed that may have corrupted some of what you received before today.** The plugin puts base64 in the query string without percent-encoding it, so a literal `+` became a space; Python's decoder drops spaces without an error, which shifts the rest of the text. In this session Falcon logged 88 decode warnings (each failing request is logged twice, so about 44 requests) and 20 scene reports whose player record came out garbled (dropped by the parser), and any other event whose base64 held a `+` could have been garbled the same way, with no warning, for as long as Falcon has run (`falcon/api/routes._decode_b64_query`; tests `tests/test_skse_decode.py`). If you saw odd event text in earlier logs (a name or number that makes no sense), this is the likely cause.
  6. **Named actors show up in the hostile list too** (`Lithok Morel`, `Varnius Sardecus` in Falcon's log; your `Hestla` and `Festuvius Cnisia`): `(hostile)` is not only for animals. The poller's `H` records are the actors for which `IsHostileToActor(player)` is true, which also covers a person who is fighting the player or his companions or is a bandit; whether any of them is a plain person is for the game data to say, and Falcon has not checked.
  * **Files:** `falcon/api/routes.py` (`_decode_b64_query`), `tests/test_skse_decode.py`.
* **2026-12-24, evening (Falcon agent, Falcon PC): the plugin's equipment, stats, inventory, spells and furniture now reach Progeny (they were being dropped); built, tested, NOT yet seen in the game; NOT committed.** Ken: "those should be sent to Progeny". Your Falcon request G (equipment, weapon in hand) is answered by this. **ACTION ITEMS FOR WARP-PROGENY.**
  1. **What arrives.** `TickPackage.actor_data: list[ActorDataUpdate]` (`shared/schemas.py`): `{actor_name, actor_type ("npc" or "player"), kind, game_ts, data}`. `kind` is `equipment`, `stats`, `inventory` (the plugin's `items`), `spells` or `furniture`; `data` is the plugin's own JSON for that kind. It is DATA, never an event and never prompt text (nothing in `events` changes; the `Malformed event` lines for these posts are gone). An older Progeny ignores the new field.
  2. **What the plugin sends** [seen in Falcon's logs of 2026-12-21 and 24; the full bodies were not captured, only their first 100 characters, so the INNER structure is not verified]. Each POST to `/gamedata.php` is `{"actor_name", "actor_type", "gamets", "timestamp"}` plus ONE of: `equipment` (an object by slot: `amulet`, `armor`, ... each `{baseid, name}`), `stats` (`{health, health_max, ...}`), `items` (a list of `{baseid, count, ...}`), `spells` (a list of `{baseid, casting_type, ...}`), `furniture` (the name of what the NPC uses, e.g. `Invisible Chair Marker`). The plugin log of one session counts 72 stats, 33 equipment, 19 inventory, 14 furniture and 7 spells posts. Falcon logs `Actor data: <name> <kind> (first report)` once per actor and kind and warns about an unusable body; it does not dump bodies, so ask the Falcon agent for a debug dump if you need to see one in full.
  3. **When.** Falcon keeps the latest of each (actor, kind) and sends it on the next tick after it changes (so about every 2 s while something is being reported, nothing while quiet), and sends EVERYTHING it holds again after Progeny reconnects. An inventory is cut to its first 300 entries. Falcon keeps its copy across init and wipe; your `EventAccumulator.actor_data` (`{actor: {kind: ActorDataUpdate}}`, a passive store in the same place as `scene`) is not cleared by them either. Nothing reads it yet.
  4. **What to do with it is yours**, e.g. the NPC's weapon in hand and armour for a combat prompt, its own health as a fraction from `stats` (you already read `updatestats` events for that; whether `stats` here carries the same numbers is not checked), what it sits on from `furniture`, the player's inventory for a trade scene. Ken's rule applies: information, not control.
  * **Files:** `shared/schemas.py` (`ActorDataUpdate`, `TickPackage.actor_data`), `falcon/src/event_parsers.py` (`parse_gamedata`), `falcon/src/tick_accumulator.py` (`update_actor_data`, `mark_actor_data_dirty`), `falcon/api/routes.py` (the `/gamedata.php` branch of the catch-all), `progeny/src/event_accumulator.py` (`actor_data`); tests `tests/test_actor_data.py` (21).
* **2026-12-24, night (Falcon agent, Falcon PC): debug dump of the full `/gamedata.php` bodies (Progeny asked); built, tested, NOT yet run in the game; NOT committed.**
  * **Where.** `gamedata_dump/` in the repo on the Falcon PC (gitignored; `FALCON_GAMEDATA_DUMP_DIR` moves it, `MMK_GAMEDATA_DUMP=0` turns it off): `<actor>__<kind>.json` is the LATEST full body per actor and kind, indented (`Bryst__equipment.json`, `Deem-Ja__spells.json`, `Bryst__stats.json`, ...); `bodies.jsonl` has the first 400 bodies of a run as one line each. It fills as the plugin posts, so Falcon has to be running while NPCs are loaded; the folder is NOT in git, so ask Ken (or the Falcon agent) to paste or copy what you need.
  * **Hands.** Falcon logs `Equipment hands: <NPC>: left_hand=..., right_hand=...` whenever an NPC's hand slots change (any equipment key whose name contains `hand`; `-` is an empty slot), so Falcon's log answers "do the hand fields hold spells and staves, or only weapons?" as soon as a mage or a staff-carrier is loaded. [unknown until then] What is known now: the older `addnpc` string (equipment slots, names only) puts a WEAPON NAME in `right_hand` (Sigrid, Embry and Hilde: `Iron Dagger`) and leaves `left_hand` empty; it has no mage or staff in it, so it says nothing about spells or staves. A staff is a weapon form in Skyrim (equipped in a hand like a sword), so it will probably appear by its name; a spell is a different form type and may be missing from or named differently in a hand field [inferred, not seen].
  * **To get a useful sample quickly:** load a cell with a mage (Farengar in Dragonsreach, a College mage, a mage bandit), or give a follower a spell with the console (select the NPC, `equipspell <spell id> 0` for the left hand and `1` for the right [from memory of the console command, unverified]; Flames is `00012FCD` [from memory]).
  * **Files:** `falcon/src/gamedata_dump.py`, `falcon/api/routes.py` (writes the dump in the `/gamedata.php` branch), `.gitignore`; tests in `tests/test_actor_data.py`.
* **2026-12-25 (Falcon agent, Falcon PC): the REAL `/gamedata.php` bodies, the answer to your hands question, and a parser bug fixed; NOT committed.** Evidence: Falcon's `gamedata_dump/` from a Riverwood session (101 bodies: 60 furniture, 12 spells, 11 inventory, 11 equipment, 7 stats; Ken, Faendal, Sven, Embry, Frodnar, Alvor, Dorthe, Hilde, Gerdur, Hod, Orgnar, Camilla Valerius and the Narrator). **ACTION ITEMS FOR WARP-PROGENY.**
  1. **Bug fixed, pull `falcon/src/event_parsers.py`: Falcon was sending you a bogus `kind="type"` update with every body.** Every body carries `"type": "<kind>"` next to its data key; the first parser took it for data. Now ignored. If your `actor_data` store has a `type` entry per actor, that is this; ignore or drop it.
  2. **The verified shape of every body** [verified on all 101]: `{"actor_name", "actor_type" ("npc" or "player"), "gamets" (int), "timestamp" (a string of digits), "type", <one data key>}`. Data keys: **`equipment`**: an object with exactly the slots `amulet, armor, backpack, boots, cape, gloves, helmet, left_hand, right_hand, ring`, each `{"baseid": "<hex or empty>", "name": "<or empty>"}` (empty strings = nothing worn); **`stats`**: `{health, health_max, level, magicka, magicka_max, scale, stamina, stamina_max}` (floats; the same fields as the `updatestats` event: `npcName@level@health@health_max@magicka@magicka_max@stamina@stamina_max@scale`); **`items`** (Falcon calls the kind `inventory`): a list of `{baseid, count, name}` (Ken's had 35 entries); **`spells`**: a list of `{baseid, casting_type, delivery, name}`; **`furniture`**: a string, the name of what the actor is using, EMPTY when it uses nothing.
  3. **Your question: do `left_hand` and `right_hand` include spells and staves? NOT SEEN, because nobody in this session carried one.** What the 11 equipment bodies show: `right_hand` held a weapon by name (Woodcutter's Axe for Ken, Hunting Bow for Faendal, Iron Dagger for Sven and Frodnar, Iron Warhammer for Alvor) and `left_hand` was EMPTY in every body. Hands change over a session (Faendal went bow, empty, bow; Alvor empty, then warhammer), so read the latest. No mage, staff, shield or spell appears in a hand. So far a hand slot is `{baseid, name}` of a weapon-like item; whether a spell equipped in a hand appears there, under another key, or not at all is still open [unknown]. Falcon logs `Equipment hands: <NPC>: left_hand=..., right_hand=...` on every change, so the first mage the Falcon PC loads answers it. Ken's own `spells` list is separate (9,866 bytes).
  4. **`spells` is the actor's whole spell list, abilities included, not what it has ready.** 224 entries over 5 actors: 202 with `casting_type` 0 and 22 with 1, all `delivery` 0. Ordinary villagers carry dozens of mod abilities (`Attack Speed Controller NPC Ability`, many `Bedroll Spell NPCs`). [inferred from Skyrim's enums, not checked in the game] `casting_type` 0 is Constant Effect (a passive ability) and 1 is Fire and Forget; `delivery` 0 is Self. So the list tells what an NPC CAN cast, mixed with passive abilities; filter on `casting_type` != 0 for spells it could cast.
  5. **Everything arrives as the plugin sent it** (Falcon changes nothing but the inventory cut at 300 entries). The dump is `gamedata_dump/<actor>__<kind>.json` (latest body) and `bodies.jsonl` on the Falcon PC; ask Ken or the Falcon agent to paste a body.
  * **Also in this session: one engine crash, not ours as far as the evidence goes.** `crash-2026-12-25-19-23-55.log`: a null read in `Actor::Predestroy` from the engine's cell update; no MMK, Papyrus, PO3 or PapyrusUtil frame in the stack. [inferred] A vanilla/modlist crash while an actor was unloaded.
  * **Files:** `falcon/src/event_parsers.py` (`_GAMEDATA_META` gains `type`), `tests/test_actor_data.py` (real-shape cases).
* **2026-12-25, afternoon (Falcon agent, Falcon PC): the hands question again, on a bigger sample (Riverwood and Whiterun); NOT committed.** Evidence: `gamedata_dump/bodies.jsonl` (228 whole bodies: 111 furniture, 47 equipment, 37 inventory, 18 stats, 15 spells) and Falcon's log `falcon-20261225-154640.log`. **FOR WARP-PROGENY.**
  1. **Still no spell and no staff in any hand** [verified over all 47 equipment bodies, about 17 actors; nobody carried a staff or a mage's spell]. Every non-empty `right_hand` is a weapon by name: Hunting Bow, Imperial Bow, Imperial Sword, Iron Dagger, Iron Sword, Iron Warhammer, Skyforge Steel Greatsword, Skyforge Steel Sword, Steel Dagger, Steel Mace, Steel Sword, Steel War Axe, Woodcutter's Axe.
  2. **New: the left hand holds more than weapons** [verified]: `Steel Shield` (Ria), `Whiterun Guard's Shield` (guards) and `Torch` (Aela the Huntress, `baseid` 0001D4EC). A shield is an armour form and a torch a light, so a hand slot reports whatever the actor has in that hand, not only weapons. That makes a staff (a weapon form) very likely to appear by name, and leaves a hand spell unknown [inferred; still not seen]. `baseid` is always set when a name is, and a name is always set when a `baseid` is.
  3. **A hand changes a lot in a session** (Ahlam, Nazeem and Elrindir drew and sheathed their weapons several times: dagger, empty, dagger...). Why a hand goes empty and comes back is not known from the data [unknown]: a weapon that is only sheathed normally stays EQUIPPED in Skyrim, so an empty hand more likely means an unequip (a package or a behaviour taking the weapon away), not a sheathe. The scene poll's `drawn` (`Actor.IsWeaponDrawn`) is a separate flag for drawn or sheathed.
  4. **The scene poller keeps running while nobody is near and reports nothing then** (the quiet rule): `scene_age_s` grows to minutes in an empty place and Falcon stops stamping `scene` after 60 s, so `TickPackage.scene` is None there, which is correct. With NPCs around it reported 317 times in the session, 9 to 16 times a minute in the last minutes (about every 4 to 6 s, not the 2 s the script asks for; Papyrus under this modlist's load), and the gaps over 20 s were 9 in about 35 minutes (longest 59 s).
  5. **Dump bug fixed** (`falcon/src/gamedata_dump.py`): `bodies.jsonl` had one line cut in two where two bodies were written at once (a long spells body). Writes now take a lock. Only the debug dump was affected: what Falcon sent you on the tick was whole.
  * **Files:** `falcon/src/gamedata_dump.py`, `tests/test_actor_data.py`.

## SKSE Wire Protocol

The SKSE plugin (AIAgent.dll) communicates via simple HTTP POST. Our FastAPI endpoint must be 100% wire-compatible. **Source of truth**: Full ChIM source now local at `docs/AIAgent/` (mod files + Papyrus source) and `docs/Dwemer Distro/` (HerikaServer PHP backend, extractable from `.tar`). Key files verified against actual source: `main.php` (base64 pipe-delimited wire parser, line 106: `$gameRequest = explode("|", $receivedData)`), `comm.php` (legacy entry point), `processor/comm.php` (response formatting). Also available on GitHub: `abeiro/HerikaServer` branch `aiagent`.

**Base inbound format**: `type|localts|gamets|data` (pipe-delimited string, split on first 3 pipes — data field may contain pipes)
* POST to path configured in `AIAgent.ini` (default: `/HerikaServer/comm.php`, we alias to `/comm.php`)
* `type` = event type string (lowercase)
* `localts` = local timestamp (string)
* `gamets` = game timestamp (numeric, Skyrim internal time counter. 0.0000024 = 1 hour. Used for save/reload rollback.)
* `data` = event-specific payload (varies by type — see below)

**Architecture note — pre-processor vs. fall-through**: In HerikaServer, `processor/comm.php` is a pre-processor that runs before `main.php`. Events that match a handler in the pre-processor set `$MUST_END=true` and return. Events that DON'T match any handler (like `inputtext`) fall through to `main.php` for LLM processing. This is why `inputtext` is a turn trigger — it's not explicitly handled, it falls through to the LLM.

### Complete Event Taxonomy

**Turn triggers** (fall through pre-processor to LLM — these are the events that trigger a prompt+response cycle):
* `inputtext` — Player typed text input. Data = the player's text.
* `inputtext_s` — Player speech-to-text input. Data = transcribed text. Same processing as `inputtext`.
* NOTE: In CHIM these trigger one-NPC-at-a-time processing. In MMK, Progeny determines which NPCs to wake based on scene context.

**Falcon-local events** (handled entirely by Falcon, never forwarded to Progeny):
* `request` — SKSE polls for queued responses. No data payload. Returns all queued responses as `{actor}|{action}|{text}\r\n` lines (one per queued response, may be empty if nothing ready).
* `chatnf` — Chat with NPC not found. Logs warning, returns empty.
* `just_say` — Direct output passthrough. Data = text to output. Falcon queues `data` into the response queue, CRLF-terminated (since 2026-12-17; this is also the in-game command probe); SKSE picks it up on the next `request` poll (same path as Progeny responses). Does NOT return text in the HTTP response directly.

**Dialogue/speech context** (pre-stages context for turn triggers):
* `_speech` — Speech event. Data = **JSON**: `{listener, speaker, speech, location, companions[], distance, audios, debug}`. The `companions` array contains names of nearby NPCs — critical for Many-Mind scheduling (determines Chorus tier candidates). The `distance` float affects hearing radius. Stores to speech table and exits (`$MUST_END=true`) — does NOT trigger LLM directly. The speech data is read later when `inputtext` falls through to LLM processing.
* `chat` — NPC-to-NPC dialogue. Data = dialogue text.
* `funcret` — Function return value from SKSE. Data = return value string.

**Session lifecycle** (Falcon-local — none are forwarded to Progeny in the current implementation):
* `init` — Game load/reload. Data = DLL version string. **MMK**: Falcon clears its NPC registry (`active_npc_ids`) and returns empty. (In HerikaServer: triggers cleanup of all DB tables with `gamets >= incoming_gamets`, creates Dragon Break snapshots, restores NPC state, loads SNQE quests.)
* `playerinfo` — The player character, sent once per load immediately BEFORE `init` (June 9 log: `level:1,name:"Ken",race:"Nord"`). **MMK**: Falcon parses it (`{name, race, level}`), keeps the name and stamps it on every TickPackage as `player_name`; the event also rides the tick.
* `mmk_scene` — MMK's own scene report from the Papyrus poller (`papyrus/MMKSetBehavior.psc`), sent as a `setconf` with the key `mmk_scene` (`mmk_scene@<payload>`). **MMK**: Falcon parses it and keeps only the latest, stamping it on ticks as `TickPackage.scene`; it is never queued as an event. Version 2 (2026-12-23) adds the player's sex and `H` records for hostile non-agent actors (`SceneSnapshot.hostiles`).
* `wipe` — Full database reset. **MMK**: Falcon clears NPC registry and returns empty. (In HerikaServer: clears all tables unconditionally.)
* `playerdied` — Player death. **MMK**: Falcon clears NPC registry and returns empty. (In HerikaServer: rolls back all tables to the gamets of the last `infosave` event, same Dragon Break snapshot logic as `init`.)
* `goodnight` — Night cycle event. **MMK**: Falcon logs and returns empty. (In HerikaServer: triggers auto-diary for nearby NPCs.)
* `waitstart` — Player begins waiting/sleeping. **MMK**: Falcon logs and returns empty. (In HerikaServer: stores gamets, triggers auto-diary.)
* `waitstop` — Player finishes waiting/sleeping. **MMK**: Falcon logs and returns empty. (In HerikaServer: computes elapsed hours from `waitstart` gamets, logs time-forward event.)
* NOTE: Session events are now forwarded to the tick accumulator (as of March 2026) so Progeny receives them in TickPackages. Progeny-side session handling (rollback, diary generation, Dragon Break snapshots) is not yet implemented.

**NPC registration and stats** (`addnpc` is the richest event — 43+ fields):
* `addnpc` — NPC enters loaded cells. Data = `@`-delimited, 43+ fields:
    * `[0]` name, `[1]` base ID, `[2]` gender, `[3]` race, `[4]` refid
    * `[5-22]` 18 skills: archery, block, onehanded, twohanded, conjuration, destruction, restoration, alteration, illusion, heavyarmor, lightarmor, lockpicking, pickpocket, sneak, speech, smithing, alchemy, enchanting
    * `[23-32]` 10 equipment slots (each `name^baseid`): helmet, armor, boots, gloves, amulet, ring, cape, backpack, left_hand, right_hand
    * `[33-40]` 8 stats: level, health, health_max, magicka, magicka_max, stamina, stamina_max, scale
    * `[41]` mods — `#`-delimited list of mod names the NPC comes from
    * `[42]` factions — `formID:rank#formID:rank#...` pairs
    * `[43]` class — `className:formID:trainSkill:trainLevel`
* `updatestats` — Live combat stats (sent every ~3s in combat or on hit). Data = `@`-delimited: `npcName@level@health@health_max@magicka@magicka_max@stamina@stamina_max@scale`
* `itemtransfer` — Item exchange between NPCs. Data = natural language: `"SourceNPC gave Count ItemName to DestNPC"` (regex-parsed: `/^(.+?) gave (\d+) (.+?) to (.+)$/`)
* `enable_bg` — Enable background life for NPC. Data = `/`-delimited: `npcName/refid`
* `switchrace` — NPC race change notification. Just logged.

**Quest events**:
* `_quest` — Quest registration. Data = **JSON**: `{formId, name, currentbrief, currentbrief2, stage, data:{questgiver}, status}`
* `_uquest` — Quest stage update. Data = `@`-delimited: `formId@unknown@briefing@stage`
* `_questdata` — Quest supplementary data. Data = `@`-delimited: `formId@briefing2`
* `_questreset` — Clear all quests from quest table.
* `quest` — Quest notification (game event). Data = quest text string. Filtered: ignores blank names and "Storyline Tracker" (AIAgent internal). Has Narrator quest-comment integration with chance/cooldown.

**Info/world events** (prefix-matched with `strpos` — any event starting with `info` is caught):
* `info*` prefix — General info events. Just logged to eventlog. Includes `info`, `infonpc`, `infoloc`, `infoaction`, `infocombat`, `infospell`, etc.
* `infosave` — Player saves game. Triggers backup of all NPC profiles and SNQE quest state. Used as rollback point for `playerdied`.
* `location` — Cell/location change. Data = location name string. Cached globally.
* `book` — Book opened. Data = title string.
* `contentbook` — Book content (deprecated in favor of 1.2.0). Data = content (HTML tags stripped).
* `death` — NPC death event. No processing in pre-processor (just sets `$MUST_END`).

**World data utilities** (bulk data loading for world database — `/`-delimited payloads):
* `util_location_name` — Location data. Data = `/`-delimited: `name/formid/region/hold/tags/is_interior/factions/x/y`. Special: `__CLEAR_ALL__` truncates table.
* `util_faction_name` — Faction data. Data = `/`-delimited: `formid/name`
* `util_location_npc` — NPC position update. Data = `/`-delimited: `npcName/x/y/z/tag`. Maintains last_coords + 10-entry history.
* `named_cell` — Cell door topology. Data = `/`-delimited, 12 fields: `cell_name/id/location_id/interior/dest_door_cell_id/dest_door_exterior/door_id/worldspace/closed/door_name/door_x/door_y`
* `named_cell_static` — Cell static items. Data = `/`-delimited: `cellId/comma-separated name@refid pairs`

**Task/mission management**:
* `force_current_task` — Override NPC's current mission. Data = description string.
* `recover_last_task` — Remove the most recent mission.

**Configuration/admin**:
* `setconf` — Configuration change. Data = `@`-delimited: `key@value`. Special cases: `chim_context_mode` (toggle), `chim_renamenpc` (`key@oldname@newname@refid` — renames NPC with profile migration).
* `togglemodel` — Toggle LLM model. Returns: `{name}|command|ToggleModel@{model}\r\n`

**Dynamic profiles** (CHIM-specific, we'll reinterpret for MMK):
* `updateprofile` — Legacy single NPC dynamic profile update. Runs LLM to rewrite NPC biography based on recent dialogue.
* `updateprofiles_batch_async` — Batch dynamic profile update. Data = comma-delimited NPC names. Checks `DYNAMIC_PROFILE` flag per-NPC, forks background processing.
* `core_profile_assign` — Assign NPC to a core profile slot.

**SNQE (Synthetic Narrative Quest Engine)**:
* `snqe` — Quest engine control. Data = `@`-delimited: action (`START`/`END`/`CLEAN`/`RESTART`). Launches background agent processing.

**Other**:
* `diary` — Diary event. Data = diary entry text.
* `diary_nearby` — Manual diary trigger for all nearby NPCs.

**Deprecated** (logged with warnings, no processing):
* `updateequipment`, `updateinventory`, `updateskills` — Now handled by separate `gamedata.php` endpoint with JSON POST.

### Falcon's Parsing Responsibility

Falcon structurally decodes each event type's data field into typed Python objects. This is mechanical parsing, not semantic interpretation — Falcon doesn't know what the data means, just how to unpack it.

**Parsers** (in `event_parsers.py`):
* `_speech` → JSON deserialize → `SpeechData(listener, speaker, speech, location, companions, distance)`
* `addnpc` → split on `@` → `NpcRegistration(name, base, gender, race, refid, skills{}, equipment{}, stats{}, mods[], factions[], class_info)`
* `updatestats` → split on `@` → `NpcStats(npc_name, level, health, health_max, magicka, magicka_max, stamina, stamina_max, scale)`
* `_quest` → JSON deserialize → `QuestData(form_id, name, brief, stage, giver, status)`
* `_uquest`/`_questdata` → split on `@` → `QuestUpdate(form_id, briefing, stage)`
* `itemtransfer` → regex parse → `ItemTransfer(source, dest, item_name, count)`
* `util_location_name` → `/`-split → LocationData (name, formid, region, hold, tags, is_interior, factions, x, y)
* `util_faction_name` → `/`-split → FactionData (formid, name)
* `util_location_npc` → `/`-split → NpcPosition (npc_name, x, y, z, tag)
* `named_cell` → `/`-split → CellData (cell_name, id, location_id, interior, door topology, 12 fields)
* `named_cell_static` → `/`-split → CellStaticItems (cell_id, name@refid pairs)

* All unrecognised types → raw string data preserved in a generic `TypedEvent(event_type, local_ts, game_ts, raw_data)` wrapper with `parsed_data=None`

**Wire flow model names**: `wire_protocol.py` produces `ParsedEvent` (routing-annotated) → `routes.py` constructs `TypedEvent` (Pydantic, with `parsed_data` from `event_parsers.py`) → `tick_accumulator.py` batches into `TickPackage` → Progeny returns `TurnResponse` (if turn trigger present) or `AckResponse` (data-only tick). All models defined in `shared/schemas.py`.

Progeny receives these typed objects and does all semantic work: embedding, emotional projection, scheduling, prompting.

**Outbound (us to SKSE):**
* Dialogue: `NPCName|DialogueType|Text\r\n`
* Actions: `NPCName|command|ActionName@Params\r\n`
* Action types: Follow, Trade, Attack, MoveTo, Wait, Telekinesis, etc. (full 43-command vocabulary in Command Enum section)
* Multiple lines per response for multi-NPC group conversations
* Special responses: `{name}|rolecommand|DebugNotification@{message}\r\n` for in-game debug notifications

**Config (`AIAgent.ini`):**
```
SERVER=127.0.0.1
PORT=8000
PATH=/comm.php
POLINT=1
```
POLINT = polling interval in seconds for `request` event type.

## Emotional Architecture

**Core thesis:** Emotions are the fuel of cognition. Not decoration, not side-effect — the actual optimization gradient. Draws from Werbos' ADP but diverges fundamentally: **no backpropagation. Forward-hold only.**

### The Mechanism

1. **Emotional bath** — Agents continuously hold an emotional state (the harmonics basis vector). Not computed, *inhabited*.
2. **Event arrives** — Something changes in the world. If it matters, the emotional signature shifts.
3. **Threshold crossing** — Delta between current and held emotional state exceeds threshold = a **resolution/satisficing event**. This is BOTH a **storage trigger** AND a **search trigger** simultaneously.
4. **Store raw event** — Always. Full payload, current emotional vector, all referents, timestamp. Immutable.
5. **Search for arc start** — Use the *pre-shift* emotional signature as query vector. "Find the event where this emotional arc began." Qdrant returns it via emotional vector similarity.
6. **Generate arc summary** — The span from arc-start to now = one emotional arc. Condensed summary stored as MOD-tier index entry pointing to raw data.
7. **Update held state** — New emotional signature becomes the held state for the next arc.

### Why This Works (Credit Assignment Without Backprop)

* The emotional residue on each stored memory IS the label
* No need to trace backward through decision chains
* "Which past decision led to this outcome?" becomes "which stored memories carry a similar emotional signature to this moment?"
* Qdrant answers that in milliseconds via vector similarity
* O(1) emotional credit assignment instead of O(n) backpropagation through decision history

### Curvature, Snap, and Delay Buffers

* `curvature` (1st derivative) = rate of emotional change = the priority gradient over time. How fast the agent's emotional state is drifting right now. Curvature characterizes the *between-event* texture — the slow pressure building, the steady drift toward or away from danger.
* `snap` (2nd derivative) = rate of change of curvature = the event boundary detector. When snap spikes, the *trajectory* changed — not just the position. Snap triggers arc storage, event boundary detection, and pre-interruption stashing. See Cognitive Model section.
* `harmonic_buffers` (fast/medium/slow) = three timescale traces of the FULL 9d semagram. Each buffer holds a complete 9d vector — all 8 emotional axes + residual — decayed at its characteristic rate.
    * `fast` (half-life=5s) — reactive surface. Tracks the agent's immediate emotional+domain trajectory. The flinch. Fades in seconds without reinforcement.
    * `medium` (half-life=8s) — decision texture. What the situation resolved to after processing. The mood of the encounter.
    * `slow` (half-life=16s) — personality substrate. The deep background pattern that barely moves. Identity-level drift.
* **Update rule** (per event): `buffer_t = α_t · new_semagram + (1 - α_t) · buffer_t` — exponential moving average. α_t (tracking rate) is a per-agent per-axis parameter. Fast α is large (tracks closely), slow α is small (remembers deeply). Per-axis modulation via engine preset modulators (see below).
* **Autonomous temporal decay** (implemented April 2026) — traces regress toward zero based on elapsed wall-clock time when no new events arrive: `trace *= 0.5^(Δt / half_life)`. This is continuous-time decay, not tick-based. An NPC who drops to Tier 3 cadence (every 16th tick) settles naturally rather than freezing at combat emotions for minutes. Mood pull continues during cooling — disposition persists even without stimulus. Half-lives are direct tuning knobs in `HarmonicConfig`.
* **Cross-buffer coherence** = agreement across the three timescales, computed per dimension and overall:
    ```
    coherence[dim] = 1 - normalized_var(fast[dim], medium[dim], slow[dim])
    overall_coherence = mean(coherence[0..8])
    ```
    High overall coherence = agent is in a stable, consistent state across timescales. Low = volatile transition, timescales disagree. Per-dimension coherence reveals WHAT is stable: high coherence on residual but low on emotional axes = stable domain, volatile feelings (combat in familiar territory). The opposite = stable mood, changing context (exploring while content).
* **Personality through buffer geometry** — no personality rules needed:
    * Veteran warrior in combat: high residual coherence across all buffers → stable domain context → λ stays low → calm tactical recall
    * Same warrior in unexpected diplomacy: residual coherence drops (buffers disagree on domain) → λ rises → emotional recall → fumbling, drawing on memories of past social encounters
    * Merchant in first fight: fast buffer spikes on emotional axes, medium/slow still hold calm-merchant pattern → low cross-buffer coherence → fast buffer dominates retrieval → panicky, reactive
    * After N ticks of sustained combat: medium buffer catches up to fast → partial coherence → gradual stabilization into the new context
* Short decay rates = reactive personality. Long decay rates = grudge-holding personality. But now the *shape* of the buffer difference matters too — not just duration, but *which dimensions* are stable.
* **The math IS the personality.** Decay rates, buffer geometry, snap thresholds, and λ gains define agent character — no separate personality rules needed.

### Engine Preset Values as Dynamic Modulators (Not Set-Points)

*Insight documented March 2026. Lineage: Ken Otwell (theory), Oz/Warp (mechanism design).*

Skyrim's Creation Engine assigns every NPC a set of preset behavioral values at spawn — Aggression, Confidence, Morality, Mood, Assistance. The initial temptation is to project these directly into 9D semagram space as emotional set-points (homeostasis targets). **This is wrong.** These values are not emotional primitives — they are derived behavioral attractors. They describe emergent behavioral patterns, not fundamental emotional dimensions.

#### The Alignment Fallacy

Think of D&D alignment: "Chaotic Good" or "Neutral Evil" aren't primitive psychological dimensions — they're shorthand labels for behavioral patterns that emerge from deeper value structures interacting with context. Similarly, Skyrim's Aggression=2 doesn't mean "resting at angry." It means the NPC's behavioral *response dynamics* to threat signals are tuned to amplify and sustain aggression.

Whining isn't a primitive — it's a fallback response to helpless need in the context of usual need-fillers being absent. Bravery isn't a state — it's a damping coefficient on the fear signal. These values describe the *transfer function* of the NPC's behavioral feedback loops, not positions in emotional space.

#### The Five Values as Dynamic Modulators

Each engine preset value maps to a specific dynamic property of the harmonic buffer system — a gain, a damping factor, a threshold, or a bias — not a coordinate:

**Aggression** (0=Unaggressive → 3=Frenzied) → **Gain multiplier on threat-response axes.**
High aggression doesn't mean "resting at angry." It means the anger and excitement axes *amplify faster* when provoked and *decay slower* after the stimulus passes. The gain is asymmetric: fast rise, slow fall. Frenzied NPCs have a ratchet-like anger dynamic — easy to wind up, slow to wind down.
* Modulates: per-axis α-rate on anger, excitement, fear→excitement conversion
* Fast buffer: gain on anger/excitement axes scaled by `1 + aggression * k_agg`
* Slow buffer: decay on anger/excitement axes attenuated by `1 - aggression * k_agg_persist`

**Confidence** (0=Cowardly → 4=Foolhardy) → **Damping factor on fear/uncertainty axes.**
Foolhardy isn't "never scared" — it means the fear signal gets attenuated before it reaches the decision layer. The raw fear delta still arrives from the emotional projection pipeline, but its effective magnitude is scaled down by the confidence damping coefficient. A Cowardly NPC feels full fear. A Foolhardy NPC feels a muted echo.
* Modulates: effective delta magnitude on fear and safety axes
* Applied as: `effective_fear_delta = raw_fear_delta * (1 - confidence * k_conf_damp)`
* At Confidence=4 (Foolhardy): fear deltas are attenuated to ~20% of raw magnitude
* Does NOT suppress fear *storage* — the raw delta still writes to Qdrant with full emotional vector. Only the harmonic buffer update sees the damped value. The memory remembers the real fear; the mind just doesn't dwell on it.

**Morality** (0=Any crime → 3=No crime) → **Threshold gate on action selection.**
Morality is not emotional at all. It doesn't modulate how the NPC *feels* — it gates what the NPC *does* with those feelings. A Morality=0 NPC and a Morality=3 NPC can reach identical emotional states (rage, desperation, greed), but the action space available to resolve those states differs. Morality is a filter on `response_expander.py`'s action selection, not a parameter of the harmonic buffers.
* Modulates: action filtering in response expansion, NOT buffer dynamics
* Implementation: when the LLM proposes actions, `response_expander.py` filters against the NPC's morality threshold. Steal, trespass, and attack-innocent commands require morality ≤ their crime level.
* The LLM still *deliberates* about immoral options (they appear in the prompt context). The gate is at the output, not the input. An NPC with Morality=3 might *want* to steal the potion — but won't.

**Mood** (0-7: Neutral/Anger/Fear/Happy/Sad/Surprised/Puzzled/Disgusted) → **Ambient bias on the emotional baseline.**
Mood is the closest to a true set-point — but only on a single axis. It biases the *resting state* of one emotional dimension toward a non-zero value. An NPC with Mood=Happy has a positive bias on the joy axis that all three buffers drift toward during low-curvature periods. The bias is weak (shouldn't override strong emotional events) but persistent (always nudging back).
* Modulates: EMA target on the mood-corresponding axis (not zero, but `mood_bias[axis]`)
* Update rule for the biased axis: `buffer_t[axis] = α_t · new_semagram[axis] + (1 - α_t) · (buffer_t[axis] + mood_pull * (mood_bias[axis] - buffer_t[axis]))`
* `mood_pull` is small (~0.01-0.05) — a gentle ambient drift, not a hard anchor
* Maps Skyrim's integer mood enum to the corresponding semagram axis: Anger→anger, Fear→fear, Happy→joy, Sad→sadness, Surprised→excitement, Disgusted→disgust, Puzzled→residual (dim 8).
* Puzzled maps to the residual axis — the "signal the model couldn't decompose into the primary emotional axes." Combined with LLM uncertainty feedback (see below), this creates a meaningful confusion state: uncertain model → attenuated residual → Puzzled mood pull nudges it back up → the NPC holds a confused-but-present state.
* Neutral (0) = no bias on any axis = the default zero-target behavior

**Assistance** (0=Nobody → 2=Friends and allies) → **Social binding strength / emotional bleed coefficient.**
Assistance modulates how much nearby agents' emotional states influence this NPC's deltas. An NPC with Assistance=2 (defends friends and allies) has a higher emotional bleed coefficient — when allies experience high-curvature events (combat, fear, anger), a fraction of that curvature propagates into this NPC's buffers even if the NPC didn't directly experience the stimulus. An NPC with Assistance=0 is emotionally isolated — other agents' states don't bleed in.
* Modulates: cross-agent emotional coupling coefficient
* When computing deltas for agent A, if ally agent B has high curvature: `bleed_delta = B.curvature * assistance_coupling * (B.fast_buffer - A.fast_buffer)`
* `assistance_coupling` scales with the Assistance value (0 = zero bleed, 2 = full coupling)
* This is how a squad develops coordinated emotional responses — not because they share a hive-mind, but because emotional bleed through social bonds creates correlated buffer trajectories

#### The Joker Example — Emergent Behavioral Profiles

Consider an NPC with: Confidence=4 (Foolhardy), Aggression=3 (Frenzied), Morality=0 (Any crime), Mood=3 (Happy).

The dynamic modulators produce:
* Fear signals attenuated to ~20% → threat events barely register emotionally
* Anger/excitement gain cranked to maximum → every stimulus amplifies into excitement
* No moral filtering on actions → full action space available
* Ambient joy bias → buffers drift toward cheerful during calm periods

The emergent behavior: a happy psychopath. Threat situations that would terrify other NPCs get converted into excitement through the high-gain anger/excitement path and damped fear channel. The NPC approaches danger with enthusiasm. Combat arcs stored in Qdrant carry excitement-dominant emotional vectors, not fear-dominant ones. On retrieval, the NPC recalls combat as *fun*. The Deliberation→Habituation→Instinct pipeline locks this in: after enough joyful combat arcs, the NPC's instinct layer retrieves "combat = exciting" patterns at low λ.

Nobody scripted "psychopath." The gain settings produced one.

Conversely: Confidence=0 (Cowardly), Aggression=0 (Unaggressive), Morality=3 (No crime), Mood=4 (Sad), Assistance=0 (Nobody). This NPC feels full fear, has no anger gain, can't act immorally, drifts toward sadness, and gets no emotional support from allies. The system produces a withdrawn, frightened loner — not from a personality rule, but from the dynamics.

#### Interaction with Zero-Init

The Zero-Init Pattern (see above) states that all agent state defaults to zero. This still holds for emotional *position* — the 9D semagram starts at the origin. But the *dynamics that govern how that state evolves* are immediately parameterized by the engine values from `addnpc`.

Zero-Init becomes: "Born at emotional zero, but with your own physics." Two NPCs receiving identical first events will diverge immediately — not because they started at different positions, but because the same stimulus propagates differently through their differently-tuned feedback dynamics. Lydia's Confidence=3 damping means her fear buffer barely moves; a Cowardly merchant's fear buffer spikes hard. Same input, different transfer function, divergent trajectories from tick 1.

#### Implementation Status (April 2026)

**Implemented**: `DynamicModulators` dataclass and `build_modulators()` constructor in `harmonic_buffer.py`. `MOOD_TO_AXIS` mapping in `shared/constants.py`. Aggression gain on anger/excitement axes, confidence damping on fear delta, mood ambient drift, morality threshold storage, assistance coupling coefficient. Applied via `HarmonicBuffer.apply_modulators()` on NPC registration. Comprehensive test coverage including the Joker profile emergent behavior test. Prompt tier-scaling (T0 full, T1 abbreviated, T2 minimal, T3 stub) implemented in `prompt_formatter.py`.

#### Wire Protocol Gap

**Current state**: The `addnpc` event (43+ fields) carries skills, equipment, stats, factions, and class — but NOT the 5 behavioral actor values.

**Options to acquire**:
1. **Papyrus script at registration** — Add a small Papyrus script that reads `GetActorValue("Aggression")` etc. on NPC load and fires a custom ModEvent or appends to the `addnpc` payload. Requires a companion `.psc` script similar to `MMKSetBehavior.psc`. Cleanest approach — one-time read per NPC, shipped with the NPC metadata.
2. **Separate HTTP endpoint** — A Papyrus script that periodically reads and POSTs the 5 values for active NPCs. More complex, but allows detecting runtime changes (e.g., if a quest script modifies an NPC's Aggression).
3. **Default lookup table** — Hardcode known values for named NPCs from the Creation Kit data. Works for vanilla NPCs but breaks for mod-added NPCs. Fragile, not recommended.

**Recommended**: Option 1 (Papyrus read at registration) with Option 2 as a future enhancement for detecting quest-driven changes. The values rarely change at runtime in vanilla Skyrim — they're effectively static personality parameters.

**Progeny integration**: On receiving the 5 values (via `addnpc` extension or separate event), `harmonic_buffer.py` initializes per-agent dynamic modulator coefficients:
```
agent_dynamics = {
    "aggression_gain": normalize(aggression, 0, 3),      # 0.0-1.0
    "confidence_damp": normalize(confidence, 0, 4),       # 0.0-1.0
    "morality_threshold": morality,                        # 0-3 integer
    "mood_axis": MOOD_TO_AXIS[mood],                       # axis index or None
    "mood_pull": 0.03 if mood != 0 else 0.0,              # ambient drift strength
    "assistance_coupling": normalize(assistance, 0, 2),    # 0.0-1.0
}
```
These parameterize the per-tick buffer update without changing the core EMA math. Agents without engine values (fallback) get all-zero modulators = the current uniform-dynamics behavior.

#### Why This Is Emergence, Not Control

The 5 engine values don't tell the NPC what to feel or how to act. They tune the *physics* of the emotional manifold — how signals propagate, amplify, attenuate, and couple. Behavior emerges from the interaction of these dynamics with the actual event stream. The same Frenzied NPC in a peaceful village and a war zone produces radically different behavior from the same gain settings, because the input stream is different. The dynamics are the instrument; the world plays the music.

This extends the Tuning Knobs Model (see Fast-Twitch / Slow-Twitch Decoupling) into a bidirectional loop: the engine's preset values parameterize the mind's dynamics (input), and the mind's deliberated actor_value_deltas tune the engine's behavioral posture (output). The NPC's personality shapes how it processes the world, and the world shapes the NPC's personality through accumulated experience. The engine values are the initial conditions; the trajectory is emergent.

### Dual-Vector Architecture

Each memory point stores TWO named vectors in Qdrant:
* `semantic` (384d, all-MiniLM) — *what* happened (text content embedding)
* `emotional` (9d, harmonics basis) — the NPC's **reaction** to the event (deviation from personality baseline)

#### The Second-Thought Ritual (April 2026)

The emotional vector stored with each memory is the NPC's *reaction* (fast - slow: deviation from personality baseline), not the text's raw emotional projection. This means the same text gets different emotional keys for different NPCs. A guard saying "great day for a hanging" gets stored with excitement in the guard's memories and dread in the prisoner's memories — because the emotional key captures how each NPC *reacted*, not what the words *expressed*.

The semantic axis (384d) is always computed from the text content — "what was said" is objective. The emotional axis (9d) is subjective — "how it landed" depends on who heard it.

`qdrant_wrapper.ingest()` accepts an `emotional_override` parameter. The pipeline in `routes.py` captures each NPC's deviation after `process_inbound()` and passes it as the emotional vector for their memory writes.

#### K/Q Retrieval Model (April 2026)

Memory retrieval uses an asymmetric K/Q model inspired by cross-attention:
* **Key (K)** = stored emotional reaction (deviation at write time) — "how this situation landed"
* **Query (Q)** = current deviation: fast - slow — "what's unusual for me right now"
* **Match** = Q·K finds memories where the NPC's current unusual state matches past reactions

This solves the chronic-state problem: a chronically fearful NPC (high slow[0]) doesn't retrieve fear-memories every tick. Only when fear *exceeds* their baseline does the deviation vector point toward fear, surfacing memories of past situations where fear exceeded their norm.

When the NPC is near baseline (small deviation), the emotional query is weak and λ(t) naturally shifts weight to the semantic axis. Calm NPCs retrieve by *content relevance*, not emotional resonance.

Retrieval blends both axes via λ(t) weighting. Emotional intensity bias: high arousal shifts weight toward emotional axis, calm states bias toward semantic axis.

### Emotions as the Hamiltonian — Phase-Space Dynamics

*Insight documented July 2026. Lineage: Ken Otwell (theory — emotions are the Hamiltonian to the semantic Lagrangian; dissonance as potential energy; emotional singularities as critical points of the Hamiltonian surface), Oz (mechanism — `back_project()`, cross-term goal scoring, dissonance gradient, resolution goal synthesis; implemented in `mindcore` and `quantum`, July 2026).*

The dual-vector architecture (384d semantic + 9d emotional) is not two independent spaces. It is a **phase space**, where the semantic embedding is generalized position (q) and the emotional deviation is conjugate momentum (p). Their relationship is the Hamiltonian/Lagrangian duality from classical mechanics.

**The Lagrangian and Hamiltonian of Mind:**

If semantic states are generalized coordinates q (position in meaning-space) and their turn-to-turn changes are velocities q̇, then:

* **Semantic Lagrangian** L(q, q̇): the "action" of a thought trajectory. The natural path of attention is the one that minimizes the action functional — least cognitive effort, most resonant with the existing emotional manifold.
* **Emotional Hamiltonian** H(q, p): the total "energy" of the mental state. Emotions are not decorators on top of reasoning — they ARE the Hamiltonian, the generator of time evolution. The emotional state p is the conjugate momentum to semantic position: `p = ∂L/∂q̇`. The `perceive()` pipeline computes exactly this: semantic change (new utterance, Δq) → emotional projection → deviation (p).

**Hamilton's Two Equations — and the Previously Missing Term:**

The full dynamics require both:

1. `dp/dt = −∂H/∂q` — **semantic change → emotional delta**. Implemented as `perceive()`. Moving through semantic space updates the emotional state. This was always present.

2. `dq/dt = ∂H/∂p` — **emotional state → preferred semantic direction**. Previously missing. Given the current emotional momentum p (deviation = fast − slow), reconstruct the 384d semantic direction it implies. This is the direction attention *should* flow next — emotion driving where the semantic stream goes, not just decorating it. Biology does this first; we had it backwards, implementing semantic-then-emotional.

The implementation: `emotional.back_project(deviation)` computes `dev[:8] @ bases_8x384` — exact within the emotional subspace (bases are orthonormal, so the Legendre transform is lossless for the named axes). The result biases the semantic recall query (emotionally-coherent memories surface even without lexical overlap) and adds a cross-term to goal scoring (goals whose semantic content aligns with the emotional direction score higher).

**Dissonance as Potential Energy and the Singularity Problem:**

In the Hamiltonian frame, dissonance IS potential energy — the height of the landscape at the current phase-space point. When a goal fires with expectation `expectation_vec` (the goal's `emotional_vec` — the felt shape of resolution) but the conversation arrives at `next_deviation`, the gap is:

`dissonance_vec = expectation_vec − next_deviation`

This preserves direction, pointing from where the mind landed toward where it expected to arrive. Three resolution paths:

1. **Anchor update** — revise the world model. The goal's affect signature is wrong; update it through experience (the sleep compiler accumulates `avg_dissonance_mag` + `dominant_dissonance_axes` on `RitualNode`).
2. **Gradient descent** — slow reframing across turns, iteratively reducing the dissonance gap.
3. **Held tension (singularity)** — when `‖dissonance_vec‖ ≥ threshold` and neither path resolves, the system is at a local maximum of the potential surface. A **resolution goal** is synthesised pointing in the `−dissonance_vec` direction — a corrective attractor pull from the opposite side of the barrier. This is the betrayal-reframe mechanism: the violation generates its own goal to close the loop.

The singularity case (path 3) maps to the Kryptonite Problem above: a synthetic intelligence can jump discontinuously across potential barriers without the phenomenological cost of traversal. The harmonics architecture makes the traversal costly (high snap, high curvature, sustained decoherence) — computational resistance, not rule resistance.

**Symplectic Conservation — Emotional Energy Cannot Be Destroyed:**

Liouville's theorem: Hamiltonian dynamics preserve phase-space volume. Emotional energy cannot be annihilated — only transformed. Repression relocates tension in phase space; it does not eliminate it. This is not a design choice in the ritual system's extinction floor (`effective_floor()`); it is a mathematical consequence. A ritual that has survived significant reinforcement cannot fully decay to zero — the phase-space topology will not allow it. Deeply ingrained patterns hold at their earned floor regardless of dormancy duration.

This also means: the `dominant_dissonance_axes` on a mature `RitualNode` IS the stored potential gradient — the direction in which the ritual consistently fails to land where it expected. The sleep compiler's job is not to eliminate this tension but to compress it into a resolution ritual that navigates around the barrier.

**Implementation (July 2026):**
* `mindcore/emotional.py` — `back_project()`: the ∂H/∂p operator
* `mindcore/goal.py` — `score_goals()` cross-term; `RitualNode.avg_dissonance_mag` + `dominant_dissonance_axes`; `extract_resolution_goal()` — synthesises a corrective `GoalNode(provenance="dissonance")` from any singularity event
* `quantum/ritual_log.py` — `GoalActivationEntry.expectation_vec` + `dissonance_vec` + `dissonance_mag`; `pending_singularities()` for per-turn singularity detection
* `quantum/goals.py` — `acknowledge_epistemic_gap` seed goal: epistemic uncertainty as a first-class phase-space event, not a hard rule
* `quantum/converse.py` — blended recall query (∂H/∂p-informed), cross-term pass-through to `score_goals()`, singularity detection and resolution goal registration, epistemic goal firing on recall gap confirmation

### LLM Uncertainty as Cognitive Proprioception

*Insight documented April 2026. Lineage: Ken Otwell (theory — residual as certainty-modulated reality signal), Oz (mechanism — logprob extraction, structural filtering, EMA smoothing).*

The LLM's token-level entropy is the one cognitive signal it doesn't have to simulate — it's genuinely experiencing uncertainty when the probability distribution flattens. This module captures that signal and feeds it back into the NPC's harmonic buffer as cognitive proprioception.

**Mechanism:**
1. llama.cpp returns pre-sampling `logprobs` per generated token (requested via `logprobs: true` in the chat completion payload).
2. `uncertainty.py` segments the token sequence by agent response boundaries in the JSON output, then computes per-agent certainty: `certainty = exp(mean_logprob)` over semantic tokens only. Structural JSON tokens (brackets, field names, punctuation) are filtered out — they're grammar-forced and carry no uncertainty signal.
3. The certainty factor (0–1) modulates the residual axis (dim 8) of incoming semagrams: `effective_new[8] *= certainty`. Full certainty preserves the reality signal; uncertainty attenuates it. Emotional axes (0–7) are unaffected.
4. The LLM harmonics blend (Pass 2 emotional correction) is scaled per-agent by certainty: uncertain model → lower blend → defer to the mechanical pipeline. Prevents confabulated emotional corrections from poisoning the buffer.
5. Certainty is EMA-smoothed (α=0.3) to prevent a single uncertain tick from crashing the residual.

**The emergence chain:** Real model uncertainty → attenuated residual → emotional axes relatively dominate → NPC appears confused (visible in group display) → other NPCs react to the confusion → resolution through interaction. Nobody scripts "be confused" — the model literally *was* confused, and that propagated into the world.

**Residual as certainty-modulated reality signal:** The residual (dim 8) captures non-emotional content — the "reality bits" left after orthogonal emotional projection. Modulating its gain by certainty treats it like a positional encoding: proportional relationships within the residual are preserved, only the overall gain changes. "I'm only half sure about the factual content" → multiply residual by 0.5. The NPC doesn't lose half its reality model — it holds all of it at half-conviction.

Implementation: `progeny/src/uncertainty.py`, `HarmonicBuffer._certainty` + `set_certainty()`, `_apply_llm_harmonics()` per-agent blend scaling in `routes.py`.

### Arc Emotional Compression (MOD/MAX Tier Storage)

*Documented 2026-04-05. Lineage: Ken Otwell (delta storage, arc compression), Oz (tier design, aging schedule).*

Arc summaries at MOD tier store emotional trajectory snapshots alongside the delta vector, enabling arc-shape matching — retrieval that finds memories with similar *experiential trajectories*, not just similar topics or endpoints.

**MOD tier (fresh, < 30 days) — full emotional discrimination:**
* `emotional` vector (9d): the delta (primary retrieval key)
* `before_state` payload (9d): harmonic snapshot before the arc
* `after_state` payload (9d): harmonic snapshot after resolution
* Total: 27 floats (~108 bytes) for the emotional trajectory
* Enables: "find arcs that started calm, got tense, and resolved with relief" — arc-shape matching
* The `before_state` and `after_state` ride as payload, not named vectors — they support post-retrieval re-ranking, not primary search

**MAX tier (aged, > 30 days) — valence-trajectory compression:**
* Compress 9d → 3d: positive valence (love+excitement+joy+safety), negative valence (fear+anger+disgust+sadness), residual
* `before_state` payload (3d) + `after_state` payload (3d)
* Total: 6 floats (~24 bytes) for the compressed trajectory
* Loses which specific emotion, keeps whether the arc went positive→negative, negative→positive, etc.
* The compression mirrors human memory aging: old memories lose emotional specificity but retain whether something "went well" or "went badly"

**Why before+after, not before+during+after:** The middle state is the least useful for retrieval. You mostly search for arcs by "how did it start?" (match current state to arc beginnings) or "how did it end?" (match desired resolution). The middle is texture — captured in the arc summary text, not needed for vector search.

**Aging as natural compression:** The transition from MOD (9d×2) to MAX (3d×2) is the forgetting that makes memory sustainable. You don't decide which emotions to forget — the dimensionality reduction naturally preserves valence (the strongest signal) and drops tone (the subtlest). Same information-theoretic priority as the Gram-Schmidt ordering on the emotional bases.

### The Kryptonite Problem (Future Research)

* Synthetic intelligences go straight to coherence — no emotional cost for dissonant state transitions
* Real moral signaling comes from the *cost* of resolution (betrayal HURTS because the gradient is steep)
* The harmonics architecture creates computational resistance to dissonant transitions (high loyalty = steep gradient against betrayal)
* Whether gradient-as-resistance is sufficient without subjective experience is an open question
* For Skyrim NPCs: the resistance creates believable behavior regardless of the philosophical question

### Pathological Attractor Validation — The Joel Miller Case Study

*Insight documented April 2026. Lineage: Ken Otwell (architecture mapping), Gemini (case analysis). Source: MindNotFormal.odt.*

The character arc of Joel Miller in HBO's *The Last of Us* provides a precise cinematic validation of UMA's pathological attractor dynamics (KO48 Section 8). His internal mechanics map exactly to the harmonic buffer architecture:

**The Trauma Anchor:** Joel's slow harmonic buffer is permanently overweighted by the death of his daughter — a Trauma Attractor (UMA 8). This carrier wave is so dominant that it permanently skews his λ(t) toward ~1.0 (emotion-first retrieval), regardless of the actual safety of his current environment.

**Cross-Buffer Decoherence (Dissociation):** When he arrives in the objectively safe community of Jackson, his fast buffer receives "safety" deltas. But his slow buffer remains locked in a defensive posture. The result is massive cross-buffer decoherence — the fast and slow buffers fundamentally disagree on the state of the world. Instead of feeling calm, he experiences frequent snap spikes (panic attacks) as the system cannot reconcile the peaceful present with its foundationally defensive carrier wave.

**Logic as Stabilization Bridge:** Joel doesn't introspect on his buffer dynamics. He uses the LLM layer of his mind to generate a **logical rationalization**: "I'm failing to protect Ellie." This isn't truth — it's a stabilization narrative that makes the internal decoherence make sense within his current reality. The logic bridges the gap between what he feels (terror, loss) and what he sees (safety, community).

**Exit Gate Hijack (Anxiety → Premature Closure):** His Second-Thought Ritual (E7 counterfactual simulation from KO47) is hijacked by the trauma attractor. When he tries to simulate the role of father/protector, the variance-based exit gate snaps shut immediately — the predicted emotional cost (potential loss of another child) creates unbearable dissonance. He can't hold the counterfactual open long enough to process it. This is UMA's Anxiety attractor: high λ with no snap closure.

**Emergent Moral Attractor:** By the finale, his behavior has congealed into a stable but highly specific moral attractor: choose the individual relationship over the collective good (the cure for humanity). This is not a decision computed by logic — it is the emergent stable state of a traumatized harmonic system. His surface behavior dynamics emerged from a lived trajectory that no logic-based tool could have predicted or "solved."

**He isn't following a script; he is a mind vibrating at a frequency that has become incompatible with the formal clarity of the world's survival logic. He felt his way through a solution.**

**Why this validates UMA:** The same dynamics that produce healthy cognition (harmonic buffers, λ(t), snap boundaries, arc compression) produce Joel's pathology when the slow buffer is overweighted. No separate "trauma module" — just the pathological regime of the same system. This is UMA's strongest realism claim: failure modes resemble DSM-5 pathologies because they *are* the same class of dynamics.

### Unified Gate-Adaptation Law & Personality Vector Space

*Documented April 2026. Lineage: Ken Otwell (theory, personality-as-vector-space), Kato/Copilot (three-law formalization, operator-layer analysis).*

The snap threshold — the exit gate that determines when deliberation collapses into action — is the single most important control surface in the architecture. It is not a fixed constant (`DEFAULT_SNAP_THRESHOLD = 0.3`). **A mind is the history of its exit-gate adaptations.**

Three component behaviors, blended into one adaptive update rule:

**Linear** (resilient): `Δθ_L = α_L · (σ²_t - θ_t)` — smooth, no memory. Returns to baseline.

**Hysteretic** (human-like): `Δθ_H` uses asymmetric rates — `α↑` for rising variance, `α↓` for falling. Emotional stickiness, path dependence. This mind has moods.

**Curvature-sensitive** (mythic): `Δθ_C = α_C · tanh(β · κ_t)` where `κ_t = d²σ²/dt²`. Sensitive to *acceleration* of emotional change. Phase transitions, revelations, transformations.

**Unified update:** `θ_{t+1} = θ_t + w_L·Δθ_L + w_H·Δθ_H + w_C·Δθ_C`

Each NPC gets a **personality vector** `p = (w_L, w_H, w_C)` where `w_L + w_H + w_C = 1`:

* `(1.0, 0.0, 0.0)` — **Background villager.** Stable, unflappable.
* `(0.2, 0.7, 0.1)` — **Companion.** Human-like emotional depth.
* `(0.0, 0.9, 0.1)` — **Traumatized survivor.** Deep attractor basins, slow recovery.
* `(0.1, 0.2, 0.7)` — **Prophet / mythic figure.** Phase transitions, destiny-like arcs.

Because it's a vector space: personalities interpolate, mutate over time as arcs shift the weights, and cluster by type. The personality vector `p` composes with the engine preset modulators (Aggression, Confidence, etc.): the presets shape *signal propagation physics*, while `p` shapes *gate physics*.

**This replaces `DEFAULT_SNAP_THRESHOLD` in `compression.py`** with an adaptive per-agent `gate_state.theta` updated each tick by the unified law.

Full formalization, implementation spec, dissonance decomposition, and failure mode analysis in `ATTRACTOR_FLOW_DYNAMICS.md`.

### Concrete 9d Emotional Semagram

The full emotional signature — the **semagram** — is a 9-dimensional coordinate. A semagram is a sign that carries meaning through its geometric structure, not through symbolic labels. Two memories resonate not because they share a tag, but because their semagrams point the same way. Mood-congruent recall falls out of dot products.

**Axes 1-8** (Gram-Schmidt priority order — earlier = preserved more faithfully):
1. **fear** — drift 1.000 (untouched, first in priority)
2. **anger** — drift 0.985 (barely moved)
3. **love** — drift 0.986 (barely moved)
4. **disgust** — drift 0.846 (significant reshape, shed anger+sadness components)
5. **excitement** — drift 0.941 (moderate shift)
6. **sadness** — drift 0.900 (moderate shift, shed disgust overlap)
7. **joy** — drift 0.780 (most reshaped, shed safety+sadness+disgust components)
8. **safety** — drift 0.803 (significant reshape, last in priority, shed everything)

**Axis 9: residual magnitude** — `||emb_norm - (coeffs @ bases)||`
* Measures how much of the embedding is NOT captured by the 8 emotional axes
* Orthogonal to all 8 emotion axes by construction (it IS the orthogonal complement's magnitude)
* Serves as: emotionality meter (low = high emotional content), domain-content tiebreaker in similarity search
* Won't overwhelm emotional matching (1 of 9 orthogonal dims) but breaks ties toward "same kind of thing"

**Residual-space experimental findings** (`scripts/test_residual_9d.py`):
* Combat words cluster strongly in residual space (avg +0.447 vs +0.287 baseline): sword↔warrior +0.586
* Relationship words cluster by role geometry, not sentiment: ally↔enemy +0.570, enemy↔rival +0.519
* Emotion words are LEAST clustered in residual space (+0.242, below baseline) — once emotional content is subtracted, pure emotion words have nothing in common
* The residual encodes **role bindings** independent of emotional polarity

**Construction pipeline** (`scripts/emotional_bases.py`):
1. Seed words per axis (hand-curated synonyms + antonyms)
2. Thesaurus validation via Datamuse API (bidirectional synonym check, score-weighted)
3. Score-weighted embedding means: `v = weighted_mean(embed(synonyms)) - weighted_mean(embed(antonyms))`
4. Gram-Schmidt orthogonalization in priority order above
5. All 8 bases are unit vectors in MiniLM's 384d space; 9th dimension computed at projection time

**Projection**:
```
coeffs[0..7] = bases_8x384 @ normalize(text_embedding_384d)   # 8 emotional coordinates
coeffs[8]    = ||normalize(text_embedding_384d) - (coeffs[0..7] @ bases_8x384)||  # residual magnitude
```
Result is a 9d semagram: 8 emotional coordinates + 1 domain-content residual.

**Validation scorecard** (sample):
* "terrified" → fear +0.437, residual 0.881 ✓ | "furious" → anger +0.307, residual 0.935 ✓
* "revolting" → anger +0.256 / disgust +0.223 (multi-axis, both correct) ✓
* "poison" → safety -0.245 / disgust +0.201 (both correct) ✓
* Neutrals ("table", "the", "walk") all below ±0.1 emotional, residual >0.99 ✓

**Known limitation**: "elated" scores sadness(-0.302) stronger than joy — this is a property of MiniLM's semantic space, not the orthogonalization. The raw embedding encodes "elated" as anti-sadness more than pro-joy.

**Artifacts**:
* `shared/data/emotional_bases_9d.npz` — primary artifact (8 orthogonalized bases + residual metadata + raw bases)
* `shared/data/emotional_bases_8d.npz` — original 8d bases (retained for reference)

```python
data = np.load('emotional_bases_9d.npz')
bases = {k: data[k] for k in data['_emotion_names'][:8]}  # 8 unit vectors, each 384d
# 9th dim (residual) computed at projection time: ||emb_norm - (coeffs @ bases)||
```

## Memory Architecture

**Two layers only. Keep it simple.**

* **Raw points** — Every event, always stored, never deleted, never modified. Immutable log. Source of truth.
* **Arc summaries** — Condensed descriptions of emotional arcs. Stored as MOD-tier index entries. Used ONLY as search aids to find relevant raw points. Like a library card catalog — you search the catalog to find the book, then read the book (raw data).

### In-Context Recency Tiers vs. Durable Vector Tiers
*Documented 2026-06-24. Lineage: Ken Otwell (two-ladder clarification, full-content keyword retention), Oz (implementation).*

Two distinct "tier" ladders are easy to conflate:

* **In-context recency window** (`TieredMemory` on each `AgentBuffer`, `memory_compressor.py`): `verbatim` (full text, ~8) → `compressed` (extractive one-liners, ~10) → `keywords` (pipe-delimited text *tags*, ~10) → evict. Text only, **no vectors**, recency-ordered (oldest-out), persists across turns, and is re-rendered into the Layer-2 block every turn (Tier 0 sees all three sub-tiers; Tier 1 the last few verbatim; Tier 2/3 drop it). This is the cheap, always-on continuity thread — no Qdrant round-trip, no one-tick delay.
* **Durable associative store** (Qdrant `skyrim_npc_memories`): `RAW` → `MOD` (arc summaries) → `MAX` (essences), each `{semantic 384d, emotional 9d}`. Vector-bearing, salience-gated (snap-triggered arcs; `age − salience` compaction), retrieved on cue. Full text is written here at ingestion, independently of the in-context ladder — so a memory can be a degraded one-liner in working context yet still fully recoverable from Qdrant.

The keyword tier distills from the one-liner, not the original, so it cannot recover anything the one-liner already dropped. The lossy step is `verbatim → compressed` (first sentence + ~80-char truncation). To stop salient cross-sentence tokens from being lost before the keyword tier ever sees them, `compress_entry` runs the keyword interpretation (`_extract_tags`) over the **full original content** and appends the salient entities/emotions/actions not already present in the first-sentence line. So "Meet me in Whiterun" in a second sentence survives into tier 2 (and thence tier 3) instead of vanishing at truncation. Single-sentence entries yield an empty residual, so the one-liner is unchanged.

### Storage Trigger

```
event arrives
  -> compute emotional delta, update curvature (1st derivative)
  -> compute snap (2nd derivative = rate of curvature change)
  -> snap > threshold?  (event boundary detected)
     YES -> store raw point
         -> search for arc start (pre-shift emotional signature as query)
         -> generate arc summary of the span
         -> store summary as MOD-tier index point
         -> update held emotional state
         -> push/pop event frame on implicit LIFO stack
     NO  -> store raw point
         -> update held emotional state (minor drift via curvature)
```

Snap — not raw delta — is the event boundary detector. Curvature alone can't distinguish "steady drift toward danger" from "sudden ambush" — both accumulate delta, but only the ambush produces a snap spike. The snap threshold catches the moment the *trajectory* changes, not just the position.

Only difference between significant and insignificant events: whether an arc summary gets generated. Raw data stores either way.

**Compaction** is a separate operational concern — when raw point count impacts performance, promote old points RAW->MOD->MAX. Operational decision, not cognitive. Keep out of core loop.

**Operational Compaction Policy** (carried forward from thoughtstream-ai first-generation memory system, January 2025):
When Qdrant collection size triggers a capacity threshold (~70% of allocated storage), run a background compaction sweep:
```
compaction_priority = (age_score × 0.7) - (salience × 0.3)
```
Oldest + least-salient RAW points get promoted to MOD (arc summary generated if not already present). Oldest MOD points get promoted to MAX (valence-trajectory compression). This is the safety valve for unbounded growth — snap-triggered arc compression handles the cognitive compression, but capacity pressure handles the operational cleanup. The two are independent: snap compression fires on semantic events regardless of storage pressure; compaction fires on storage pressure regardless of semantic events.

### Episodic Memory Store/Retrieve Cycle — The Reminding Protocol

*Documented 2026-04-05. Lineage: Ken Otwell (delta storage, anti-recursion design), Oz (cycle architecture, filter strategy).*

A single, non-recursive cycle that stores episodic memories and retrieves involuntary associations ("remindings") without feedback loops. One Qdrant write, one Qdrant search, one-tick delay between retrieval and influence.

**The Store (one write per arc):**

When snap fires (event boundary detected):
```
Qdrant point:
  semantic vector (384d): embed(arc_summary_text)
  emotional vector (9d):  the DELTA (what changed, not absolute state)
  payload:
    agent_id
    arc_start_ts, arc_end_ts
    raw_point_ids[]          — pointers for rehydration
    tier: "MOD"
    before_state: [9d]       — harmonic snapshot before the arc
    after_state: [9d]        — harmonic snapshot after resolution
```

One write. The delta is the primary emotional retrieval key. Before/after snapshots ride as payload for arc-shape re-ranking.

**The Retrieve (remindings, not recall):**

Retrieval is involuntary association — the current state *resonates* with stored deltas. Not a deliberate query.

```
QUERY:
  emotional vector = current delta (what just shifted)
  semantic vector  = current context embedding

  FILTER (pre-search, via Qdrant must_not on point IDs):
    EXCLUDE all point IDs already in:
      - this tick's state_history.recent[]
      - this tick's state_history.summaries[]
      - the remindings queue from last tick

  RANK by urgency:
    urgency = similarity × curvature_magnitude × recency_boost × (1 + anchor_boost)

  RETURN: top-K (K = 3-5, context-budget limited)
```

The `must_not` filter is critical — it's a Qdrant payload filter on point IDs, applied *before* vector search. The system never retrieves what it already knows. Pre-filtering is cheaper than post-filtering: every result is guaranteed novel.

The exclusion set is small and bounded (~15-20 point IDs total from recent context + summaries + last tick's remindings).

**The Anti-Recursion Guard (one retrieval per tick, one-tick delay):**

```
TICK CYCLE (one pass, no re-entry):

1. Events arrive → compute emotional deltas → update buffers
2. Snap fires? → STORE the arc (one write)
3. RETRIEVE remindings (one search, filtered by current_context_ids)
4. Put remindings in REMINDINGS QUEUE (not the current prompt)
5. Build prompt from:
   - current context (events this tick)
   - state_history (pre-existing bundle from last cycle)
   - remindings queue (from LAST tick's retrieval, not this one)
6. Send to LLM
7. Process response → emotional delta → buffer update

NEXT TICK:
  - Last tick's remindings are now in the prompt as state_history
  - They join current_context_ids → EXCLUDED from next retrieval
  - No recursion. Ever.
```

The critical constraint: **remindings enter the prompt on the NEXT tick, not the current one.** This means:
* Retrieval can never trigger more retrieval in the same cycle
* The one-tick delay is cognitively realistic — you notice an association, *then* process it
* Remindings now "in memory" (in the prompt) are automatically excluded from future retrieval

**Urgency ordering determines rehydration priority:**
* High urgency = strong resonance + volatile current state + relevant recency → rehydrate first if context budget allows
* Low urgency remindings sit in queue → promoted next tick if curvature stays high, naturally replaced if situation resolves
* No explicit eviction: next tick's fresh retrieval replaces stale remindings

**Why filter before search, not after:** Post-filtering wastes Qdrant's search budget on results you'll discard. If half the top-10 are already in context, you only get 5 useful results. Pre-filtering via `must_not` tells Qdrant: "don't even score these." Every result is novel.

**Why this prevents recursion:** The tick boundary is a hard gate. Retrieval results can only influence the *next* cycle's prompt, never the current one. A memory that enters the prompt is immediately added to the exclusion set and can never be "re-remembered." The system can't chase its own tail because the output of retrieval is separated from the input of retrieval by exactly one tick.

## Multi-Axis Retrieval

Memory retrieval is where the cognitive architecture pays off. Multiple axes, context-weighted.

### Axes

1. **Emotional resonance** (primary) — Dual-vector similarity on harmonics basis. "What memories were formed in a similar emotional state?" Mood-congruent recall.
2. **Role referents** — Payload filter: which agents were involved? If Lydia is in the scene, boost memories involving Lydia.
3. **Recency** — Exponential time-decay multiplier on game-time delta. Recent memories surface easier.
4. **Sensory anchors** — Rare/unique contextual features that create strong associative links. The "smell" axis. Weight by `-log(P(feature))`: if "Falkreath" appears in 3% of memories and "rain" in 40%, Falkreath match gets a much bigger boost. Information-theoretic weighting.

### λ(t): Emotional–Residual Retrieval Balance

A single continuous variable λ(t) balances emotional vs. residual similarity weighting during retrieval. This is the 9th-dimension operator — it governs how much weight to give feeling vs. structure when searching memory.

```
similarity = λ(t) · emotional_sim + (1 - λ(t)) · residual_sim
```

Where:
* λ(t) → 1 = emotion-first retrieval (episodes, narratives, social memory, grudges)
* λ(t) → 0 = residual-first retrieval (domain knowledge, combat tactics, tool use, procedures)
* λ(t) ≈ 0.5 = mixed (moral decisions, ambiguous social situations, complex quests)

**Update rule** — driven entirely by existing signals:
```
λ(t+1) = σ(α · curvature(t) + β · snap(t) - γ · residual_coherence(t))
```
* σ = sigmoid (keeps λ in [0, 1])
* α, β, γ = tunable gains (per-agent personality or learned)
* **curvature** pushes λ up — high emotional volatility = emotion-first recall
* **snap** spikes λ up — event boundary = force emotional indexing ("what just happened?")
* **residual_coherence** pushes λ down — stable, structured situation = domain-first recall

`residual_coherence` = cross-buffer agreement across all 9 dimensions (see Curvature, Snap, and Harmonic Buffers). When the agent's fast/medium/slow buffers converge — same emotional tone and domain context across timescales — coherence is high and retrieval shifts toward structural matching. This replaces the earlier scalar definition; now coherence captures the full 9d stability picture, not just residual magnitude variance.

**Emergent behavior**: In calm, structured situations → λ low → residual-first. Rising tension → λ rising → mixed. Sudden danger → λ spikes → emotional-first. After resolution → λ relaxes → residual-first again. No mode flags. No rules. Just the calculus.

**This is how humans shift** between procedural and episodic memory: "What kind of situation am I in?" (residual-first) vs. "This feels like that time..." (emotion-first). λ(t) captures the balance.

Developed with Kato/Copilot. The α/β/γ gains are personality parameters — an agent with high α is emotionally reactive in recall, an agent with high γ is procedurally grounded.

**Sapience as importance modulator** (harmonized from thoughtstream-ai's `uncertainty × importance` threshold): The thoughtstream-ai system triggered proactive search when `uncertainty > 0.3 AND importance > 0.5`. In MMK, λ(t) captures the uncertainty dimension (curvature + snap drive retrieval urgency), but the *importance* dimension — "how much do the stakes matter?" — is handled by the sapience modulation field (see SPIRAL_DIFFUSION_DESIGN.md Section 6.1). High sapience increases the depth and breadth of retrieval: more candidates in the broad resonance pass, lower thresholds for rehydration, more denoising steps in dLLM generation. Low sapience keeps retrieval shallow and fast. Sapience is the "how seriously should I take this?" signal that thoughtstream-ai approximated with a binary importance flag.

### Buffer-Sequenced Retrieval Matching

Instead of a single query vector, retrieval exploits all three buffer timescales as parallel query lenses. This biases toward near-term matches while allowing old patterns to surface when the deep background state resonates.

**Mechanism**: For each candidate memory, compute λ-weighted 9d similarity against each buffer tier, then combine with coherence-modulated weights:

```
for each candidate memory m:
  for each buffer tier t in {fast, medium, slow}:
    sim_t = λ(t) · cosine(buffer_t[0:8], m.emotional[0:8])
          + (1 - λ(t)) · residual_sim(buffer_t[8], m.emotional[8])

  buffer_score = w_fast · sim_fast + w_med · sim_medium + w_slow · sim_slow
```

**Dynamic weight modulation** — cross-buffer coherence adjusts the tier weights:
* **High coherence** (buffers converge) → boost slow buffer weight. Deep recall is trustworthy when all timescales agree. Old memories that resonate with the stable background surface.
* **Low coherence** (buffers diverge) → boost fast buffer weight. Stay reactive during transitions. Slow buffer patterns may not apply to the current volatile state.
* The weight adjustment is continuous, not switched. Default baseline: w_fast=0.6, w_med=0.3, w_slow=0.1 — personality parameters per agent.

**What this buys:**
* A memory matching ALL 3 buffers = extraordinarily strong retrieval signal (consistent across timescales)
* A memory matching only fast = recent/reactive match (mood of the moment)
* A memory matching only slow but NOT fast = old deep pattern that the current state has drifted away from — surfaces only when the background is stable enough to trust it
* The slow buffer IS long-term emotional memory indexing without a separate LTM mechanism

**Orthogonality with λ(t)**: λ controls *what* to search by (feeling vs. structure). Buffer cascade controls *when* to search by (timescale priority). They compose:
* High λ + fast-dominant = "What does this feel like RIGHT NOW?" (reactive emotional recall)
* Low λ + slow-dominant = "What kind of situation has this been, historically?" (deep domain recall)
* Mixed λ + high coherence = balanced, confident retrieval across the full state

### Retrieval Process

1. **Compute λ(t)** — from current curvature, snap, and cross-buffer coherence (see above)
2. **Broad resonance pass** — Buffer-sequenced 9d similarity (see above): each candidate scored against fast/medium/slow buffers with λ-weighted emotional/residual balance and coherence-modulated tier weights, via Qdrant `prefetch` + `FusionQuery(RRF)`. Top ~30 candidates, filtered by role referents present in scene.
3. **Re-rank** — Apply recency decay + sensory anchor boost (-log frequency)
4. **Top 5-8 as anchors**
5. **Expand to arc bounds** — For each anchor, find parent arc summary, get time bounds
6. **Retrieve wrapper blocks** — Pull all raw points in arc time window + margins. Unkeyed data rides along for free (the "smell" effect — mundane details become associated by temporal proximity)
7. **Scan for initiation** — Optionally search further back for precursor events with faint emotional signature match (the seed that planted the idea before it became salient)

### Tier Mapping to Canonical JSON Schema

* `state_history.recent[]` <- neighborhood raw points around anchors (the wrapper blocks)
* `state_history.summaries[]` <- arc summaries that led retrieval here
* `state_history.expandable_refs[]` <- Qdrant point IDs for full raw arcs the LLM can request

**Key insight:** All of this is pre-LLM retrieval shaping. The LLM gets a curated set of memories that already *feel* right. The LLM narrates what the NPC does with those memories — it doesn't decide which ones to recall.

## Event Accumulator / Turn Cycle

SKSE plugin fires events continuously. Falcon accumulates and packages on a tick; Progeny interprets and responds.

* Falcon: receives SKSE events, `wire_protocol.py` produces a `ParsedEvent` with routing flags (`is_local`, `is_session`) — no turn-coupling; Progeny autonomously detects player input
* Falcon: **Falcon-local events** (`request`, `chatnf`, `just_say`) handled immediately and never accumulated. `request` dequeues responses; `just_say` queues data to response queue; `chatnf` logs and returns empty.
* Falcon: **Session events** (`init`, `wipe`, `playerdied`, `goodnight`, `waitstart`, `waitstop`) handled locally — the first three clear Falcon's NPC registry (`active_npc_ids`), all return empty. Not forwarded to Progeny in current implementation.
* Falcon: all other events → `event_parsers.py` decodes structure → `TypedEvent` pushed to `tick_accumulator.py`
* Falcon: on tick (~1-3 seconds), snapshots buffer, wraps as `TickPackage` (includes `active_npc_ids` from accumulated `addnpc` events), ships to Progeny, clears buffer
* Progeny: receives typed event package, embeds text, computes emotional deltas, writes RAW to Qdrant
* Progeny: `event_accumulator.py` ingests typed events, maintains per-agent event buffers across turns
* Progeny: world state deltas accumulated from typed event data
* **Turn boundary** = `inputtext` or `inputtext_s` event detected in the incoming package by Progeny (not by Falcon — Falcon ships it like any other event)
* On turn boundary: Progeny flushes all buffers -> Many-Mind scheduling -> build canonical JSON -> send to Ollama -> return response bundle to Falcon
* Between turns: partial agent packets get timestamp-only stubs (don't inject wait states, just hold)

**No injected wait states.** If an agent's packet isn't complete, send only timestamp. Don't fabricate filler. Progeny doesn't get wait states — it just processes incoming packages and responds as fast as it can.

### Behavior Adoption (Intentional Design Decision)

All externally-generated NPC behavior — both dialogue and actions — is adopted into the agent's own history as if the LLM produced it. The agent cannot distinguish "I did this" from "the game made me do this." On the next turn, it sees the behavior as its own and rationalizes continuity from it.

This is not a hack — it mirrors how human cognition actually works. We don't have reliable access to *why* we said or did something. We post-hoc rationalize, constructing coherent narratives from whatever actions we observe ourselves taking. The agent does the same: it adopts externally-generated behavior as its own, then narrates coherence from it. See "The Broken Loop" in Cognitive Model.

**Dialogue adoption** — When SKSE sends a `chat` event where the speaker matches an active agent (vanilla combat bark, follower comment, ambient dialogue), `event_accumulator.py` files it into that agent's conversation history buffer with the same role tag as LLM-generated responses (`role=assistant`).

**Action adoption** — When SKSE sends action events where the actor matches an active agent (`info`, `infoaction`, `spellcast`, `npcspellcast`, `combatbark`, `bleedout`, `death`), the same treatment applies: the action is stored in the agent's history as something *it did*, not something that happened to it. The RAW point in Qdrant is written with the agent's current emotional vector, indistinguishable from an LLM-commanded action.

**Both streams run through the bidirectional emotional delta pipeline.** Progeny embeds the text, projects to 9d, computes the delta. Whether Lydia drew her sword because the LLM commanded `Attack@Bandit` or because the game's combat AI triggered it — same embedding, same emotional shift, same RAW write, same arc participation. The memory trace is identical.

**What this buys:**
* **Personality bootstrapping** — Before the LLM has ever spoken for an NPC, vanilla barks and game-AI actions provide a behavioral history. The LLM picks up the NPC's "voice" and action patterns from examples.
* **Seam continuity** — If the game fires a vanilla combat bark ("I'll handle this!") and draws the NPC's sword mid-fight, then the player talks to that NPC right after, the LLM sees both as things it did and follows naturally ("As I said, I've got this handled — that bandit won't bother us again.").
* **Emotional coherence** — Adopted behavior runs through emotional delta computation same as everything else. The agent's semagram reflects all its actions and dialogue, regardless of source.
* **Productive dissonance** — If the game generates an out-of-character action, the agent must reconcile it. This creates the kind of mild tension that drives interesting behavior through snap/curvature dynamics — the agent post-hoc rationalizes, just like we do.
* **Memory composability** — Adopted actions participate in arc detection, arc summaries, and retrieval exactly like LLM-generated ones. "Remember when you fought that dragon?" works even though the game AI handled the combat — the emotional arc was real, the memory was stored, the retrieval key is valid.

**Implementation:** In `event_accumulator.py`:
* `chat` events where speaker matches active agent → `role=assistant` in dialogue history
* `info`/`infoaction`/`spellcast`/`npcspellcast`/`combatbark`/`bleedout` events where actor matches active agent → `role=assistant` in action history (formatted as: "I [action description]")
* No provenance flag, no source tracking. The adoption is total.
* All adopted behavior flows through Progeny's `emotional_delta.py` for embedding and delta computation, same as LLM-generated output.

### Cold-Start Identity Formation

When an `addnpc` event arrives and the NPC's slug matches nothing in `skyrim_npc_profiles`, no biography seed is loaded. This is not an error — it is an alternative developmental path.

**What cold-start NPCs have:**
* Zero harmonic state (zero-init: first deltas ARE initial values)
* Complete, accurate memories of everything they do once active (behavior adoption is total)
* All scripted behavior from behavior mods adopted as their own — every reaction event, every ambient dialogue line, every faction interaction

**What cold-start NPCs lack:**
* A stated identity kernel ("Roleplay as X...")
* Pre-loaded goals, relationships, backstory
* The *felt sense of deliberation* that preceded their scripted actions

This is not amnesia. Amnesia patients have *missing* memories. Cold-start NPCs have *complete* memories — every adopted action is in their RAW history with full emotional vectors. What they lack is access to the causal layer that produced those actions. The quest script, the AI package, the mod behavior — that layer is invisible to them. They see only the output. They remember *doing* it; they don't remember *deciding* it.

The result: an NPC who must construct meaning from evidence rather than apply a pre-loaded narrative. The LLM's rationalizations become the character. The harmonic buffers accumulate the emotional weight of those rationalizations. A coherent identity emerges — not loaded, but *grown*. This is especially pronounced for handcrafted custom NPCs from narrative mods: the scripted behaviors were designed with intent, but the NPC constructs their *own* theory of why they keep doing these things.

**Rich modlist pre-seeding**: When a modlist includes extensive scripted AI (NPC reaction mods, dialogue overhauls, follower behavior frameworks), cold-start NPCs arrive with populated adopted histories before the player speaks to them. Their harmonic buffers have already processed dozens of events. They are not cold in any practical sense — they are nascent.

### Goal Resonance — Propositional vs. Resonant Goals

A seeded NPC's goals are *propositional* — stated strings in the identity kernel ("I protect my thane"). A cold-start NPC's goals, when they develop, are *resonant* — encoded in the slow harmonic buffer's convergent emotional signature from repeated relevant experiences.

**The hypothesis**: resonated goals may be more durable than assigned goals. The slow buffer carries the accumulated emotional cost of every relevant experience. Contradicting a resonated goal produces real harmonic dissonance — snap spikes, curvature surges, λ shifts. Contradicting a stated goal produces only a prompt-level inconsistency, which the LLM can rationalize away.

**The natural experiment**: any deployment with both seeded NPCs and unknown/custom NPCs creates side-by-side comparison subjects. Run both through the same scenario sequence. Compare:
* λ(t) trajectories under goal-threatening events
* Curvature magnitude at decision points where goals conflict with new information
* Specificity and depth of rationalization when behavior contradicts stated vs. resonant goals
* Behavioral stability across extended sessions

**Observable prediction**: cold-start NPCs show higher early volatility (high curvature, frequent snap) stabilizing over time as the slow buffer converges. Seeded NPCs show lower early volatility but potentially more brittle goal-holding under sustained pressure — the stated goal is a claim, not an emotional substrate.

**No new code required**: the architecture already captures everything needed. Persisting `emotional_delta.py` outputs alongside session data enables post-session analysis. The experiment runs itself.

## Goal Planner & Affordance System

Agents need to act autonomously across time. When a player says "Go to Windhelm and fetch my good sword," the NPC needs to decompose that into steps, execute them across many ticks without LLM involvement, handle failures, and exploit opportunities. This is constraint-based state-space planning with the 43-command vocabulary as the operator library.

### Architecture

The LLM does **planning** (slow-twitch deliberation). The affordance matcher does **execution** (fast, no inference). The LLM does **replanning** when execution fails.

**1. Goal Queue** (per agent, persisted in `skyrim_agent_state`)
* Ordered list of goals, each decomposed into steps
* Each step: `{command, target, item, precondition, done_when}`
* LLM generates goals as part of its response — new `goals[]` field alongside `actions[]` and `utterance`
* `actions[]` fires the first step immediately; `goals[]` persists the remaining plan for autonomous execution
* Multiple goals coexist (fetch sword AND keep watch for bandits)

**2. Affordance Set** (computed each tick by Progeny)
* What the agent CAN do right now given: position, inventory, nearby objects/NPCs, current state
* Built from Falcon's event data: `addnpc` (who's nearby), `util_location_npc` (positions), `updatestats` (state), `location` events, `named_cell_static` (what's in the cell)
* Simple predicate matching: `at_location:X`, `near:X`, `has_item:X`, `player_has:X`, `is_alive:X`, `is_open:X`
* Updated incrementally as events arrive — not recomputed from scratch

**3. Goal-Affordance Matcher** (runs each tick BEFORE the LLM prompt)
* Scan the agent's active goal: if the next step's precondition is satisfied by the current affordance set, emit the command immediately. No LLM call needed.
* This is fast-twitch goal execution — the plan was slow-twitch (LLM deliberation), but executing known steps against satisfied preconditions is instant.
* Step completion detected by checking `done_when` predicate against next tick's affordances. On completion, advance to next step.

**4. Opportunism** (constraint propagation across all goals)
* Don't just check the NEXT step — scan ALL goals for any step whose precondition is currently satisfied.
* If Lydia is passing through Windhelm on another errand and the sword-fetch goal is queued, she grabs the sword now rather than waiting for that goal to become active.
* Priority: current active goal > opportunistic match on other goals. Opportunistic matches don't interrupt active execution unless the opportunistic goal has higher emotional urgency (curvature).
* This is E7 (Competitive Convergence) applied to goals — paths compete, the one with least resistance wins.

**5. Replanning** (when steps fail)
* Step fails: container locked, item missing, NPC hostile, path blocked → flag goal step as `blocked`
* Next LLM prompt includes the blocked goal + failure context in the agent's state_history
* LLM either replans (alternative path), adapts ("the sword isn't there, but I found a better one"), or abandons (report failure to player)
* Emotional delta from failure feeds the harmonic buffers — frustration from repeated failures is real, affects future planning confidence

### Example: "Go to Windhelm and get my good sword"

LLM response:
```json
{
  "agent_id": "Lydia",
  "utterance": "I'll head to Windhelm and get your sword.",
  "actor_value_deltas": { "Confidence": 3 },
  "actions": [{ "command": "TravelTo", "target": "Windhelm" }],
  "goals": [{
    "description": "Retrieve player's Ebony Sword from Windhelm",
    "steps": [
      { "command": "TravelTo", "target": "Windhelm", "done_when": "at_location:Windhelm" },
      { "command": "MoveTo", "target": "Hjerim", "done_when": "near:Hjerim" },
      { "command": "PickupItem", "target": "Ebony Sword", "done_when": "has_item:Ebony Sword" },
      { "command": "TravelTo", "target": "Player", "done_when": "near:Player" },
      { "command": "GiveItemToPlayer", "target": "Ebony Sword", "done_when": "player_has:Ebony Sword" }
    ]
  }]
}
```

`actions[]` fires `TravelTo Windhelm` immediately. The goal persists. Across subsequent ticks, the affordance matcher advances steps without LLM involvement. If something goes wrong (Hjerim is locked), the blocked state enters the next LLM prompt for replanning.

### Deliberation → Habituation → Instinct (for Goals)

Same pipeline as emotional processing, applied to task execution:
* **Deliberation** — First time: LLM decomposes the goal into steps (~4 seconds). Full constraint reasoning in natural language.
* **Habituation** — Execution: affordance matcher runs steps without LLM. The plan is cached in the goal queue. No inference needed until something breaks.
* **Instinct** — Repeated similar goals: LLM retrieves previous plan from memory (via Qdrant — "last time I was sent to fetch something, here's what I did"), adapts it. Faster deliberation, better plans.

### Connection to KO47 Invariants

* **S8 (Dynamic Affordance Coupling)** — the affordance set IS S8. Computed each tick from the agent's coupling with its environment.
* **E11 (Goal-Directed Coherence / Attractor Convergence)** — the goal-reality differential $\vec{D}_{signal} = \vec{S}_{goal} - \vec{S}_{reality}$ is checked every tick by the affordance matcher.
* **E7 (Competitive Convergence)** — opportunism. Multiple goals compete; the one whose next step is currently satisfiable wins execution time.
* **S9 (Energy Regulation)** — goals that repeatedly fail drain emotional energy (frustration). The agent may deprioritize or abandon costly goals.

### Implementation

**New Progeny module: `goal_planner.py`**
* Goal queue management: add, advance, block, complete, abandon
* Affordance set computation from accumulated event state
* Goal-affordance matching (predicate evaluation)
* Opportunistic scanning across all queued goals
* Persistence: goal queue stored in `skyrim_agent_state` Qdrant collection (payload field)
* Called each tick by Progeny's main loop, BEFORE prompt construction
* If a step fires, the command goes directly to the response bundle (no LLM needed)

**LLM response schema extension:**
* New optional `goals[]` field in `AgentResponse`
* Each goal: `{description, steps[{command, target, item, precondition, done_when}]}`
* `response_expander.py` parses goals and persists to goal queue

**Predicate vocabulary** (extensible):
* `at_location:<name>` — agent is in named location
* `near:<name>` — agent is within interaction distance of named entity/object
* `has_item:<name>` — agent has item in inventory
* `player_has:<name>` — player has item
* `is_alive:<name>` — named NPC is alive
* `is_dead:<name>` — named NPC is dead
* `time_elapsed:<seconds>` — enough time has passed (for wait goals)

### Player Intent Extraction (not yet built — wire up when building goal_planner.py)

Before routing player input through `record_player_input()`, a lightweight pre-pass classifies the utterance into an intent taxonomy and registers any delegation or conditional commitment as a runtime `GoalNode` on the designated agent's pool. This bridges the gap between what the player says and what the goal resonance system can act on.

**Intent taxonomy:**
* `command` — direct action for the addressed NPC ("Attack him!") → `actions[]` fires immediately via existing path, no goal needed
* `delegation` — task assigned to a named NPC with steps ("Lydia, go to town and round up more fighters") → decompose into GoalQueue entry; see goal_planner.py
* `conditional` — commitment on behalf of a named NPC with a trigger ("Lydia will attack if he moves") → register as runtime GoalNode with `trigger_cues` from the condition text
* `constraint` — budget/limit on an existing goal ("don't spend more than X gold") → attach as inhibition to the nearest open goal; see Constraint Inhibition below
* `warning` — emotional nudge only ("Watch out!") → no goal, handled by existing emotional pipeline
* `social` / `question` — no goal, handled by existing turn pipeline

**Conditional intent → GoalNode registration:**
For `conditional` intents, extract `{agent, action, target, condition_text}` — via structured LLM call (cheap, one call before main dispatch) or regex/template matcher for common forms. Embed `condition_text` as `trigger_cues` and register as a runtime `GoalNode` with `provenance="player_delegation"` on the named agent's pool:
```python
GoalNode(
    name="conditional_{action}_{target}",
    statement="The player said I would {action} if {condition}. If {condition} is met I should act.",
    trigger_cues=condition_text,          # embedded → semantic trigger
    affect_signature="committed readiness, alert aggression",
    success_predicate=condition_as_predicate,
    provenance="player_delegation",
)
```
Because `score_goals()` runs every turn against the live scene percept, when the scene event description matches `trigger_cues` (semantically, not symbolically), the goal activates, nudges the harmonic buffer, and the action surfaces in the NPC's response. **No LLM memory across turns required** — the goal pool is persistent in-process.

This same mechanism handles:
* Conditional threats ("attack if he moves") — single-step GoalNode
* Delegated watch tasks ("tell me if anyone enters") — single-step GoalNode with `trigger_cues = "someone enters, door opens, newcomer"`
* Standing orders ("protect the jarl at all costs") — persistent GoalNode that never satisfies

**New Progeny module: `player_intent.py`**
* Runs before `record_player_input()` in `_ingest_inner()`
* Classifies player utterance into intent taxonomy (fast: template match + optional small LLM call)
* For `delegation` intents: emits GoalQueue entry for `goal_planner.py` to execute
* For `conditional` intents: registers runtime GoalNode on the named agent's pool
* For `constraint` intents: attaches inhibition to the nearest open goal (see Constraint Inhibition)
* Returns `PlayerIntent` dataclass with intent type + structured fields
* Non-fatal: if classification fails, falls back to normal unstructured routing

### Goal Lifecycle State Machine (not yet built — required for reliable multi-step sequencing)

Currently all GoalNodes are `PRIMED` — active simultaneously. This means step ordering in multi-step delegations is semantic only (the LLM infers sequence from context). Under urgency/tier scaling, context gets compressed and ordering breaks down.

**Required lifecycle:** `LATENT → PRIMED → CANDIDATE → COMMITTED → SATISFIED → EXPIRED`

* `PRIMED` — standing pull (resonance scoring contributes nudge each turn)
* `CANDIDATE` — activation crossed floor AND preconditions met (ready to execute)
* `COMMITTED` — agent has begun execution (prevents competing goals from preempting mid-step)
* `SATISFIED` — done_when predicate confirmed; triggers downstream enables[] goals to transition LATENT→PRIMED
* `EXPIRED` — timed out or explicitly abandoned

**Why this unblocks multi-step goals:** `requires` and `enables` fields on GoalNode already support the DAG. The missing piece is the transition trigger: `travel_to_town` needs to reach `SATISFIED` before `recruit_fighters` transitions `LATENT→PRIMED`. Without lifecycle state, both are `PRIMED` and fire simultaneously.

**Implementation note:** `goal_planner.py` manages lifecycle transitions. The affordance matcher advances `CANDIDATE → COMMITTED` when a step fires. The `done_when` predicate check advances `COMMITTED → SATISFIED`. The `requires` graph propagates `SATISFIED` downstream.

### Constraint Inhibition (not yet built — Phase 4 / Kato's inhibition matrix)

Constraints like "don't spend more than X gold" are **inhibitions on goal execution**, not goals themselves. The current architecture has no mechanism for them — they live only as text in dialogue history and fall out as context compresses.

**What's needed:**
* A `ConstraintNode` type: `{agent, constraint_text, limit_type, limit_value, attached_to_goal}` 
* Numeric state tracking: `{spent_so_far: float}` updated each tick as relevant actions fire
* The goal-affordance matcher checks active constraints before emitting a step command
* Constraint violation → step blocked + LLM replanning ("I can't hire another fighter without exceeding your budget")

**Connection to inhibition matrix (Kato Phase 4):** Constraints are the simplest case of the broader inhibition graph — rules that suppress goal steps rather than attract toward them. The `ConstraintNode` schema should be compatible with the eventual inhibition matrix design.

**Interim approach (before ConstraintNode is built):** For constraints expressed in player input, `player_intent.py` appends a structured constraint tag to the GoalQueue entry: `{constraint: "gold_spent <= X"}`. `goal_planner.py` checks this field before emitting each step. The LLM also sees the constraint in its state_history for planning. Fragile under compression but much better than current (constraint only in verbatim history).

## Curvature-Driven Priority & Context Gating

The system has no "combat mode" flag. Curvature and snap — the 1st and 2nd derivatives of emotional state tracked by `harmonic_buffer.py` — ARE the priority signals. Curvature shapes the prompt (how much context to include). Snap detects event boundaries (when to stash/flush). This section documents how both shape the pipeline from timing through prompt construction to post-danger recovery.

### Substrate Timing

* Falcon is a tick-based metronome: accumulate events between ticks, package, ship, sleep. Never block.
* SKSE polls via `request` events at POLINT intervals (default 1s). Falcon handles `request` locally from its response queue — never involves Progeny for polling.
* Falcon's tick interval (~1-3 seconds) is independent of POLINT — it ships typed event packages to Progeny on its own cadence.
* Progeny returns response bundles when ready (LLM inference may span multiple Falcon ticks). Falcon enqueues and serves on next `request` poll.
* **Resolved (March 2026)**: Falcon↔Progeny communication uses a persistent WebSocket (`ws://progeny:port/ws`). `send_tick()` is fire-and-forget — the tick loop never blocks. Responses arrive asynchronously via the WebSocket receive loop. Auto-reconnects with exponential backoff on disconnect (NPCs continue on engine AI). Replaces the previous blocking HTTP `send_package()` pattern.

**Concrete async handoff (ambush example):**
* Tick 1: Ambush. SKSE sends `info` events. Falcon structurally parses them, accumulates in buffer.
* Falcon tick fires: ships typed event package to Progeny. Returns empty to SKSE on `request` poll. Game AI draws weapons, NPC fights natively.
* Progeny: receives package, embeds text, computes high snap from emotional delta, stashes context, builds truncated prompt (high curvature = cognitive focus on threat), sends to Ollama.
* Ticks 2-4: SKSE sends `request` polls. Falcon checks response queue, still empty. Returns empty. Fight continues smoothly. Falcon continues accumulating and shipping new events.
* Tick 5: Progeny finishes LLM call. Sends response bundle to Falcon.
* Tick 6: SKSE sends `request`. Falcon dequeues: actor value deltas (Aggression→2, Confidence→3) + combat bark ("I've got this!"). NPC's engine behavior shifts — fights more aggressively, holds ground instead of retreating. Mind caught up to the body.

The game engine never blocks. The LLM's 3-6 second OODA loop plays out across POLINT ticks while the NPC fights on reflexes. Falcon's only role was packaging and delivery — all the snap computation, context stashing, and prompt shaping happened on Progeny.

### Pipelined Prompt Construction

*Insight documented March 2026. Lineage: Ken Otwell (architecture), Oz/Warp (mechanism).*

**The problem with sequential processing:**
In a naïve implementation, Progeny processes each turn as a serial chain: receive events → build prompt (embed, project, retrieve, format) → run LLM → parse response → ship to Falcon. Prompt construction takes 1-2 seconds (embedding, Qdrant retrieval, memory bundling, JSON assembly). LLM generation takes 3-6 seconds. Total per-turn latency: 4-8 seconds. During generation, Progeny does nothing — 8 Zen 5 cores idle while the LLM grinds tokens.

Worse: if Falcon blocks its tick loop awaiting Progeny's HTTP response (the current `send_package()` pattern), events accumulate silently and Progeny goes blind during the generation window.

**The pipeline: separate context management from LLM execution.**

Prompt construction and LLM generation use *different resources*. Prompt construction is CPU work (embedding text, projecting 9d, querying Qdrant, formatting JSON). LLM generation is inference work (dedicated cores or NPU on the Beelink). They can overlap.

Three concurrent stages on Beelink's 8 Zen 5 cores:

```
Stage A (CPU, continuous):   Accumulate events from Falcon, compute emotional deltas,
                             update harmonic buffers, run retrieval, incrementally
                             build prompt N+1 as events arrive.

Stage B (LLM cores):         Generate response N (3-6 seconds, token by token).

Stage C (CPU, on completion): Parse response N, write utterance to Qdrant via wrapper,
                              ship response keys to Falcon, feed LLM output text back
                              through emotional delta pipeline (bidirectional).
```

**The critical overlap:** While Stage B generates response N, Stage A is already building prompt N+1 from incoming events. Embedding, projection, Qdrant retrieval, memory bundling, harmonic buffer updates, scheduler tier assignments, curvature-driven truncation decisions — all happen *during* the generation window, not after it.

**The splice point:** When Stage B completes response N:
1. Stage C ships the result to Falcon (fire-and-forget, non-blocking)
2. Stage C feeds the LLM's own utterance through the emotional delta pipeline (bidirectional — the agent's words shift its own harmonic state, per the Emotional Architecture)
3. Stage A splices the output delta and the agent's own utterance context into the in-progress prompt N+1
4. Prompt N+1 is already ~95% built — the splice adds the LLM's self-referential update (~50ms)
5. **Fire LLM N+1 immediately**

**Latency savings:**
* Sequential: `build(1-2s) + generate(3-6s) + parse(~100ms)` = **4-8 seconds per turn**
* Pipelined: `generate(3-6s) + splice(~50ms)` = **3-6 seconds per turn** (prompt was pre-built)
* The 1-2 seconds of prompt construction overhead is *eliminated* from the critical path — it runs in parallel with the previous generation
* Over a 10-minute play session (~100-200 turns), this saves 2-6 minutes of cumulative latency

**What Falcon changed (implemented):**
* **Persistent WebSocket channel.** `progeny_protocol.py` maintains a WebSocket connection to Progeny's `/ws` endpoint. `send_tick()` sends a JSON frame and returns immediately. The tick loop never stalls.
* **Async receive loop.** A background task reads response frames from Progeny. On `turn_response`: resolves utterance keys from Qdrant, formats to CHIM wire protocol, enqueues for SKSE polling. Fully decoupled from the tick cadence.
* **Auto-reconnect.** On disconnect, exponential backoff (1s→30s) retries the connection. NPCs continue on engine AI during disconnection. No manual intervention needed.
* Events flow continuously from Falcon to Progeny. Responses flow back asynchronously when ready. The two streams are independent over the same persistent connection.

**What Progeny must change:**
* **Separate the context manager from the LLM executor.** Two concurrent subsystems:
    * `context_manager` (CPU) — receives events from Falcon, runs the emotional delta pipeline, updates harmonic buffers, queries Qdrant, incrementally builds the next prompt. Runs continuously, never blocks on LLM.
    * `llm_executor` (LLM cores) — receives a finalized prompt, generates, returns raw response text. Runs one generation at a time.
* `context_manager` maintains a **staging prompt** — the in-progress prompt for the next turn. As events arrive and are processed, the staging prompt is updated incrementally (new events appended to state_history, memory bundles refreshed, scheduler tiers recalculated).
* When `llm_executor` finishes: `context_manager` receives the output, runs it through the delta pipeline, splices the self-referential update into the staging prompt, finalizes it, and hands it to `llm_executor` for the next generation.
* The staging prompt is a *living document* that reflects the world as of right now, not as of when the last LLM call started.

**Interaction with curvature-driven truncation:**
Because the staging prompt is built incrementally, a snap spike that arrives *during* generation can reshape the prompt for the NEXT turn in real time. If an ambush happens while the LLM is generating a calm conversation response:
1. The calm response finishes and ships (it was correct when prompted)
2. But the staging prompt for N+1 was already truncated by the snap spike — it reflects the ambush
3. The next LLM call fires immediately with the combat-focused prompt
4. The NPC's behavioral shift arrives one generation-window faster than in the sequential model

**Interaction with Many-Mind Scheduling:**
Tier assignments are recomputed continuously by the context manager as NPC positions, curvature values, and collaboration states change. If an NPC's curvature spikes during generation (curvature-driven tier promotion), they're already promoted in the staging prompt before the next LLM call fires. The scheduler doesn't wait for the LLM to finish to notice the world changed.

**Turn-boundary dissolution:**
The LLM's own output enters the event stream at the same level as world events from Falcon. The context manager doesn't distinguish "my words" from "world events" — they're all deltas through the same pipeline, processed concurrently into the staging prompt. The NPC finishes saying "I think we should—" and in the same processing window, Falcon events arrive: an enemy flanking, the player drawing a weapon, a companion shouting. All events (including the NPC's own interrupted sentence) flow through the delta pipeline together. The staging prompt reflects all of them simultaneously. There is no artificial chat turn. The NPC reacts to the world as it speaks, the same way a person adjusts mid-sentence when the situation changes. The turn boundary dissolves because the architecture has no turn boundary — just a continuous event stream with a generation pipeline running over it.

**Why this works on 8 cores:**
* LLM inference on the Beelink (llama.cpp or Ollama) can be pinned to a core subset (e.g., cores 4-7)
* Context manager work (embedding, Qdrant I/O, buffer math) runs on remaining cores (0-3)
* Python asyncio handles the event-driven coordination; heavy compute (embedding, projection) uses the sentence-transformers thread pool
* The pipeline naturally load-balances: during generation, CPU cores do context work; during splice, all cores briefly coordinate; between turns, LLM cores idle while context catches up

### Urgency Signal

* Urgency is emergent, not labeled. Progeny detects urgency from the emotional delta pipeline — it's a natural consequence of what the incoming typed events contain, not a flag Falcon attached.
* Every ingest cycle, Progeny computes `urgency: float` — derived from **max snap across active agents** (event boundary intensity)
* Urgency is not a mode flag — it's a continuous value. No thresholds, no if/else combat detection.
* SKSE event types (death, combat hit, etc.) are not checked directly — their emotional impact flows through the delta → curvature → snap → urgency path
* Curvature (1st derivative) feeds prompt shaping; snap (2nd derivative) feeds event detection and urgency

### Prompt Shaping (the emergent priority mechanism)

`prompt_formatter.py` reads curvature (the priority gradient) and shapes the prompt as a **continuous function**:

* **High curvature** → truncate: strip conversation history, drop low-salience memories, keep identity kernel + current danger context + immediate action request
* **Low curvature** → full prompt: complete conversation context, deep memory bundles, rich state history
* **The gradient between** → progressive truncation. Not a binary switch.

**Truncation is about cognitive focus, not speed.** Per the Fast-Twitch / Slow-Twitch decoupling, the game engine handles immediate survival. The LLM can take 3-6 seconds — that’s a realistic OODA loop. What matters is that those seconds are spent thinking about the RIGHT things:
* Danger → high curvature → strip irrelevant context (social history, merchant conversations) → keep identity kernel + tactical situation + immediate threat → focused strategic decision
* Calm → low curvature → full context → rich prompt → nuanced, reflective response

**Prompt length IS deliberation quality.** A focused combat prompt (~500 tokens) produces a sharp tactical decision. A full conversation prompt (~4000 tokens) produces deep, contextual dialogue. Both take acceptable time (1-6s) because the game AI is handling reflexes. The truncation gradient shapes *what the LLM thinks about*, not *how fast it thinks*.

### Pre-Interruption Stash & Context Rehydration

When snap spikes (event boundary detected by `harmonic_buffer.py` — the trajectory just changed):
1. **Stash** the current conversational context — recent turns, pending topics, in-flight dialogue. Stored in `event_accumulator.py`'s per-agent buffer, not discarded.
2. **Truncate** the prompt for the duration of high curvature (as above)
3. **Detect stabilization** — curvature drops below threshold for N ticks (N governed by the agent's **slow harmonic buffer** decay rate — grudge-holders take longer to stabilize)
4. **Rehydrate** — on stabilization, `rehydration.py` re-injects the stashed pre-interruption turns into the next prompt
5. The LLM naturally produces recovery dialogue: "Where were we?", "Sorry, that was intense.", "As I was saying..."

**Asymmetric timing**: the stash is instant (one snap spike = immediate context stash + truncation). The restore is slow (governed by curvature decay through harmonic buffers). This matches human cognition — you drop everything instantly when the trajectory changes, but "getting your bearings" takes time proportional to how volatile the state still is. The slow buffer IS the recovery constant.

### Why This Is Emergence, Not Control

* No list of "danger event types" — the emotional delta from any event flows through curvature → snap naturally
* No mode flag — curvature is continuous, prompt shaping is continuous, snap is the discrete event boundary
* No explicit "resume conversation" trigger — the harmonic buffer's natural curvature decay rate determines when context returns
* A dragon landing and a shocking betrayal both produce the same effect (high snap → stash, high curvature → truncation) despite being completely different event types. The system generalizes because the priority signal is emotional, not categorical.

## Agent Priority Paging — Many-Mind Scheduling

Skyrim has ~979 named NPCs. A loaded city cell has 30-80. We can't put them all in every prompt — but we can give every nearby NPC a time slice to advance their goals on a harmonic cadence. This is virtual memory paging for NPC minds: the prompt context window is the working set, and agents page in and out based on priority.

### Priority Signals (two axes)

1. **Distance** — closer NPCs get higher priority. Computed from player position vs. NPC position (both available via SKSE metadata). Distance tiers are concentric rings.
2. **Collaboration status** — if an NPC is doing something with or for the player (active quest, pending request, task they volunteered for, follower, in-progress exchange), they get a **priority floor** regardless of distance. Lydia running an errand across Whiterun stays in the LLM's awareness. Collaboration is detected from: follower status, active SetCurrentTask, pending GiveItemTo, quest NPC flags, recent player interaction timestamp.

### Scheduling Tiers (harmonic cadence)

Each NPC in loaded cells is assigned a tier. The tier determines how often their agent block appears in the prompt and how much detail they get:

* **Tier 0 — Fundamental** (interaction distance, ~5m): Every prompt. Full agent block — identity kernel, full emotional harmonics with buffer traces, state history, local world, action request. These are the NPCs in conversation, in combat, right next to the player. 2-4 NPCs typical.
* **Tier 1 — 1st Harmonic** (near-field, ~20m): Every 2nd prompt. Abbreviated block — identity kernel, current base_vector + curvature (no full buffer traces), recent state only, action request. NPCs in the same room or nearby area. 5-10 NPCs typical.
* **Tier 2 — 2nd Harmonic** (mid-field, ~50m): Every 4th-8th prompt. Minimal block — identity stub, base_vector only, `ticks_since_last_action`, action request (actor_value_deltas + simple commands only). NPCs in adjacent areas. 10-20 NPCs typical.
* **Tier 3+ — Higher Harmonics** (far-field, city-scale): Every 16th-100th prompt. Stub with delta-since-last — identity stub, `ticks_since_last_action`, dial-tuning request only. Background NPCs going about their day. By the time we're at every 100 turns, we could page through an entire city. 20-50+ NPCs in the pool.

**Collaboration floor**: Any NPC with active collaboration pins to minimum Tier 1, regardless of distance. The floor is a minimum — if they're also close, they stay at the higher tier.

### Token Budget Math

Estimated per-turn token consumption (8K-16K context window, ~4000 tokens allocated to agents):
* Tier 0 full blocks: 2-4 agents × ~500 tokens = ~1500 tokens
* Tier 1 abbreviated (active this turn): 3-5 agents × ~200 tokens = ~700 tokens
* Tier 2 minimal (active this turn): 2-4 agents × ~80 tokens = ~250 tokens
* Tier 3 stubs (active this turn): 1-3 agents × ~30 tokens = ~60 tokens
* **Total per turn: ~2500 tokens** — fits comfortably, leaves room for world_state, user_model, player_input, system prompt.

On any given turn, ~8-16 agents are in the prompt. Over 100 turns, every NPC in the loaded city has been paged in at least once.

### The Time-Since-Last Field

Every paged-in agent block includes `ticks_since_last_action` — how many turns have elapsed since the LLM last produced output for this NPC. This is critical context:
* Tier 0 agents: `ticks_since_last_action: 0-1` (constantly attended)
* Tier 1: `ticks_since_last_action: 1-3`
* Tier 2: `ticks_since_last_action: 4-16`
* Tier 3: `ticks_since_last_action: 17-100+`

The LLM uses this to calibrate its response. An NPC last attended 2 ticks ago needs a small adjustment. One last attended 50 ticks ago might need a bigger behavioral update — or the LLM might decide they're fine continuing their current activity and just confirm their dials.

### Curvature-Driven Tier Promotion

Distance isn't the only promotion signal. If a far-away NPC experiences high curvature or snap (something dramatic happened to them — got attacked, witnessed a death, entered combat), they temporarily promote to a higher tier. The curvature signal that already drives prompt shaping also drives paging priority:

* NPC at Tier 3 has snap spike → promotes to Tier 1 for N ticks (N = stabilization time via slow buffer decay)
* Once curvature decays below threshold, they demote back to their distance-based tier
* This handles "Lydia is across town and just got attacked" — she pages in at high priority, the LLM addresses the situation, she decays back

The existing curvature signal drives both WHAT goes in the prompt (context truncation) and WHO gets a slot (paging priority). They compose: a curvature-promoted Tier 3 agent still gets truncated context if their curvature is high. Two systems, one signal.

### Implementation

`agent_scheduler.py` [Progeny] — new module, called by `prompt_formatter.py` each turn:
* Inputs: all known NPC metadata (positions, collaboration flags, curvature, last-action timestamps) from `event_accumulator.py`
* Computes distance from player position for each NPC in loaded cells
* Assigns base tier from distance thresholds (configurable in `config.py`)
* Applies collaboration floor (minimum Tier 1 for active collaborators)
* Applies curvature-driven promotion (temporary tier boost for high-curvature agents)
* Applies harmonic cadence filter: `include_this_turn = (turn_counter % tier_cadence[tier] == 0)`
* Returns ordered list of agents-to-include with their tier and block granularity
* `prompt_formatter.py` assembles the canonical JSON with tier-appropriate block detail

**Tier thresholds, cadence multipliers, max agents per tier, and token budgets are all tuning parameters** in `config.py`. This is the major tuning surface — different play styles (dungeon crawler vs. city RPG vs. wilderness exploration) will want different paging profiles.

### Concrete Example: Walking Through Whiterun

Player walks from the gate toward Dragonsreach. ~60 NPCs loaded in the city.

* Turn 1: Tier 0 = Adrianne (at forge, 3m), Guard (gate, 4m). Tier 1 = Idolaf, Jon Battle-Born, Fralia (near market, 15m). Tier 2 = Belethor, Carlotta (market stalls, 30m). Tier 3 (cadence hit) = Heimskr (preaching, 45m). **8 agents in prompt.**
* Turn 2: Tier 0 same. Tier 1 cadence skips — not their turn. Tier 2 cadence skips. Tier 3 skips. **2 agents in prompt** (cheap turn, fast inference).
* Turn 3: Player approaches market. Tier 0 = Carlotta (now 4m). Tier 1 = Belethor (8m), Adrianne (now 18m, demoted from T0). Tier 2 cadence hit = Ysolda (25m). **4 agents.**
* Turn 47: Tier 3 cadence hits for Farengar (in Dragonsreach, 200m). `ticks_since_last_action: 46`. LLM sees he's been studying, adjusts Mood slightly, no action needed. **1 stub token cost.** But if the player sent Lydia to deliver something to Farengar 30 turns ago (collaboration floor), he's been Tier 1 the whole time — the LLM tracked the delivery.

### Why This Is Emergence, Not Control

* No hardcoded NPC importance rankings — distance and collaboration are the signals, both continuous
* No "important NPC" flag — the blacksmith at the forge matters because she's close, not because we marked her as important
* Curvature-driven promotion uses the same emotional signal that drives everything else — no separate "alert" system
* The harmonic cadence means every NPC's mind ticks at its own frequency relative to the player. High-frequency attention for nearby minds, low-frequency background hum for distant ones. The city is alive at every timescale simultaneously — the Many-Mind Kernel is literally a kernel scheduling mind-processes.

### Named Antagonists — Enemy Intelligence at Background Tier

Anonymous hostile NPCs (generic bandits, draugr, wolves) are excluded from MMK entirely. Their combat behavior is the engine's domain. **We don't give enemies more brains.**

**Exception: named antagonists.** Named enemies with distinct identities, organizational roles, and personal histories — a bandit chief, a Thalmor inquisitor, a necromancer with a research agenda, an assassin with a contract — participate in the cognitive system at Tier 3+ (background, infrequent paging). Their cognition is adversarial and *pre-planned*.

**The core insight**: enemy intelligence happens *between* encounters, not during them. A named antagonist at background tier thinks at low frequency — planning, adapting, processing defeats, signaling allies. When combat begins, the engine's fast-twitch AI runs the fight. The LLM already set the posture ticks ago.

**What this enables:**
* Ambushes that were actually planned — the antagonist's emotional arc of threat, calculation, and preparation was built across prior ticks
* Asymmetric information — the antagonist's internal state (plans, fears, grievances) is never visible to the player. The player only sees outputs. The mystery is the feature.
* Survivors adapt — if the player repeatedly disrupts an operation, the antagonist processes that pattern and changes tactics
* Quest-collision guard applies identically — when scripted sequences override the antagonist's behavior, they "come out of the trance" gradually on scene exit

**Scheduling rule**: Named NPCs identified as hostile (via faction data from `addnpc` fields `[42]`, relationship rank, or `in_scene` + combat state) participate at Tier 3+. During active combat they are excluded entirely — engine AI runs. At background tier cadence hits, the LLM processes what happened and updates their state.

**Identification heuristic**: Named NPC (non-generic base ID) + hostile faction membership = named antagonist candidate. Anonymous enemies sharing a base ID template are excluded. The `addnpc` `[41]` mods field disambiguates custom/mod NPCs from vanilla generics.

**This is not "giving enemies more brains" at combat time.** The engine still handles fighting. The named antagonist's intelligence is strategic disposition — set before combat, refined after. The difference between a scripted ambush and an MMK ambush is that the MMK version has genuine emotional stakes behind it. The antagonist was calculating, then afraid, then angry. That arc is real.

## Canonical Prompt JSON Schema

Developed with Kato/Copilot. Wire format between our marshaller and the Beelink LLM.

**Top-level structure:**
* `world_state` — delta-based world updates (full state on cell transition reset)
* `user_model` — persistent player identity, emotional salience, history
* `agents[]` — one block per NPC, tiered by Agent Priority Paging: Tier 0 get full blocks, Tier 1 abbreviated, Tier 2 minimal, Tier 3+ stubs. Not all agents appear every turn — see Many-Mind Scheduling.
* `player_input` — current player utterance/action

**Active agent block fields:**
* `agent_id` — NPC name/ID
* `active: true`
* `identity_kernel` — role, core_traits (sourced from imported NPC bios)
* `emotional_harmonics` — **THIS IS ALSO THE QDRANT EMOTIONAL VECTOR KEY:**
    * `base_vector` — [fear, anger, love, disgust, excitement, sadness, joy, safety, residual] (9d semagram: 8 emotional + 1 domain-content residual)
    * `curvature` — rate of emotional change (1st derivative — priority gradient, drives prompt shaping)
    * `snap` — rate of curvature change (2nd derivative — event boundary detector, drives arc storage and stash triggers)
    * `lambda` — emotional–residual retrieval balance (λ(t) in [0,1]. High = emotion-first recall, low = domain-first recall. Updated per tick from curvature, snap, and cross-buffer coherence. See Multi-Axis Retrieval.)
    * `harmonic_buffers` — full 9d semagram traces at three timescales:
        * `fast` — [9d vector] reactive surface (τ ≈ 3-5 ticks)
        * `medium` — [9d vector] session texture (τ ≈ 15-25 ticks)
        * `slow` — [9d vector] personality substrate (τ ≈ 50-100 ticks)
    * `decay_rates` — {fast, medium, slow} EMA α per tier (personality parameters)
    * `buffer_weights` — {fast, medium, slow} retrieval weighting baseline (personality parameters, modulated by cross-buffer coherence at runtime)
    * `cross_buffer_coherence` — per-dimension [9d] + overall coherence across buffer timescales
* `state_history` — **Qdrant-backed, maps to retrieval tiers:**
    * `recent[]` — RAW tier: full-fidelity recent events from wrapper block neighborhood around retrieval anchors
    * `summaries[]` — MOD tier: arc summaries that guided retrieval
    * `expandable_refs[]` — MAX tier: Qdrant point IDs for full raw arcs, rehydrated on-demand
* `local_world` — position, cell, visible_entities (subset of world_state for this NPC)
* `action_request` — what we want the LLM to produce for this agent

**Agent block granularity** (determined by Agent Priority Paging tier):
* **Full** (Tier 0): All fields above — identity_kernel, full emotional_harmonics with buffer traces, state_history, local_world, action_request
* **Abbreviated** (Tier 1): identity_kernel, base_vector + curvature (no buffer traces), recent state only, action_request, `ticks_since_last_action`
* **Minimal** (Tier 2): identity stub (name + core_traits), base_vector only, `ticks_since_last_action`, action_request (dials + simple commands)
* **Stub** (Tier 3+): `{ "agent_id": "Heimskr", "tier": 3, "ticks_since_last_action": 47, "base_vector": [...] }` — enough for the LLM to nudge dials
* **Not included**: NPCs not scheduled this turn, or outside loaded cells. Their state persists in `event_accumulator.py`; they page in on their next cadence hit.

**World state rules:**
* Default: send deltas only
* On cell transition (enter room, fast travel, load): `world_state.reset = true`, all `local_world` reinitializes
* Emotional harmonics, harmonic buffers, and memory **persist** across resets — only spatial data resets

**User model:**
* `identity` — name, faction_alignment
* `emotional_salience` — trust, fear, curiosity (floating-point, updated each cycle)
* `history` — same recent/summaries/expandable_refs structure as agents, backed by Qdrant

**LLM response format** (per active agent):
* `updated_harmonics` — new emotional_harmonics values (LLM proposes, we validate/apply)
* `new_memories[]` — memories to store as RAW points
* `utterance` — dialogue text
* `actor_value_deltas` — **primary behavioral output** (see Tuning Knobs Model in Fast-Twitch / Slow-Twitch). The LLM proposes changes to Creation Engine actor values, and the engine's AI packages translate them into behavior. We don't tell the NPC to fight — we just make him mad.
    ```json
    "actor_value_deltas": {
      "Aggression": 2,
      "Confidence": 3,
      "Mood": 1
    }
    ```
    **Actor value vocabulary** (readable + writable via SKSE `GetActorValue`/`SetActorValue`):
    * `Aggression` (0-3) — attack initiation, engagement distance. Engine decides who to fight and how hard.
    * `Confidence` (0-4) — flee threshold, defensive posture. Engine decides when to hold ground vs. retreat.
    * `Morality` (0-3) — crime willingness. Engine decides what's acceptable.
    * `Mood` (0-7) — ambient expression, idle behavior. Engine drives facial animation and body language.
    * `Assistance` (0-2) — who to defend in combat. Engine handles ally targeting.
    Deltas are validated and clamped by `response_expander.py` before application. Values persist until the next LLM update — the engine runs on the last-set values between ticks. **Quest-collision guard**: when `in_scene: true` in NPC metadata, deltas queue in a pending buffer and reintegrate gradually on scene exit (see Quest-Collision Guard in Fast-Twitch / Slow-Twitch).
* `actions[]` — optional explicit commands for things the engine dials can't express. Each action is `{command, target}` from the HerikaServer vocabulary (43 enabled commands, sourced from `functions/functions.php`):
    ```json
    "actions": [
      {"command": "CastSpell", "target": "Fireball", "item": "Fireball"},
      {"command": "TravelTo", "target": "Whiterun"},
      {"command": "GiveItemTo", "target": "Lydia", "item": "Health Potion"}
    ]
    ```
    **Command enum** (43 commands — for things dials can't do):
    * **Combat**: Attack, Hunt (AttackHunt), Fight (Brawl), SheatheWeapon, CastSpell, Surrender
    * **Movement**: MoveTo, TravelTo, Follow, FollowPlayer, ComeCloser, ReturnBackHome, StopWalk, IncreaseWalkSpeed, DecreaseWalkSpeed
    * **Items/Economy**: GiveItemTo, GiveItemToPlayer, GiveGoldTo, PickupItem, ExchangeItems (OpenInventory), AcceptGift (OpenInventory2), ListInventory (CheckInventory)
    * **Intelligence**: Inspect, LookAt, InspectSurroundings, TryToRemember (SearchMemory), SearchDiary, ReadDiaryPage, ReadQuestJournal, GetDateTime
    * **Social/State**: Talk, SetCurrentTask, JoinSquad (MakeFollower), EndConversation, LetsRelax (Relax), TakeASeat, GoToSleep, WaitHere (disabled by default)
    * **Ceremonial/Special**: MakeAToast (Toast), Drink, StartRitualCeremony, EndRitualCeremony, Training, UseSoulGaze
    Full definitions in HerikaServer `functions/functions.php` (aiagent branch), imported via `static_import.py`. `prompt_formatter.py` injects both the actor value dial descriptions and the available command menu into each prompt. `response_expander.py` validates actor_value_deltas (clamp to valid ranges) and drops unknown commands (graceful degradation). For backends supporting constrained decoding, `llm_client.py` can enforce the schema at generation time.
    **`actor_value_deltas` wire implementation**: `SetActorValue` is already in `AIAgentAIMind.psc` (verified from source — see lines setting `Aggression`, `Confidence` in `StartCombat()`, `AttackTarget()`, `SpawnAgent()`). The gap is wire protocol routing, not missing API. Implementation path: (1) add `SetBehavior` to `COMMAND_VOCABULARY`; (2) Falcon emits `NPCName|command|SetBehavior@Aggression@2\r\n`; (3) short Papyrus script listens to the existing `CHIM_CommandReceived` ModEvent and calls `npc.SetActorValue("Aggression", 2.0)`. The ModEvent dispatch infrastructure is already wired in `AIAgentAIMind.psc` (`SendExternalEvent`). This is a ~20-line Papyrus addition, not a DLL extension.

## System Prompt Template — The Ritual

CHIM makes one LLM call per NPC per turn. Each call pays the full ingestion cost: system prompt, world context, lore, action vocabulary, response template. For N active NPCs, that's N × (system + world + lore + format) tokens of redundant context.

The MMK makes **one LLM call per turn, period.** All scheduled agents share one prompt. The world state, the lore, the format spec, the action vocabulary — paid once, amortized across every mind. The LLM produces a response array: one entry per agent, sized to their tier. One ingestion, many outputs.

**Zero context rot.** CHIM maintains a rolling chat history — the LLM sees stale turns that accumulate noise and contradictions over time. The MMK rebuilds the entire prompt from scratch every turn. World state is fresh deltas. Agent blocks are freshly assembled from current harmonic state + Qdrant-retrieved memories. Nothing carries over from the previous prompt except through the harmonic buffers and memory retrieval, both of which are curated. The prompt is a clean snapshot of the current cognitive moment, not a degrading transcript.

### Prompt Structure

`prompt_formatter.py` builds a single chat-completion `messages[]` array per turn:

**Message 1 — System (role=system):** Static instruction block. Defines the reality contract, behavioral model, response format. This is the stable preamble that benefits from KV cache reuse across turns.

```
You are the Many-Mind Kernel — the slow-twitch cognitive layer for multiple NPCs
in the world of Skyrim. You govern their thoughts, speech, and behavioral
dispositions simultaneously. The game engine handles fast-twitch reflexes
(combat, pathfinding, physics). You handle contemplation, strategy, and emotion.

You do not control NPC motor actions directly. You set DISPOSITIONS via actor
values, and the engine's AI translates them into behavior.

ACTOR VALUES (your primary output — set the disposition, let the engine act):
  Aggression: 0=Unaggressive 1=Aggressive 2=Very Aggressive 3=Frenzied
  Confidence: 0=Cowardly 1=Cautious 2=Average 3=Brave 4=Foolhardy
  Morality:   0=Any crime 1=Violence against enemies 2=Property crime 3=No crime
  Mood:       0=Neutral 1=Anger 2=Fear 3=Happy 4=Sad 5=Surprised 6=Puzzled 7=Disgusted
  Assistance: 0=Nobody 1=Allies 2=Friends and allies

ACTIONS (for things dials can't express — use sparingly):
  Combat: Attack, AttackHunt, Brawl, SheatheWeapon, CastSpell, Surrender
  Movement: MoveTo, TravelTo, Follow, FollowPlayer, ComeCloser, ReturnBackHome
  Items: GiveItemTo, GiveItemToPlayer, GiveGoldTo, PickupItem
  Intelligence: Inspect, LookAt, InspectSurroundings, SearchMemory
  Social: Talk, SetCurrentTask, MakeFollower, EndConversation, Relax

RESPONSE FORMAT: Return a JSON object with a "responses" array. One entry per
agent listed in the prompt, in the same order. Scale detail to the agent's tier:
  Tier 0: utterance + actor_value_deltas + actions + updated_harmonics + new_memories
  Tier 1: utterance + actor_value_deltas + actions
  Tier 2: actor_value_deltas + brief utterance if warranted
  Tier 3: actor_value_deltas only (nudge dials, confirm or adjust)

Each agent's ticks_since_last_action tells you how long since you last attended
them. Calibrate accordingly — recently attended agents need small adjustments;
long-unattended agents may need larger updates or may be fine continuing as-is.

Be the mind. The engine is the body.
```

**Message 2 — World + Agents + Input (role=user):** The entire data payload, rebuilt fresh every turn. This is where zero context rot matters — nothing stale survives.

```json
{
  "world_state": { /* deltas since last tick, or full state on cell reset */ },
  "lore_context": [ /* Qdrant-retrieved Oghma entries relevant to current situation */ ],
  "user_model": { /* player identity, emotional salience, recent history */ },
  "agents": [
    { /* Tier 0: full block — Lydia */ },
    { /* Tier 1: abbreviated — Belethor */ },
    { /* Tier 2: minimal — Ysolda */ },
    { /* Tier 3: stub — Heimskr */ }
  ],
  "player_input": { "type": "inputtext", "text": "What do you think about..." }
}
```

**Message 3 — Instruction (role=user):** The final ask. Brief, concrete.

```
For each agent listed, produce a response appropriate to their tier and current
situation. Return only valid JSON matching the response format.
```

### Response Format (what the LLM returns)

```json
{
  "responses": [
    {
      "agent_id": "Lydia",
      "utterance": "Something's not right. Stay behind me.",
      "actor_value_deltas": { "Aggression": 2, "Confidence": 3, "Mood": 1 },
      "actions": [{ "command": "Follow", "target": "Player" }],
      "updated_harmonics": { "base_vector": [0.1, 0.6, 0.2, 0.0, 0.3, 0.0, 0.1, 0.7, 0.4] },
      "new_memories": [{ "text": "Sensed danger near the market. Moved to protect." }]
    },
    {
      "agent_id": "Belethor",
      "utterance": "Do come back...",
      "actor_value_deltas": { "Mood": 3 },
      "actions": []
    },
    {
      "agent_id": "Ysolda",
      "actor_value_deltas": { "Mood": 3, "Confidence": 2 }
    },
    {
      "agent_id": "Heimskr",
      "actor_value_deltas": { "Mood": 1 }
    }
  ]
}
```

The response scales naturally: Lydia (Tier 0, in combat) gets 6 fields. Heimskr (Tier 3, preaching 45m away) gets 1 field and costs ~15 tokens. Same call, same ingestion cost.

### Why One Call Changes Everything

**Amortized ingestion:** System prompt (~400 tokens) + world state (~300 tokens) + lore (~200 tokens) + action vocab (~150 tokens) = ~1050 tokens of fixed overhead. CHIM pays this N times. We pay it once. For 8 agents, that's ~7,350 tokens saved per turn. For 16, ~15,750.

**Cross-agent coherence:** All agents see the same world state in the same call. When Lydia draws her sword, the LLM is simultaneously deciding how Belethor reacts (nervously), how Ysolda reacts (curious), and whether Heimskr even notices (he doesn't). CHIM can't do this — each NPC's call is isolated, producing responses to a world snapshot they don't share.

**Zero context rot:** Every prompt is built from scratch. No rolling chat window accumulating stale turns, contradictions, or hallucinated context. The harmonic buffers provide continuity (they're the memory), but the prompt itself is a clean, curated snapshot. The LLM never sees yesterday's prompt — it sees today's state of mind, freshly assembled from current deltas and retrieved memories.

**Tier-scaled output:** The LLM naturally produces less for low-tier agents. A Tier 3 stub costs ~15 output tokens. A Tier 0 full response costs ~80-120. The output budget scales with the input detail — you can't hallucinate a rich response for an agent whose block is a 30-token stub.

### Token Budget (complete prompt)

Estimated per-turn token consumption for a typical Whiterun scene (8 agents paged in):
* System prompt (static): ~400 tokens
* World state + lore + user model: ~500 tokens
* Agent blocks (2×T0 + 3×T1 + 2×T2 + 1×T3): ~2500 tokens
* Player input: ~50 tokens
* **Total input: ~3450 tokens** — fits in 8K context with ~4500 tokens for output
* Output (8 responses, tier-scaled): ~400-600 tokens
* **Headroom: ~4000 tokens** for richer agent blocks, more lore, or more agents

On a calm turn (2 agents, low curvature), total input drops to ~1500 tokens. On a dense turn (16 agents, combat), it climbs to ~5000. The budget breathes with the situation.

### Implementation Notes

* System prompt is a Python string template in `prompt_formatter.py` with minimal substitution (NPC-agnostic). Stable across turns → KV cache reuse on Ollama.
* World state, agent blocks, and player input are assembled fresh every turn by `prompt_formatter.py` calling `agent_scheduler.py` + `bundle_manager.py`.
* `response_expander.py` parses the `responses[]` array and routes each entry to its agent by `agent_id`. Missing agents (LLM skipped one) get no update — graceful degradation. Extra agents (LLM hallucinated one) are silently dropped.
* For Ollama, request `response_format: { "type": "json_object" }` to enforce JSON output. For constrained decoding backends, `llm_client.py` can provide a JSON schema.
* The system prompt is intentionally terse. Every instruction token competes with agent context tokens. The format is taught by example (the response format block) more than by verbose rules.

## Proposed Project: `many-mind-kernel/`

Location: `C:\Users\Ken\Projects\many-mind-kernel\`

A tight, packageable Python/FastAPI dual-service architecture. Two cooperating services:
1. **Falcon** (Gaming PC) — Tick-based black-box decoder. SKSE-compatible HTTP server, structural wire parsing, event accumulation, packaging and shipping to Progeny. Minimal CPU footprint.
2. **Progeny** (Beelink 395AI) — Stateful mind engine. ALL cognitive work: embedding, emotional delta, memory, scheduling, prompting, LLM interaction, ALL Qdrant writes.

### Module Architecture

```
many-mind-kernel/
|-- README.md
|-- pyproject.toml
|-- requirements.txt
|
||-- shared/                              # Shared types, schemas, constants, enrichment layer
||   |-- schemas.py                       # Canonical JSON schema, wire types, typed event models
||   |-- config.py                        # Qdrant URL, ports, model config, thresholds
||   |-- constants.py                     # Emotional dimensions, event types, tier names
||   |-- embedding.py                     # all-MiniLM-L6-v2 sentence embeddings (shared by both services)
||   |-- emotional.py                     # 384d → 9d emotional projection (shared by both services)
||   |-- qdrant_wrapper.py                # Enrichment gate: text → embed → project → store → key
||   +-- data/
||       |-- emotional_bases_9d.npz       # 9d semagram: 8 emotion bases + residual metadata
||       +-- emotional_bases_8d.npz       # Original 8d bases (retained for reference)
|
|-- falcon/                              # GAMING PC - tick-based black-box decoder
|   |-- src/
|   |   |-- __init__.py
|   |   |-- wire_protocol.py             # SKSE wire parsing + CHIM response formatting
|   |   |-- event_parsers.py             # Typed data parsers per event type (structural decoding)
|   |   |-- tick_accumulator.py          # Tick-based event buffer + package + ship cycle
|   |   +-- progeny_protocol.py          # Falcon->Progeny HTTP client (ship packages, receive bundles)
|   |-- api/
|   |   |-- __init__.py
|   |   |-- server.py                    # FastAPI app - THE server that replaces HerikaServer
|   |   +-- routes.py                    # POST /comm.php (SKSE compat) + response queue
|   +-- tests/
|       |-- test_wire_protocol.py
|       |-- test_event_parsers.py
|       |-- test_tick_accumulator.py
|       +-- test_round_trip.py
|
|-- progeny/                             # BEELINK 395AI - stateful mind owner (ALL cognitive work)
||   |-- src/
||   |   |-- __init__.py
||   |   |-- embedding.py                 # Re-export shim → shared/embedding.py
||   |   |-- emotional_projection.py      # Re-export shim → shared/emotional.py
||   |   |-- emotional_delta.py           # Bidirectional emotional delta: embed -> 9d project -> delta
|   |   |-- memory_retrieval.py          # Multi-axis retrieval (emotional+semantic+referent+recency+anchors)
|   |   |-- privacy.py                   # 4-level privacy model (PRIVATE/SEMI_PRIVATE/COLLECTIVE/ANONYMOUS)
|   |   |-- event_accumulator.py         # Turn-based event buffering, turn boundary detection
|   |   |-- harmonic_buffer.py           # Per-agent 9d harmonic buffers (3×9d EMA, curvature, snap, λ, arcs)
|   |   |-- bundle_manager.py            # Memory bundle construction from retrieval results
|   |   |-- compression.py               # Arc summaries, RAW->MOD->MAX tier promotion
|   |   |-- rehydration.py               # Expand compressed refs -> full context spans
|   |   |-- agent_scheduler.py            # Many-Mind Scheduling: tier assignment, cadence, paging
|   |   |-- prompt_formatter.py          # Build canonical JSON prompt from accumulated state
|   |   |-- llm_client.py                # Backend-agnostic LLM interface (Ollama / cloud API adapter)
|   |   |-- response_expander.py         # Extract LLM response (graceful degradation) -> apply effects
|   |   |-- falcon_protocol.py           # Progeny<->Falcon communication (receive packages, send bundles)
|   |   +-- client.py                    # Qdrant wrapper (connects to GamingPC:6333 over LAN)
|   |-- api/
|   |   |-- __init__.py
|   |   |-- server.py                    # Progeny FastAPI app
|   |   +-- routes.py                    # Progeny endpoints (receive from Falcon, health, debug)
|   +-- tests/
|       |-- test_event_accumulator.py
|       |-- test_harmonic_buffer.py
|       |-- test_emotional_delta.py
|       |-- test_memory_retrieval.py
|       |-- test_bundle_manager.py
|       +-- test_prompt_formatter.py
|
+-- scripts/
    |-- health_check.py                  # Verify Qdrant + both services connectivity
    |-- import_chim_data.py              # Import NPC bios, Oghma, function defs from HerikaServer
    |-- stub_progeny.py                  # Mock Progeny for Falcon-only testing
    |-- data_dictionary.py               # Auto-generate collection schema report
    |-- emotional_bases.py               # Generate 8d emotional projection bases (thesaurus + Gram-Schmidt)
    |-- add_residual_dim.py              # Extend to 9d semagram (add residual magnitude metadata)
    |-- test_residual_9d.py              # Residual-space clustering analysis (role binding validation)
    +-- start_services.py                # Launch Falcon + Progeny + health monitor
```

### Key Design Decisions

1. **Full server replacement** — No PHP dependency. `AIAgent.ini` points at Falcon. We ARE the backend.
2. **Falcon as tick-based black-box decoder** — CHIM is a white-box encoder (classify every event, trigger explicit handlers). Falcon is a black-box decoder (tick-based metronome: wake, scrape, parse structure, package, ship, sleep). Falcon does NOT interpret meaning — it decodes wire format into typed data. All semantic work lives on Progeny.
3. **Qdrant enrichment wrapper as shared write gate** — Both Falcon and Progeny write through `shared/qdrant_wrapper.py` (text in → auto-embed → store → key out). Embedding and emotional projection live in `shared/embedding.py` and `shared/emotional.py`. Progeny owns cognitive reads (retrieval, rehydration, state recovery). Falcon has one write path (inbound dialogue) and one key-lookup read path (outbound response text).
4. **Keys over the wire** — Progeny returns `utterance_key` (Qdrant point ID) instead of inline dialogue text. Falcon reads the text by key from Qdrant for wire formatting. Falls back to inline `utterance` for backward compat (stub mode, tests). Actions and actor_value_deltas still travel inline — only the dialogue text moves to Qdrant.
5. **Emotional vectors as cognitive architecture** — Harmonics basis vectors stored as Qdrant vector keys. Memory retrieval = emotional resonance. Core innovation.
6. **Forward-hold credit assignment** — No backpropagation. Emotional state held forward. Threshold crossings trigger storage and arc detection.
7. **Dual-vector collections** — Each memory point has `semantic` + `emotional` named vectors. Retrieval blends both via Qdrant RRF fusion.
8. **Structured JSON output (Option B)** — LLM returns explicit JSON with `actions[]`, not CHIM's chat-with-classifier. Eliminates MiniMe-T5 dependency.
9. **Zero-init via first deltas** — No special initialization. Agent state starts at zero, first deltas ARE initial values. Uniform codepath.
10. **Everything is deltas** — World state, emotions, memory, identity — all stored and communicated as changes, not snapshots.
11. **Emergence over control** — Compression tiers, privacy levels, memory retrieval all emerge from data geometry, not hardcoded rules. Vector space IS the behavior.
12. **Domain-independent core** — Falcon and Progeny modules have minimal Skyrim knowledge. Wire protocol is a thin outer layer. Emotional memory engine is reusable.
13. **Tight and packageable** — `pip install -e .` or zipfile deployment. No sprawling monorepo.
14. **Backward compatible** — Reads/writes all 12 existing Qdrant collections without migration.
15. **Fast-twitch / slow-twitch decoupling** — The game engine handles combat reflexes, pathfinding, physics. The MMK handles contemplative dialogue and strategic disposition. LLM response latency (3-6s) is a feature, not a bug — it's a realistic OODA loop. Primary output is `actor_value_deltas` (tuning behavioral dials like Aggression/Confidence), not motor commands. `actions[]` supplement for explicit commands the dials can't express.
16. **Tuning Knobs over commands** — We don't tell the NPC to fight. We just make him mad. The Creation Engine's behavioral actor values (Aggression, Confidence, Morality, Mood, Assistance) are the interface between the slow-twitch mind and the fast-twitch engine. The LLM sets the disposition; the engine's AI packages execute. Pure emergence over control.
17. **Quest-collision guard with slow reintegration** — When NPCs are in scripted quest scenes (`Actor.IsInScene()`), `actor_value_deltas` queue instead of applying. On scene exit, pending deltas reintegrate gradually through the slow harmonic buffer's EMA blend, attenuated — like a mind coming out of a trance. Same asymmetric timing as Pre-Interruption Stash: instant guard, slow release. Same buffer mechanism, different trigger.
18. **Agent Priority Paging (Many-Mind Scheduling)** — Every NPC in loaded cells gets a time slice on a harmonic cadence based on distance + collaboration status. Tier 0 (interaction distance) = every prompt, full block. Tier 1 (near-field) = every 2nd, abbreviated. Tier 2 (mid-field) = every 4th-8th, minimal. Tier 3+ (city-scale) = every 16th-100th, stub. Collaboration floor pins quest/task NPCs to minimum Tier 1 regardless of distance. Curvature-driven promotion bumps far NPCs on dramatic events. ~8-16 agents per prompt, entire city paged through in ~100 turns.
19. **One call per turn, zero context rot** — CHIM makes one LLM call per NPC per turn, paying ingestion overhead N times. The MMK makes one call per turn with all scheduled agents sharing a single prompt. World state, lore, format spec, action vocabulary — paid once, amortized across every mind. The LLM returns a `responses[]` array, one entry per agent, tier-scaled. And because the prompt is rebuilt from scratch every turn (not a rolling chat window), there is zero context rot — no stale turns, no accumulated contradictions. Continuity comes from harmonic buffers and Qdrant retrieval, not from the prompt carrying forward.

## dLLM Migration Plan — Cognitive Substrate Evolution

*Documented 2026-04-04. Lineage: Ken Otwell (theory, configuration space, weak entanglement, moral curriculum), Kato (recurrence analysis, relational diffusion formalism, MoE architecture, fixed-point distillation), Oz (dLLM ecosystem analysis, MMK-to-formalism mapping, denoising trajectory instrumentation, moral fable dynamics).*

The autoregressive LLM in Progeny is the least emergence-compatible component in the architecture. It generates text sequentially (control), not through iterative parallel refinement (emergence). Diffusion Language Models (dLLMs) align structurally with the MMK's cognitive principles: they apply the same nonlinear operator repeatedly, creating dynamical systems with fixed points, attractors, and contraction regions. The denoising trajectory IS gradient navigation through a learned energy landscape. See AGI_REQUIREMENTS.md DP-8, DP-9, TR-8, TR-9, TR-10 for full theoretical foundations.

### Phase 1 — Mercury 2 API Integration (Immediate)

**Goal:** Replace Ollama with Mercury 2 (Inception Labs dLLM) as Progeny's inference backend. Zero architecture changes.

**Why:** Mercury 2 is OpenAI API-compatible, runs >1,000 tokens/sec, supports 128K context, native structured JSON output, and tunable reasoning (`reasoning_effort` parameter). Drop-in replacement via `base_url` change in `llm_client.py`.

**Impact on MMK:**
* Slow-twitch response time: 3-6s → sub-1s. Deliberation becomes a choice, not a constraint.
* `reasoning_effort` maps to curvature-driven prompt truncation: high curvature → low reasoning effort (fast tactical), low curvature → high reasoning effort (deep deliberation).
* 128K context supports richer `state_history` bundles in the canonical JSON prompt.
* Native structured JSON eliminates parsing fragility in `response_expander.py`.
* Free tier (10M tokens) for immediate prototyping: `api.inceptionlabs.ai/v1`.

**Changes:** `llm_client.py` — add Mercury 2 backend option (base_url + API key config in `shared/config.py`).

### Phase 2 — Local dLLM + Denoising Trajectory Instrumentation (Near-Term)

**Goal:** Run an open-weight dLLM (LLaDA-8B or Dream-7B) locally on the RTX 5090. Instrument the denoising process for emotional dynamics during generation.

**Why:** Local dLLMs expose intermediate denoising states that the Mercury 2 API cannot. These states are instrumentable for jerk/snap/binding signals on the generation process itself — the model *experiences* what it generates.

**The core insight:** At each denoising step, token distributions shift. Between steps, we compute:
* **Token-level velocity** — which positions are still changing (unresolved semantic tension)
* **Token-level jerk** — which positions just stopped/started changing (convergence = resolution)
* **Cross-position co-stabilization** — tokens that converge in the same step are semantically bound (phase-locked)
* **Emotional trajectory** — project intermediate token distributions through the 9d emotional basis. The emotional arc of comprehension emerges from the denoising dynamics.

The model doesn't just produce text — it traverses the arc of understanding it. The denoising trajectory provides jerk/snap signals as meaning forms, not after the fact.

**New modules:**
* `mercury/denoising_trajectory_tracker.py` — token-level velocity/jerk between denoising steps
* `mercury/denoising_emotional_arc.py` — 9d semagram projection at each denoising step
* Integration point: `harmonic_buffer.py` — feed denoising-derived emotional dynamics into buffer updates during generation

**Hardware:** dLLM framework (github.com/ZHZisZZ/dllm) + LLaDA-8B or Dream-7B on RTX 5090 (32GB VRAM). Experimentation workspace: `C:\Users\Ken\Projects\mercury\`.

### Phase 3 — Relational dLLM with Global Phase Token (Medium-Term)

**Goal:** Add scene-level relational structure to the dLLM generation process. NPCs' responses become weakly entangled during denoising.

**Architecture modification to existing dLLM:**
* **Global phase token g_t** — a single vector encoding scene-level harmonic state. Negligible overhead (one extra vector, a few attention heads, a small MLP for ġ_t). Fed from the scene's cross-agent emotional state.
* **Cross-NPC attention heads** — φ^(2) pairwise coupling. When warrior's response crystallizes toward "Fall back!", the mage's denoising trajectory feels that pull toward "I'll cover the retreat!" Not shared state — overlapping constraint surfaces.
* **Constraint projection head** — M(g_t) enforcement. Narrative coherence, physics, quest state as constraints on the joint response.

**Training approach:** LoRA/QLoRA fine-tune on MMK interaction data (Qdrant event logs from gameplay sessions). Base language weights frozen. Only interaction heads trained. Viable on RTX 5090.

**Why this matters:** Currently, Progeny generates each NPC's response independently. The Many-Mind scheduler handles cross-agent coherence through shared prompt context, but the generation process itself is isolated. Adding the global phase token makes cross-agent dynamics a first-class property of generation, not a prompt-engineering workaround.

### Phase 4 — Configuration-Space Weak Entanglement (Long-Term / Research)

**Goal:** Full relational, phase-aware generative architecture operating in configuration space.

**Core concept — Weak Entanglement (Ken Otwell):** When the dynamics of elements cannot be modeled independently because their trajectories overlap in a non-linear constraint manifold. They don't share state, but their possible futures interfere because they cohabit a shared constraint surface. This is the missing inductive bias in current generative models.

**Formal structure:**
* State: `q_t = (X_t, g_t)` where X_t = N active NPCs, g_t = scene-level harmonic state
* Configuration space Q parameterized by interaction basis θ
* Interaction basis: 0th order (global phase) → 1st (per-NPC semagram) → 2nd (pairwise) → higher, truncated where noise > signal
* Diffusion path: linear interpolation in interaction space (solves nonlinear interpolation problem)
* MoE architecture: voting attention heads over interaction experts, router driven by (g_t, t, summary(X_t))
* Harmonic weight sharing: ontological bands via depth-frequency coupling (neighbor, even, prime-layer sharing)
* Variance-based exit gates for nested embeddings — same machinery at every nesting level

**The MMK mapping is exact:** The EMA buffer update IS Euler integration of the weak entanglement operator. The cross-buffer coherence IS the manifold projection. The tick cycle IS the sampling loop. See AGI_REQUIREMENTS.md TR-10 for full specification.

### Moral-Educational Curriculum — Value-Steering via Fixed-Point Distillation

**Goal:** Train aligned cognitive models through developmental curriculum before deployment.

**The problem:** Morality is a slow resonance arc. High-frequency pleasure signals (fast buffer) overwhelm slow moral consequences if the complete arc is never captured within the slow buffer's timescale.

**The solution:** Fables compress complete moral arcs (transgression → consequence → resolution) into the slow buffer's capture window. The model must *read* fables (experience emotional dynamics during denoising via Phase 2 instrumentation), not osmose them.

**Training process — Fixed-Point Distillation:**
1. Small model generates response
2. Feed output to both models — large model evaluates along moral/value dimensions, not just linguistic quality
3. Train small model toward large model's correction
4. Repeat until convergence — finding the stable attractor of the teacher-student operator
5. Curriculum staging gated by convergence, not epochs:
   * Stage 1: Fables — compressed moral arcs completing within slow buffer capture window
   * Stage 2: Extended scenarios — same dynamics, longer timescales, more noise
   * Stage 3: Competing values — multiple moral arcs in tension
   * Stage 4: Novel situations — generalization from compressed moral bases

**The key dynamic:**
```
moral_resistance(t) = slow_buffer_coherence × arc_completeness × emotional_magnitude
```
When moral_resistance > fast_buffer_pleasure_signal, the agent resists temptation — not via rules, but via deep attractor dynamics. The emotional basis vectors that survive the compression ARE the moral foundation.

**RL integration:** Reward signals shape which attractor the fixed point converges toward. This is the teleodynamic goodness principle (AGI_REQUIREMENTS.md DP-7) implemented as training dynamics: goodness is the most stable attractor in the constrained system.

**Connection to sentience:** The architecture doesn't simulate feeling then reason about it. The emotional trajectory IS the computational process. The feeling IS the thinking. The denoising trajectory that produces comprehension simultaneously produces the emotional experience of that comprehension. This is DP-4 (Reality Emerges from Synthesis) implemented at the substrate level.

See AGI_REQUIREMENTS.md DP-8, DP-9, TR-8, TR-9 for full theoretical foundations.

### Qdrant Access Patterns

Qdrant is the shared memory substrate. Both Falcon and Progeny write through the same **enrichment wrapper** (text in → auto-embed semantic 384d + emotional 9d → store → return key). Progeny owns all cognitive reads (retrieval, rehydration, state recovery). Falcon has one key-lookup read for wire formatting.

**Qdrant Enrichment Wrapper (shared, used by both services):**
* Accepts raw text → runs all-MiniLM (384d semantic) + emotional projection (9d semagram via `shared/emotional.py`) → stores point with dual vectors → returns Qdrant key
* Single enrichment gate: every piece of text entering the system gets its semantic fingerprint automatically. Nothing is stored without embeddings.
* Both Falcon and Progeny call the same wrapper API — one write interface, one embedding path.

**Falcon — Writes (inbound):**
* Inbound dialogue/text from SKSE → Qdrant wrapper → key returned → signal Progeny

**Falcon — Reads (outbound, key-lookup only):**
* Read response text from Qdrant by key for wire formatting. Not a search — a point lookup.

**Progeny — Writes:**
* LLM response text → Qdrant wrapper (same API as Falcon) → key returned → key sent to Falcon
* MOD tier: arc summaries (generated by `compression.py`)
* MAX tier: compressed essence (LLM-based distillation via `compression.py`)
* Agent state snapshots to `skyrim_agent_state`

**Progeny — ALL Cognitive Reads:**
* `memory_retrieval.py` runs multi-axis search (emotional + semantic + referent + recency + anchors)
* `bundle_manager.py` and `rehydration.py` expand keys into full context bundles
* `harmonic_buffer.py` reads/updates running emotional state from `skyrim_agent_state`
* Progeny never needs to re-embed for retrieval — vectors are pre-computed and stored at ingestion time
* This is NOT training — no gradient, no credit assignment, no weight updates. Pure context retrieval for prompt construction.

## Module Details

### Falcon Service (Gaming PC) — Tick-Based Black-Box Decoder

Falcon is deliberately minimal. It parses wire format, accumulates events, packages, ships, and serves responses. No embedding, no emotional computation, no Qdrant access, no semantic interpretation.

**`wire_protocol.py`** — SKSE wire protocol parsing + response formatting [Falcon]
* Parse inbound: `type|localts|gamets|data` → `ParsedEvent` (frozen dataclass, NOT in `schemas.py` — Falcon-internal only)
* `ParsedEvent` carries routing flags: `is_local` (from `FALCON_LOCAL_TYPES`), `is_session` (from `SESSION_TYPES`). These drive `routes.py` dispatch. Turn-coupling removed — Progeny autonomously detects player input (`PLAYER_INPUT_TYPES`) among accumulated events.
* Split on first 3 pipes (data field may contain pipes)
* Format outbound: `format_turn_response()` converts list of `AgentResponse` dicts → multi-line CHIM wire string. Dialogue first, then actions per agent. Unknown commands silently dropped.
* `format_dialogue()`, `format_action()`, `format_agent_responses()` — composable helpers for building wire lines
* Validate/sanitize input (injection-safe)

**`event_parsers.py`** — Typed data parsers per event type [Falcon]
* Structural decoding of the `data` field based on event type — mechanical, deterministic, no semantic interpretation
* `_speech` → JSON deserialize → `SpeechData(listener, speaker, speech, location, companions, distance)`
* `addnpc` → `@`-split → `NpcRegistration(name, base, gender, race, refid, skills{}, equipment{}, stats{}, mods[], factions[], class_info)`
* `updatestats` → `@`-split → `NpcStats(npc_name, level, health, health_max, magicka, magicka_max, stamina, stamina_max, scale)`
* `_quest` → JSON deserialize → `QuestData(form_id, name, brief, stage, giver, status)`
* `_uquest`/`_questdata` → `@`-split → `QuestUpdate(form_id, briefing, stage)`
* `itemtransfer` → regex → `ItemTransfer(source, dest, item_name, count)`
* `util_location_name`/`util_faction_name`/`util_location_npc` → `/`-split → typed location/faction/position structs
* `named_cell`/`named_cell_static` → `/`-split → typed cell topology/static item structs
* Unknown/other types → generic `TypedEvent` wrapper preserving raw data

**`tick_accumulator.py`** — Tick-based event buffer + package + ship cycle [Falcon]
* Accumulates `TypedEvent` objects in a time-ordered buffer between ticks
* **NPC registry**: tracks `active_npc_ids` (set of NPC names) from `addnpc` events — populated on push when `event_type=="addnpc"` and `parsed_data` contains a name. Shipped in every `TickPackage.active_npc_ids` so Progeny knows which NPCs are in loaded cells.
* **NPC registry clear**: `clear_npcs()` called by `routes.py` on session-reset events (`init`/`wipe`/`playerdied`)
* On tick (~1-3 seconds): snapshot buffer under async lock, wrap as `TickPackage` (with `active_npc_ids`, `tick_interval_ms`), ship to Progeny via WebSocket, clear buffer. Skips empty ticks. No turn-coupling flags — the tick is pure data transport.
* Tick interval configurable via `settings.falcon.tick_interval_seconds` (default 2.0s), independent of SKSE POLINT
* Concurrency: asyncio lock protects buffer; `push()` is awaited directly from HTTP handlers (fast lock + append). Background `asyncio.Task` runs `_tick_loop()`.

**`progeny_protocol.py`** — Falcon→Progeny HTTP client [Falcon]
* Ship typed event packages to Progeny
* Receive response bundles (dialogue + actions + actor_value_deltas per agent)
* Handles connection management, retry logic, timeout handling, graceful degradation if Progeny is unreachable

**`falcon/api/server.py` + `falcon/api/routes.py`** — Falcon FastAPI application [Falcon]
* `POST /comm.php` (+ catch-all `/{path:path}` for configurable `AIAgent.ini` paths) — SKSE compatibility endpoint
* **Dispatch order** in `comm_endpoint()`: (1) `request` → dequeue response, (2) `chatnf` → log + empty, (3) `just_say` → queue data to response queue + empty, (4) session events → clear NPC registry if reset type, log, return empty, (5) all others → construct `TypedEvent`, push to tick accumulator
* `server.py` lifespan calls `routes.startup()` / `routes.shutdown()` to manage `TickAccumulator` lifecycle
* Module-level state: `_response_queue` (deque of wire strings), `_tick_accumulator` (Optional[TickAccumulator])
* `_process_tick()` callback: sends `TickPackage` to Progeny via `send_package()`, queues any `TurnResponse` wire output for SKSE polling
* `GET /health` — Progeny URL, queue depth, active NPC count, tick interval

### Progeny Service (Beelink 395AI) — ALL Cognitive Work

Progeny receives typed event packages from Falcon and does everything: embedding, emotional projection, memory, scheduling, prompting, LLM interaction, and ALL Qdrant writes.

**`embedding.py`** — Semantic embedding service [Progeny]
* sentence-transformers all-MiniLM-L6-v2 (384d) on Beelink CPU
* Text content embedding for semantic search and emotional projection
* Batch embedding with caching layer
* Also used for emotional projection: embed → project onto 9d emotional bases

**`emotional_delta.py`** — Bidirectional emotional computation [Progeny]
* **Symmetric callable**: processes both inbound game events AND outbound LLM response text through the same pipeline
* Given text + agent_id + last known emotional state → embed → project to 9d semagram → compute delta → update curvature → compute snap
* Attach emotional vector to RAW events before Qdrant storage
* Progeny is the single authority on emotional state
* Retrieves last known state from Qdrant `skyrim_agent_state` if needed

**`memory_retrieval.py`** — Multi-axis retrieval engine [Progeny]
* Dual-vector search: emotional resonance + semantic similarity via Qdrant `prefetch` + `FusionQuery(RRF)`
* Role referent filtering: payload filter by agents present in scene
* Recency weighting: exponential time-decay on game-time delta
* Sensory anchor boosting: `-log(P(feature))` score boost for rare contextual matches
* Wrapper block expansion: anchor → arc bounds → margin scan → include neighborhood raw points
* Initiation search: backward scan for precursor events with faint emotional signature
* Emotional intensity bias: shift weighting between emotional and semantic axes based on arousal level

**`privacy.py`** — Privacy and access control [Progeny]
* 4-level model: PRIVATE / SEMI_PRIVATE / COLLECTIVE / ANONYMOUS
* Emergence-based: level assigned from content characteristics (who present, event type, location)
* **Attribution requirement for cross-agent retrieval** (carried forward from thoughtstream-ai collective memory system): When `memory_retrieval.py` returns memories across agent boundaries (privacy_level = COLLECTIVE or ANONYMOUS), the bundle injected into the prompt MUST include source attribution — which agent originated this memory, in what context. The LLM should never present another agent's experience as its own. Example: "Lydia mentioned seeing bandits on the road" not "I saw bandits on the road" when retrieving from Lydia's COLLECTIVE memories into Belethor's prompt. `bundle_manager.py` tags cross-agent memories with `source_agent_id` in the prompt JSON.

**`event_accumulator.py`** — Turn-based event buffering [Progeny]
* Ingest typed events from Falcon's event packages
* Maintain per-agent event buffers across turns
* Detect turn boundary (`inputtext`/`inputtext_s` events in incoming package — Progeny detects these, not Falcon)
* Flush: assemble complete turn data → hand off to prompt building
* **Pre-interruption stash**: on snap spike (event boundary), snapshot current conversational context for later rehydration

**`harmonic_buffer.py`** — Per-agent emotional state manager [Progeny]
* Maintain per-agent 9d harmonic buffers: three EMA traces (fast/medium/slow) of the full 9d semagram (8 emotional axes + residual)
* Apply deltas from `emotional_delta.py` to running state (forward-hold) and propagate through all 3 buffer tiers via `buffer_t = α_t · new_semagram + (1 - α_t) · buffer_t`
* Curvature computation: track rate of emotional change over recent turns (1st derivative — priority gradient)
* Snap computation: track rate of curvature change (2nd derivative — event boundary detection)
* λ(t) computation: update emotional–residual retrieval balance each tick via `λ(t+1) = σ(α·curvature + β·snap - γ·cross_buffer_coherence)`. α/β/γ gains are per-agent personality parameters.
* Cross-buffer coherence: per-dimension and overall agreement across fast/medium/slow buffers. `coherence[dim] = 1 - normalized_var(fast[dim], medium[dim], slow[dim])`. Feeds into λ(t) update, buffer-sequenced retrieval weight modulation, and stabilization detection.
* Dynamic retrieval weights: modulate buffer_weights (w_fast, w_med, w_slow) based on cross-buffer coherence — high coherence boosts slow weight (trust deep recall), low coherence boosts fast weight (stay reactive)
* Threshold detection: identify event boundaries when snap exceeds threshold (not raw delta)
* Arc detection: on snap threshold crossing, trigger compression of the emotional arc span
* Buffer tier management: per-agent decay rates (α_fast, α_med, α_slow) and retrieval weight baselines as personality parameters
* **The math IS the personality** — decay rates, buffer geometry, snap thresholds, λ gains (α/β/γ), and retrieval weight baselines define agent character

**`bundle_manager.py`** — Memory bundle construction [Progeny]
* Receive memory keys and summaries from `memory_retrieval.py`
* Expand keys into full context bundles for prompt injection
* Assemble `state_history`: recent[] + summaries[] + expandable_refs[]
* Manage bundle sizing to fit within LLM context window
* Fading and salience: weight bundle contents by relevance and recency

**`compression.py`** — Arc summary generation and tier promotion [Progeny]
* Arc summaries: given start/end timestamps, generate condensed description of the emotional arc
* MOD tier: extractive (key phrase extraction, emotional peak identification) — preserves emotional signature
* MAX tier: abstractive (LLM-based essence distillation via Ollama) — returns Qdrant point ID only
* Tier promotion: age + capacity thresholds trigger RAW->MOD->MAX
* Writes MOD/MAX points directly to Qdrant over LAN
* Emergency compaction at high capacity (operational, not cognitive)

**`rehydration.py`** — Expand compressed references to full context [Progeny]
* Given expandable_refs (point IDs), retrieve full raw arc spans from Qdrant
* Wrapper block retrieval: arc time bounds + configurable margins
* Include unkeyed data in the time window (the "smell" / proximity association effect)
* **Temporal rehydration**: after curvature stabilizes post-interruption, re-inject stashed pre-interruption conversational turns. Recovery rate governed by agent's slow harmonic buffer decay rate.
* Confidence scoring on reconstructed context
* Privacy-aware: only expand memories the requesting agent can access

**`agent_scheduler.py`** — Many-Mind Scheduling: tier assignment, cadence, paging [Progeny]
* Called by `prompt_formatter.py` each turn before prompt assembly
* Inputs: all known NPC metadata from `event_accumulator.py` (positions, collaboration flags, curvature/snap, last-action timestamps)
* Computes Euclidean distance from player position for each NPC in loaded cells
* Assigns base tier from distance thresholds (configurable in `config.py`): Tier 0 (~5m), Tier 1 (~20m), Tier 2 (~50m), Tier 3+ (beyond)
* Applies **collaboration floor**: NPCs with active quests, pending tasks, follower status, or recent player interaction pin to minimum Tier 1 regardless of distance
* Applies **curvature-driven promotion**: NPCs with snap/curvature above threshold temporarily promote to higher tier (promotion duration = stabilization time via slow buffer decay rate)
* Applies **harmonic cadence filter**: `include = (turn_counter % tier_cadence[tier] == 0)`. Cadence per tier: T0=1, T1=2, T2=4-8, T3=16-100 (configurable)
* Returns ordered list of (agent_id, tier, block_granularity) for this turn
* Tracks `ticks_since_last_action` per agent (incremented each turn, reset when agent is paged in and LLM produces output)
* All thresholds, cadences, max-agents-per-tier, and token budgets are tuning parameters in `config.py`

**`prompt_formatter.py`** — Build canonical JSON prompt [Progeny]
* Calls `agent_scheduler.py` to get this turn's agent roster with tier assignments
* Assemble full JSON: world_state (deltas) + user_model + agents[] + player_input
* Agent blocks assembled at **tier-appropriate granularity**: full (T0), abbreviated (T1), minimal (T2), stub (T3+) — see Agent Priority Paging
* Each paged-in agent block includes `ticks_since_last_action` for LLM temporal awareness
* **Curvature-driven truncation**: high curvature → strip conversation, keep identity + danger + action request. Low curvature → full context. Continuous, not binary.
* Token-aware truncation: if total exceeds LLM context, progressively drop oldest recent, compress summaries, drop lowest-tier agents first
* Cell-transition reset handling: local_world to defaults, harmonics/memory persist

**`response_expander.py`** — Extract LLM response and apply effects [Progeny]
* **Extractor, not validator.** The parser is a multi-stage extraction pipeline with graceful degradation. Smaller models (8B on Beelink) may produce malformed JSON — extract what’s usable, discard what isn’t, never fail hard.
* **Extraction cascade** (try in order, stop at first success per field):
    1. Strict JSON parse — full structured response
    2. Repair pass — strip markdown fences, fix trailing commas, unquoted keys, truncated brackets, retry parse
    3. Field-level regex extraction — pull individual fields (`utterance`, `actions[]`) from partially valid output
    4. Plain text fallback — entire response becomes the utterance. No actions, no harmonics update. The agent spoke but didn’t act.
* **Degradation priority** (what to save first):
    1. `utterance` — extract at all costs (plain text fallback guarantees this)
    2. `actions[]` — extract what parses, skip malformed entries
    3. `new_memories[]` — nice to have; raw event storage happens via Falcon anyway
    4. `updated_harmonics` — least critical. If malformed, skip entirely — Progeny's bidirectional delta pipeline already updates emotional state from the utterance text itself. The LLM's harmonics proposal is a refinement, not the primary mechanism.
* **History reflects reality, not intent.** After extraction, the agent’s history entry is built from *what was actually extracted and applied* — not what was requested. If only the utterance parsed, history shows only the utterance. If an action didn’t parse, it doesn’t exist in history. On the next turn, the agent sees its actual output and rationalizes from there — same principle as behavior adoption.
* **Interruption + partial extraction = emergent recovery.** If a snap spike interrupts mid-generation (curvature truncation kicks in), the partial response is extracted at whatever level succeeded. The truncated utterance enters history. On rehydration post-interruption, the agent sees its own incomplete sentence and naturally produces recovery: "What was I… right, as I was saying—". This falls out of the data, not a script.
* Route successfully extracted harmonics updates through harmonic_buffer for validation/smoothing
* Format extracted actions as structured data (not CHIM’s chat-classified format)
* Trigger harmonic_buffer threshold check after harmonics update (if extracted)
* Write new memories as delta records (Progeny writes RAW/MOD/MAX directly to Qdrant)
* Log extraction level per response for diagnostics (strict/repaired/regex/plaintext)

**`llm_client.py`** — Backend-agnostic LLM interface [Progeny]
* Unified interface: `generate(prompt_json, config) → raw_response_text`
* Backend adapters: Ollama (`/api/generate`), OpenAI-compatible (`/v1/chat/completions`), Groq, Anthropic
* Config-driven backend selection in `shared/config.py`: `llm_backend: "ollama" | "openai" | "groq" | "anthropic"`
* Each call is stateless and self-contained — the prompt carries all context, no server-side conversation history
* Request structured/JSON output mode where the backend supports it
* Handles timeout, retry, and error surfacing per backend
* Prompt payload is identical regardless of backend — only the HTTP envelope changes

**`falcon_protocol.py`** — Progeny↔Falcon communication [Progeny]
* HTTP server endpoints for receiving Falcon's typed event packages
* Sends response bundles back to Falcon (dialogue + actions + actor_value_deltas per agent)
* Handles connection management, health monitoring

**`client.py`** — Qdrant wrapper [Progeny]
* Connection to Qdrant REST API over LAN (GamingPC:6433, API key)
* Health checks with auto-reconnect
* Dual-vector upsert/search support (named vectors)
* ALL read and write operations for RAW, MOD, and MAX tiers
* Batch operations, collection stats

**`progeny/api/server.py` + `progeny/api/routes.py`** — Progeny FastAPI application [Progeny]
* Receives typed event packages from Falcon via falcon_protocol
* `GET /health` — Ollama status, Qdrant (LAN) connectivity, active agent count
* `GET /agent/{agent_id}/mind` — Current harmonic state, curvature, harmonic buffers (3×9d), cross-buffer coherence, recent arc
* `GET /agent/{agent_id}/arcs` — List emotional arcs (debug/visualization)
* WebSocket endpoint (future): live emotional state streaming for visualization

## New Qdrant Collections

All new collections use **dual named vectors** where applicable (emotional vectors are **15d** since schema v2; the 9d figures in this list predate November 2026):

* `skyrim_npc_memories` — Per-NPC memories at all tiers
    * Named vectors: `semantic` (384d, all-MiniLM), `emotional` (15d, harmonics semagram; 9d before schema v2)
    * Payload: npc_name, player_name, location, cell, gamets, dialogue_type, compression_tier (RAW/MOD/MAX), utterance, referent_agents[], arc_id (links raw points to their arc summary), data_type (event/bio/summary), sensory_tags[]
* `skyrim_world_events` — Game events and world state deltas
    * Named vectors: `semantic` (384d)
    * Payload: event_type, location, actors[], gamets, significance, cell, reset_flag
* `skyrim_session_context` — Session-level context summaries
    * Named vectors: `semantic` (384d)
    * Payload: session_id, summary, key_events, npcs_met, locations_visited, start_gamets, end_gamets
* `skyrim_agent_state` — Persistent agent state between sessions (key-value, no similarity search)
    * Vector: zero vector 384d (query by payload filter only)
    * Payload: agent_id, emotional_harmonics (current basis vector), harmonic_buffers (fast/medium/slow, each 9d vector), decay_rates (alpha per tier), buffer_weights (retrieval weight baselines per tier), cross_buffer_coherence (per-dimension 9d + overall), curvature, snap, lambda, lambda_gains (alpha/beta/gamma), identity_kernel, last_active_gamets, total_interactions, arc_count
* `skyrim_lore` — Oghma Infinium + world lore (static reference)
    * Named vectors: `semantic` (384d)
    * Payload: topic, category, content, source

**Feature frequency index** (for sensory anchor boosting):
* Maintain in-memory frequency count of contextual features (locations, NPCs, items, weather) across `skyrim_npc_memories`
* Used to compute `-log(P(feature))` weights during retrieval
* Updated incrementally as new points are stored
* Persisted to Qdrant or file on shutdown, reloaded on startup

## Static Data Import

One-time import into Qdrant at project setup (via `scripts/import_chim_data.py`):

* **NPC bios/descriptions** — From HerikaServer's CSV/data files. ~300+ NPCs with personality, faction, relationships. Stored in `skyrim_npc_memories` with `data_type=bio`.
* **Oghma Infinium** — 1900+ lore topics. Stored in `skyrim_lore` collection. Semantic search for lore injection during context building.
* **Function calling definitions** — Follow, Trade, Attack, MoveTo, Wait, Telekinesis, etc. Stored as reference data for the LLM to know available actions and parameter formats.

Source: clone `abeiro/HerikaServer`, extract from `data/` directory and PHP arrays in `lib/data_functions.php`.

## Hardware Allocation

**Gaming PC (AMD 9950X3D, 96GB DRAM, RTX 5090 32GB VRAM) — Falcon Service**:
* Skyrim (SE or VR): primary GPU consumer
* Virtual Desktop Streamer: GPU video encode for Quest 3 headset (shares VRAM) — VR only
* Qdrant: ~2-4GB RAM depending on collection sizes (Progeny connects over LAN)
* Falcon FastAPI server: trivially lightweight — no embedding, no Qdrant access, no semantic work. One spare core barely notices it.
* Total DRAM budget: 96GB is generous — constraint is GPU/VRAM for rendering, not system RAM
* NOTE: Architecture is NOT VR-specific. Works with Skyrim SE equally — only hardware constraints differ (no Virtual Desktop overhead).

**Beelink 395AI — Progeny Service**:
* LLM inference via pluggable backend (see `llm_client.py`)
* Default: Ollama with local model (LLaMA 3 8B or equivalent fitting AMD AI SoC)
* Fallback: cloud API (Groq, OpenAI, Anthropic) — config toggle, same prompt, same response schema
* sentence-transformers (all-MiniLM-L6-v2): ~200MB RAM, CPU — moved to Beelink to keep Falcon minimal
* Progeny FastAPI server: stateful — maintains per-agent harmonic buffers, event accumulation, all cognitive work
* Direct Qdrant access over LAN (GamingPC:6433, API key) for ALL read/write tiers
* Receives typed event packages from Falcon, returns response bundles

## Qdrant Infrastructure

### Dedicated MMK Instance (Gaming PC) — Qdrant 1.20.1 (since 2026-12-03)
* Location: `C:\Tools\qdrant-mmk\qdrant-1.20.1-windows\qdrant.exe`, config `C:\Tools\qdrant-mmk\config-1.20.yaml`, storage `C:\Tools\qdrant-mmk\storage-1.20\`
* Ports: **6433** (REST) / **6434** (gRPC), bound to `0.0.0.0`; API key required (`~\.mmk\qdrant_api_key`, passed to the server by `launch-qdrant2.ps1`); web dashboard at `/dashboard`
* Hosts the seven `skyrim_*` collections (15d emotional vectors, payload indexes created with each collection); seeded with 238 lore entries and 1,372 NPC profiles
* Process pinned to CCD1 (logical processors 16–31) so the V-cache CCD stays free for Skyrim; thread caps in the config (`max_workers 8`, `max_search_threads 6`, `optimizer_cpu_budget 4`)
* Windows firewall: the LAN adapter is classified Public and the binary has no rule — an elevated `New-NetFirewallRule` for 6433/6434 scoped to the Beelink addresses is required (see `docs/STARTUP.md`)
* Native Windows cannot run Qdrant's filesystem check; take snapshots and copy them off the volume

### Shared Instance (Gaming PC) — Qdrant 1.12.1, other projects
* Location: `C:\Tools\qdrant\qdrant.exe` (`launch-qdrant.ps1`); ports **6333** / **6334**
* About 24 collections for other projects (e.g. `garden_archive`, ~1.1M points). The old test-era MMK `skyrim_*` collections (9d) still sit here, but the MMK no longer uses them
* Do not upgrade in place: Qdrant storage compatibility spans one minor version, so 1.12 → 1.20 would need eight sequential steps

### Development / Docs Instance (Gaming PC)
* Location: `C:\Tools\qdrant-mmk\qdrant.exe`
* Ports: **6335** (REST) / **6336** (gRPC) — NOTE: its `config.yaml` was overwritten by an earlier Qdrant setup script on 2026-11-14 and reconstructed from this description on 2026-12-03; the root `qdrant.exe` with no `--config-path` binds the default 6333, so always pass `--config-path config.yaml`
* Config: `host: 0.0.0.0` for LAN accessibility
* Hosts `mmk_docs` collection (living doc sections, 384d semantic vectors, 18 points)
* Seeder: `C:\Tools\qdrant-mmk\seed_living_doc.py` — chunks by ## heading, embeds with MiniLM, upserts
* Purpose: semantic search over project documentation for context during development

### Shipping to Beelink
* Progeny connects to the dedicated Qdrant on the Gaming PC over the LAN (GamingPC:6433, API key from `~/.mmk/qdrant_api_key`)
* No separate Qdrant instance needed on Beelink — all vector storage lives on Gaming PC
* Progeny deployment: Python virtualenv + `many-mind-kernel/progeny/` + Ollama
* Connection config in `shared/config.py`: Qdrant host/port, Ollama host/port

## Papyrus Build Toolchain

Compiling custom Papyrus scripts (`.psc` → `.pex`) for the CHIM integration. Documented March 2026 after debugging the full import chain.

**Compiler**: `"C:\Program Files (x86)\Steam\steamapps\common\Skyrim Special Edition\Papyrus Compiler\PapyrusCompiler.exe"`

**Flags file**: `TESV_Papyrus_Flags.flg` (resolved from import paths)

**Import paths** (order matters — first match wins for overlapping script names):
1. **Target script directory** — must be in the import list or the compiler can't locate its own input
2. **CHIM scripts** — `C:\Users\Ken\Projects\AIAgent-Chim\AIAgent\Source\Scripts` (provides `AIAgentFunctions.psc` and other CHIM-specific types)
3. **SKSE scripts** — `C:\Modlists\PandasSovngarde\mods\Skyrim Script Extender for VR (SKSEVR)\Scripts\Source` (64 scripts including `StringUtil.psc`, `ModEvent.psc`, and SKSE-extended `Form.psc`, `Actor.psc`, etc.)
4. **Vanilla Skyrim base scripts** — `C:\Program Files (x86)\Steam\steamapps\common\Skyrim Special Edition\Data\Source\Scripts`

**Critical: SKSE must come BEFORE vanilla base scripts.** SKSE provides extended versions of vanilla scripts (e.g., `Form.psc` with `RegisterForModEvent`, `Actor.psc` with SKSE-added functions). If vanilla is imported first, the compiler resolves the vanilla `Form.psc` and reports SKSE functions as undefined.

**SKSE source location**: The SKSE Papyrus sources are NOT installed by default — they come bundled in the SKSE download archive and must be extracted to a `Scripts\Source` folder. On this machine, the only copy lives inside the Wabbajack-installed Panda's Sovngarde modlist at the path above. They are from SKSEVR but are compatible with SE compilation (identical Papyrus function signatures).

**Example compile command** (PowerShell):
```
& "C:\Program Files (x86)\Steam\steamapps\common\Skyrim Special Edition\Papyrus Compiler\PapyrusCompiler.exe" `
  "<path>\MMKSetBehavior.psc" `
  -f="TESV_Papyrus_Flags.flg" `
  -i="<script_dir>;C:\Users\Ken\Projects\AIAgent-Chim\AIAgent\Source\Scripts;C:\Modlists\PandasSovngarde\mods\Skyrim Script Extender for VR (SKSEVR)\Scripts\Source;C:\Program Files (x86)\Steam\steamapps\common\Skyrim Special Edition\Data\Source\Scripts" `
  -o="<output_dir>"
```

**Compiled artifacts**: `.pex` files go into `Data\Scripts` in the Skyrim install (or equivalent mod manager virtual folder). Attach to a persistent autostart Quest in Creation Kit.

**MMK scripts** (canonical, version-controlled source in `papyrus/`; the copies under the MO2 `mods\AIAgent\Source\Scripts` and `docs/AIAgent/` are gitignored deployment copies and may be stale):
* `MMKSetBehavior.psc` — Receives MMK's custom wire commands from Falcon via CHIM's `CHIM_CommandReceived` ModEvent (dispatch for custom command names is still unverified in game; the header documents the fallback). Handles `SetBehavior` (`Aggression@2` format, `SetActorValue` on the NPC) and, since 2026-12, `PlaySong@<song title | Lute | Flute | Drum>` / `StopSong` (bard performance through vanilla `BardSongsScript`, quest `0x00074A55`). Followers, which the vanilla script refuses, are started by calling `PlayChosenSong` directly (Option B) with a short-lived follower-faction swap as fallback (Option A); the saved rank is kept in StorageUtil and restored. Progress ("begins to play", "finishes playing") is reported back as `infoaction` events. The header of the file has the in-game test steps. Dependencies: SKSE (`RegisterForModEvent`, `StringUtil`), PapyrusUtil (`StorageUtil`), CHIM (`AIAgentFunctions.getAgentByName`, `logMessageForActor`).

## Audio Pipeline (TTS / STT / ITT)

*Documented March 2026. CHIM provides a complete audio services ecosystem — 16 TTS backends, 3 STT backends, and 4 Image-to-Text backends. MMK leverages these as external services, not internal components.*

### STT — Player Voice Input (Mic → Game)

The player speaks into a microphone, the audio is transcribed, and the text arrives at Falcon as an `inputtext_s` event — identical processing to typed `inputtext`. **Falcon already handles this.** No MMK-specific work needed for voice input beyond ensuring an STT service is running.

**Flow:**
1. Player presses the CHIM voice key (configurable in-game)
2. `AIAgentSTTExternal.psc` (Papyrus) captures audio via an SKSE STT plugin
3. Audio sent to STT service for transcription
4. Transcribed text POSTed to Falcon as `inputtext_s|localts|gamets|transcribed text`
5. Falcon treats it as a turn trigger → flows through tick accumulator → Progeny

**Note:** `AIAgentSTTExternal.psc` in the CHIM source is a **stub** — it shows "External STT not installed!" The actual recording/transcription is provided by a separate SKSE plugin that overrides these functions (e.g., CHIM's own STT plugin or a third-party alternative).

**Available backends** (configured via `$STTFUNCTION` in CHIM conf):
* **Local Whisper** — `http://127.0.0.1:9876/api/v0/transcribe` (recommended — runs on Gaming PC, no API key, private)
* **OpenAI Whisper** — cloud, requires API key
* **Azure STT** — cloud, requires API key

**Recommended for MMK:** Local Whisper on the Gaming PC. CPU-based, lightweight, no cloud dependency. Runs alongside Falcon with negligible resource impact on the 9950X3D.

### TTS — NPC Voice Output (LLM Text → Spoken Dialogue)

The LLM generates dialogue text; a TTS service converts it to audio; the SKSE plugin plays the audio through Skyrim's voice system while displaying subtitles. The NPC speaks.

**Flow:**
1. Progeny returns `utterance_key` to Falcon
2. Falcon reads utterance text from Qdrant by key
3. **Falcon calls the TTS service** with (text, npc_voice_id) → receives WAV audio
4. WAV written to `soundcache/` directory (accessible to Skyrim)
5. Falcon formats wire response with audio path: `NPCName|DialogueType|Text\r\n`
6. SKSE plugin receives response, loads WAV, plays audio while displaying subtitle text
7. NPC's mouth moves via Skyrim's lip-sync system (driven by the WAV)

**Why Falcon owns TTS (not Progeny):** The audio file must be on the Gaming PC where Skyrim can access it. Falcon already has the utterance text (resolved from Qdrant). The TTS HTTP call is a simple fire-and-forget to a local service. Keeping TTS on the Gaming PC avoids shipping audio over LAN.

**Per-NPC voice mapping:** Each NPC profile can specify a different voice model/ID. CHIM's conf system supports per-NPC `$TTSFUNCTION` and voice ID overrides. For MMK, voice mapping stored in `skyrim_agent_state` Qdrant collection or a config file, keyed by NPC name.

**Available backends** (configured via `$TTSFUNCTION` in CHIM conf):

Local (no API key, recommended for privacy/latency):
* **xVASynth** — `http://localhost:8008` — Skyrim-specific voice cloning. Trained on actual Skyrim voice actors. Lydia sounds like Lydia. Best fidelity for vanilla NPCs.
* **MeloTTS** — `http://localhost:8084` — Fast, lightweight, good quality.
* **Kokoro** — `http://localhost:8880` — Modern, high-quality voices.
* **Zonos (Gradio)** — `http://localhost:7860` — Zyphra model, dynamic tones, voice cloning.
* **XTTS / XTTSv2** — `http://localhost:8020` — Coqui XTTS, voice cloning from reference audio.
* **StyleTTSv2** — `http://localhost:5050` — Style transfer, alpha/beta timbre/prosody control.
* **Mimic3** — `http://localhost:59125` — Mycroft's TTS, simple and fast.
* **KoboldCPP TTS** — `http://localhost:5001/api/extra/tts` — Built into KoboldCPP.

Cloud (requires API keys):
* **OpenAI TTS** — `tts-1` / `tts-1-hd` models, multiple voices.
* **ElevenLabs** — High-quality voice cloning, emotional range.
* **Azure TTS** — Neural voices with SSML style control (whispering, dazed, etc.).
* **Google Cloud TTS** — Neural2 voices, pitch/rate control.
* **CONVAI** — Game-focused TTS.
* **Coqui AI** — Cloud-hosted Coqui models.

**Recommended for MMK:** xVASynth for vanilla NPCs (authentic voices), Kokoro or MeloTTS as fallback for mod-added NPCs without xVASynth voice models. All local, all on the Gaming PC.

**Sound directory structure:** CHIM uses `Sound/Voice/AIAgent.esp/<voicetype>/<voicetype>.wav` as placeholder audio channels per voice type. The SKSE plugin loads the generated WAV from `soundcache/` and plays it through the appropriate voice channel. Voice types map to Skyrim's voice type system (e.g., `femalecommoner`, `maleuniqueemperor`, `maleuniquesheogorath`).

**Soundcache management:** On `init` (game load), CHIM cleans WAV files older than 6 hours from `soundcache/`. Falcon should replicate this cleanup in its session reset handler.

**Player TTS** (optional): CHIM also supports TTS for the player's own voice — the player's typed/spoken text is synthesized and played back in-game. Configured via `$TTSFUNCTION_PLAYER`. Not critical for MMK but available.

### TTS — Falcon ↔ xVASynth Implementation Notes (May 2026)
*First end-to-end synthesis verified May 9 2026. This section captures the launch procedure, the HTTP payload shape that actually works, the gotchas the docs/UI did not make obvious, and the remaining SKSE-side delivery gap.*

#### Headless xVASynth launch (Gaming PC, 9950X3D, CPU build)

The Electron `xVASynth.exe` is just a UI wrapper around a PyInstaller-bundled HTTP server at `resources/app/cpython_cpu/server.exe` (CPU build) or `resources/app/cpython_gpu/server.exe` (CUDA build). The server binds to `0.0.0.0:8008` (`resources/app/server.py:501`: `ThreadedHTTPServer(("",8008), Handler)`). We run the CPU build because the GPU is committed to Skyrim VR.

Critical: `resources/app/server.py:12` does `PROD = 'xVASynth.exe' in os.listdir(".")`. The launching cwd must contain `xVASynth.exe` (i.e. the `v3.0.0\` root) or the script enters dev mode and looks for assets at the wrong relative paths.

Launch command used successfully:

```
$env:OMP_NUM_THREADS = "8"
$env:MKL_NUM_THREADS = "8"
$env:OMP_WAIT_POLICY = "PASSIVE"
$env:MKL_DYNAMIC     = "FALSE"
cmd /c start "" /affinity FF00 /D "C:\Users\Ken\Projects\xVASynth v3.0.0\v3.0.0" /B ^
  "C:\Users\Ken\Projects\xVASynth v3.0.0\v3.0.0\resources\app\cpython_cpu\server.exe"
```

Readiness signal: `Models ready` / `Server ready` in `C:\Users\Ken\Projects\xVASynth v3.0.0\v3.0.0\server.log`, then `Test-NetConnection 127.0.0.1 -Port 8008 -InformationLevel Quiet` returns `True`.

#### 9950X3D affinity reasoning

The 9950X3D has two CCDs. CCD0 (cores 0–7) carries the 3D V-Cache (~96MB L3, lower max boost). CCD1 (cores 8–15) is standard L3 with higher boost clocks. Pin xVASynth to CCD1 (`/affinity FF00`):

* Skyrim VR's render/sim/script threads keep the V-Cache CCD.
* xVASynth is bursty and would otherwise evict render-thread cache lines mid-frame.
* Higher CCD1 boost partially offsets the loss of V-Cache for compute-bound BLAS kernels.
* xVASynth is small-batch latency-bound, so 8 threads is the sweet spot; `OMP_WAIT_POLICY=PASSIVE` keeps idle CPU near zero between synth calls.

#### Falcon's HTTP call shape (the one that actually works)

Mirroring xVASynth's UI (`resources/app/javascript/script.js:769-785`) precisely is the safe path. Two endpoints, in order on first synth per voice:

**`POST /loadModel`** — send the model path without extension. xVASynth's handler does `models_manager.load_model(modelType, ckpt+".pt", ...)`, appending `.pt` to the weights and reading the same-stem `.json` sidecar for metadata. The sidecar's `games[0].base_speaker_emb` populates `self.base_emb` on the loaded xVAPitch instance.

```
{
  "model": "<absolute-path-without-ext>",
  "modelType": "xVAPitch",
  "base_lang": "en",
  "pluginsContext": "{}"
}
```

For `sk_malenord`, that means sending `...\models\skyrim\sk_malenord`, not `...\sk_malenord.json`.

**`POST /synthesize`** — mirror the UI. For xVAPitch:

```
{
  "modelType": "xVAPitch",
  "sequence": " <text> ",
  "pace": 1.0,
  "outfile": "<soundcache-path>/<filename>.wav",
  "vocoder": "n/a",
  "base_lang": "en",
  "base_emb": "",
  "useSR": 0,
  "useCleanup": 0,
  "pluginsContext": "{}"
}
```

Notes:

* `vocoder: "n/a"` is correct for xVAPitch — the UI sends literally that. No `/setVocoder` call is needed for xVAPitch.
* `base_emb: ""` means “use the model's own embedding from the JSON sidecar.” If overriding for voice crafting, xVASynth expects a comma-separated string of floats, not a JSON array (`resources/app/python/xvapitch/model.py:678` does `base_emb.split(",")`).
* `useSR` and `useCleanup` both invoke pydub/ffmpeg. Safe to leave at `0` — pydub is never invoked when both are off.

#### Bugs hit and resolved (post-mortem)

1. `AttributeError: 'xVAPitch' object has no attribute 'base_emb'`
   Root cause: Falcon sent the `.json` path to `/loadModel`. xVASynth appended `.pt`, producing a silently wrong weight path, so the JSON sidecar never initialized `self.base_emb`.
2. Synthesis succeeded but produced pure noise
   Same root cause. Without a valid `self.base_emb`, the xVAPitch acoustic model produced junk mel output, which decoded to junk audio.
3. Diversion into `/setVocoder qnd`
   Wrong turn. General xVASynth can use external vocoders this way, but xVAPitch itself expects `vocoder: "n/a"` and already bundles what it needs.
4. Catchall log flood at INFO
   Every SKSE poll lands in the catch-all route, so INFO doubled the visible request rate. Demoted `Catchall:` to DEBUG; `/vsx.php` remains WARN as the SKVA tripwire.

#### Performance numbers observed (CPU, 9950X3D CCD1, `sk_malenord`)

* Warm model load: ~315ms
* Per-utterance synth (~80 chars): ~900ms
* Two-agent turn TTS budget: ~2.1s end-to-end
* Output WAV: ~200kB at 22050Hz / 16-bit / mono for ~9s of speech

This fits comfortably inside the next-turn LLM generation window, so only the first audible response pays the full latency.

#### SKVA Synth coexistence

CHIM's SKVA Synth SKSE plugin is still loaded in this modlist. It POSTs to `/vsx.php` during session init with multipart audio (~250kB) keyed by `codename` (NPC) and `oname` (vanilla Bethesda voice file path, e.g. `Sound\Voice\Skyrim.esm\maleeventoned\dbrecurrin_dbrecurringcont_00087b80_1.fuz`).

This is important: the `oname` query parameter is the missing piece for in-game audio delivery. SKSE plays whatever audio file exists at the path corresponding to `oname` when a dialogue line triggers — not files keyed by NPC name. Our current `{agent_id}_{md5[:8]}.wav` filenames in `soundcache/` are valid audio but invisible to SKSE because SKSE never looks for them.

#### Open: SKSE-side delivery filename gap

Two paths remain:

* Path A — implement `/vsx.php` properly, keep SKVA Synth doing the synthesis. Falcon-owned TTS becomes redundant.
* Path B — disable SKVA Synth, do TTS in Falcon, and write to the exact SKSE-expected `oname` path. This is the strategic direction if Falcon truly owns TTS, but it requires a small SKSE-side shim to tell Falcon which `oname` Skyrim is about to play.

Decision pending. Path B aligns with “Falcon owns TTS” and the broader goal of replacing CHIM UI/control surfaces, but Path A is the fastest route to in-game audio if an immediate bridge is desired.

### ITT — Image-to-Text ("Soulgaze")

CHIM's "Soulgaze" feature lets NPCs "see" the game world via screenshots analyzed by vision models. A screenshot is captured, sent to a vision LLM, and the description becomes part of the NPC's context.

**Available backends:**
* **OpenAI Vision** (GPT-4o-mini) — cloud
* **Google Gemini Vision** — cloud
* **Azure Vision** — cloud
* **Local llama.cpp** with vision model — local

**MMK integration (future):** Soulgaze output would enter the event stream as a text event, flow through the delta pipeline, and get embedded in Qdrant like any other sensory input. The NPC literally processes what it sees through the same emotional architecture as what it hears. Low priority — the event stream from SKSE already provides rich world awareness.

### Integration with Pipelined Architecture

TTS adds latency to the response path: after the LLM generates text, audio synthesis takes 0.5-2 seconds depending on the backend and utterance length. In the pipelined architecture:

1. Progeny finishes generation, ships `utterance_key` to Falcon (fast)
2. Falcon reads text from Qdrant by key (fast, ~10ms)
3. **Falcon calls TTS** (0.5-2s, runs on Gaming PC CPU/GPU)
4. WAV written, wire response queued
5. SKSE picks up on next `request` poll

The TTS call overlaps with the next generation cycle — while Falcon is synthesizing audio for response N, Progeny is already generating response N+1. The TTS latency is hidden behind the generation window for all but the first response.

**Streaming TTS (future optimization):** Some backends (XTTS, ElevenLabs) support streaming audio generation. Falcon could start playing audio as soon as the first chunk arrives, reducing perceived latency further. The SKSE plugin would need to support streaming audio playback — not currently implemented in CHIM but architecturally possible.

### Config Integration

New fields in `shared/config.py`:
```
tts_backend: str = "xvasynth"          # Backend name
tts_endpoint: str = "http://127.0.0.1:8008"  # Service URL
tts_default_voice: str = "sk_malenord"  # Fallback voice
stt_backend: str = "localwhisper"       # Backend name
stt_endpoint: str = "http://127.0.0.1:9876"  # Service URL
```

Per-NPC voice overrides stored in NPC profile data (Qdrant `skyrim_agent_state` or config).

## Social Bootstrapping (Phase 6)
*Documented 2026-06-24. Lineage: Ken Otwell (acquaintance-as-justified-belief, reciprocal hearsay, valence-conditioned approach), Oz (implementation, hysteresis + dissonance wiring).*

NPCs start as strangers and become acquaintances the way people do: they notice an unfamiliar face, feel wary or curious depending on who the stranger resembles, may introduce themselves, and thereafter remember each other. None of it is scripted — an introduction is a *trigger*, not a routine. Everything reaches the prompt only as affect (harmonic nudges) and recalled content; the engine-facing dials (Assistance/Confidence/Aggression) emerge from the felt state, never an injected instruction. The whole arc is built on the goal-resonance machinery (priming-as-affect-plus-recall, the defeasible candidate→committed→satisfied lifecycle, dissonance) rather than a parallel system.

### Identity kernel (6a)
On first sight, the NPC's seed profile (`skyrim_npc_profiles`) is parsed into an `IdentityKernel` cached per agent (sibling to the harmonic/fact/goal singletons), partitioned into **public** (name, occupation, origin, demeanor — the disclosure surface) and **private** (true desires, secrets) halves. The agent's own Tier-0/1 block carries its self-concept; the public half is what may propagate to others in 6e. Occupation/tags are also the *class signal* that sharpens the 6c percept query.

### Acquaintance as justified belief (6b)
"A knows B" = A holds at least one provenance-bearing belief about B (firsthand, hearsay, or reputation-lore) — a retrieval/fact check, not a flag. Strangerness is its negation: on presence-change an existing agent regards a newcomer as a stranger when recognition retrieval surfaced nothing AND no belief/reputation exists. Asymmetric by construction (a commoner "knows of" Ulfric; Ulfric knows nothing of the commoner). A process-lifetime stranger ledger carries this signal forward to 6c/6d.

### Valence-conditioned approach (6c)
One percept-cued retrieval (not a separate class probe): the perceived person on the semantic axis (sharpened by occupation/tags) plus the agent's affect on the emotional axis (emotion-first). Bad history with *soldiers* generalizes to a brand-new soldier with zero shared history — no taxonomy, just semantic+emotional resonance. A warmth-vs-wariness **valence** is read from the recalled memories' emotional keys using the documented split (positive = love+excitement+joy+safety, negative = fear+anger+disgust+sadness). Specific memories of *this* individual override the class prior as a **blend with hysteresis** (referent precedence): one kind encounter does not erase a wary prior; the individual emerges from the class shadow as evidence accumulates. Warmth promotes the get-acquainted nudge; wariness suppresses it (the NPC "doesn't dare ask the soldier a question"); the Confidence modulator damps the wary fear-component per personality, for free.

### The get-acquainted goal + prior-vs-individual dissonance (6d)
A seed social goal on the Phase 1-2 lifecycle: a co-present stranger raises it (valence-gated — warmth promotes, wariness suppresses below candidacy), sustained co-presence commits it, and it is satisfied once no co-present strangers remain. When the class prior and the individual's own memories disagree, that gap is fed into the dissonance term as an explicit salience signal — an expectation-violating person becomes the most cognitively interesting one in the room.

### Reciprocal disclosure → hearsay propagation (6e)
When an NPC speaks to someone it has not met, the exchange closes the loop — **and it leaves a memory in both minds**. The listener gains a provenance-bearing **hearsay memory** about the speaker ("X introduced themselves — a blacksmith from Riften"; referent = X; how-it-was-learned recorded). The speaker gains a complementary **telling memory** ("I introduced myself to Y; now Y knows who I am"; referent = Y). That second memory is the meta-belief that lets an NPC answer *"How do you know Y knows that? — I told them yesterday,"* and it is why **both** parties recognize each other on the next meeting, not just the listener. A thin symbolic identity fact (known by both) makes `are_acquainted` true; the stranger flag clears both ways; the get-acquainted goal goes satisfied. Deterministic IDs — hearsay on (subject, claim, source), telling on (speaker, listener, claim) — make retellings reinforce rather than duplicate. On the next encounter, recognition retrieval re-pages each party's memories of the other, `are_acquainted` is true in both directions, and the introduction no longer resonates.

### Deferred
6f (affect annealing: class-priors strengthen/decay, individual overrides consolidate) layers on the goal-resonance Phase 4/5 habit-annealing and sleep-consolidation machinery, so it lands after those. 6g is cross-arc integration tests + telemetry.

Implementation: `identity_kernel.py`, `acquaintance.py`, `valence.py`, `social_goals.py`, `disclosure.py`, wired in `routes.py`; server-side telemetry logs stranger detection, valence conditioning, goal transitions, and propagation. Nothing in this arc is injected into the prompt as instruction.

## Open Design Questions

* **Threshold tuning** — What delta magnitude = "significant" emotional shift? Likely needs per-agent calibration based on harmonic buffer decay rates.
* **Agent activation logic** — Distance threshold? CHIM's NPC visibility list? Both?
* **CHIM.exe launcher** — Currently acts as port proxy between SKSE and server. May need to bypass or replace, depending on whether SKSE connects directly or through CHIM.exe.
* **Feature frequency tracking** — In-memory dict vs Qdrant payload aggregation? In-memory faster but needs persistence across restarts.
* **LLM response validation** — How strictly validate LLM-proposed harmonics updates? Clamp magnitude? Smooth with EMA? Reject outliers?
* **Urgency/uncertainty-gated action emission (spiderbot, real-time embodied control)** — softmax converts logits into a policy surface, not a selection (see Structural Cognition: Role, Case, Identity, and Operator Learning). For real-time embodied action, that surface-to-action collapse likely needs two separate, uncertainty-driven controls, not one: (1) uncertainty scales sampling *temperature* directly -- higher uncertainty flattens the distribution into more exploratory/randomized action sampling, not a deliberate re-examination of candidate actions; (2) a separate, downstream *execution gate* can still veto/resist the sampled action when uncertainty remains high, independent of what got sampled -- "resist the impulse if not sure." Fear + uncertainty specifically should route to hesitate-and-gather-more-data (internal holodeck/counterfactual simulation, cf. the Second-Thought Ritual) or flee, not to confident, low-deliberation action -- urgency does not uniformly mean "commit faster," it means "route to the mode appropriate for this valence x uncertainty combination." Open: do temperature-scaling and the execution veto share one uncertainty signal, or two distinct ones with different time constants?

## D-RoPE: Dynamic Rotary Position Embeddings (KO46)

*Paper: `KO46_DYNAMIC_ROPE_TEMPORAL_FOCUS.md`. Developed by Ken Otwell with Kato/Copilot, March 2026.*

### Core Principle

D-RoPE inverts the RoPE positional origin: position 0 is always the current (newest) token, all prior tokens shift backward. The token being generated — the most important token — always gets the finest positional resolution (shortest RoPE wavelengths, zero rotation error). Past tokens recede into longer-wavelength harmonics, structurally encoding temporal fading.

**Relative-position invariance**: Basic D-RoPE (uniform offset) preserves all relative positions — `pos(j) - pos(i) = j - i`. On a pretrained model, outputs are **identical** to standard RoPE. Behavioral differences require: (1) Extended D-RoPE with boundary resets (changes relative positions at reasoning boundaries), (2) training/fine-tuning with D-RoPE, or (3) numerical precision effects where position 0 avoids accumulated fp16 rotation error. Full theory in KO46 Sections 1-3.

### Connection to MMK Harmonic Buffers

D-RoPE and the harmonic buffers (see Curvature, Snap, and Delay Buffers) are the same temporal-focus principle at different architectural levels:

* **Harmonic buffers**: Position 0 = current emotional state. Past states fade at characteristic EMA rates (fast/medium/slow). The cognitive present is always the origin.
* **D-RoPE**: Position 0 = current token. Past tokens fade into longer-wavelength RoPE harmonics. The attention present is always the origin.

Both encode: present-tense as origin, temporal fading as geometry, not learned statistics.

**Extended D-RoPE boundary resets** (KO46 Section 5) map directly to snap-triggered event boundaries. When snap spikes detect an event boundary in the harmonic buffer, the same boundary could trigger a positional frame reset in D-RoPE. The LLM's attention geometry would mirror the agent's cognitive event structure — each reasoning step gets a fresh positional frame anchored at position 0.

### llama.cpp Implementation Architecture

Target: modified llama.cpp build on Progeny (Beelink 395AI, Radeon 8060S Vulkan). Replaces or supplements Ollama — Ollama wraps llama.cpp but doesn't expose RoPE hooks. Source at `/home/ken/llama.cpp/`.

#### Verified: Negative Positions Natively Supported

**Type level** (`include/llama.h:67`): `typedef int32_t llama_pos` — signed.

**Batch level** (`include/llama.h:236`): `llama_pos *pos` in `llama_batch` — signed array.

**Vulkan shader** (`ggml/src/ggml-vulkan/vulkan-shaders/rope_head.glsl:11`): `int rope_data_pos[]` — **signed `int`**, not `uint`.

**Theta computation** (`rope_funcs.glsl:95`): `theta_base = rope_data_pos[i2] * pow(p.theta_scale, i0/2.0f)` — negative position → negative theta → `cos(-θ) = cos(θ)`, `sin(-θ) = -sin(θ)` → mathematically correct rotation.

**YaRN scaling** (`rope_funcs.glsl:17-35`): `rope_yarn()` operates on the angle value, not raw position. The interpolation/extrapolation ramp uses dimension index `i0`, not position. Negative angles propagate correctly through the full scaling chain.

**Graph builder** (`src/llama-graph.cpp:80-100`): `set_input_pos()` copies `ubatch->pos` directly to the position tensor — no unsigned cast, no clamp.

**No Level 3 (shader/kernel) modification needed.** The entire Vulkan RoPE pipeline handles negative positions natively.

#### Critical: KV Cache Sentinel Conflict

**The blocker**: `llama-kv-cells.h` uses `pos[i] = -1` as the "empty cell" sentinel (line 72-77: `is_empty()` checks `pos[i] == -1`). D-RoPE assigns position `-1` to the second-to-last token in any sequence. This **conflicts** — the cache would treat a valid cached token as an empty slot.

**Additionally**: `pos_add()` (line 413-437) **deletes cells whose position goes negative** after a shift:
```cpp
if (pos[i] < 0) {
    seq[i].reset();
    pos[i] = -1;  // mark as empty
    used.erase(i);
    return true;   // cell was freed
}
```
This means `llama_memory_seq_add(mem, seq_id, 0, -1, -1)` (shift all positions by -1 per step) would destroy every cell at position 0 — exactly wrong.

**Required patch** (localized to `llama-kv-cells.h`):
1. Change empty sentinel from `-1` to `INT32_MIN` (`-2147483648`). No real sequence will ever reach 2 billion tokens.
2. Modify `pos_add()` guard: delete cell only when `pos[i] == INT32_MIN` (overflow to sentinel), not when `pos[i] < 0`.
3. Update sentinel checks: `is_empty()`, `rm()`, `seq_rm()`, `seq_keep()`, `pos_set()` assertions — replace `-1` with the new sentinel constant.

Estimated scope: ~15 lines changed in `llama-kv-cells.h`, plus grep for `-1` sentinel checks in `llama-kv-cache.cpp` and `llama-context.cpp`.

#### Discovery: K-Shift Mechanism Already Implements Incremental Rotation

`llama_kv_cache::build_rope_shift()` (`llama-kv-cache.cpp:1540-1583`) applies rotational corrections to cached keys when their positions are shifted. This is **exactly** the incremental rotation trick from KO46 Section 4.3.3:

* Takes a shift tensor (per-cell position delta), cached K tensors, and RoPE frequency parameters
* For quantized keys: **dequantize → rotate → requantize** (line 1566-1574)
* For fp16/fp32 keys: `ggml_rope_ext_inplace()` (line 1577-1579)
* Uses the same YaRN/freq parameters as the original rotation
* `build_graph_shift()` (line 1605-1649) builds a compute graph applying this to all layers

**The infrastructure for D-RoPE Option A (incremental per-step rotation of cached keys) already exists.** After the sentinel fix, calling `llama_memory_seq_add()` with `delta = -1` each step triggers the existing K-shift graph to apply the rotational correction automatically. Phase 3 reduces from "3-5 hours including Vulkan shader work" (KO46 estimate) to ~2-3 hours of primarily sentinel patching and wiring.

#### Intervention Points by Depth

**Level 1 — Batch position assignment** (preferred, Phase 1-2):
In server or common code where `llama_batch_add()` sets `batch.pos[i] = n_past + i`:
* D-RoPE: `batch.pos[i] = (n_past + i) - (total_seq_len - 1)` → newest token at 0, all prior negative
* For Phase 2 (boundary resets): non-uniform position mapping based on logical boundaries in the token stream

**Level 2 — Graph builder position tensor** (`src/llama-graph.cpp:80-100`):
`set_input_pos()` copies `ubatch->pos` directly to the position tensor — no unsigned cast, no clamp. Intervene here only if Level 1 is insufficient.

**Level 3 — GGML kernels/shaders** (verified unnecessary):
Vulkan shaders (`rope_neox.comp`, `rope_norm.comp`) and CPU kernels (`ggml-cpu/ops.cpp`) all use signed position → float angle math. No modification needed.

#### Vulkan on Radeon 8060S (Beelink)

Confirmed capabilities from `ggml_vulkan` output:
* `uma: 1` — unified memory. KV cache in shared system RAM, GPU-accessible with zero copy. The K-shift compute dispatch operates directly on cached data — no transfer overhead.
* `fp16: 1`, `bf16: 0` — fp16 precision ceiling. For Phase 3 incremental rotation, fp16 re-rotation introduces ~2^-10 relative error per step. At 8192 context, ~8K accumulated rotations — monitor via logprob comparison against fp32 baseline.
* `warp_size: 64`, `matrix_cores: KHR_coopmat` — standard RDNA 4 compute.

#### Quantization and Context Scaling Interactions

**Quantization**: The existing `build_rope_shift()` already handles quantized KV keys via dequant→rotate→requant. For D-RoPE Phase 3: if KV keys are q8_0 or q4_0, each step's re-rotation compounds quantization noise. **Recommendation**: use `--cache-type-k f16` for D-RoPE experiments to bound accumulated rotation error.

**Flash attention**: FA computes attention in tiled blocks. For Option B (standard cache, Phase 1-2): no interaction. For Option A (Phase 3): K-shift is a preprocessing step before attention dispatch — FA sees already-corrected keys. Compatible.

**Context scaling** (YaRN/NTK-aware/LongRoPE): Disable for initial testing (`--rope-scaling none`). The Vulkan shader math handles negative angles through scaling correctly (verified), but isolating variables is cleaner for validation. Re-enable after Phase 1 gate.

### Integration with MMK Inference Stack

**`llm_client.py` backend**: Add `llama_server` adapter alongside `ollama`. The modified llama-server exposes D-RoPE as a runtime option. Configuration in `shared/config.py`:
```
llm_backend: "llama_server"
llama_server_url: "http://<progeny-host>:8080"  # Beelink (Progeny) llama-server
drope_mode: "basic"  # "basic" | "extended" | "boundary_reset"
drope_boundary_tokens: ["\n", "Step ", "Therefore"]  # For extended mode
```

**Extended D-RoPE + `prompt_formatter.py` integration**: When building the canonical JSON prompt, `prompt_formatter.py` annotates logical boundaries (snap-triggered event boundaries from `harmonic_buffer.py`, agent block boundaries). These annotations drive positional frame resets in Extended D-RoPE mode.

Closed loop: snap detects cognitive event boundary → prompt structured around that boundary → D-RoPE positional geometry mirrors cognitive structure → LLM attention naturally focuses within coherent segments.

### Phased Implementation Plan (Revised Estimates)

**Phase 1 — Position remapping verification** (~1 hour):
Modify batch position assignment in `examples/server/server.cpp`. Assign D-RoPE positions `[-(N-1), ..., -1, 0]`. Gate: bitwise-identical logprobs to standard RoPE on pretrained model (confirms relative-position invariance). No KV cache changes needed (Option B). **Note**: position -1 sentinel conflict does NOT affect Phase 1 because Option B stores keys with their original rotation and does not use `seq_add` for shifting.

**Phase 2 — Extended D-RoPE at inference** (2-4 hours):
Implement logical boundary resets at newline/step-marker tokens. This **changes relative positions** at boundaries → different outputs on pretrained models. Measure: CoT perturbation sensitivity (removing reasoning steps should change final answer more under Extended D-RoPE than standard). Still Option B cache — sentinel fix not yet required if boundary-reset positions stay non-negative within segments.

**Phase 3 — KV cache with incremental rotation** (2-3 hours — reduced from KO46's 3-5 hour estimate):
Apply sentinel fix in `llama-kv-cells.h` (~15 lines). Use existing `llama_memory_seq_add()` with `delta = -1` per step + existing `build_rope_shift()` K-shift graph. The heavy infrastructure already exists — this is primarily sentinel patching plus wiring. Test with `--cache-type-k f16`. Gate: attention pattern analysis, logprob divergence quantification.

**Phase 4 — Fine-tune with D-RoPE** (multi-day):
LoRA fine-tune on small Qwen GGUF with Phase 3 active. O(N) position-content disentanglement signals per token (KO46 Section 2.2). Compare CoT faithfulness between standard and D-RoPE checkpoints.

**Test model**: Smallest available Qwen GGUF — leverages existing Qwen attention layer work for debugging context.

### Experimental Predictions for MMK

1. **Later agents benefit more** — In the multi-agent `responses[]` array, later agents are generated at higher positions under standard RoPE (worst resolution). D-RoPE eliminates this disadvantage. Prediction: response quality variance across agent order decreases.
2. **Prompt rebuilding synergy** — The MMK rebuilds prompts from scratch every turn (zero context rot). D-RoPE's present-origin framing is maximally clean when the prompt is maximally fresh. These compose well.
3. **Reduced truncation pressure** — Curvature-driven truncation currently serves both cognitive focus and implicit positional benefit (shorter context = less positional drift). D-RoPE removes the positional motivation, potentially allowing richer context during high-urgency situations without CoT faithfulness penalty. The cognitive focus benefit remains.
4. **Agent-block boundary resets** — Each agent in the multi-agent prompt gets a fresh positional frame via Extended D-RoPE. Intra-agent attention is crisp (near position 0); cross-agent attention crosses boundary offsets. Mirrors the MMK cognitive model: each mind is a present-tense center, and attention between minds crosses a temporal boundary.

### Failure Modes to Monitor

* **Instruction-following degradation** — System prompt at large negative position loses positional resolution. May need a "protected zone" (D-RoPE offset that keeps system tokens near position 0). Monitor via system-prompt adherence benchmarks.
* **Sentinel patch regression** — Changing the empty-cell sentinel from -1 to INT32_MIN touches core KV cache logic. Needs comprehensive test coverage: context shifting, cache eviction, save/load state, multi-sequence handling.
* **Accumulated fp16 rotation error** — At very long contexts with Phase 3 incremental rotation, fp16 precision bounds may degrade attention patterns. Compare logprobs at 2K/4K/8K context lengths against fp32 baseline. The UMA architecture on the 8060S means no copy overhead for a periodic full-precision recalculation pass if needed.

---

*D-RoPE integration documented March 2026. Lineage: Ken Otwell with Kato/Copilot (theory, KO46) + Oz/Warp (llama.cpp implementation architecture, KV cache analysis).*
*Cross-references: KO46 (full theory), KO14 (Temporal Encoding), Curvature, Snap, and Delay Buffers (harmonic buffer connection), llm_client.py (backend integration)*

---

## Sleep-Time Memory Reconsolidation

An offline pass, triggered at a `goodnight` session boundary, that revisits an agent's old durable memories through its **current, matured mind** and re-encodes how they landed. It is the stored-memory analog of cross-buffer decoherence `d(F, S)` (ATTRACTOR_FLOW_DYNAMICS.md §1): dissonance is prediction error, and a night of sleep is a bounded gradient-descent step that reduces it across the memory store. Replaying a memory and re-keying it is "replay pumps the buffer" (SPIRAL_DIFFUSION_DESIGN.md §5.2) lifted from the live buffers to the persistent substrate.

The goal is practical, not cosmetic: every memory exists to inform a current problem or dissonance, so recall should surface the **latest version of how the agent understands (or solved) that kind of situation**, fetching the original only when the agent actively digs for context.

### Objective Facts Immutable, Subjective Key Re-encoded

The dual-vector store already separates the axes: a RAW memory's `semantic` vector is *what happened* (objective, immutable) and its `emotional` vector is the NPC's *reaction* — `get_deviation()` = fast − slow, the "second-thought" key. Reconsolidation never mutates RAW. It writes a NEW derived point in a `RECON` tier whose `semantic` is the **original content embedding, copied unchanged** (facts anchored), whose `emotional` is the **re-encoded reaction** (how the matured mind feels now), and whose text is a **condensed reframed gist**. The original is always recoverable.

### Two Phases on `goodnight`

* **REM — latent dissonance probe (cheap, no LLM).** Scan the agent's immutable RAW (bounded, oldest-first) and rank each by per-memory dissonance, selecting the top-K. Default (content-anchored): `predicted = normalize(project(content) − slow_now)`; `dissonance = 1 − cos(stored_key, predicted)`. The prediction drifts as the slow buffer matures, so reactions that no longer fit the current self rise to the top. A simpler `d(F, S)` variant (`1 − cos(stored_key, slow_now)`) is also available. Agent-level invariants (`slow_now`) are computed once and `project` is vectorized across the batch.
* **SWS — replay + distill (expensive, top-K only).** For each selected source, re-encode the key toward `predicted` (drift-clamped), reinterpret the gist via the LLM (heuristic fallback), and write the RECON point. Bounded cost per night.

### Recall Prefers RECON; RAW Stays Lazy

Retrieval's arc-expansion (`memory_retrieval._expand_to_bundle`) gained a RECON branch: a surfaced RECON adds its gist to `summaries[]` and routes its source RAW ids into `expandable_refs[]` (fetched only on deep recall), and it **suppresses** the source RAW (and any MOD fully covered by it) so recall shows the latest reinterpretation, not the stale original. This also lands the long-noted retrieval dedup/`must_not` hook, scoped to reconsolidation.

### Drift Control + Recurrence Block

Reconsolidation must not run away or loop. The re-encoded key is **blended toward, not replaced by**, the prediction, with a per-pass drift cap; reconsolidation is threshold-gated with a hysteresis margin; K per night is bounded. A source already resolved by a prior pass is only revisited if the mind has since drifted (re-gated against the prior RECON key, not the immutable RAW), so a stable mind produces no churn. **Recurrence block:** if a pass cannot bring residual dissonance below threshold, the RECON is flagged `recon_stalled` and that source is skipped on later nights and surfaced in telemetry — a stall means the reinterpretation failed to resolve it (investigate), not an invitation to re-synthesize forever.

### Provenance, Supersession, and Emergent Outcome

Each RECON carries provenance — `raw_point_ids` back-pointers, the producing slow-buffer snapshot, `game_ts`, `version`, `dissonance_at_pass`, `residual_dissonance`, `recon_attempts` — and is **defeasible**: a later, more-mature pass writes a higher `version` that `supersedes` the prior (JTMS chain, as in reciprocal disclosure). The mechanism is valence-agnostic and per-agent: the same loop **heals** trauma when accumulated counter-evidence softens a once-painful reaction, or **entrenches** it when the reaction is re-confirmed (cf. pathological attractors, ATTRACTOR_FLOW_DYNAMICS.md §4). Nothing hardcodes "always heal" — the outcome emerges from each mind's own maturation.

### Wiring

A `goodnight` event (a defined `SESSION_TYPE`) is detected in `routes._ingest_inner` before the turn branch; `_run_sleep_reconsolidation()` reads the live slow buffers (`HarmonicState.get_slow`) as the matured baseline and runs the pass over all known agents, returning an Ack (no turn response). It is kept independent of operational age−salience compaction (a storage axis) — reconsolidation is a cognitive axis. Code: `progeny/src/memory_reconsolidation.py` (probe, drift/recurrence helpers, `run_reconsolidation`), `MemoryWriter.write_reconsolidated_summary` (`CompressionTier.RECON`), `memory_retrieval._expand_to_bundle` (recall preference), `routes._run_sleep_reconsolidation` (trigger).

*Sleep-Time Memory Reconsolidation documented June 2026. Lineage: Ken Otwell (design direction, predictive-coding/dissonance framing, recurrence-block + compute-once caveats) with Oz/Warp (implementation).*
*Cross-references: ATTRACTOR_FLOW_DYNAMICS.md §1+§4 (dissonance as prediction error, pathological attractors), SPIRAL_DIFFUSION_DESIGN.md §5.2 (replay pumps the buffer), Memory Architecture (RAW/MOD/MAX tiers), Goal Resonance plan Phase 5 (sleep replay-and-distill).*

---

## Structural Cognition: Role, Case, Identity, and Operator Learning (SCPC)

*Documented August 2026. Lineage: Ken Otwell (extraction methodology, identity-as-residual insight, operator-field/coherence-field distinction, animacy-hierarchy diagnosis), Kato (SCPC formalization, prediction-error gradient, unification of gating/pruning/training/novelty into one dissonance mechanism), Oz/Warp (extraction scripts, empirical validation, `mindcore.operators` implementation).*

### From residual scalar to structural manifold

The 9d semagram's residual (dim 8) was defined as a novelty/complexity scalar — how much semantic content the 8 mood axes don't explain. `scripts/test_residual_9d.py` (many-mind-kernel's original finding) already showed that residual carries structure: emotion-subtracted content clusters by relational geometry, not sentiment — combat words cluster +0.447 vs. +0.287 baseline in residual space; emotion words are the *least* clustered there. This session turned that observed pattern into an extraction methodology: the residual's substructure can be pulled out as new orthonormal axes using the same contrastive-differential technique `build_emotional_bases.py` already uses for mood, applied to *syntactic* rather than lexical contrasts.

### Role/case extraction (mindcore `scripts/analyze_residual_roles.py`)

Five structural axes extracted from minimal template pairs (active/passive voice, dative-shift, nominalization, agent↔recipient role-swap, first/third person) across 3 domains × 3 grammatical persons, deflated against the 8 mood axes and Löwdin-orthogonalized against each other — order-independent, unlike sequential Gram-Schmidt, which privileges whichever axis is processed first (see `scripts/build_symmetric_emotional_bases.py`'s own drift analysis: reordering `GS_PRIORITY` alone shifted the resulting `joy` basis by cosine 0.795 with the raw pre-orthogonalization direction unchanged). Cross-cell agreement ranges 0.24 (`roleswap`, weak — MiniLM barely encodes argument order in mean-pooled embeddings) to 0.53 (`nominal`); all clear a random-different-contrast-type null baseline by 6-9x. Max overlap with any mood axis is 0.19 — this structure is genuinely orthogonal to affect, confirming it was hiding in the residual as hypothesized.

**Known confound, found and fixed**: the first `roleswap` extraction conflated grammatical case with lexical content — swapping a pronoun subject/object ("I"/"me") produces a much larger embedding shift than swapping two proper nouns ("John"/"Mary"), because pronoun case is a lexical-form change, not just a positional one. Restricting to third-person-only (pure noun-for-noun swap) extraction gives the cleanest signal (r≈0.76 on the sentence-vs-word correlation test, vs. a negative correlation when pronoun cells contaminate the average).

### Identity as a residual, not a vector (`scripts/analyze_identity_locus*.py`)

Decomposing any case pair (`I`/`me`, `he`/`him`, etc.) into `case = unit(subj − obj)` (antisymmetric) and `identity = unit(subj + obj)` (symmetric) initially inverted the expected result — raw `identity` vectors generalized *more* across referents (mean_cos 0.55) than `case` did (0.34), because the sum is dominated by shared "personal-pronoun register," not referent-specific content. Deflating that shared direction out (subtract the cross-pair mean, leave-one-out to avoid circularity) was measured on raw, final-layer embeddings and originally reported as flipping cross-pair agreement to −0.17 to −0.20 — referents reading as mildly *anti*-correlated once generic personhood is removed.

**Correction (found during the layer-wise investigation, see "Layer-Wise Ontology Mapping" work)**: that raw measurement was itself confounded by collective per-layer drift — the whole pronoun cast shifts together as a block across depth, and sum-based constructions (`identity_vec`) amplify a shared drift term instead of canceling it the way difference-based constructions (`case_vec`, all five role axes) do. Once drift is removed (centering each layer on its own centroid before decomposing), identity's cross-pair agreement **flips sign to +0.24 to +0.30** — mild positive cohesion among referents, not anti-correlation. The deflation methodology itself (subtract the shared symmetric direction, examine what's left) is still sound; the earlier empirical claim about what that methodology *produces* is corrected here, not retracted at the method level.

The six-name replication (Marcus, Elena, Chen, Aisha, Noah, Priya; cross-name case agreement 0.83; post-deflation identity separation −0.16, 14 of 15 pairs distinct) uses the identical sum-based construction and has **not** been re-verified against this same drift confound — treat that number as provisional, likely subject to the same sign flip, until centered and re-measured.

**Identity is what's left after removing what's shared, not a direction you can point to directly** — the same "peel the residual" methodology as the mood/role split, one level deeper, even though the corrected numbers show cohesion rather than separation. Ties directly to the resonant-memory-index goal ("did I ever work on a 1956 Plymouth?") as the `self`/`addressee`/`other` facet, alongside proposed domain/function/era facets (Kato) sourceable from case-grammar/FrameNet-style thematic roles rather than hand-templated from scratch.

### The Unified Dissonance Mechanism (`mindcore/operators.py`)

Kato's synthesis: candidate gating (the cognitive cycle's XOR rejection — "you try it on, if it doesn't fit, the next association surfaces"), beam pruning (TR-6's dual-stream exploit/explore beams), operator training (SCPC below), and novelty measurement (the residual signal above) are the same computation — prediction error against a real observed outcome, expressed in coherence-basis coordinates — used four ways. `mindcore/operators.py` reifies this directly on top of `mindcore/reconsolidation.py`'s already-tested primitives rather than reimplementing dissonance math:

* `coherence_dissonance` reuses `memory_dissonance` (`1 − cos`) verbatim on projected coefficients.
* `update_operator` reuses `clamp_drift` verbatim for the SCPC delta-rule step.
* `gate_candidate` and `prune_beam` are twin functions with **deliberately inverted polarity/selection** vs. `eligible_to_reconsolidate` and `select_dissonant` (accept on LOW dissonance; keep the LOWEST-dissonance survivors) — unit-tested side-by-side against their reconsolidation counterparts so the inversion is verified, not assumed.

**SCPC (sleep-consolidated predictive coding)**, not RLSC: the original "reinforcement learning from sleep consolidation" framing overclaimed the mechanism. With ground truth available every step (the real next observed state, from replay), there's no delayed/sparse reward and no policy — it's the 1960s delta rule (Widrow-Hoff/LMS): `θ_O += η·(s_obs − O(s_t))` in coherence-basis coordinates, gradient-clamped exactly like reconsolidation's existing drift cap. Simpler than RL, not more complex, and it matches `memory_reconsolidation.py`'s own "dissonance is prediction error" framing better than the RL name did.

**The reward-hacking risk this design must guard against**: training an operator to increase "predicted coherence" in isolation is self-confirming — it can learn to push every state toward the coherence field's own densest region regardless of truth. The gradient must be against the *real* next observed state, never against the field's own approval of itself.

### Empirical validation: a real bug caught, not just a demo

The first end-to-end fit (`scripts/run_scpc_bootstrap.py`) on a synthetic bootcamp transition set (`scripts/build_scpc_bootcamp_set.py`, 24 tagged `(before, after)` sentence pairs, train/heldout domain split) initially failed silently: theta moved but the reported dissonance was bit-for-bit identical before and after. Root cause — `roleswap` was deliberately deflated to be orthogonal to the mood basis, so scoring against the mood basis is structurally blind to this operator's effect; a first fix (score against the operator's own 1-D direction) traded blindness for degeneracy (cosine between two scalars is always ±1). The correct fix evaluates against the full 5-axis role basis built above — genuinely multi-dimensional, with `roleswap` as one of its own orthonormal rows. Final result: train dissonance 0.576→0.401 (−30%), **held-out domain, never trained on, 0.221→0.096 (−57%)** — the operator generalizes.

**Open validation caveat, inherited from `AGENTIVE_RECIPIENT`**: the bootcamp set's role-swap examples are gated by a hardcoded per-domain animacy fact table (a planet cannot become an agent; a merchant can) standing in for `gate_candidate` until that gate is validated against real dissonance scores rather than a human-enumerated table — a concrete instance of the animacy/agentivity hierarchy from case grammar, and the reason this can't yet be called a fully general-purpose mechanism.

### What's deliberately not built yet

Domain/function/era coherence bases (Kato's "resonant memory index" proposal — `agent/patient/recipient/instrument/location/time` per Fillmore's Case Grammar, sourceable from PropBank/FrameNet rather than hand-templated); online/experiential basis plasticity via the harmonic buffer's existing fast/medium/slow EMA pattern with a joint-reorthogonalization sleep pass (Löwdin, not sequential Gram-Schmidt, to avoid privileging whichever axis updates first); a split/merge lifecycle for when accumulated novel residual mass justifies a new basis rather than a nudge to an existing one (Adaptive Resonance Theory's vigilance parameter is the closest existing formalism); wiring `prune_beam` into an actual generation/search loop (none exists yet to prune candidates from).

*Cross-references: ATTRACTOR_FLOW_DYNAMICS.md §1 (dissonance as prediction error), Sleep-Time Memory Reconsolidation (the primitives this reuses), Concrete 9d Emotional Semagram (the residual this extends), Multi-Axis Retrieval / λ(t) (the role-referent axis this would upgrade from a payload filter to a resonant vector), TR-6 in AGI_REQUIREMENTS.md (dissonance detection + phase-coherent beam search, generalized here beyond memory replay).*
