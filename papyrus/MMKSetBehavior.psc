; MMKSetBehavior.psc
; Many-Mind Kernel — in-game handler for MMK's custom wire commands.
;
; Commands handled (wire lines sent by Falcon, see falcon/src/wire_protocol.py):
;
;   NPCName|command|SetBehavior@Aggression@2   apply an actor value (dial) to the NPC
;   NPCName|command|PlaySong@<request>         start a bard performance
;   NPCName|command|StopSong                   end it
;   NPCName|command|FreeRoam                   end AIAgent's Follow/Wait/MoveTo/Seat/Travel orders
;   NPCName|command|SceneWatch@on|off          start or stop the scene poller (below); the NPC name is ignored
;
; Scene poller: every SCENE_INTERVAL seconds the quest reports where the player, the nearest
; CHIM agents and the nearest hostile creatures are, so Falcon can hand Progeny real geometry (who
; faces whom, who stands how far away, who has a weapon out, what is closing in). It sends one
; `setconf` with the key `mmk_scene`, a transport CHIM itself uses, through
; AIAgentFunctions.logMessage("mmk_scene@<payload>", "setconf"). Falcon keeps the latest report as
; data; it never becomes an event or prompt text. Payload, version 2 (whole game units and
; degrees; `;` between records, `~` between fields; version 1 had no sex and no H records):
;
;   S~2~<radius>
;   P~x~y~z~yaw~<name of the actor under the crosshair, or empty>~<sex: 0 male, 1 female, or empty>
;   N~name~x~y~z~yaw~heading~playerHeading~distance~flags~rightHand~leftHand      (up to SCENE_MAX_NPCS, nearest first)
;   H~name~x~y~z~distance~flags~target      (hostile actors that are NOT CHIM agents, mostly creatures; up to
;                                            SCENE_MAX_HOSTILES, nearest first; found with
;                                            PO3_SKSEFunctions.GetActorsByProcessingLevel(0), the actors near the
;                                            player that the game is actively processing)
;
; History: MiscUtil.ScanCellNPCs (PapyrusUtil) was tried first and crashed Skyrim VR 1.4.15 with an access
; violation inside PapyrusUtil.dll on the first poll after a load (Crash Logger report 2026-12-24, call stack
; CollectHostiles -> ScanCellNPCs). Do not use it here. The poll also skips the loading screen.
;
;   yaw           Actor.GetAngleZ(). Which compass direction zero is: unverified.
;   heading       the NPC's GetHeadingAngle toward the player: -180..180, 0 = the NPC's body faces the player
;   playerHeading the player's GetHeadingAngle toward the NPC: 0 = the player faces the NPC
;   flags         D weapon drawn, C in combat, S in a scene, F in the vanilla follower faction
;   H flags       C Actor.IsInCombat (CHIM's infonpc never marks a creature as in combat: this answers whether
;                 the call works on creatures), L the player has line of sight to it, P its combat target is the
;                 player. `target` is the display name of its combat target, or empty.
;
; The poller starts by itself in a new game (OnInit) and on the first command this quest receives;
; the on/off state is saved with the game. It sends nothing while no agent is near (one empty report
; when the last one leaves). No camera yaw: this Papyrus stack has no call for it.
;
; The CHIM DLL receives these and fires CHIM_CommandReceived with:
;   npcname   = "Lydia"
;   command   = "SetBehavior" | "PlaySong" | "StopSong" | "FreeRoam"
;   parameter = "Aggression@2" | "Lute" | ""        (everything after the first '@')
;
; FreeRoam hands the NPC back to its own routine: it removes exactly the package overrides,
; factions and linked ref that AIAgent's own commands add (the list is AIAgentAIMind.ResetPackages
; and StopCurrent). Unlike StopCurrent (the "Stop All AI" wheel option) it does NOT stop combat,
; unequip weapons or clear package overrides that other mods placed. An NPC that belongs to a
; follower framework (CurrentFollowerFaction, e.g. Nether's Follower Framework) stays a follower:
; only AIAgent's orders end. AIAgent's Attack package is left alone on purpose.
;
; ---------------------------------------------------------------------------
; PlaySong request (the parameter) — what MMK's `perform` affordance offers
; ---------------------------------------------------------------------------
;   A song title:   "Ragnar the Red", "The Age of Oppression", "The Dragonborn Comes",
;                   "Tale of the Tongues" (only once main quest MQ306 has progressed)
;   An instrument:  "Lute", "Flute", "Drum", "Instrumental"
;   Anything else (e.g. "Any", empty): the game picks.
; A title the bard cannot sing (voice-type limits, or MQ306 not reached) falls back
; to a playable song instead of failing.
;
; ---------------------------------------------------------------------------
; How a song is started, and why followers need a hack
; ---------------------------------------------------------------------------
; Vanilla BardSongsScript.PlaySong (quest 0x00074A55) refuses any actor in
; CurrentFollowerFaction (0x0005C84E): "Bard is a follower! Aborting song."
; Followers are exactly the NPCs a player is most likely to ask for a song, so:
;
;   * A non-follower is started the sanctioned way: PlaySongRequest(npc, instrument,
;     false, song). (playContinuous=false: one song, then back to sandboxing.)
;   * A follower is started with Option B: do what PlaySong does MINUS the follower
;     guard — force the actor into the two bard aliases, RegisterLocationOwner, then
;     PlayChosenSong(id). Nothing about the NPC's faction state is touched.
;   * If Option B does not actually start a scene within ~4 s (the scenes might be
;     conditioned on BardSongsScript's private `Playing` flag, which only PlaySong sets),
;     fall back to Option A: swap the NPC out of CurrentFollowerFaction (rank -1), call
;     PlaySongRequest, and restore the saved rank as soon as the scene is playing (or
;     after a timeout). With playContinuous=false the guard only matters in that first
;     call, so the window is a few seconds, not the whole song.
;
; Safety for Option A: the original rank is saved in StorageUtil (survives save/load)
; and the NPC is listed in a global FormList; every command, ResetPhase and the update
; timer restore any stranded NPC. Nether's Follower Framework is installed in the
; modlist and has a periodic follower check — if a follower is ever dismissed during
; the window, that is the first suspect.
;
; Progress is reported back to MMK with AIAgentFunctions.logMessageForActor(..,
; "infoaction", ..), which reaches Progeny as a world event ("Lisette begins to play
; the lute", "Lisette finishes playing"), and shown in-game as a notification.
; Vanilla has no "song ended" event, so the end is detected by polling the 16
; BardSongs scenes with Scene.IsPlaying().
;
; ---------------------------------------------------------------------------
; Installation (a standalone Quest script — it does NOT modify any CHIM file)
; ---------------------------------------------------------------------------
;   Already installed? Just recompile and replace MMKSetBehavior.pex; the attached
;   quest keeps working (new script variables default to 0/None on load).
;   Fresh install:
;   1. Compile (see the Living Doc, "Papyrus Build Toolchain") and put the .pex in
;      Data\Scripts (or the MO2 mod folder).
;   2. Create a Quest in the Creation Kit: Start Game Enabled, Run Once = false,
;      attach this script, save as MMKSetBehavior.esp (or .esl, no new forms).
;
; ---------------------------------------------------------------------------
; In-game test (look for the "[MMK]" notifications; Papyrus traces need
; bEnableLogging=1 in Skyrim.ini)
; ---------------------------------------------------------------------------
;   0. Scene poller: stand near an NPC CHIM has registered (a follower is fine), then inject
;      `SceneWatch@on` the way step 1 injects PlaySong (any NPC name). Falcon's /health shows
;      "scene_age_s" (a few seconds, never None) and its log, at DEBUG, the parsed snapshot.
;      Walk away from everyone: scene_age_s climbs, and Falcon drops the snapshot after 60 s.
;   1. Dispatch: with a bard standing near you, have the LLM send NPC|command|PlaySong@Lute,
;      or inject the line yourself (Falcon queues a `just_say` payload verbatim and the game
;      picks it up on its next `request` poll; no Progeny needed). PowerShell, Falcon on :8000:
;        $l = "just_say|0|0|Lisette|command|PlaySong@Lute`r`n"
;        $d = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($l))
;        Invoke-RestMethod "http://localhost:8000/comm.php?DATA=$([uri]::EscapeDataString($d))"
;      Any command can be probed this way (FreeRoam, Follow@Player, WaitHere, ...). A
;      "[MMK] ... " notification proves CHIM_CommandReceived fires for custom commands. No
;      notification at all = it does not; use the fallback below.
;   2. Non-follower bard (e.g. Lisette in the Winking Skeever): expect the song to play
;      and "[MMK] <name> begins to play" then "finishes playing".
;   3. Follower bard (recruit one with Nether's Follower Framework): expect the song to
;      play via Option B. If the trace/notification says it fell back to the swap path,
;      Option B is unavailable on this setup; check the follower still follows afterwards.
;   4. Save mid-song and reload: the NPC must still be a follower afterwards.
;
; ---------------------------------------------------------------------------
; Fallback (if CHIM_CommandReceived does NOT fire for custom commands)
; ---------------------------------------------------------------------------
;   Edit CHIM's AIAgentPapyrusFunctions.psc, event CommandManager, after the existing
;   "IntCmd" elseif, to forward the commands to this quest's HandleCommand function:
;
;     elseif (command == "SetBehavior" || command == "PlaySong" || command == "StopSong" || command == "FreeRoam" || command == "SceneWatch")
;         MMKSetBehavior mmk = Game.GetFormFromFile(<quest formid>, "MMKSetBehavior.esp") as MMKSetBehavior
;         if mmk
;             mmk.HandleCommand(npcname, command, parameter)
;         endif
;
;   This modifies a CHIM file — only use it if the standalone approach doesn't work.
;
; Requires: AIAgent (CHIM), SKSE (RegisterForModEvent, StringUtil), PapyrusUtil (StorageUtil,
; ActorUtil), PowerOfThree's Papyrus Extender (PO3_SKSEFunctions.SetLinkedRef; CHIM needs it too).
; ============================================================================

Scriptname MMKSetBehavior extends Quest

; ---------------------------------------------------------------------------
; Constants
; ---------------------------------------------------------------------------

; Performance state machine
int Property PHASE_IDLE       = 0 AutoReadOnly
int Property PHASE_B_VERIFY   = 1 AutoReadOnly  ; direct start issued, waiting for a scene to play
int Property PHASE_A_VERIFY   = 2 AutoReadOnly  ; PlaySongRequest issued (swap active if perfSwapped)
int Property PHASE_PERFORMING = 3 AutoReadOnly  ; a scene is playing; polling for its end

float Property B_VERIFY_SECONDS   = 4.0   AutoReadOnly
float Property A_VERIFY_SECONDS   = 12.0  AutoReadOnly
float Property PERFORM_MAX_SECONDS = 900.0 AutoReadOnly

; Scene poller
float Property SCENE_INTERVAL = 2.0    AutoReadOnly   ; seconds between reports
float Property SCENE_RADIUS   = 3000.0 AutoReadOnly   ; game units (about 43 m) around the player
int   Property SCENE_MAX_NPCS = 12     AutoReadOnly   ; nearest first; keeps the report well under a URL limit
int   Property SCENE_MAX_HOSTILES = 8  AutoReadOnly   ; nearest hostile non-agents

; StorageUtil keys (per-NPC saved rank, and a global list of NPCs currently swapped out)
String Property KEY_RANK = "MMK_SongFollowerRank" AutoReadOnly
String Property KEY_LIST = "MMK_SongSwappedNpcs"  AutoReadOnly

; ---------------------------------------------------------------------------
; State (script variables are saved with the game)
; ---------------------------------------------------------------------------

int    phase = 0
Actor  perfNpc
String perfInstrument = "Any"
int    perfSong = 0
bool   perfSwapped = false
float  phaseStart = 0.0

; One update timer serves both the song state machine and the scene poll (see ArmTimer).
; Due times are real-time seconds; 0 = nothing scheduled.
float perfDue = 0.0
float sceneDue = 0.0
bool  sceneOn = false
bool  sceneInit = false      ; the poller has been started once (so a later "off" is respected)
int   lastSceneCount = 0
String hostileRecs = ""    ; filled by CollectHostiles for the report being built

; ---------------------------------------------------------------------------
; Registration and dispatch
; ---------------------------------------------------------------------------

Event OnInit()
    ; CHIM_CommandReceived is the external ModEvent fired by the AIAgent DLL
    ; for commands it processes. Register once — persists across saves.
    RegisterForModEvent("CHIM_CommandReceived", "OnCHIMCommand")
    Debug.Trace("[MMK] command handler registered for CHIM_CommandReceived")
    EnsureSceneWatch()
EndEvent

; Receives: npcname="Lydia", command="SetBehavior", parameter="Aggression@2"
Event OnCHIMCommand(String npcname, String command, String parameter)
    HandleCommand(npcname, command, parameter)
EndEvent

; Also callable directly (see the Fallback section in the header).
Function HandleCommand(String npcname, String command, String parameter)
    ; An install that predates the poller never runs OnInit again, so the first command starts it.
    EnsureSceneWatch()
    if command == "SceneWatch"
        SetSceneWatch(parameter != "off")
    elseif command == "SetBehavior"
        ApplySetBehavior(npcname, parameter)
    elseif command == "PlaySong"
        Debug.Trace("[MMK] PlaySong received: <" + npcname + "> <" + parameter + ">")
        StartPerformance(npcname, parameter)
    elseif command == "StopSong"
        Debug.Trace("[MMK] StopSong received: <" + npcname + ">")
        StopPerformance(npcname)
    elseif command == "FreeRoam"
        Debug.Trace("[MMK] FreeRoam received: <" + npcname + ">")
        FreeRoamNpc(npcname)
    endif
EndFunction

; ---------------------------------------------------------------------------
; SetBehavior
; ---------------------------------------------------------------------------

Function ApplySetBehavior(String npcname, String parameter)
    ; Parse "Aggression@2" into valueName + newValue
    int atPos = StringUtil.Find(parameter, "@")
    if atPos < 0
        Debug.Trace("[MMK] SetBehavior: malformed parameter '" + parameter + "' for " + npcname)
        return
    endif

    String valueName = StringUtil.Substring(parameter, 0, atPos)
    float  newValue  = (StringUtil.Substring(parameter, atPos + 1)) as float

    ; Locate the NPC among active CHIM agents
    Actor npc = AIAgentFunctions.getAgentByName(npcname) as Actor
    if !npc
        Debug.Trace("[MMK] SetBehavior: NPC '" + npcname + "' not found in agent list")
        return
    endif

    npc.SetActorValue(valueName, newValue)
    Debug.Trace("[MMK] SetBehavior: " + npcname + "." + valueName + " = " + newValue)
EndFunction

; ---------------------------------------------------------------------------
; FreeRoam
; ---------------------------------------------------------------------------

; AIAgent.esp forms that AIAgent's own commands put on an NPC. Form ids and the choice of what to
; undo are taken from AIAgentAIMind.ResetPackages and StopCurrent (CHIM source, docs/AIAgent).
Function FreeRoamNpc(String npcname)
    Actor npc = AIAgentFunctions.getAgentByName(npcname) as Actor
    if !npc
        Debug.Trace("[MMK] FreeRoam: NPC '" + npcname + "' not found in agent list")
        return
    endif
    if npc.IsDead() || npc.IsDisabled()
        Debug.Trace("[MMK] FreeRoam: " + npcname + " is dead or disabled - nothing to do")
        return
    endif

    ; Package overrides: TravelTo, MoveTo, Follow, Seat, Wait, FollowPlayer, Sandbox, WaitSoft, FollowSoft
    int[] pkgs = new int[9]
    pkgs[0] = 0x01ABFE
    pkgs[1] = 0x01C6E8
    pkgs[2] = 0x01BC25
    pkgs[3] = 0x01C6E9
    pkgs[4] = 0x02021F
    pkgs[5] = 0x02226D
    pkgs[6] = 0x020CE2
    pkgs[7] = 0x0268B1
    pkgs[8] = 0x0268B0
    int i = 0
    while i < pkgs.Length
        Package p = Game.GetFormFromFile(pkgs[i], "AIAgent.esp") as Package
        if p
            ActorUtil.RemovePackageOverride(npc, p)
        endif
        i += 1
    endwhile
    ; The vanilla "do nothing" package that CHIM's InterruptScene command uses to hold an NPC still
    Package freeze = Game.GetForm(0x000654E2) as Package
    if freeze
        ActorUtil.RemovePackageOverride(npc, freeze)
    endif

    ; Factions: Follow, Wait, Seat, Sandbox, MoveTo, TravelTo (Attack is left alone)
    int[] facs = new int[6]
    facs[0] = 0x01BC24
    facs[1] = 0x02021E
    facs[2] = 0x01C6EA
    facs[3] = 0x021246
    facs[4] = 0x01A69B
    facs[5] = 0x01A69C
    i = 0
    while i < facs.Length
        Faction f = Game.GetFormFromFile(facs[i], "AIAgent.esp") as Faction
        if f
            npc.RemoveFromFaction(f)
        endif
        i += 1
    endwhile

    ; Follow/MoveTo/Travel aim the package at a target through this linked ref
    Keyword moveTarget = Game.GetFormFromFile(0x021245, "AIAgent.esp") as Keyword
    if moveTarget
        PO3_SKSEFunctions.SetLinkedRef(npc, None, moveTarget)
    endif

    ; An order that set CHIM's busy flags would otherwise leave the NPC refusing new commands
    AIAgentFunctions.setLocked(0, npc.GetDisplayName())
    AIAgentFunctions.setAnimationBusy(0, npc.GetDisplayName())

    npc.EvaluatePackage()

    String name = npc.GetDisplayName()
    Debug.Trace("[MMK] FreeRoam: " + name + " released from AIAgent orders")
    Debug.Notification("[MMK] " + name + " is free to roam")
    if npc.IsInFaction(GetFollowerFaction())
        Report(npc, name + " stops following orders and carries on as a follower")
    else
        Report(npc, name + " goes back to their own routine")
    endif
EndFunction

; ---------------------------------------------------------------------------
; PlaySong / StopSong
; ---------------------------------------------------------------------------

BardSongsScript Function GetBardSongs()
    return (Game.GetForm(0x00074A55) as Quest) as BardSongsScript
EndFunction

Faction Function GetFollowerFaction()
    return Game.GetForm(0x0005C84E) as Faction  ; CurrentFollowerFaction (same object the vanilla guard checks)
EndFunction

Function StartPerformance(String npcname, String request)
    BardSongsScript bs = GetBardSongs()
    if !bs
        Debug.Trace("[MMK] PlaySong: BardSongs quest/script (0x00074A55) not found")
        Debug.Notification("[MMK] PlaySong: BardSongs script not found")
        return
    endif

    Actor npc = AIAgentFunctions.getAgentByName(npcname) as Actor
    if !npc
        Debug.Trace("[MMK] PlaySong: NPC '" + npcname + "' not found in agent list")
        return
    endif

    ; One performance at a time under this handler: close out any earlier one first
    ; (this also restores a swapped follower), then sweep for strays.
    ResetPhase()
    RestoreStrandedFollowers()

    if npc.IsDead() || npc.IsDisabled() || !npc.Is3dLoaded() || npc.IsInCombat()
        Debug.Trace("[MMK] PlaySong: " + npcname + " cannot perform right now")
        Debug.Notification("[MMK] " + npc.GetDisplayName() + " cannot play right now")
        Report(npc, npc.GetDisplayName() + " is in no state to play music right now")
        return
    endif

    perfNpc = npc
    perfInstrument = InstrumentFromRequest(request)
    perfSong = SongIdFromTitle(request)
    phaseStart = Utility.GetCurrentRealTime()

    if npc.IsInFaction(GetFollowerFaction())
        ; Follower: the vanilla guard would refuse. Option B first.
        int direct = DirectSongId(bs, npc, perfInstrument, perfSong)
        Debug.Trace("[MMK] PlaySong: " + npcname + " is a follower - Option B (direct), song " + direct)
        bs.StopAllSongs()
        bs.BardSongs_Bard.ForceRefTo(npc)
        bs.BardSongsInstrumental_Bard.ForceRefTo(npc)
        bs.RegisterLocationOwner(npc)
        bs.PlayChosenSong(direct)
        phase = PHASE_B_VERIFY
        SchedulePerf(1.0)
    else
        ; Not a follower: the sanctioned path.
        Debug.Trace("[MMK] PlaySong: " + npcname + " - PlaySongRequest (" + perfInstrument + ", song " + perfSong + ")")
        bs.PlaySongRequest(npc, perfInstrument, false, PlayableSong(bs, npc, perfSong))
        perfSwapped = false
        phase = PHASE_A_VERIFY
        SchedulePerf(2.0)
    endif
EndFunction

Function StopPerformance(String npcname)
    BardSongsScript bs = GetBardSongs()
    Actor npc = AIAgentFunctions.getAgentByName(npcname) as Actor
    if bs
        bs.StopAllSongs()
    endif
    ResetPhase()
    if npc
        RestoreFollowerRank(npc)
        Debug.SendAnimationEvent(npc, "IdleForceDefaultState")  ; drop the instrument pose (as CHIM does)
        npc.EvaluatePackage()
        Debug.Notification("[MMK] " + npc.GetDisplayName() + " stops playing")
        Report(npc, npc.GetDisplayName() + " stops playing")
    endif
    RestoreStrandedFollowers()
EndFunction

; The quest's one update timer. It runs whatever is due: the scene poll, the song state machine.
Event OnUpdate()
    float now = Utility.GetCurrentRealTime()
    if sceneOn && Due(sceneDue, now)
        PollScene()
        sceneDue = Utility.GetCurrentRealTime() + SCENE_INTERVAL
    endif
    if phase != PHASE_IDLE && Due(perfDue, now)
        perfDue = 0.0
        PerformanceStep()
    endif
    ArmTimer()
EndEvent

; Drives the song state machine: verify the song started, then watch for its end.
Function PerformanceStep()
    if phase == PHASE_IDLE
        return
    endif

    BardSongsScript bs = GetBardSongs()
    if !bs || !perfNpc
        ResetPhase()
        return
    endif

    float now = Utility.GetCurrentRealTime()
    if now < phaseStart
        phaseStart = now  ; the real-time clock restarted (game was reloaded) - start counting again
    endif
    float elapsed = now - phaseStart
    String npcName = perfNpc.GetDisplayName()

    if phase == PHASE_B_VERIFY
        if AnySongPlaying(bs)
            EnterPerforming(npcName, "Option B (direct)")
        elseif elapsed > B_VERIFY_SECONDS
            ; Option B did not start a scene - fall back to the faction swap.
            Debug.Trace("[MMK] PlaySong: Option B did not start a song for " + npcName + " - falling back to the follower-faction swap (Option A)")
            SwapOutOfFollowerFaction(perfNpc)
            perfSwapped = true
            bs.PlaySongRequest(perfNpc, perfInstrument, false, PlayableSong(bs, perfNpc, perfSong))
            phase = PHASE_A_VERIFY
            phaseStart = Utility.GetCurrentRealTime()
            SchedulePerf(2.0)
        else
            SchedulePerf(1.0)
        endif

    elseif phase == PHASE_A_VERIFY
        if AnySongPlaying(bs)
            bool wasSwapped = perfSwapped
            RestoreFollowerRank(perfNpc)  ; no-op unless the swap was used
            perfSwapped = false
            if wasSwapped
                EnterPerforming(npcName, "Option A (follower-faction swap)")
            else
                EnterPerforming(npcName, "PlaySongRequest")
            endif
        elseif elapsed > A_VERIFY_SECONDS
            Debug.Trace("[MMK] PlaySong: no song started for " + npcName + " within " + A_VERIFY_SECONDS + "s")
            Debug.Notification("[MMK] " + npcName + " could not start a song")
            Report(perfNpc, npcName + " tried to play music but could not")
            ResetPhase()
        else
            SchedulePerf(1.0)
        endif

    elseif phase == PHASE_PERFORMING
        if !AnySongPlaying(bs)
            Debug.Notification("[MMK] " + npcName + " finishes playing")
            Report(perfNpc, npcName + " finishes playing")
            ResetPhase()
        elseif elapsed > PERFORM_MAX_SECONDS
            ResetPhase()
        else
            SchedulePerf(3.0)
        endif
    endif
EndFunction

Function EnterPerforming(String npcName, String how)
    Debug.Trace("[MMK] PlaySong: " + npcName + " is performing (" + how + ")")
    Debug.Notification("[MMK] " + npcName + " begins to play (" + how + ")")
    Report(perfNpc, npcName + " begins to play " + DescribeRequest())
    phase = PHASE_PERFORMING
    phaseStart = Utility.GetCurrentRealTime()
    SchedulePerf(3.0)
EndFunction

; Back to idle; restores a swapped follower. Safe to call at any time.
Function ResetPhase()
    perfDue = 0.0
    if perfNpc
        RestoreFollowerRank(perfNpc)
    endif
    phase = PHASE_IDLE
    perfNpc = None
    perfSwapped = false
    perfSong = 0
    perfInstrument = "Any"
    ArmTimer()  ; the scene poll, if on, keeps the timer
EndFunction

; ---------------------------------------------------------------------------
; Shared update timer
; ---------------------------------------------------------------------------

Function SchedulePerf(float delay)
    perfDue = Utility.GetCurrentRealTime() + delay
    ArmTimer()
EndFunction

; Real time restarts from near zero when a save is loaded, so a due time that is far in the future
; (nothing here is ever scheduled more than a few seconds ahead) means "it is due now".
bool Function Due(float due, float now)
    return due > 0.0 && (now >= due || due - now > 120.0)
EndFunction

float Function Remaining(float due, float now)
    float r = due - now
    if r > 120.0 || r < 0.1
        return 0.1
    endif
    return r
EndFunction

; Arm the single timer for whichever of the song step and the scene poll is due first.
Function ArmTimer()
    float now = Utility.GetCurrentRealTime()
    float delay = -1.0
    if phase != PHASE_IDLE && perfDue > 0.0
        delay = Remaining(perfDue, now)
    endif
    if sceneOn && sceneDue > 0.0
        float d = Remaining(sceneDue, now)
        if delay < 0.0 || d < delay
            delay = d
        endif
    endif
    if delay < 0.0
        UnregisterForUpdate()
    else
        RegisterForSingleUpdate(delay)
    endif
EndFunction

; ---------------------------------------------------------------------------
; Scene poller (see the header for the payload)
; ---------------------------------------------------------------------------

Function EnsureSceneWatch()
    if !sceneInit
        SetSceneWatch(true)
    endif
EndFunction

Function SetSceneWatch(bool on)
    sceneInit = true
    sceneOn = on
    if on
        sceneDue = Utility.GetCurrentRealTime() + 0.5
    else
        sceneDue = 0.0
        lastSceneCount = 0
    endif
    Debug.Trace("[MMK] scene watch " + on)
    Debug.Notification("[MMK] scene watch " + on)
    ArmTimer()
EndFunction

String Function CrosshairName()
    Actor target = Game.GetCurrentCrosshairRef() as Actor
    if target
        return target.GetDisplayName()
    endif
    return ""
EndFunction

String Function HandName(Actor a, bool left)
    Weapon w = a.GetEquippedWeapon(left)
    if w
        return w.GetName()
    endif
    return ""
EndFunction

; The player's sex as the poller reports it: "0" male, "1" female, "" when unknown.
String Function SexCode(Actor a)
    ActorBase ab = a.GetActorBase()
    if !ab
        return ""
    endif
    int sex = ab.GetSex()
    if sex == 0
        return "0"
    elseif sex == 1
        return "1"
    endif
    return ""
EndFunction

bool Function IsListed(Actor[] list, int total, Actor a)
    int i = 0
    while i < total
        if list[i] == a
            return true
        endif
        i += 1
    endwhile
    return false
EndFunction

String Function HostileRecord(Actor h, Actor player, float distance)
    String flags = ""
    if h.IsInCombat()
        flags += "C"
    endif
    if player.HasLOS(h)
        flags += "L"
    endif
    String targetName = ""
    Actor target = h.GetCombatTarget()
    if target
        targetName = target.GetDisplayName()
        if target == player
            flags += "P"
        endif
    endif
    return ";H~" + h.GetDisplayName() + "~" + (h.GetPositionX() as int) + "~" + (h.GetPositionY() as int) \
        + "~" + (h.GetPositionZ() as int) + "~" + (distance as int) + "~" + flags + "~" + targetName
EndFunction

; Hostile actors within the scene radius that CHIM does not list as agents (bears, wolves, bandits not
; added to CHIM), nearest first. Their records go into hostileRecs; returns how many. The candidates are the
; actors at processing level 0 (high: the ones near the player that the game is running AI for).
int Function CollectHostiles(Actor player, Actor[] agents, int agentTotal)
    hostileRecs = ""
    Actor[] around = PO3_SKSEFunctions.GetActorsByProcessingLevel(0)
    if !around
        return 0
    endif
    int n = around.Length
    if n > 128
        n = 128
    endif
    float[] dist = new float[128]
    bool[] used = new bool[128]
    int i = 0
    while i < n
        Actor h = around[i]
        dist[i] = 999999.0
        if h && h != player && !h.IsDead() && !h.IsDisabled() && h.Is3DLoaded() && h.IsHostileToActor(player) && !IsListed(agents, agentTotal, h)
            dist[i] = player.GetDistance(h)
        endif
        i += 1
    endwhile
    int count = 0
    bool more = true
    while more && count < SCENE_MAX_HOSTILES
        int best = -1
        float bestDist = 999999.0
        i = 0
        while i < n
            if !used[i] && dist[i] <= SCENE_RADIUS && dist[i] < bestDist
                best = i
                bestDist = dist[i]
            endif
            i += 1
        endwhile
        if best < 0
            more = false
        else
            used[best] = true
            hostileRecs += HostileRecord(around[best], player, bestDist)
            count += 1
        endif
    endwhile
    return count
EndFunction

String Function SceneRecord(Actor a, Actor player, float distance)
    String flags = ""
    if a.IsWeaponDrawn()
        flags += "D"
    endif
    if a.IsInCombat()
        flags += "C"
    endif
    if a.GetCurrentScene()
        flags += "S"
    endif
    if a.IsInFaction(GetFollowerFaction())
        flags += "F"
    endif
    return ";N~" + a.GetDisplayName() + "~" + (a.GetPositionX() as int) + "~" + (a.GetPositionY() as int) \
        + "~" + (a.GetPositionZ() as int) + "~" + (a.GetAngleZ() as int) \
        + "~" + (a.GetHeadingAngle(player) as int) + "~" + (player.GetHeadingAngle(a) as int) \
        + "~" + (distance as int) + "~" + flags + "~" + HandName(a, false) + "~" + HandName(a, true)
EndFunction

; Report the player, the nearest CHIM agents and the nearest hostile non-agents. Quiet when nobody is
; near (one empty report as the last one leaves, so Falcon knows the scene emptied).
Function PollScene()
    Actor player = Game.GetPlayer()
    if !player
        return
    endif
    ; Not while a save is loading or the player's cell is not attached: the first version polled mid-load
    ; and the game crashed.
    if UI.IsMenuOpen("Loading Menu") || !player.Is3DLoaded() || !player.GetParentCell()
        return
    endif
    Actor[] near = AIAgentFunctions.findAllNearbyAgents()
    int total = 0
    if near
        total = near.Length
    endif
    if total > 128
        total = 128
    endif
    int hostiles = CollectHostiles(player, near, total)
    if total == 0 && hostiles == 0 && lastSceneCount == 0
        return
    endif

    float[] dist = new float[128]
    bool[] used = new bool[128]
    int i = 0
    while i < total
        Actor a = near[i]
        if a && a != player
            dist[i] = player.GetDistance(a)
        else
            dist[i] = 999999.0
        endif
        i += 1
    endwhile

    String msg = "S~2~" + (SCENE_RADIUS as int)
    msg += ";P~" + (player.GetPositionX() as int) + "~" + (player.GetPositionY() as int) \
        + "~" + (player.GetPositionZ() as int) + "~" + (player.GetAngleZ() as int) + "~" + CrosshairName() \
        + "~" + SexCode(player)

    int count = 0
    bool more = true
    while more && count < SCENE_MAX_NPCS
        int best = -1
        float bestDist = 999999.0
        i = 0
        while i < total
            if !used[i] && dist[i] <= SCENE_RADIUS && dist[i] < bestDist
                best = i
                bestDist = dist[i]
            endif
            i += 1
        endwhile
        if best < 0
            more = false
        else
            used[best] = true
            msg += SceneRecord(near[best], player, bestDist)
            count += 1
        endif
    endwhile

    msg += hostileRecs
    AIAgentFunctions.logMessage("mmk_scene@" + msg, "setconf")
    lastSceneCount = count + hostiles
EndFunction

; ---------------------------------------------------------------------------
; Follower-faction swap (Option A) with save-safe restore
; ---------------------------------------------------------------------------

Function SwapOutOfFollowerFaction(Actor npc)
    Faction f = GetFollowerFaction()
    int rank = npc.GetFactionRank(f)
    if rank < 0
        return  ; not a follower - nothing to swap
    endif
    StorageUtil.SetIntValue(npc, KEY_RANK, rank)
    StorageUtil.FormListAdd(None, KEY_LIST, npc, false)
    npc.SetFactionRank(f, -1)
    if npc.IsInFaction(f)
        ; Rank -1 is normally "not a member"; if this build treats it otherwise, remove outright.
        Debug.Trace("[MMK] SetFactionRank(-1) left IsInFaction true for " + npc.GetDisplayName() + " - removing from faction")
        npc.RemoveFromFaction(f)
    endif
EndFunction

; Put the NPC back in CurrentFollowerFaction at its saved rank. No-op if nothing was saved.
Function RestoreFollowerRank(Actor npc)
    if !npc
        return
    endif
    if !StorageUtil.HasIntValue(npc, KEY_RANK)
        return
    endif
    int rank = StorageUtil.GetIntValue(npc, KEY_RANK, 0)
    npc.SetFactionRank(GetFollowerFaction(), rank)
    StorageUtil.UnsetIntValue(npc, KEY_RANK)
    StorageUtil.FormListRemove(None, KEY_LIST, npc, true)
    npc.EvaluatePackage()
    Debug.Trace("[MMK] restored follower rank " + rank + " for " + npc.GetDisplayName())
EndFunction

; Restore anyone left swapped out (a crash or a save made mid-window), except the
; NPC whose swap window is legitimately open right now.
Function RestoreStrandedFollowers()
    int i = StorageUtil.FormListCount(None, KEY_LIST)
    while i > 0
        i -= 1
        Actor stray = StorageUtil.FormListGet(None, KEY_LIST, i) as Actor
        if stray && !(perfSwapped && stray == perfNpc)
            RestoreFollowerRank(stray)
        endif
    endwhile
EndFunction

; ---------------------------------------------------------------------------
; Request parsing and song selection
; ---------------------------------------------------------------------------

; Instrument name BardSongsScript.PlaySong understands, or "Any".
; (Papyrus string comparison is case-insensitive.)
String Function InstrumentFromRequest(String request)
    if request == "Lute" || request == "Flute" || request == "Drum" || request == "Instrumental"
        return request
    endif
    return "Any"
EndFunction

; BardSongsScript song id for a title, or 0 when the request is not a title.
; Matches on word fragments that skip the first letter, so capitalisation never matters.
int Function SongIdFromTitle(String request)
    if request == ""
        return 0
    endif
    if StringUtil.Find(request, "agnar") >= 0
        return 1    ; Ragnar the Red
    elseif StringUtil.Find(request, "ppression") >= 0
        return 2    ; The Age of Oppression
    elseif StringUtil.Find(request, "ragonborn") >= 0
        return 3    ; The Dragonborn Comes
    elseif StringUtil.Find(request, "ongues") >= 0
        return 10   ; Tale of the Tongues
    endif
    return 0
EndFunction

; The same substitutions the vanilla script applies: a title the bard cannot sing
; becomes a playable song rather than silence.
int Function PlayableSong(BardSongsScript bs, Actor npc, int songId)
    if songId == 10
        if !bs.MQ306 || bs.MQ306.GetStage() <= 0
            return 0  ; not available yet - let the game choose
        endif
    endif
    VoiceType vt = npc.GetVoiceType()
    if songId == 2 && vt == bs.FemaleYoungEager
        return 1
    endif
    if songId == 3 && vt == bs.MaleYoungEager
        return 1
    endif
    return songId
EndFunction

; Song id for Option B, which bypasses PlaySong and so must choose for itself.
int Function DirectSongId(BardSongsScript bs, Actor npc, String instrument, int songId)
    int chosen = PlayableSong(bs, npc, songId)
    if chosen > 0
        return chosen
    endif
    if instrument == "Lute"
        return Utility.RandomInt(6, 7)
    elseif instrument == "Flute"
        return Utility.RandomInt(11, 12)
    elseif instrument == "Drum"
        return Utility.RandomInt(8, 9)
    elseif instrument == "Instrumental"
        return Utility.RandomInt(4, 9)
    endif
    return bs.GetRandomSong(npc)
EndFunction

String Function DescribeRequest()
    if perfSong == 1
        return "Ragnar the Red"
    elseif perfSong == 2
        return "The Age of Oppression"
    elseif perfSong == 3
        return "The Dragonborn Comes"
    elseif perfSong == 10
        return "Tale of the Tongues"
    elseif perfInstrument != "Any"
        return "a " + perfInstrument + " tune"
    endif
    return "a song"
EndFunction

; ---------------------------------------------------------------------------
; Scene polling and reporting
; ---------------------------------------------------------------------------

; Vanilla has no "song ended" event: a performance is playing while any of the 16
; BardSongs scenes (the same set StopAllSongs stops) is playing.
bool Function AnySongPlaying(BardSongsScript bs)
    if bs.BardSongsBallad01Scene.IsPlaying() || bs.BardSongsBallad01WithIntroScene.IsPlaying()
        return true
    endif
    if bs.BardSongsDrinkingSong01Scene.IsPlaying() || bs.BardSongsDrinkingSong01WithIntroScene.IsPlaying()
        return true
    endif
    if bs.BardSongsDrinkingSong02Scene.IsPlaying() || bs.BardSongsDrinkingSong02WithIntroScene.IsPlaying()
        return true
    endif
    if bs.BardSongsDrinkingSong03Scene.IsPlaying() || bs.BardSongsDrinkingSong03WithIntroScene.IsPlaying()
        return true
    endif
    if bs.BardSongsInstrumentalFlute01.IsPlaying() || bs.BardSongsInstrumentalFlute02.IsPlaying()
        return true
    endif
    if bs.BardSongsInstrumentalLute01.IsPlaying() || bs.BardSongsInstrumentalLute02.IsPlaying()
        return true
    endif
    if bs.BardSongsInstrumentalDrum01.IsPlaying() || bs.BardSongsInstrumentalDrum02.IsPlaying()
        return true
    endif
    if bs.BardSongsInstrumentalFluteonly01.IsPlaying() || bs.BardSongsInstrumentalFluteonly02.IsPlaying()
        return true
    endif
    return false
EndFunction

; Tell MMK what happened. Arrives at Falcon as an "infoaction" event and reaches
; Progeny as a world event, so the LLM can ground its next words in what actually
; occurred.
Function Report(Actor npc, String text)
    AIAgentFunctions.logMessageForActor(text, "infoaction", npc.GetDisplayName())
EndFunction
