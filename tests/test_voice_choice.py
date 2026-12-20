"""Which xVASynth voice an NPC gets (falcon/src/tts.py resolve_voice) and how Falcon learns gender and race."""
from pathlib import Path

import pytest

from falcon.src import tts
from falcon.src.event_parsers import parse_typed_data
from falcon.src.tick_accumulator import TickAccumulator
from shared.schemas import TypedEvent

INSTALLED = [
    "sk_malenord", "sk_femalenord", "sk_maleargonian", "sk_femaleargonian", "sk_malekhajiit", "sk_femalekhajiit",
    "sk_maleorc", "sk_femaleorc", "sk_maledarkelfcommoner", "sk_femaledarkelf", "sk_maleelfhaughty",
    "sk_femaleelfhaughty", "sk_malecommoner", "sk_femalecommoner", "sk_malevampire", "sk_femalevampire",
    "sk_serana", "sk_ulfric", "sk_maleeventoned",
]


@pytest.fixture(autouse=True)
def voices(tmp_path, monkeypatch):
    """A fake models folder holding exactly INSTALLED, and a clean voice map."""
    for name in INSTALLED:
        (tmp_path / f"{name}.pt").write_bytes(b"x")
        (tmp_path / f"{name}.json").write_text("{}")
    monkeypatch.setattr(tts, "XVASYNTH_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(tts, "_npc_voice_map", {})
    monkeypatch.setattr(tts, "_chosen_logged", {})
    monkeypatch.setattr(tts, "voice_hints", None)
    return tmp_path


class TestResolveVoice:
    def test_race_and_gender(self):
        assert tts.resolve_voice("Deem-Ja", gender="female", race="Argonian") == "sk_femaleargonian"
        assert tts.resolve_voice("Bryst", gender="male", race="Nord") == "sk_malenord"
        assert tts.resolve_voice("Kharjo", gender="male", race="Khajiit") == "sk_malekhajiit"
        assert tts.resolve_voice("Urag", gender="female", race="Orc") == "sk_femaleorc"

    @pytest.mark.parametrize("race, gender, voice", [
        ("Dark Elf", "male", "sk_maledarkelfcommoner"),
        ("DarkElf", "female", "sk_femaledarkelf"),
        ("Dunmer", "female", "sk_femaledarkelf"),
        ("High Elf", "male", "sk_maleelfhaughty"),
        ("Wood Elf", "female", "sk_femaleelfhaughty"),
        ("Breton", "female", "sk_femalecommoner"),
        ("Redguard", "male", "sk_malecommoner"),
        ("Imperial", "male", "sk_malecommoner"),
    ])
    def test_race_names_as_the_game_may_spell_them(self, race, gender, voice):
        assert tts.resolve_voice("Someone", gender=gender, race=race) == voice

    def test_vampire_beats_the_base_race(self):
        assert tts.resolve_voice("Orthjolf", gender="male", race="Nord Vampire") == "sk_malevampire"

    def test_a_voice_made_for_the_character_beats_race(self):
        assert tts.resolve_voice("Serana", gender="female", race="Nord Vampire") == "sk_serana"
        assert tts.resolve_voice("Ulfric Stormcloak", gender="male", race="Nord") == "sk_ulfric"

    def test_voicetype_beats_race(self):
        assert tts.resolve_voice("Bryst", voicetype="maleeventoned", gender="male", race="Nord") == "sk_maleeventoned"

    def test_voicetype_that_is_not_installed_falls_through_to_race(self):
        assert tts.resolve_voice("Bryst", voicetype="malenordcommander2", gender="male", race="Nord") == "sk_malenord"

    def test_explicit_choice_wins_over_everything(self):
        tts.set_npc_voice("Serana", "sk_femalecommoner")
        assert tts.resolve_voice("Serana", gender="female", race="Nord Vampire") == "sk_femalecommoner"

    def test_unknown_race_female_gets_a_female_voice(self):
        assert tts.resolve_voice("Mystery", gender="female", race="Snow Elf") == "sk_femalecommoner"

    def test_nothing_known_is_the_default(self):
        assert tts.resolve_voice("Mystery") == tts.DEFAULT_VOICE_ID
        assert tts.resolve_voice("Mystery", gender="male", race="Snow Elf") == tts.DEFAULT_VOICE_ID

    def test_a_voice_that_is_not_installed_is_never_returned(self, voices):
        (Path(voices) / "sk_femaleargonian.pt").unlink()
        tts._exists_cache.clear()
        # the Argonian voice is gone: the female fallback is used instead of a voice that cannot load
        assert tts.resolve_voice("Deem-Ja", gender="female", race="Argonian") == "sk_femalecommoner"

    def test_punctuation_in_a_name_cannot_escape_the_models_folder(self):
        assert tts.resolve_voice("../../evil", gender="male", race="Nord") == "sk_malenord"

    def test_decision_is_logged_once_per_change(self, caplog):
        with caplog.at_level("INFO", logger=tts.logger.name):
            tts.resolve_voice("Deem-Ja", gender="female", race="Argonian")
            tts.resolve_voice("Deem-Ja", gender="female", race="Argonian")
        assert sum("Voice for Deem-Ja" in r.message for r in caplog.records) == 1


class TestGetVoiceId:
    def test_uses_the_hints_the_routes_install(self):
        tts.voice_hints = lambda name: {"gender": "female", "race": "Argonian"}
        assert tts.get_voice_id("Deem-Ja") == "sk_femaleargonian"

    def test_a_failing_hint_source_degrades_to_the_default(self):
        def boom(name):
            raise RuntimeError("nope")
        tts.voice_hints = boom
        assert tts.get_voice_id("Deem-Ja") == tts.DEFAULT_VOICE_ID


class TestSynthesizeUsesTheChosenVoice:
    async def test_synthesize_loads_the_resolved_voice(self, monkeypatch, tmp_path):
        loaded = []

        async def fake_load(voice_id):
            loaded.append(voice_id)
            return False  # stop before any HTTP

        monkeypatch.setattr(tts, "load_model", fake_load)
        tts.voice_hints = lambda name: {"gender": "female", "race": "Orc"}
        assert await tts.synthesize("Urag", "Hello", str(tmp_path / "a.wav")) is None
        assert loaded == ["sk_femaleorc"]

    async def test_synthesize_responses_passes_the_voicetype_on(self, monkeypatch, tmp_path):
        seen = []

        async def fake_synthesize(npc_name, text, output_path, voicetype=None):
            seen.append((npc_name, voicetype))
            return None

        monkeypatch.setattr(tts, "synthesize", fake_synthesize)
        monkeypatch.setattr(tts, "SOUNDCACHE_DIR", str(tmp_path))
        await tts.synthesize_responses([{"agent_id": "Bryst", "utterance": "Hail."}], voicetypes={"Bryst": "maleeventoned"})
        assert seen == [("Bryst", "maleeventoned")]


class TestTraitsFromAddnpc:
    def _addnpc(self, name, gender, race):
        raw = f"{name}@Base@{gender}@{race}@000D9547" + "@10" * 18
        parsed = parse_typed_data("addnpc", raw)
        assert parsed and parsed["gender"] == gender
        return TypedEvent(event_type="addnpc", local_ts="t", game_ts=1.0, raw_data=raw, parsed_data=parsed)

    async def test_gender_and_race_are_kept_and_survive_a_registry_clear(self):
        async def sink(package):
            return None

        acc = TickAccumulator(interval_seconds=60, on_package=sink)
        await acc.push(self._addnpc("Deem-Ja", "female", "Argonian"))
        assert acc.get_npc_traits("Deem-Ja") == {"gender": "female", "race": "Argonian"}
        await acc.clear_npcs()  # init/wipe empties the registry, not what an NPC is
        assert acc.get_npc_traits("Deem-Ja") == {"gender": "female", "race": "Argonian"}
        assert acc.get_npc_traits("Nobody") == {}
