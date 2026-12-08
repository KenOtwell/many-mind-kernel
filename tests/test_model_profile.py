"""Tests for the built-in model profiles in shared.config."""
from __future__ import annotations

from shared.config import MODEL_PROFILES, ModelProfile, load_model_profile, settings
from progeny.src.prompt_formatter import build_prompt
from tests.test_prompt_formatter import _make_context, _make_roster


def test_qwen36_profile_values(monkeypatch):
    for var in ("LLM_TEMPERATURE", "LLM_TOP_P", "LLM_REPEAT_PENALTY", "LLM_STRICT_ALTERNATION", "LLM_JSON_MODE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_PROFILE", "qwen36-35b-a3b")
    prof = load_model_profile()
    assert isinstance(prof, ModelProfile)
    assert prof.name == "qwen36-35b-a3b"
    assert (prof.temperature, prof.top_p, prof.repeat_penalty) == (0.6, 0.95, 1.0)
    assert prof.supports_json_mode and not prof.strict_alternation


def test_env_overrides_still_win_over_the_profile(monkeypatch):
    monkeypatch.setenv("LLM_PROFILE", "qwen36-35b-a3b")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.2")
    assert load_model_profile().temperature == 0.2


def test_every_profile_names_itself_and_has_complete_fields():
    for key, cfg in MODEL_PROFILES.items():
        assert cfg["name"] == key
        assert {"temperature", "top_p", "repeat_penalty", "strict_alternation", "supports_json_mode"} <= cfg.keys()


def test_qwen36_uses_the_split_prompt_layout_and_nemo_does_not(monkeypatch):
    """strict_alternation is what gates the two-user-message layout."""
    monkeypatch.setattr(settings, "model", ModelProfile(**MODEL_PROFILES["qwen36-35b-a3b"]))
    assert len(build_prompt(_make_context(), _make_roster(["Lydia"]))) == 3
    monkeypatch.setattr(settings, "model", ModelProfile(**MODEL_PROFILES["mistral-nemo"]))
    assert len(build_prompt(_make_context(), _make_roster(["Lydia"]))) == 2
