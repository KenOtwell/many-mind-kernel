"""infonpc / infonpc_close parsers (falcon.src.event_parsers).

Payloads are the exact strings seen in the 2026-06-09 live session
(falcon-20260609-144619.log). The names carry a " (far away)" suffix the DLL adds, which
Progeny's participant parser would otherwise treat as part of the name.
"""
from __future__ import annotations

from falcon.src.event_parsers import parse_infonpc, parse_infonpc_close, parse_typed_data


class TestInfoNpc:
    def test_all_in_range(self):
        assert parse_infonpc("(beings in range:Bryst,Deem-Ja,)") == {
            "beings": [{"name": "Bryst", "far_away": False}, {"name": "Deem-Ja", "far_away": False}],
        }

    def test_far_away_suffix_is_a_flag_not_part_of_the_name(self):
        assert parse_infonpc("(beings in range:Deem-Ja (far away),Bryst,)") == {
            "beings": [{"name": "Deem-Ja", "far_away": True}, {"name": "Bryst", "far_away": False}],
        }

    def test_both_far_away(self):
        beings = parse_infonpc("(beings in range:Bryst (far away),Deem-Ja (far away),)")["beings"]
        assert [b["name"] for b in beings] == ["Bryst", "Deem-Ja"]
        assert all(b["far_away"] for b in beings)

    def test_empty_list(self):
        assert parse_infonpc("(beings in range:)") == {"beings": []}

    def test_not_a_beings_payload(self):
        assert parse_infonpc("something else entirely") is None
        assert parse_infonpc("") is None

    def test_dispatcher_routes_infonpc(self):
        assert parse_typed_data("infonpc", "(beings in range:Bryst,)") == {
            "beings": [{"name": "Bryst", "far_away": False}],
        }


class TestInfoNpcClose:
    def test_conversation_with_two_npcs_and_the_player(self):
        assert parse_infonpc_close("Deem-Ja/Bryst//Ken") == {
            "participants": ["Deem-Ja", "Bryst", "Ken"], "far_away": [],
        }

    def test_reversed_order(self):
        assert parse_infonpc_close("Bryst/Deem-Ja//Ken")["participants"] == ["Bryst", "Deem-Ja", "Ken"]

    def test_far_away_names_are_cleaned_and_listed(self):
        assert parse_infonpc_close("Bryst (far away)//Ken") == {
            "participants": ["Bryst", "Ken"], "far_away": ["Bryst"],
        }

    def test_trailing_empty_slot(self):
        assert parse_infonpc_close("Bryst (far away)/") == {
            "participants": ["Bryst"], "far_away": ["Bryst"],
        }

    def test_nothing_usable(self):
        assert parse_infonpc_close("") is None
        assert parse_infonpc_close("//") is None

    def test_dispatcher_routes_infonpc_close(self):
        assert parse_typed_data("infonpc_close", "Deem-Ja/Bryst//Ken")["participants"] == [
            "Deem-Ja", "Bryst", "Ken",
        ]

    def test_progeny_participant_parser_accepts_the_parsed_form(self):
        """Progeny prefers a `participants` list; the cleaned names must match agent ids."""
        from progeny.src.conversation_partner import ConversationPartner, parse_participants

        parsed = parse_infonpc_close("Bryst (far away)//Ken")
        participants = parse_participants("Bryst (far away)//Ken", parsed)
        assert participants == ["Bryst", "Ken"]

        partner = ConversationPartner()
        partner.set("Bryst")
        assert partner.end_conversation(participants) is True
        assert partner.partner is None

    def test_raw_suffix_would_not_match_without_the_parser(self):
        """Documents why the parser exists: the raw string yields a name that is no agent."""
        from progeny.src.conversation_partner import parse_participants

        assert "Bryst" not in parse_participants("Bryst (far away)//Ken", None)
