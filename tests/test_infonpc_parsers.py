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

    def test_hostile_is_a_status_not_part_of_the_name(self):
        """Real sample (2026-06-09): a hostile bear and a far-away rabbit shared the list with Deem-Ja."""
        assert parse_infonpc("(beings in range:Deem-Ja,Bear (hostile),Rabbit (far away),)") == {
            "beings": [
                {"name": "Deem-Ja", "far_away": False},
                {"name": "Bear", "far_away": False, "status": ["hostile"]},
                {"name": "Rabbit", "far_away": True},
            ],
        }

    def test_two_of_the_same_creature_are_two_entries(self):
        beings = parse_infonpc("(beings in range:Bear (hostile),Bear (hostile),)")["beings"]
        assert [b["name"] for b in beings] == ["Bear", "Bear"]

    def test_stacked_annotations_are_all_read(self):
        being = parse_infonpc("(beings in range:Bear (hostile) (far away),)")["beings"][0]
        assert being == {"name": "Bear", "far_away": True, "status": ["hostile"]}

    def test_the_other_annotations_in_the_dll_string_table(self):
        beings = parse_infonpc(
            "(beings in range:A (busy),B (dead),C (in combat),D (LOOKING AT),)")["beings"]
        assert [(b["name"], b["status"]) for b in beings] == [
            ("A", ["busy"]), ("B", ["dead"]), ("C", ["in combat"]), ("D", ["looking at"]),
        ]

    def test_a_last_annotated_name_without_a_trailing_comma(self):
        assert parse_infonpc("(beings in range:Bryst,Bear (hostile))")["beings"][1] == {
            "name": "Bear", "far_away": False, "status": ["hostile"],
        }

    def test_parentheses_that_are_not_a_dll_status_stay_in_the_name(self):
        assert parse_infonpc("(beings in range:Dar (the Brave),)")["beings"] == [
            {"name": "Dar (the Brave)", "far_away": False},
        ]

    def test_list_order_is_not_significant_but_is_kept(self):
        """The game reshuffles the list on every send; membership and flags are what matter."""
        a = parse_infonpc("(beings in range:Bryst,Deem-Ja,)")["beings"]
        b = parse_infonpc("(beings in range:Deem-Ja,Bryst,)")["beings"]
        assert sorted(x["name"] for x in a) == sorted(x["name"] for x in b)

    def test_progeny_reads_the_clean_names_and_flags(self):
        from progeny.src.conversation_partner import parse_beings

        raw = "(beings in range:Deem-Ja,Bear (hostile),Rabbit (far away),)"
        assert parse_beings(raw, parse_infonpc(raw)) == {
            "Deem-Ja": False, "Bear": False, "Rabbit": True,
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

    def test_other_statuses_are_reported_by_name_only_when_present(self):
        assert parse_infonpc_close("Bryst (in combat)/Deem-Ja//Ken") == {
            "participants": ["Bryst", "Deem-Ja", "Ken"], "far_away": [],
            "status": {"Bryst": ["in combat"]},
        }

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

    def test_progeny_raw_fallback_strips_the_annotations_too(self):
        """With no parsed data Progeny's own fallback gives the same clean names (it once kept the suffix)."""
        from progeny.src.conversation_partner import parse_participants

        assert parse_participants("Bryst (far away)//Ken", None) == ["Bryst", "Ken"]
