import unittest

from vericlaim.agents.voice_agent import extract_candidates, make_review_flags


class VoiceCandidateExtractionTests(unittest.TestCase):
    def test_extracts_date_time_and_event_with_segment_references(self):
        candidates = extract_candidates([
            {"start": 1.2, "end": 4.0, "text": "J'ai eu un accident le 17/11/2026 vers 09h30."}
        ])
        self.assertEqual(candidates["incident_dates"][0]["value"], "2026-11-17")
        self.assertEqual(candidates["incident_times"][0]["value"], "09:30")
        self.assertEqual(candidates["event_type_hints"][0]["value"], "collision")
        self.assertEqual(candidates["incident_dates"][0]["segment_index"], 0)

    def test_does_not_infer_no_injury_when_no_injury_terms_are_spoken(self):
        candidates = extract_candidates([{"start": 0, "end": 2, "text": "Un choc a eu lieu."}])
        self.assertEqual(candidates["injury_mentions"], [])

    def test_spelled_french_date_and_negated_injury_are_flagged(self):
        candidates = extract_candidates([
            {"start": 10, "end": 15, "text": "Le 17 novembre 2026, personne n'a été blessé."}
        ])
        self.assertEqual(candidates["incident_dates"][0]["value"], "2026-11-17")
        self.assertTrue(candidates["injury_mentions"][0]["negation_candidate"])
        flags = make_review_flags(candidates["transcript_description"], candidates)
        self.assertTrue(any("confirm whether it is affirmed or negated" in flag for flag in flags))

    def test_extracts_location_vehicle_and_missing_estimate(self):
        candidates = extract_candidates([
            {"start": 0, "end": 8, "text": "Véhicule fictif VC-TEST-01, à Casablanca, près de la gare."},
            {"start": 8, "end": 12, "text": "Je n'ai pas encore reçu le devis du garage."},
        ])
        self.assertEqual(candidates["vehicle_ids"][0]["value"], "VC-TEST-01")
        self.assertIn("Casablanca", [item["value"] for item in candidates["locations"]])
        self.assertIn("la gare", [item["value"] for item in candidates["locations"]])
        self.assertEqual(candidates["repair_estimate_mentions"][0]["status"], "reported_missing")
        self.assertEqual(candidates["repair_estimate_mentions"][0]["quoted_text"], "n'ai pas encore reçu le devis")


if __name__ == "__main__":
    unittest.main()
