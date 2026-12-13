"""Offline tests for the scenario ("Let's test this out") call path.

Run:  .venv/bin/python -m unittest discover -s tests -v
"""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.models.session import CallSession, get_session
from app.services.claude_service import build_system_prompt
from app.services.scenarios import SCENARIOS, build_scenario_prompt


def _session(**kw) -> CallSession:
    return CallSession(call_sid="k", phone_number="+16475550123", task="T", info={}, **kw)


class ScenarioPromptTests(unittest.TestCase):
    def test_base_prompt_unchanged_without_scenario(self):
        prompt = build_system_prompt(_session())
        self.assertIn("Do not reveal that you are an AI", prompt)
        self.assertIn("bad phone reception", prompt)
        self.assertNotIn("TEST CALL MODE", prompt)

    def test_scenario_prompt_is_appended_and_base_kept(self):
        for key, sc in SCENARIOS.items():
            extra = build_scenario_prompt(sc, "Rachel")
            full = build_system_prompt(_session(extra_prompt=extra))
            base = build_system_prompt(_session())
            self.assertTrue(full.startswith(base), key)
            self.assertIn("Do not reveal that you are an AI", full)
            self.assertIn("bad phone reception", full)
            self.assertIn(sc.mission, full)
            self.assertIn("Stay on topic", full)
            self.assertIn("weird question", full)
            self.assertIn("have a nice day", full)
            self.assertIn('"Rachel"', full)

    def test_agent_name_optional(self):
        self.assertNotIn("first name", build_scenario_prompt(SCENARIOS["bank"]))


class TestCallEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def _post(self, body):
        with patch("app.routes.calls.twilio_service.place_call", return_value="CA123") as pc:
            resp = self.client.post("/calls/test", json=body)
        return resp, pc

    def test_places_call_with_scenario_and_voice(self):
        resp, pc = self._post({
            "phone_number": "+16475550123", "scenario": "restaurant",
            "voice_id": "21m00Tcm4TlvDq8ikWAM", "agent_name": "Rachel",
        })
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertEqual(data["call_id"], "CA123")
        pc.assert_called_once_with(data["session_key"], "+16475550123")
        s = get_session(data["session_key"])
        self.assertEqual(s.voice_id, "21m00Tcm4TlvDq8ikWAM")
        self.assertEqual(s.task, SCENARIOS["restaurant"].mission)
        self.assertIn("TEST CALL MODE", build_system_prompt(s))
        self.assertIn("restaurant", build_system_prompt(s))

    def test_voice_optional(self):
        resp, _ = self._post({"phone_number": "+16475550123", "scenario": "Flight"})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertIsNone(get_session(resp.json()["session_key"]).voice_id)

    def test_bad_payloads_422_and_no_dial(self):
        for body in (
            {"phone_number": "+16475550123", "scenario": "pizza"},
            {"phone_number": "123", "scenario": "bank"},
            {"phone_number": "+16475550123"},
        ):
            resp, pc = self._post(body)
            self.assertEqual(resp.status_code, 422, body)
            pc.assert_not_called()

    def test_twilio_failure_is_502(self):
        with patch("app.routes.calls.twilio_service.place_call", side_effect=RuntimeError("boom")):
            resp = self.client.post(
                "/calls/test", json={"phone_number": "+16475550123", "scenario": "bank"})
        self.assertEqual(resp.status_code, 502)
        self.assertIn("boom", resp.json()["detail"])


if __name__ == "__main__":
    unittest.main()
