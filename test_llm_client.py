import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from llm_client import InferenceError, configured_route, generate


def reply(text):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}}]}).encode())


class InferenceTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "LLM_PROVIDER": "openai-compatible",
            "LLM_BASE_URL": "https://example.org/proxy/v1/",
            "LLM_MODEL": "search",
            "LLM_TABLE_MODEL": "lab/table",
            "LLM_FALLBACK_MODEL": "alternate",
            "LLM_API_KEY": "server-value",
        }, clear=True)
        env.start()
        self.addCleanup(env.stop)
        network = patch("urllib.request.urlopen")
        self.send = network.start()
        self.addCleanup(network.stop)

    def test_gemini_remains_default(self):
        os.environ.clear()
        self.send.return_value = io.BytesIO(b'{"candidates":[{"content":{"parts":[{"text":"answer"}]}}]}')
        result = generate("query", configured_route(), "session-value")
        self.assertEqual(result, ("answer", "gemini-2.5-flash"))
        req = self.send.call_args.args[0]
        self.assertTrue(req.full_url.endswith("/models/gemini-2.5-flash:generateContent"))
        self.assertEqual(req.get_header("X-goog-api-key"), "session-value")
        self.assertEqual(json.loads(req.data)["contents"][0]["parts"][0]["text"], "query")

    def test_table_model_and_prompt_survive_custom_api_root(self):
        self.send.return_value = reply("rows")
        prompt = "🌌 銀河\n" * 450
        self.assertEqual(generate(prompt, configured_route(table=True), "session-value"), ("rows", "lab/table"))
        req = self.send.call_args.args[0]
        self.assertEqual(req.full_url, "https://example.org/proxy/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer server-value")
        self.assertEqual(json.loads(req.data), {"model": "lab/table", "messages": [{"role": "user", "content": prompt}]})

    def test_only_explicit_rate_limit_uses_alternate_once(self):
        limit = HTTPError("https://example.org", 429, "", {}, None)
        self.send.side_effect = [limit, reply("ok")]
        self.assertEqual(generate("query", configured_route()), ("ok", "alternate"))
        self.assertEqual([json.loads(c.args[0].data)["model"] for c in self.send.call_args_list],
                         ["search", "alternate"])

    def test_ambiguous_failures_and_rejected_keys_are_not_replayed(self):
        for error in (TimeoutError(), HTTPError("url", 401, "", {}, None),
                      HTTPError("url", 503, "", {}, None), reply(""), io.BytesIO(b"{}")):
            with self.subTest(error=error):
                self.send.reset_mock()
                self.send.side_effect = [error]
                with self.assertRaises(InferenceError):
                    generate("query", configured_route())
                self.send.assert_called_once()

    def test_no_implicit_google_credentials_or_default_api_root(self):
        os.environ["GOOGLE_API_KEY"] = "google-value"
        for name in ("LLM_MODEL", "LLM_API_KEY", "LLM_BASE_URL"):
            with patch.dict(os.environ, {name: ""}), self.assertRaises(InferenceError):
                generate("query", configured_route(), "session-value")
        self.send.assert_not_called()
