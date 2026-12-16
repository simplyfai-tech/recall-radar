import json
import unittest
from unittest import mock

from copilot import embed


class Tracing(unittest.TestCase):
    def _sent(self, endpoint, body):
        sent = {}

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b"{}"

        def fake_urlopen(req, timeout=60):
            sent.update(json.loads(req.data))
            return Resp()
        with mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "test"}), \
                mock.patch("urllib.request.urlopen", fake_urlopen), mock.patch("json.load", lambda r: {}):
            embed._openrouter(endpoint, body)
        return sent

    def tearDown(self):
        embed.set_trace(None)

    def test_no_session_sends_no_trace_fields(self):
        embed.set_trace(None)
        self.assertNotIn("session_id", self._sent("rerank", {"model": "m"}))

    def test_session_and_trace_reach_the_request(self):
        embed.set_trace("copilot-eval-x", trace_id="copilot-eval-x-H06", trace_name="copilot eval x H06")
        body = self._sent("rerank", {"model": "cohere/rerank-5-fast", "query": "q"})
        self.assertEqual(body["session_id"], "copilot-eval-x")
        self.assertEqual(body["trace"]["trace_id"], "copilot-eval-x-H06")
        self.assertEqual(body["trace"]["generation_name"], "rerank")
        self.assertEqual(body["query"], "q")


if __name__ == "__main__":
    unittest.main()
