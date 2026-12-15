"""Tests for failing-message skipping, Ollama request options, truncation
handling, keep-alive/preload, and the IMAP timeout."""
import os
import threading
import unittest
from http.server import HTTPServer
from unittest import mock

import spam_filter_agent as sfa
from spam_filter_agent import Classification, ClassificationError, FailureTracker, OllamaClassifier, SmtpForwarder
from test_timings import FakeIMAP, FakeOllama, FakeSMTP, make_config, sample_email

GOOD_REPLY = {"message": {"content": '{"spam_probability": 0.2, "reason": "fine"}'}}


class FailureTrackerTests(unittest.TestCase):
    def test_skips_after_max_attempts_and_success_resets(self):
        t = FailureTracker(2)
        t.failed("v", "1")
        self.assertFalse(t.should_skip("v", "1"))
        t.failed("v", "1")
        self.assertTrue(t.should_skip("v", "1"))
        self.assertEqual(t.skipped(), 1)
        t.succeeded("v", "1")
        self.assertFalse(t.should_skip("v", "1"))

    def test_zero_attempts_never_skips(self):
        t = FailureTracker(0)
        for _ in range(10):
            t.failed("v", "1")
        self.assertFalse(t.should_skip("v", "1"))
        self.assertEqual(t.skipped(), 0)

    def test_sync_forgets_gone_uids_and_other_uidvalidity(self):
        t = FailureTracker(1)
        t.failed("v", "1")
        t.failed("v", "2")
        t.sync("v", ["2", "3"])
        self.assertEqual(set(t.counts), {("v", "2")})
        t.sync("w", ["2"])
        self.assertEqual(t.counts, {})


class PoisonMessageTests(unittest.TestCase):
    def setUp(self):
        saved = (FakeIMAP.search_result, FakeIMAP.uidvalidity)
        self.addCleanup(lambda: (setattr(FakeIMAP, "search_result", saved[0]), setattr(FakeIMAP, "uidvalidity", saved[1])))
        FakeIMAP.instances = []
        FakeIMAP.search_result = b"11 12 13"
        FakeIMAP.uidvalidity = b"1"
        patches = [mock.patch.object(sfa.imaplib, "IMAP4_SSL", FakeIMAP), mock.patch.object(sfa.smtplib, "SMTP", FakeSMTP)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def run_batches(self, n, config, classifier, tracker):
        results = []
        with mock.patch.object(sfa.LOG, "isEnabledFor", return_value=True), \
                mock.patch.object(sfa.LOG, "handle") as handle:
            for _ in range(n):
                results.append(sfa.process_batch(config, classifier, SmtpForwarder(config), None, tracker))
        return results, [call.args[0].getMessage() for call in handle.call_args_list]

    def test_failing_messages_stop_blocking_new_mail(self):
        # UIDs 11 and 12 always fail; the batch holds 2, so 13 was starved before.
        config = make_config(batch_size=2, max_message_attempts=2)
        classifier = mock.Mock()
        classifier.classify.side_effect = lambda raw, uid: (
            Classification(0.1, False, "ok") if uid == "13" else (_ for _ in ()).throw(ClassificationError("bad")))
        tracker = FailureTracker(config.max_message_attempts)
        results, logs = self.run_batches(3, config, classifier, tracker)
        self.assertEqual(results, [(0, 2), (0, 2), (1, 0)])
        self.assertEqual(FakeIMAP.instances[-1].fetched, ["13"])
        self.assertEqual(sum("skipping it until" in line for line in logs), 2)

    def test_without_long_lived_tracker_behaviour_is_unchanged(self):
        config = make_config(batch_size=2, max_message_attempts=2)
        classifier = mock.Mock()
        classifier.classify.side_effect = ClassificationError("bad")
        with self.assertLogs("spam-filter", "ERROR"):
            for _ in range(3):
                self.assertEqual(sfa.process_batch(config, classifier, SmtpForwarder(config)), (0, 2))
        self.assertEqual(FakeIMAP.instances[-1].fetched, ["11", "12"])

    def test_uidvalidity_change_resets_skips(self):
        config = make_config(batch_size=5, max_message_attempts=1)
        classifier = mock.Mock()
        classifier.classify.side_effect = ClassificationError("bad")
        tracker = FailureTracker(1)
        self.run_batches(1, config, classifier, tracker)
        self.run_batches(1, config, classifier, tracker)
        self.assertEqual(FakeIMAP.instances[-1].fetched, [])
        FakeIMAP.uidvalidity = b"2"
        self.run_batches(1, config, classifier, tracker)
        self.assertEqual(FakeIMAP.instances[-1].fetched, ["11", "12", "13"])

    def test_imap_timeout_is_passed(self):
        with sfa.ImapClient(make_config(imap_timeout=17)):
            pass
        self.assertEqual(FakeIMAP.instances[-1].kwargs, {"timeout": 17})


class OllamaRequestTests(unittest.TestCase):
    def setUp(self):
        FakeOllama.requests = []
        FakeOllama.response = GOOD_REPLY
        self.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def classify(self, **overrides):
        return OllamaClassifier(make_config(ollama_url=self.url, **overrides)).classify(sample_email(), uid="5")

    def test_default_request_has_schema_context_and_output_cap(self):
        self.classify()
        path, body = FakeOllama.requests[-1]
        self.assertEqual(path, "/api/chat")
        self.assertEqual(body["format"], sfa.RESPONSE_SCHEMA)
        self.assertEqual(body["options"], {"temperature": 0, "num_predict": 128, "num_ctx": 8192})
        self.assertNotIn("keep_alive", body)
        self.assertEqual(list(sfa.RESPONSE_SCHEMA["properties"])[0], "spam_probability")

    def test_options_can_be_turned_off_or_changed(self):
        self.classify(ollama_json_schema=False, ollama_num_ctx=0, ollama_num_predict=64, ollama_keep_alive="-1")
        body = FakeOllama.requests[-1][1]
        self.assertEqual(body["format"], "json")
        self.assertEqual(body["options"], {"temperature": 0, "num_predict": 64})
        self.assertEqual(body["keep_alive"], -1)

    def test_keep_alive_duration_is_sent_as_text(self):
        self.classify(ollama_keep_alive="2h")
        self.assertEqual(FakeOllama.requests[-1][1]["keep_alive"], "2h")

    def test_truncated_reply_keeps_probability(self):
        FakeOllama.response = {"message": {"content": '{"spam_probability": 0.87, "reason": "Lots of urg'},
                               "done_reason": "length"}
        with self.assertLogs("spam-filter", "WARNING") as logs:
            result = self.classify()
        self.assertEqual((result.probability, result.is_spam, result.reason), (0.87, True, "[reason truncated]"))
        self.assertIn("OLLAMA_NUM_PREDICT", logs.output[0])

    def test_truncated_reply_without_probability_fails(self):
        FakeOllama.response = {"message": {"content": '{"spam_prob'}, "done_reason": "length"}
        with self.assertLogs("spam-filter", "WARNING"), self.assertRaises(ClassificationError):
            self.classify()

    def test_truncated_probability_out_of_range_fails(self):
        FakeOllama.response = {"message": {"content": '{"spam_probability": 7, "reason": "x'}, "done_reason": "length"}
        with self.assertLogs("spam-filter", "WARNING"), self.assertRaises(ClassificationError):
            self.classify()

    def test_complete_reply_at_limit_parses_normally(self):
        FakeOllama.response = dict(GOOD_REPLY, done_reason="length")
        self.assertEqual(self.classify().reason, "fine")

    def test_non_object_response_is_an_error(self):
        FakeOllama.response = []
        with self.assertRaises(ClassificationError):
            self.classify()

    def test_warns_when_prompt_nearly_fills_context(self):
        FakeOllama.response = dict(GOOD_REPLY, prompt_eval_count=8100)
        with self.assertLogs("spam-filter", "WARNING") as logs:
            self.classify()
        self.assertIn("8100 of 8192", logs.output[0])

    def test_logs_slow_model_load(self):
        FakeOllama.response = dict(GOOD_REPLY, load_duration=4_500_000_000, prompt_eval_count=300)
        with self.assertLogs("spam-filter", "INFO") as logs:
            self.classify()
        self.assertIn("4.5 s", logs.output[0])

    def test_preload_uses_same_options_and_keep_alive(self):
        classifier = OllamaClassifier(make_config(ollama_url=self.url, ollama_keep_alive="-1"))
        with self.assertLogs("spam-filter", "INFO"):
            self.assertTrue(classifier.preload())
        path, body = FakeOllama.requests[-1]
        self.assertEqual(path, "/api/generate")
        self.assertEqual(body, {"model": "test-model", "keep_alive": -1,
                                "options": {"temperature": 0, "num_predict": 128, "num_ctx": 8192}})
        self.assertNotIn("prompt", body)

    def test_preload_failure_is_only_a_warning(self):
        classifier = OllamaClassifier(make_config(ollama_url="http://127.0.0.1:9"))
        with self.assertLogs("spam-filter", "WARNING"):
            self.assertFalse(classifier.preload())


class ConfigTests(unittest.TestCase):
    BASE = dict(IMAP_HOST="i", IMAP_USERNAME="u", SMTP_HOST="s", SMTP_FROM="f@x",
                HAM_FORWARD_ADDRESS="h@x", SPAM_FORWARD_ADDRESS="s@x")

    def test_defaults(self):
        with mock.patch.dict(os.environ, self.BASE, clear=True):
            c = sfa.Config.from_env()
        self.assertEqual((c.imap_timeout, c.max_message_attempts, c.ollama_num_ctx, c.ollama_num_predict,
                          c.ollama_json_schema, c.ollama_keep_alive, c.ollama_preload, c.email_max_chars),
                         (60, 3, 8192, 128, True, "", True, 12000))

    def test_overrides(self):
        env = dict(self.BASE, IMAP_TIMEOUT_SECONDS="5", MAX_MESSAGE_ATTEMPTS="0", OLLAMA_NUM_CTX="0",
                   OLLAMA_NUM_PREDICT="64", OLLAMA_JSON_SCHEMA="false", OLLAMA_KEEP_ALIVE="-1", OLLAMA_PRELOAD="no")
        with mock.patch.dict(os.environ, env, clear=True):
            c = sfa.Config.from_env()
        self.assertEqual((c.imap_timeout, c.max_message_attempts, c.ollama_num_ctx, c.ollama_num_predict,
                          c.ollama_json_schema, c.ollama_keep_alive, c.ollama_preload),
                         (5, 0, 0, 64, False, "-1", False))

    def test_rejects_tiny_num_predict(self):
        with mock.patch.dict(os.environ, dict(self.BASE, OLLAMA_NUM_PREDICT="4"), clear=True):
            with self.assertRaises(sfa.ConfigurationError):
                sfa.Config.from_env()


if __name__ == "__main__":
    unittest.main()
