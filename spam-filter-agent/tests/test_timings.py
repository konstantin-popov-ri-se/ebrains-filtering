import json
import os
import statistics
import tempfile
import threading
import unittest
from email.message import EmailMessage
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import spam_filter_agent as sfa
from spam_filter_agent import Classification, Config, OllamaClassifier, SmtpForwarder, Timings


def make_config(**overrides):
    values = dict(
        imap_host="imap.test", imap_port=993, imap_username="u", imap_password="p",
        imap_mailbox="INBOX", imap_use_ssl=True, imap_search="UNSEEN",
        smtp_host="smtp.test", smtp_port=587, smtp_username="relay", smtp_password="pw",
        smtp_from="relay@test", smtp_use_ssl=False, smtp_starttls=True,
        ham_address="ham@test", spam_address="spam@test",
        ollama_url="http://127.0.0.1:1", ollama_model="test-model", spam_threshold=0.5,
        poll_seconds=60, batch_size=20, email_max_chars=24000, llm_timeout=5, llm_retries=0,
        mark_seen=True, dry_run=False,
    )
    values.update(overrides)
    return Config(**values)


def sample_email():
    message = EmailMessage()
    message["From"] = "a@test"
    message["Subject"] = "Hello"
    message.set_content("Body")
    return message.as_bytes()


class TimingsStatisticsTests(unittest.TestCase):
    def test_statistics_match_statistics_module(self):
        values = [0.12, 0.5, 0.31, 0.07, 0.9, 0.44]
        timings = Timings(enabled=True)
        for v in values:
            timings.record("x.op", v)
        s = timings.summary()["x.op"]
        self.assertEqual(s["count"], len(values))
        self.assertAlmostEqual(s["mean"], statistics.mean(values))
        self.assertAlmostEqual(s["median"], statistics.median(values))
        self.assertAlmostEqual(s["stdev"], statistics.stdev(values))
        self.assertEqual((s["min"], s["max"]), (min(values), max(values)))
        self.assertAlmostEqual(s["p95"], statistics.quantiles(values, n=20, method="inclusive")[-1])

    def test_single_sample_has_zero_stdev(self):
        timings = Timings(enabled=True)
        timings.record("x.op", 0.25)
        s = timings.summary()["x.op"]
        self.assertEqual((s["mean"], s["median"], s["stdev"], s["p95"]), (0.25, 0.25, 0.0, 0.25))

    def test_window_bounds_median_but_not_mean(self):
        timings = Timings(enabled=True, window=3)
        for v in [100.0, 1.0, 2.0, 3.0]:
            timings.record("x.op", v)
        s = timings.summary()["x.op"]
        self.assertEqual(s["median"], 2.0)
        self.assertAlmostEqual(s["mean"], 26.5)
        self.assertEqual(s["max"], 100.0)

    def test_failures_are_counted_not_averaged_and_reraised(self):
        timings = Timings(enabled=True)
        with timings.measure("x.op"):
            pass
        with self.assertRaises(ValueError), timings.measure("x.op"):
            raise ValueError("boom")
        s = timings.summary()["x.op"]
        self.assertEqual((s["count"], s["errors"]), (1, 1))

    def test_only_failures_gives_empty_statistics(self):
        timings = Timings(enabled=True)
        with self.assertRaises(OSError), timings.measure("x.op"):
            raise OSError
        s = timings.summary()["x.op"]
        self.assertEqual((s["count"], s["errors"], s["mean"], s["median"]), (0, 1, None, None))
        self.assertIn("x.op", timings.format_summary())

    def test_disabled_records_nothing(self):
        timings = Timings(enabled=False)
        with timings.measure("x.op"):
            pass
        timings.record("y.op", 1.0)
        self.assertEqual(timings.summary(), {})

    def test_samples_file_gets_one_json_line_per_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "samples.jsonl")
            timings = Timings(enabled=True, samples_path=path)
            with timings.measure("imap.fetch", uid="7"):
                pass
            with self.assertRaises(RuntimeError), timings.measure("smtp.send"):
                raise RuntimeError
            timings.close()
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
        self.assertEqual([(r["metric"], r["ok"]) for r in rows], [("imap.fetch", True), ("smtp.send", False)])
        self.assertEqual(rows[0]["uid"], "7")
        self.assertEqual(rows[0]["unit"], "s")

    def test_summary_table_shows_durations_in_ms(self):
        timings = Timings(enabled=True)
        timings.record("imap.fetch", 0.25)
        timings.record("ollama.output_rate", 40.0, unit="tok/s")
        table = timings.format_summary()
        self.assertRegex(table, r"imap\.fetch\s+ms\s+1\s+0\s+250\.00")
        self.assertRegex(table, r"ollama\.output_rate\s+tok/s\s+1\s+0\s+40\.00")

    def test_maybe_report_respects_interval(self):
        timings = Timings(enabled=True)
        timings.record("x.op", 1.0)
        with self.assertLogs("spam-filter", level="INFO") as logs:
            timings.maybe_report(0)       # 0 = periodic reports off
            timings.last_report -= 10
            timings.maybe_report(5)
            timings.maybe_report(5)       # interval restarted, nothing logged
        self.assertEqual(len(logs.output), 1)
        self.assertIn("periodic", logs.output[0])


class FakeOllama(BaseHTTPRequestHandler):
    response = {}
    requests = []

    def do_POST(self):
        FakeOllama.requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        body = json.dumps(self.response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class OllamaTimingTests(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_records_request_and_server_breakdown(self):
        FakeOllama.response = {
            "message": {"content": '{"spam_probability": 0.9, "reason": "x"}'},
            "total_duration": 2_000_000_000, "load_duration": 100_000_000,
            "prompt_eval_count": 500, "prompt_eval_duration": 500_000_000,
            "eval_count": 40, "eval_duration": 1_000_000_000,
        }
        timings = Timings(enabled=True)
        result = OllamaClassifier(make_config(ollama_url=self.url), timings).classify(sample_email(), uid="1")
        self.assertTrue(result.is_spam)
        s = timings.summary()
        for name in ("ollama.classify", "ollama.request", "ollama.server_total", "ollama.load",
                     "ollama.prompt_eval", "ollama.eval"):
            self.assertEqual(s[name]["count"], 1, name)
        self.assertAlmostEqual(s["ollama.server_total"]["mean"], 2.0)
        self.assertEqual(s["ollama.prompt_tokens"]["mean"], 500)
        self.assertAlmostEqual(s["ollama.prompt_rate"]["mean"], 1000.0)
        self.assertAlmostEqual(s["ollama.output_rate"]["mean"], 40.0)

    def test_missing_server_fields_are_skipped(self):
        FakeOllama.response = {"message": {"content": '{"spam_probability": 0.1}'}, "eval_count": "bad"}
        timings = Timings(enabled=True)
        OllamaClassifier(make_config(ollama_url=self.url), timings).classify(sample_email())
        self.assertEqual(set(timings.summary()), {"ollama.request", "ollama.classify"})

    def test_invalid_model_output_fails_classify_but_not_request(self):
        FakeOllama.response = {"message": {"content": "not json"}}
        timings = Timings(enabled=True)
        with self.assertRaises(sfa.ClassificationError):
            OllamaClassifier(make_config(ollama_url=self.url), timings).classify(sample_email())
        s = timings.summary()
        self.assertEqual((s["ollama.request"]["count"], s["ollama.request"]["errors"]), (1, 0))
        self.assertEqual((s["ollama.classify"]["count"], s["ollama.classify"]["errors"]), (0, 1))

    def test_unreachable_server_counts_request_error(self):
        timings = Timings(enabled=True)
        with self.assertRaises(sfa.ClassificationError):
            OllamaClassifier(make_config(ollama_url="http://127.0.0.1:9"), timings).classify(sample_email())
        self.assertEqual(timings.summary()["ollama.request"]["errors"], 1)


class FakeSMTP:
    def __init__(self, *args, **kwargs):
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def starttls(self, context=None):
        pass

    def login(self, user, password):
        pass

    def sendmail(self, sender, recipients, message):
        self.sent.append((sender, recipients, message))


class FakeIMAP:
    search_result = b"11 12"
    uidvalidity = b"1"
    instances = []

    def __init__(self, *args, **kwargs):
        self.stored = []
        self.fetched = []
        self.kwargs = kwargs
        FakeIMAP.instances.append(self)

    def login(self, user, password):
        return "OK", [b""]

    def select(self, mailbox):
        return "OK", [b"2"]

    def response(self, code):
        return code, [self.uidvalidity]

    def uid(self, command, *args):
        if command == "SEARCH":
            return "OK", [self.search_result]
        if command == "FETCH":
            self.fetched.append(args[0])
            return "OK", [(b"1 (BODY[] {10}", sample_email()), b")"]
        if command == "STORE":
            self.stored.append(args[0])
            return "OK", [b""]
        raise AssertionError(command)

    def close(self):
        return "OK", [b""]

    def logout(self):
        return "BYE", [b""]


class SmtpAndImapTimingTests(unittest.TestCase):
    def test_smtp_steps_are_measured(self):
        timings = Timings(enabled=True)
        with mock.patch.object(sfa.smtplib, "SMTP", FakeSMTP):
            SmtpForwarder(make_config(), timings).forward(b"Subject: x\r\n\r\nbody\r\n",
                                                          Classification(0.1, False, "ok"), uid="3")
        self.assertEqual(set(timings.summary()),
                         {"smtp.forward", "smtp.connect", "smtp.starttls", "smtp.login", "smtp.send"})

    def test_smtp_without_tls_or_login_skips_those_steps(self):
        timings = Timings(enabled=True)
        with mock.patch.object(sfa.smtplib, "SMTP", FakeSMTP):
            SmtpForwarder(make_config(smtp_starttls=False, smtp_username=""), timings).forward(
                b"x", Classification(0.1, False, "ok"))
        self.assertEqual(set(timings.summary()), {"smtp.forward", "smtp.connect", "smtp.send"})

    def test_process_batch_measures_every_access(self):
        timings = Timings(enabled=True)
        classifier = mock.Mock()
        classifier.classify.return_value = Classification(0.8, True, "spam")
        with mock.patch.object(sfa.imaplib, "IMAP4_SSL", FakeIMAP), mock.patch.object(sfa.smtplib, "SMTP", FakeSMTP):
            processed, failed = sfa.process_batch(make_config(), classifier,
                                                  SmtpForwarder(make_config(), timings), timings)
        self.assertEqual((processed, failed), (2, 0))
        s = timings.summary()
        for name in ("imap.connect", "imap.login", "imap.select", "imap.search", "imap.logout"):
            self.assertEqual(s[name]["count"], 1, name)
        for name in ("imap.fetch", "imap.store", "smtp.forward", "smtp.send", "message.total"):
            self.assertEqual(s[name]["count"], 2, name)
        classifier.classify.assert_called_with(mock.ANY, uid="12")

    def test_failed_message_counts_as_error(self):
        timings = Timings(enabled=True)
        classifier = mock.Mock()
        classifier.classify.side_effect = sfa.ClassificationError("model down")
        with mock.patch.object(sfa.imaplib, "IMAP4_SSL", FakeIMAP), self.assertLogs("spam-filter", "ERROR"):
            processed, failed = sfa.process_batch(make_config(), classifier, SmtpForwarder(make_config(), timings), timings)
        self.assertEqual((processed, failed), (0, 2))
        self.assertEqual(timings.summary()["message.total"]["errors"], 2)
        self.assertNotIn("smtp.forward", timings.summary())

    def test_components_work_without_timings(self):
        classifier = mock.Mock()
        classifier.classify.return_value = Classification(0.1, False, "ok")
        with mock.patch.object(sfa.imaplib, "IMAP4_SSL", FakeIMAP), mock.patch.object(sfa.smtplib, "SMTP", FakeSMTP):
            self.assertEqual(sfa.process_batch(make_config(), classifier, SmtpForwarder(make_config())), (2, 0))


if __name__ == "__main__":
    unittest.main()
