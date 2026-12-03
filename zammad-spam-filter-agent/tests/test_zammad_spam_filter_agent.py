import unittest
from datetime import datetime, timedelta, timezone

from zammad_spam_filter_agent import (
    ClassificationError,
    html_to_text,
    parse_classification,
    spam_expired,
    ticket_to_prompt,
)


class ClassificationTests(unittest.TestCase):
    def test_threshold_and_probability(self):
        result = parse_classification('{"spam_probability": 0.75, "reason": "scam"}', 0.5)
        self.assertTrue(result.is_spam)
        self.assertEqual(result.probability, 0.75)
        self.assertEqual(result.reason, "scam")

    def test_rejects_invalid_model_values(self):
        for value in ["text", "[]", '{"spam_probability": true}', '{"spam_probability": 2}']:
            with self.subTest(value=value), self.assertRaises(ClassificationError):
                parse_classification(value, 0.5)


class TicketTextTests(unittest.TestCase):
    def test_uses_public_articles_and_excludes_internal_notes(self):
        ticket = {"title": "Printer failure"}
        articles = [
            {"body": "The office printer is offline", "internal": False},
            {"body": "Previous classification", "internal": True},
        ]
        text = ticket_to_prompt(ticket, articles, 10000)
        self.assertIn("Printer failure", text)
        self.assertIn("office printer", text)
        self.assertNotIn("Previous classification", text)

    def test_strips_html_scripts_and_styles(self):
        ticket = {"title": "Test"}
        articles = [{"body": "<script>bad</script><p>Visible text</p>", "content_type": "text/html"}]
        text = ticket_to_prompt(ticket, articles, 10000)
        self.assertIn("Visible text", text)
        self.assertNotIn("bad", text)
        self.assertEqual(html_to_text("<style>x</style><b>Hello</b>"), "Hello")


class RetentionTests(unittest.TestCase):
    def test_expiration_uses_updated_at(self):
        now = datetime(2026, 1, 8, tzinfo=timezone.utc)
        updated = (now - timedelta(days=8)).isoformat()
        self.assertTrue(spam_expired({"updated_at": updated}, 604800, now))

    def test_recent_and_invalid_tickets_fail_closed(self):
        now = datetime.now(timezone.utc)
        self.assertFalse(spam_expired({"updated_at": now.isoformat()}, 60, now))
        self.assertFalse(spam_expired({}, 0, now))
        self.assertFalse(spam_expired({"updated_at": "invalid"}, 0, now))


if __name__ == "__main__":
    unittest.main()
