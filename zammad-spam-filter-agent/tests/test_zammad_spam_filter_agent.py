import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from zammad_spam_filter_agent import (
    ClassificationError,
    PROMPT_TEMPLATE,
    Config,
    ZammadClient,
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


class PromptTemplateTests(unittest.TestCase):
    def test_format_keeps_json_example_and_inserts_ticket_with_braces(self):
        # Regression: unescaped JSON braces made format() raise KeyError.
        prompt = PROMPT_TEMPLATE.format(ticket='Ticket title: {"x": 1} {ticket}')
        self.assertIn('{"spam_probability": 0.0, "reason": "brief explanation"}', prompt)
        self.assertIn('Ticket title: {"x": 1} {ticket}', prompt)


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


class FakeZammad(ZammadClient):
    # Serves fixed /tickets pages instead of performing HTTP requests.
    def __init__(self, pages, max_pages=50):
        env = {"ZAMMAD_URL": "https://z.example", "ZAMMAD_TOKEN": "t", "ZAMMAD_MAX_SCAN_PAGES": str(max_pages)}
        with mock.patch.dict(os.environ, env):
            super().__init__(Config.from_env())
        self.pages = pages
        self.requested = []

    def list_tickets(self, page):
        self.requested.append(page)
        return self.pages[page - 1] if page <= len(self.pages) else []


class GroupScanTests(unittest.TestCase):
    def test_filters_by_group_across_pages_until_empty_page(self):
        # A short first page must not end the scan; only the empty third page does.
        client = FakeZammad([[{"id": 1, "group_id": 1}, {"id": 2, "group_id": 2}], [{"id": 3, "group_id": 1}]])
        tickets = client.group_tickets(1, 10, frozenset({1, 2}))
        self.assertEqual([t["id"] for t in tickets], [1, 3])
        self.assertEqual(client.requested, [1, 2, 3])

    def test_stops_at_batch_limit_and_skips_malformed_and_duplicates(self):
        pages = [[{"id": 1, "group_id": 1}, {"id": "x", "group_id": 1}, {"id": 4}], [{"id": 1, "group_id": 1}, {"id": 5, "group_id": 1}], [{"id": 6, "group_id": 1}]]
        client = FakeZammad(pages)
        tickets = client.group_tickets(1, 2, frozenset({1}))
        self.assertEqual([t["id"] for t in tickets], [1, 5])
        self.assertEqual(client.requested, [1, 2])

    def test_warns_once_per_unexpected_group_and_respects_page_cap(self):
        client = FakeZammad([[{"id": 1, "group_id": 9}], [{"id": 2, "group_id": 9}], [{"id": 3, "group_id": 1}]], max_pages=2)
        with self.assertLogs("zammad-spam-filter", "WARNING") as logs:
            self.assertEqual(client.group_tickets(1, 10, frozenset({1})), [])
        self.assertEqual(sum("group 9" in line for line in logs.output), 1)
        self.assertTrue(any("ZAMMAD_MAX_SCAN_PAGES" in line for line in logs.output))
        self.assertEqual(client.requested, [1, 2])


if __name__ == "__main__":
    unittest.main()
