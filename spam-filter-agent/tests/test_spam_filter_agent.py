import json
import unittest
from email.message import EmailMessage

from spam_filter_agent import (
    Classification,
    ClassificationError,
    email_to_prompt,
    forwarded_message,
    html_to_text,
    parse_classification,
)


class ClassificationTests(unittest.TestCase):
    def test_parses_probability_and_threshold(self):
        result = parse_classification('{"spam_probability": 0.72, "reason": "bulk offer"}', 0.5)
        self.assertEqual(result.probability, 0.72)
        self.assertTrue(result.is_spam)
        self.assertEqual(result.reason, "bulk offer")

    def test_rejects_non_json_and_bad_probabilities(self):
        invalid = [
            "not json",
            "[]",
            '{"spam_probability": true}',
            '{"spam_probability": "0.8"}',
            '{"spam_probability": 1.1}',
            '{"spam_probability": -0.1}',
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ClassificationError):
                parse_classification(value, 0.5)


class MessageTests(unittest.TestCase):
    def test_extracts_headers_and_plain_text(self):
        message = EmailMessage()
        message["From"] = "sender@example.com"
        message["To"] = "recipient@example.com"
        message["Subject"] = "Project update"
        message.set_content("The report is ready.")
        text = email_to_prompt(message.as_bytes(), 10000)
        self.assertIn("Subject: Project update", text)
        self.assertIn("The report is ready.", text)

    def test_falls_back_to_html(self):
        message = EmailMessage()
        message["From"] = "sender@example.com"
        message["Subject"] = "Hello"
        message.add_alternative("<style>x</style><p>Hello <b>world</b></p>", subtype="html")
        text = email_to_prompt(message.as_bytes(), 10000)
        self.assertIn("Hello world", " ".join(text.split()))

    def test_html_ignores_scripts_and_styles(self):
        self.assertEqual(html_to_text("<script>bad</script><style>x</style><p>Good</p>"), "Good")

    def test_forwarding_adds_probability_and_preserves_original(self):
        original = b"From: sender@example.com\r\nSubject: Test\r\n\r\nBody\r\n"
        result = Classification(0.123456, False, "Looks legitimate")
        forwarded = forwarded_message(original, result, "test-model")
        self.assertTrue(forwarded.endswith(original))
        self.assertIn(b"X-Spam-Probability: 0.123456\r\n", forwarded)
        self.assertIn(b"X-Spam-Probability-Percent: 12.35%\r\n", forwarded)
        self.assertIn(b"X-Spam-Status: No\r\n", forwarded)


if __name__ == "__main__":
    unittest.main()
