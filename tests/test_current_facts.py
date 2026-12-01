import io
import json
import unittest
from datetime import date, timedelta
from unittest.mock import patch

from crag.current_facts import lookup


class CurrentFactTests(unittest.TestCase):
    @patch("crag.current_facts.urlopen")
    def test_dollar_to_rupees_uses_rate_and_date(self, fetch):
        day = date.today().isoformat()
        data = {"base": "USD", "date": day, "rates": {"INR": 81.25}}
        fetch.return_value = io.BytesIO(json.dumps(data).encode())
        result = lookup("2 dollars is how much rupees")
        self.assertIn("162.50 INR", result.text)
        self.assertIn(day, result.text)
        self.assertIn("base=USD&symbols=INR", result.url)

    @patch("crag.current_facts.urlopen")
    def test_stale_rate_is_rejected(self, fetch):
        day = (date.today() - timedelta(days=10)).isoformat()
        data = {"base": "USD", "date": day, "rates": {"INR": 81}}
        fetch.return_value = io.BytesIO(json.dumps(data).encode())
        with self.assertRaisesRegex(RuntimeError, "recent"):
            lookup("1 dollar is how much rupees")

    @patch("crag.current_facts.urlopen")
    def test_officeholder_comes_from_profile(self, fetch):
        fetch.return_value = io.BytesIO(b"<p>Shri Example Name was sworn-in as India's Prime Minister.</p>")
        self.assertEqual(lookup("who is the prime minister of india").text,
                         "Example Name is the Prime Minister of India.")
        self.assertIsNone(lookup("who was the prime minister of india in 1999"))
