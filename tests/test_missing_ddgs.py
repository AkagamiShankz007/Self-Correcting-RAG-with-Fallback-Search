import io
import sys
import unittest
from unittest.mock import Mock, patch

from crag.backends import search_web
from crag.pipeline import CorrectiveRAG


class MissingSearchClientTests(unittest.TestCase):
    @patch("crag.current_facts.urlopen")
    def test_two_questions_route_and_cite_independently(self, fetch):
        from crag.documents import Passage
        handbook = Passage("Northbridge Astronomy Club\nWeekly meetings take place on Fridays at 4:00 p.m. in Room 204.", "club_handbook.txt")
        fetch.return_value = io.BytesIO(b"Shri Example Name was sworn-in as India's Prime Minister.")
        retrieve = Mock(return_value=[handbook])
        unused = Mock(side_effect=AssertionError("Unexpected generic model or search call"))
        answer = CorrectiveRAG(retrieve, unused, unused).answer(
            "when does club meet? who is the prime minister of India?")
        retrieve.assert_called_once_with("when does club meet?")
        self.assertIn("Fridays at 4:00 p.m. in Room 204. [1]", answer.text)
        self.assertIn("Example Name is the Prime Minister of India. [2]", answer.text)
        self.assertEqual(answer.sources[0], handbook)
        self.assertIn("pmindia.gov.in", answer.sources[1].url)

    @patch.dict(sys.modules, {"ddgs": None})
    @patch("crag.backends.wikipedia_data")
    def test_wikipedia_still_returns_citable_evidence(self, wikipedia):
        wikipedia.return_value = [{"title": "Example", "pageid": 42, "extract": "An example passage."}]
        hits = search_web("example")
        self.assertEqual(hits[0].text, "An example passage.")
        self.assertTrue(hits[0].url.endswith("curid=42"))

    @patch.dict(sys.modules, {"ddgs": None})
    @patch("crag.current_facts.urlopen")
    def test_misspelled_question_uses_official_profile(self, fetch):
        fetch.return_value = io.BytesIO(b"Shri Example Name was sworn-in as India's Prime Minister.")
        unused = Mock(side_effect=AssertionError("Unexpected generic retrieval"))
        result = CorrectiveRAG(unused, unused, search_web).answer("who is prime misister of india")
        self.assertEqual(result.route, "web")
        self.assertIn("Example Name", result.text)
        self.assertIn("pmindia.gov.in", result.sources[0].url)
