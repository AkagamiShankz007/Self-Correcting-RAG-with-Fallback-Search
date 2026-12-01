import unittest
from pathlib import Path
from unittest.mock import Mock

from crag.documents import Passage, load_uploads
from crag.evaluation import read_cases, run_cases
from crag.pipeline import ABSTENTION, CorrectiveRAG, retrieval_query, short_web_fact


LOCAL = Passage("The club meets in Room 204.", "club.txt")
OFF_TOPIC = Passage("The library closes at six.", "other.txt")
WEB = Passage("Neil Armstrong first walked on the Moon.", "NASA", "https://www.nasa.gov/")


def model(instruction, payload):
    passages = payload["evidence"]
    texts = " ".join(item["text"] for item in passages)
    if "Score this passage" in instruction:
        return "0" if "library" in texts else "2"
    if "Return YES" in instruction:
        question = payload["question"]
        enough = ("room" not in question or "204" in texts) and (
            "Moon" not in question or "Armstrong" in texts)
        return "YES" if enough else "NO"
    if "Rewrite" in instruction:
        return "first Moon walker"
    return texts or "Unknown"


class PipelineTests(unittest.TestCase):
    def test_archive_and_event_year_are_cited_separately(self):
        archive = Passage("The 1999 archive places Pluto beyond Neptune.", "archive.txt")
        article = Passage("Pluto was reclassified as a dwarf planet in 2006.", "Pluto", "https://example.org/pluto")
        search = Mock(return_value=[article])
        pipeline = CorrectiveRAG(lambda _: [archive], model, search)
        result = pipeline.answer("Which planet is Pluto beyond according to the archive and in what year was Pluto reclassified as a dwarf planet?")
        self.assertEqual(result.sources, [archive, article])
        self.assertIn("Neptune", result.text)
        self.assertIn("2006 [2]", result.text)
        search.assert_called_once_with("in what year was Pluto reclassified as a dwarf planet?")

    def test_rewrite_rejects_sql_and_invented_dates(self):
        q = "how many planets are there in solar system"
        for bad in ('SELECT * FROM solar_system WHERE type = "planet"', 'planet count in 2045'):
            query = retrieval_query(q, bad)
            self.assertNotEqual(query, bad)
            self.assertIn("solar system", query)

    def test_short_facts_come_from_the_returned_article(self):
        for question, title, excerpt, expected in (
            ("How many planets are there in the Solar System?", "Solar System",
             "The Solar System has eight planets.", "Eight planets."),
            ("How is Pluto classified today?", "Pluto",
             "Pluto is a dwarf planet in the Kuiper belt.", "Pluto is a dwarf planet."),
            ("On what date did Neil Armstrong first set foot on the Moon?", "Moon",
             "Neil Armstrong set foot on the Moon at 02:56 UTC on July 21, 1969.", "02:56 UTC on July 21, 1969."),
            ("Who was the first person to walk on the Moon?", "Spaceflight",
             "Neil Armstrong became the first person to walk on the Moon.", "Neil Armstrong."),
        ):
            with self.subTest(question=question):
                page = Passage(excerpt, title, "https://example.org/test")
                self.assertEqual(short_web_fact(question, [page]), (expected + " [1]", [page]))

    def test_rewrite_removes_echoed_request_metadata(self):
        question = "Who was the first person to walk on the Moon?"
        response = '{"query": "Who was the first person to walk on the Moon?", "date": "2026-11-19"}'
        self.assertEqual(retrieval_query(question, response), "first person walk Moon")

    def test_local_answer_skips_search(self):
        def unexpected_search(query):
            self.fail("Local answer should not search")
        result = CorrectiveRAG(lambda _: [LOCAL], model, unexpected_search).answer("Which room?")
        self.assertEqual(result.route, "local")
        self.assertFalse(result.web_searched)

    def test_demo_schedule_is_cited_with_or_without_other_documents(self):
        demo = Path(__file__).resolve().parents[1] / "examples" / "demo_document.txt"
        other_documents = sorted((demo.parent / "sample-pack" / "documents").iterdir())
        passages = load_uploads([(path.name, path.read_bytes()) for path in [*other_documents, demo]])
        self.assertEqual(len(passages), 4)

        chat, search = Mock(), Mock()
        for retrieved in ([passages[-1]], passages):
            pipeline = CorrectiveRAG(lambda _: retrieved, chat, search)
            for question, expected in (
                ("When does the astronomy club meet?", "every Friday at 4 p.m."),
                ("Where does the astronomy club meet?", "Room 204"),
            ):
                with self.subTest(passage_count=len(retrieved), question=question):
                    result = pipeline.answer(question)
                    self.assertEqual(result.route, "local")
                    self.assertFalse(result.web_searched)
                    self.assertEqual(result.sources, [passages[-1]])
                    self.assertIn(expected, result.text)
                    self.assertTrue(result.text.endswith("[1]"))
        chat.assert_not_called()
        search.assert_not_called()

    def test_sample_pack_schedule_uses_club_heading_and_cites_handbook(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        documents = sorted((examples / "sample-pack" / "documents").iterdir())
        passages = load_uploads([(path.name, path.read_bytes()) for path in documents])

        chat, search = Mock(), Mock()
        pipeline = CorrectiveRAG(lambda _: passages, chat, search)
        for question, expected in (
            ("When does the astronomy club meet?", "Fridays at 4:00 p.m."),
            ("What day and time does the Northbridge Astronomy Club meet each week?", "Fridays at 4:00 p.m."),
            ("Where does the Northbridge Astronomy Club meet?", "Room 204 of the Orion Building"),
            ("where is the meeting", "Room 204 of the Orion Building"),
            ("where is the astronomy club meeting", "Room 204 of the Orion Building"),
        ):
            with self.subTest(question=question):
                result = pipeline.answer(question)
                self.assertEqual(result.route, "local")
                self.assertFalse(result.web_searched)
                self.assertEqual([source.source for source in result.sources], ["club_handbook.txt"])
                self.assertIn(expected, result.text)
                self.assertTrue(result.text.endswith("[1]"))
        chat.assert_not_called()
        search.assert_not_called()

    def test_meeting_follow_up_uses_previous_group_when_several_clubs_meet(self):
        astronomy = Passage("The astronomy club meets every Friday in Room 204.", "astronomy.txt")
        chess = Passage("The chess club meets every Thursday in Room 102.", "chess.txt")
        retrieve, chat, search = Mock(return_value=[chess, astronomy]), Mock(), Mock()
        pipeline = CorrectiveRAG(retrieve, chat, search)

        ambiguous = pipeline.answer("where is the meeting")
        self.assertEqual(ambiguous.route, "clarification")
        self.assertIn("Which meeting", ambiguous.text)

        previous = pipeline.answer("When does the astronomy club meet?")
        result = pipeline.answer("where is the meeting", previous_answer=previous)
        self.assertEqual(result.text, "Room 204. [1]")
        self.assertEqual(result.sources, [astronomy])
        self.assertFalse(result.web_searched)
        retrieve.assert_called_with("where does the astronomy club meet?")

        retrieve.return_value = [chess]
        unresolved = pipeline.answer("where is the meeting", previous_answer=previous)
        self.assertEqual(unresolved.text, ABSTENTION)
        self.assertFalse(unresolved.web_searched)
        chat.assert_not_called()
        search.assert_not_called()

    def test_schedule_check_defers_when_local_evidence_is_ambiguous(self):
        schedule = Passage("The astronomy club meets every Friday at 4 p.m. in Room 204.", "club.txt")
        canceled = Passage(schedule.text + "\nFriday meetings are canceled until further notice.", "club.txt")
        update = Passage("The astronomy club has canceled its meetings until further notice.", "update.txt")
        revised = Passage("The astronomy club meets every Monday at 5 p.m.", "revision.txt")
        other_clubs = [Passage(f"{campus} Astronomy Club\nWeekly meetings take place on Fridays.", f"{campus}.txt")
                       for campus in ("Northbridge", "Southbridge")]

        def incomplete_model(instruction, payload):
            return "1" if "Score this passage" in instruction else "NO"

        for question, passages in (
            ("When does the astronomy club meet?", [canceled]),
            ("When does the astronomy club meet?", [schedule, update]),
            ("When does the astronomy club meet?", [schedule, revised]),
            ("When does the astronomy club meet?", other_clubs),
            ("What day and time does the Northbridge Astronomy Club meet each week?", other_clubs),
            ("When does the robotics club meet?", [schedule]),
            ("When does the astronomy club meet this week?", [schedule]),
        ):
            with self.subTest(question=question, passages=passages):
                result = CorrectiveRAG(lambda _: passages, incomplete_model, lambda _: []).answer(question)
                self.assertEqual(result.text, ABSTENTION)
                self.assertTrue(result.web_searched)

    def test_retry_can_recover_local_answer(self):
        def retrieve(query):
            return [OFF_TOPIC] if query == "Which room?" else [LOCAL]
        result = CorrectiveRAG(retrieve, model, lambda _: []).answer("Which room?")
        self.assertEqual(result.route, "local_retry")
        self.assertFalse(result.web_searched)

    def test_partial_context_combines_sources(self):
        result = CorrectiveRAG(lambda _: [LOCAL], model, lambda _: [WEB]).answer(
            "Which room and who walked on the Moon?")
        self.assertEqual(result.route, "web")
        self.assertEqual(result.sources, [LOCAL, WEB])
        self.assertTrue(result.web_searched)

    def test_off_topic_retries_then_searches_rewritten_query(self):
        queries = []
        def search(query):
            queries.append(query)
            return [WEB]
        result = CorrectiveRAG(lambda _: [OFF_TOPIC], model, search).answer("Who walked on the Moon?")
        self.assertEqual(queries, ["first Moon walker"])
        self.assertEqual(result.sources, [WEB])

    def test_original_question_recovers_empty_rewritten_search(self):
        question = "Who walked on the Moon?"
        queries = []
        def search(query):
            queries.append(query)
            return [WEB] if query == question else []
        result = CorrectiveRAG(lambda _: [], model, search).answer(question)
        self.assertEqual(queries, ["first Moon walker", question])
        self.assertEqual(result.sources, [WEB])
        self.assertEqual(result.route, "web")

    def test_empty_irrelevant_and_failed_search_abstain(self):
        def failed_search(query):
            raise RuntimeError("Search unavailable")
        for search in (lambda _: [], lambda _: [OFF_TOPIC], failed_search):
            with self.subTest(search=search):
                result = CorrectiveRAG(lambda _: [], model, search).answer("Who walked on the Moon?")
                self.assertTrue(result.web_searched)
                self.assertEqual(result.text, ABSTENTION)

    def test_paired_evaluation_excludes_reference_from_prompts(self):
        pipeline = CorrectiveRAG(lambda _: [LOCAL], model, lambda _: [WEB])
        rows = run_cases(pipeline, read_cases(b"question,reference\nWho walked on the Moon?,TEST REFERENCE\n"))
        self.assertIn("204", rows[0]["baseline"])
        self.assertIn("Armstrong", rows[0]["crag"])
        self.assertNotIn("TEST REFERENCE", rows[0]["crag"])


class DocumentTests(unittest.TestCase):
    def test_chunks_keep_source_and_text(self):
        text = "A useful paragraph. " * 250 + "The end."
        passages = load_uploads([("notes.txt", text.encode())])
        self.assertGreater(len(passages), 1)
        self.assertTrue(all(p.source == "notes.txt" and len(p.text) <= 1000 for p in passages))
        self.assertTrue(passages[-1].text.endswith("The end."))

    def test_empty_and_unsupported_uploads_fail(self):
        for uploads in ([], [("empty.md", b" ")], [("wrong.exe", b"text")]):
            with self.subTest(uploads=uploads), self.assertRaises(ValueError):
                load_uploads(uploads)


if __name__ == "__main__":
    unittest.main()
