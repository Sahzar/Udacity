import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lib.udaplay import UdaPlayAgent, build_game_collection
from lib.vector_db import VectorStoreManager


GAME = {
    "Name": "Grand Theft Auto: San Andreas",
    "Platform": "PlayStation 2",
    "Genre": "Action-adventure",
    "Publisher": "Rockstar Games",
    "Description": "An open-world game set in San Andreas.",
    "YearOfRelease": 2004,
    "source_file": "002.json",
}


class FakeCollection:
    def __init__(self, distance=0.1):
        self.queries = []
        self.distance = distance

    def query(self, query_texts, n_results):
        self.queries.extend(query_texts)
        document = (
            "Grand Theft Auto: San Andreas (2004). Platform: PlayStation 2. "
            "Publisher: Rockstar Games."
        )
        return {
            "ids": [["002"]],
            "documents": [[document]],
            "distances": [[self.distance]],
            "metadatas": [[GAME]],
        }


class FakeTavily:
    def __init__(self):
        self.queries = []

    def search(self, query, search_depth, max_results):
        self.queries.append(query)
        return {
            "results": [
                {
                    "title": "Rockstar Games Newswire",
                    "url": "https://www.rockstargames.com/newswire",
                    "content": "Official announcements from Rockstar Games.",
                }
            ]
        }


class FakeOpenAI:
    def __init__(self, include_inline_citations=True):
        self.messages = []
        self.include_inline_citations = include_inline_citations

    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, model, messages, response_format):
        self.messages.append(messages)
        user_content = messages[-1]["content"]
        source_id = "S1" if '"source_id": "S1"' in user_content else None
        is_web = "rockstargames.com" in user_content
        citations = [source_id] if source_id else []
        answer = (
            "Rockstar Games is working on projects announced on its Newswire"
            if is_web
            else "Rockstar Games published Grand Theft Auto: San Andreas"
        )
        if source_id and self.include_inline_citations:
            answer += " [S1]"
        response = {
            "answer": answer,
            "confidence": "high" if source_id else "low",
            "citation_ids": citations,
        }
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(response))
                )
            ]
        )


class FakeIndexedCollection:
    def __init__(self):
        self.upserts = []

    def upsert(self, documents):
        self.upserts.append(documents)

    def count(self):
        return len(self.upserts[-1]) if self.upserts else 0


class UdaPlayAgentTests(unittest.TestCase):
    def setUp(self):
        self.collection = FakeCollection()
        self.openai = FakeOpenAI()
        self.tavily = FakeTavily()
        self.agent = UdaPlayAgent(
            vector_store=self.collection,
            openai_client=self.openai,
            tavily_client=self.tavily,
        )

    def test_explicit_game_question_uses_local_record(self):
        report = self.agent.ask("Who published GTA San Andreas?")

        self.assertFalse(report.used_web_search)
        self.assertEqual(report.sources[0].source, "games/002.json")
        self.assertEqual(self.tavily.queries, [])
        self.assertEqual(report.confidence, "high")

    def test_current_information_uses_web_search_even_if_local_match_exists(self):
        report = self.agent.ask("What is Rockstar Games working on right now?")

        self.assertTrue(report.used_web_search)
        self.assertEqual(len(self.tavily.queries), 1)
        self.assertEqual(
            report.sources[0].url,
            "https://www.rockstargames.com/newswire",
        )

    def test_exact_game_titles_support_local_answers(self):
        examples = (
            ("Who published Grand Theft Auto: San Andreas?", "Grand Theft Auto: San Andreas"),
            ("When was Pokémon Gold and Silver released?", "Pokémon Gold and Silver"),
            ("What platform was Super Mario 64 launched on?", "Super Mario 64"),
        )
        for question, title in examples:
            with self.subTest(title=title):
                assessment = self.agent.evaluate_retrieval(
                    question,
                    [{"metadata": {"Name": title}, "distance": 0.5}],
                )
                self.assertTrue(assessment.useful)
                self.assertEqual(assessment.matched_game, title)

    def test_description_match_can_answer_implicit_game_question(self):
        assessment = self.agent.evaluate_retrieval(
            "Which one was the first 3D platformer Mario game?",
            [
                {
                    "metadata": {
                        "Name": "Super Mario 64",
                        "Platform": "Nintendo 64",
                        "Genre": "Platformer",
                        "Description": (
                            "A groundbreaking 3D platformer featuring Mario."
                        ),
                    },
                    "document": (
                        "Super Mario 64 (1996). Platform: Nintendo 64. "
                        "Genre: Platformer. A groundbreaking 3D platformer "
                        "featuring Mario."
                    ),
                    "distance": 0.3,
                }
            ],
        )

        self.assertTrue(assessment.useful)
        self.assertEqual(assessment.matched_game, "Super Mario 64")

    def test_low_confidence_match_falls_back_to_web(self):
        self.agent.vector_store = FakeCollection(distance=2.0)

        report = self.agent.ask("Who published GTA San Andreas?")

        self.assertTrue(report.used_web_search)
        self.assertEqual(len(self.tavily.queries), 1)

    def test_conversation_history_is_scoped_to_session(self):
        self.agent.ask("Who published GTA San Andreas?", session_id="research")
        self.agent.ask("What platform was it on?", session_id="research")

        self.assertIn("Who published GTA San Andreas?", self.collection.queries[-1])
        self.assertEqual(len(self.agent.sessions["research"]), 4)
        self.assertNotIn("research", self.agent.sessions.get("other", []))

    def test_report_contains_source_citation_in_markdown(self):
        report = self.agent.ask("Who published GTA San Andreas?")

        self.assertIn("[S1]", report.answer)
        self.assertIn("games/002.json", report.to_markdown())
        self.assertEqual(report.to_dict()["confidence"], "high")

    def test_report_adds_inline_citation_when_model_omits_it(self):
        self.agent.openai_client = FakeOpenAI(include_inline_citations=False)

        report = self.agent.ask("Who published GTA San Andreas?")

        self.assertIn("[S1]", report.answer)
        self.assertIn("[S1]", report.to_markdown())

    def test_build_index_upserts_all_fifteen_game_records(self):
        collection = FakeIndexedCollection()
        embedding_arguments = []
        manager_arguments = []
        embedding_fn = object()

        class FakeVectorStoreManager:
            def __init__(self, **kwargs):
                manager_arguments.append(kwargs)

            def get_or_create_store(self, name):
                return collection

        with tempfile.TemporaryDirectory() as persist_dir:
            with patch.dict(os.environ, {
                "OPENAI_API_KEY": "test-key",
                "OPENAI_BASE_URL": "https://openai.vocareum.com/v1",
            }), patch(
                "chromadb.utils.embedding_functions.OpenAIEmbeddingFunction",
                side_effect=lambda **kwargs: (
                    embedding_arguments.append(kwargs),
                    embedding_fn,
                )[1],
            ), patch(
                "lib.udaplay.VectorStoreManager",
                FakeVectorStoreManager,
            ):
                indexed = build_game_collection(persist_dir=persist_dir)

        self.assertIs(indexed, collection)
        self.assertEqual(collection.count(), 15)
        self.assertEqual(
            manager_arguments,
            [
                {
                    "persist_path": str(persist_dir),
                    "api_base": "https://openai.vocareum.com/v1",
                    "embedding_function": embedding_fn,
                    "space": "l2",
                }
            ],
        )
        self.assertEqual(
            embedding_arguments,
            [
                {
                    "api_key_env_var": "OPENAI_API_KEY",
                    "api_base": "https://openai.vocareum.com/v1",
                }
            ],
        )
        records = collection.upserts[-1]
        self.assertEqual(records[1].id, "002")
        self.assertEqual(records[5].metadata["Name"], "Pokémon Gold and Silver")

    def test_vector_store_manager_reuses_named_collection(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            manager = VectorStoreManager()
            store = manager.get_or_create_store("udaplay-test")
            reopened_store = manager.get_store("udaplay-test")
            missing_store = manager.get_store("not-a-collection")

        self.assertEqual(store.count(), 0)
        self.assertIsNotNone(reopened_store)
        self.assertIsNone(missing_store)


if __name__ == "__main__":
    unittest.main()
