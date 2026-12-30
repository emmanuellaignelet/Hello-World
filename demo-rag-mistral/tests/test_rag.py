import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from rag import Chunk, MiniRAG


class RetrieveTests(unittest.TestCase):
    def test_rejects_invalid_top_k_before_embedding(self) -> None:
        rag = MiniRAG.__new__(MiniRAG)
        rag.chunks = [Chunk(doc="doc.md", chunk_id=0, text="Contenu")]
        rag.vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)
        rag.embed = Mock()

        with self.assertRaisesRegex(ValueError, "top_k"):
            rag.retrieve("Question", top_k=0)

        rag.embed.assert_not_called()


class AnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rag = MiniRAG.__new__(MiniRAG)
        self.rag.chat_model = "test-model"
        self.rag.retrieve = Mock(side_effect=AssertionError("retrieve ne doit pas être appelé"))
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Réponse ancrée"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )
        self.rag.client = SimpleNamespace(
            chat=SimpleNamespace(complete=Mock(return_value=response))
        )

    def test_uses_provided_hits_and_applies_top_k(self) -> None:
        hits = [
            (Chunk(doc="a.md", chunk_id=0, text="Alpha"), 0.9),
            (Chunk(doc="b.md", chunk_id=0, text="Beta"), 0.8),
        ]

        result = self.rag.answer("Question", top_k=1, hits=hits)

        self.rag.retrieve.assert_not_called()
        self.assertEqual(result["sources"], ["a.md"])
        self.assertEqual(len(result["retrieved"]), 1)
        content = self.rag.client.chat.complete.call_args.kwargs["messages"][1]["content"]
        self.assertIn("Alpha", content)
        self.assertNotIn("Beta", content)

    def test_rejects_invalid_top_k_with_provided_hits(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_k"):
            self.rag.answer("Question", top_k=0, hits=[])

        self.rag.client.chat.complete.assert_not_called()


if __name__ == "__main__":
    unittest.main()
