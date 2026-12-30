import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np

from rag import Chunk, MiniRAG


class DocumentTests(unittest.TestCase):
    def test_loads_markdown_and_word_documents(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            (root / "notes.md").write_text("Note Markdown", encoding="utf-8")
            document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Premier paragraphe</w:t></w:r></w:p>
    <w:p><w:r><w:t>Deuxième paragraphe</w:t></w:r></w:p>
  </w:body>
</w:document>"""
            with ZipFile(root / "cv.docx", "w") as archive:
                archive.writestr("word/document.xml", document_xml)
            rag = MiniRAG.__new__(MiniRAG)

            file_count = rag.load_documents(root)

            self.assertEqual(file_count, 2)
            self.assertEqual({chunk.doc for chunk in rag.chunks}, {"cv.docx", "notes.md"})
            word_text = next(chunk.text for chunk in rag.chunks if chunk.doc == "cv.docx")
            self.assertIn("Premier paragraphe", word_text)
            self.assertIn("Deuxième paragraphe", word_text)

    def test_rejects_invalid_word_document(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            (root / "invalid.docx").write_bytes("not a Word file".encode())
            rag = MiniRAG.__new__(MiniRAG)

            with self.assertRaisesRegex(ValueError, "Word invalide"):
                rag.load_documents(root)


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
