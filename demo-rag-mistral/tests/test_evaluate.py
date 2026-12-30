import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from evaluate import _mrr_at, run_evaluation, write_reports
from rag import Chunk


class MrrTests(unittest.TestCase):
    def test_mrr_at_k_excludes_ranks_beyond_k_and_missing_documents(self) -> None:
        details = [
            {"relevant_doc_rank": 1},
            {"relevant_doc_rank": 2},
            {"relevant_doc_rank": 6},
            {"relevant_doc_rank": None},
        ]

        self.assertEqual(_mrr_at(details, k=5), 0.375)
        self.assertEqual(_mrr_at([{"relevant_doc_rank": 6}], k=5), 0.0)
        self.assertEqual(_mrr_at([], k=5), 0.0)


class EvaluationTests(unittest.TestCase):
    def test_reuses_retrieval_and_supports_custom_paths(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            golden_set_path = root / "custom_golden.json"
            golden_set_path.write_text(
                json.dumps(
                    {
                        "questions": [
                            {
                                "id": "Q1",
                                "question": "Question test",
                                "reference_answer": "Réponse test",
                                "relevant_doc": "doc.md",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            hits = [(Chunk(doc="doc.md", chunk_id=0, text="Contenu test"), 0.9)]
            judge_response = SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"faithfulness": 5, "correctness": 5, "justification": "Test"}'
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
            )
            rag = SimpleNamespace(
                chat_model="test-chat",
                embed_model="test-embed",
                embed_tokens=0,
                chunks=[],
                retrieve=Mock(return_value=hits),
                answer=Mock(
                    return_value={
                        "answer": "Réponse test",
                        "sources": ["doc.md"],
                        "retrieved": [
                            {"doc": "doc.md", "chunk_id": 0, "score": 0.9, "text": "Contenu test"}
                        ],
                        "latency_s": 0.1,
                        "prompt_tokens": 30,
                        "completion_tokens": 15,
                    }
                ),
                client=SimpleNamespace(
                    chat=SimpleNamespace(complete=Mock(return_value=judge_response))
                ),
            )

            result = run_evaluation(rag, golden_set_path=golden_set_path)

            rag.retrieve.assert_called_once_with("Question test", top_k=5)
            self.assertIs(rag.answer.call_args.kwargs["hits"], hits)
            self.assertEqual(rag.answer.call_args.kwargs["top_k"], 4)

            results_dir = root / "custom_results"
            write_reports(result, results_dir=results_dir)
            self.assertTrue((results_dir / "metrics.json").is_file())
            self.assertTrue((results_dir / "eval_details.json").is_file())
            self.assertTrue((results_dir / "quality_report.md").is_file())


if __name__ == "__main__":
    unittest.main()
