"""CLI de la démo RAG Mistral.

Usage :
    python demo.py index                 # construit l'index des documents
    python demo.py ask "Votre question"  # pose une question au RAG
    python demo.py chat                  # boucle interactive
    python demo.py eval                  # lance l'évaluation qualité complète

Prérequis : variable d'environnement MISTRAL_API_KEY.
Optionnels : MISTRAL_CHAT_MODEL (défaut : mistral-small-latest).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag import DATA_DIR, MiniRAG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index", help="Construit l'index des documents (sans cache)")
    ask = sub.add_parser("ask", help="Pose une question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=4)
    sub.add_parser("chat", help="Boucle interactive de questions-réponses")
    evaluation = sub.add_parser("eval", help="Lance l'évaluation qualité et écrit les rapports")
    evaluation.add_argument("--judge-model", default=None, help="Modèle utilisé comme juge (défaut : modèle de chat)")
    evaluation.add_argument("--golden-set", type=Path, default=None, help="Jeu de questions/références JSON personnalisé")
    evaluation.add_argument("--results-dir", type=Path, default=None, help="Répertoire de sortie des rapports")
    for name in ("index", "ask", "chat", "eval"):
        sub.choices[name].add_argument(
            "--data-dir", type=Path, default=DATA_DIR, help="Dossier contenant les documents Markdown"
        )
    for name in ("ask", "chat", "eval"):
        sub.choices[name].add_argument("--no-cache", action="store_true", help="Ré-indexe les documents")
    args = parser.parse_args()

    rag = MiniRAG()
    if args.command == "index":
        rag.build_index(data_dir=args.data_dir, use_cache=False)
        print(f"Index construit : {len(rag.chunks)} extraits.")
        return

    rag.build_index(data_dir=args.data_dir, use_cache=not args.no_cache)
    print(f"Index prêt : {len(rag.chunks)} extraits (modèle : {rag.chat_model}).")

    if args.command == "ask":
        _ask(rag, args.question, args.top_k)
    elif args.command == "chat":
        print("Posez vos questions sur les documents Novaria (fictifs). 'quit' pour sortir.")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"quit", "exit", "q"}:
                break
            if question:
                _ask(rag, question)
    elif args.command == "eval":
        import evaluate

        result = evaluate.run_evaluation(
            rag, judge_model=args.judge_model, golden_set_path=args.golden_set
        )
        results_dir = args.results_dir or evaluate.RESULTS_DIR
        evaluate.write_reports(result, results_dir=results_dir)
        print("\n--- Synthèse ---")
        print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
        print(f"\nRapports écrits dans {results_dir} (quality_report.md, metrics.json, eval_details.json).")


def _ask(rag: MiniRAG, question: str, top_k: int = 4) -> None:
    result = rag.answer(question, top_k=top_k)
    print(f"\n{result['answer']}")
    print(f"\nSources : {', '.join(result['sources'])}")
    print(f"Latence : {result['latency_s']} s — tokens : {result['prompt_tokens']} + {result['completion_tokens']}")


if __name__ == "__main__":
    main()
