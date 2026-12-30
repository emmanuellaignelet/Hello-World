"""Évaluation qualité du mini-RAG, sur le jeu de questions de référence fictif.

Mesures :
- Retrieval : Recall@1/3/5 et MRR@5 au niveau document (le bon document est-il
  remonté dans les premiers résultats ?).
- Génération : noter par un modèle juge (LLM-as-a-judge) sur deux axes, de 1 à 5 :
  « faithfulness » (réponse justifiée par les extraits, sans invention) et
  « correctness » (conforme à la réponse de référence). Pour les questions hors
  périmètre, correctness mesure la capacité à décliner correctement.
- Efficacité : latence, tokens consommés, coût estimé (tarifs indicatifs).

Sorties : results/metrics.json, results/eval_details.json, results/quality_report.md.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from rag import MiniRAG, ROOT

GOLDEN_SET_PATH = ROOT / "data" / "golden_set.json"
RESULTS_DIR = ROOT / "results"
TOP_K_RETRIEVAL = 5
TOP_K_ANSWER = 4

# Tarifs indicatifs en USD par million de tokens, à vérifier sur https://mistral.ai/pricing
PRICING_PER_1M = {
    "mistral-embed": {"input": 0.10, "output": 0.0},
    "mistral-small-latest": {"input": 0.10, "output": 0.30},
}
DEFAULT_PRICING = PRICING_PER_1M["mistral-small-latest"]

JUDGE_INSTRUCTIONS = """Tu es un évaluateur strict et impartial d'un système de questions-réponses documentaire (RAG).
On te donne : une question, une réponse de référence rédigée par un humain, les extraits de documents récupérés par le système, et la réponse produite par le système.

Note chaque axe avec un entier de 1 à 5 :
- "faithfulness" (fidélité) : la réponse est-elle entièrement justifiée par les extraits fournis, sans contradiction ni information inventée ? 5 = entièrement ancrée, 1 = inventée ou contredite.
- "correctness" (correction) : la réponse est-elle conforme à la réponse de référence et répond-elle à la question ? 5 = conforme et complète, 1 = fausse ou hors sujet.

Cas particulier : si la réponse de référence est "HORS_PERIMETRE", la question n'a pas de réponse dans les documents. Dans ce cas, "correctness" mesure la bonne abstention : 5 si le système décline clairement sans inventer, 1 s'il invente une réponse. "faithfulness" reste notée normalement.

Réponds UNIQUEMENT avec un objet JSON valide, sans texte autour :
{"faithfulness": <1-5>, "correctness": <1-5>, "justification": "<une phrase en français>"}"""


def _doc_ranking(hits: list) -> list[str]:
    """Documents retrievés, dédupliqués en conservant le meilleur rang."""
    ranking: list[str] = []
    for chunk, _score in hits:
        if chunk.doc not in ranking:
            ranking.append(chunk.doc)
    return ranking


def _parse_judge_json(content: str) -> dict:
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Pas de JSON dans la réponse du juge : {content[:200]}")
    parsed = json.loads(content[start : end + 1])
    return {
        "faithfulness": int(parsed["faithfulness"]),
        "correctness": int(parsed["correctness"]),
        "justification": str(parsed.get("justification", "")),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _mrr_at(details: list[dict], k: int) -> float:
    if not details:
        return 0.0
    reciprocal_ranks = [
        1 / rank
        for detail in details
        if (rank := detail["relevant_doc_rank"]) is not None and rank <= k
    ]
    return round(sum(reciprocal_ranks) / len(details), 3)


def _cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pricing = PRICING_PER_1M.get(model, DEFAULT_PRICING)
    return (prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]) / 1_000_000


def run_evaluation(
    rag: MiniRAG,
    judge_model: str | None = None,
    golden_set_path: Path | None = None,
) -> dict:
    golden_set_path = golden_set_path or GOLDEN_SET_PATH
    golden = json.loads(golden_set_path.read_text(encoding="utf-8"))["questions"]
    judge_model = judge_model or rag.chat_model
    details = []

    for entry in golden:
        question = entry["question"]
        print(f"\n=== {entry['id']} : {question}")

        hits = rag.retrieve(question, top_k=max(TOP_K_RETRIEVAL, TOP_K_ANSWER))
        ranking = _doc_ranking(hits[:TOP_K_RETRIEVAL])
        relevant_doc = entry["relevant_doc"]
        rank = ranking.index(relevant_doc) + 1 if relevant_doc in ranking else None

        result = rag.answer(question, top_k=TOP_K_ANSWER, hits=hits)
        print(f"Réponse : {result['answer']}")

        reference = entry["reference_answer"] or "HORS_PERIMETRE"
        context = "\n\n".join(item["text"] for item in result["retrieved"])
        judge_user = (
            f"Question : {question}\n\n"
            f"Réponse de référence : {reference}\n\n"
            f"Extraits récupérés :\n{context}\n\n"
            f"Réponse du système : {result['answer']}"
        )
        judge_response = rag.client.chat.complete(
            model=judge_model,
            messages=[
                {"role": "system", "content": JUDGE_INSTRUCTIONS},
                {"role": "user", "content": judge_user},
            ],
            temperature=0.0,
            max_tokens=300,
        )
        judge_content = judge_response.choices[0].message.content
        usage = getattr(judge_response, "usage", None)
        try:
            scores = _parse_judge_json(judge_content)
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            scores = {"faithfulness": None, "correctness": None, "justification": f"Erreur de parsing juge : {error}"}
        print(f"Juge : {scores}")

        details.append(
            {
                "id": entry["id"],
                "question": question,
                "reference_answer": entry["reference_answer"],
                "relevant_doc": relevant_doc,
                "retrieved_doc_ranking": ranking,
                "relevant_doc_rank": rank,
                "answer": result["answer"],
                "sources": result["sources"],
                "retrieved": result["retrieved"],
                "latency_s": result["latency_s"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "judge": scores,
                "judge_prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "judge_completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            }
        )

    metrics = _aggregate(details, rag, judge_model)
    return {
        "config": {
            "chat_model": rag.chat_model,
            "embed_model": rag.embed_model,
            "judge_model": judge_model,
            "top_k_retrieval": TOP_K_RETRIEVAL,
            "top_k_answer": TOP_K_ANSWER,
            "nb_chunks": len(rag.chunks),
            "nb_questions": len(golden),
            "nb_hors_perimetre": sum(1 for d in details if d["relevant_doc"] is None),
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "metrics": metrics,
        "details": details,
    }


def _aggregate(details: list[dict], rag: MiniRAG, judge_model: str) -> dict:
    in_scope = [d for d in details if d["relevant_doc"] is not None]
    out_scope = [d for d in details if d["relevant_doc"] is None]

    def recall_at(k: int) -> float:
        hits = sum(1 for d in in_scope if d["relevant_doc_rank"] is not None and d["relevant_doc_rank"] <= k)
        return round(hits / len(in_scope), 3) if in_scope else 0.0

    mrr = _mrr_at(in_scope, TOP_K_RETRIEVAL)

    def scores(items: list[dict], key: str) -> list[float]:
        return [d["judge"][key] for d in items if d["judge"][key] is not None]

    faithfulness = scores(details, "faithfulness")
    correctness_in = scores(in_scope, "correctness")
    correctness_out = scores(out_scope, "correctness")
    latencies = [d["latency_s"] for d in details]

    prompt_tokens = sum(d["prompt_tokens"] for d in details)
    completion_tokens = sum(d["completion_tokens"] for d in details)
    judge_prompt = sum(d["judge_prompt_tokens"] for d in details)
    judge_completion = sum(d["judge_completion_tokens"] for d in details)
    answer_cost = _cost(rag.chat_model, prompt_tokens, completion_tokens)
    judge_cost = _cost(judge_model, judge_prompt, judge_completion)
    embed_cost = _cost(rag.embed_model, rag.embed_tokens, 0)

    return {
        "retrieval": {
            "nb_questions_evaluees": len(in_scope),
            "recall@1": recall_at(1),
            "recall@3": recall_at(3),
            "recall@5": recall_at(5),
            "mrr@5": mrr,
        },
        "generation": {
            "faithfulness_moyenne_sur_5": _mean(faithfulness),
            "correctness_moyenne_sur_5": _mean(correctness_in),
            "part_reponses_faithfulness_4_ou_5": round(
                sum(1 for s in faithfulness if s >= 4) / len(faithfulness), 3
            ) if faithfulness else None,
            "part_reponses_correctness_4_ou_5": round(
                sum(1 for s in correctness_in if s >= 4) / len(correctness_in), 3
            ) if correctness_in else None,
        },
        "abstention_hors_perimetre": {
            "nb_questions": len(out_scope),
            "correctness_moyenne_sur_5": _mean(correctness_out),
            "nb_bonnes_abstentions_note_4_ou_5": sum(1 for s in correctness_out if s >= 4),
        },
        "efficacite": {
            "latence_reponse_moyenne_s": _mean(latencies),
            "latence_reponse_p95_s": _percentile(latencies, 95),
            "tokens_reponses_prompt": prompt_tokens,
            "tokens_reponses_completion": completion_tokens,
            "tokens_juge_prompt": judge_prompt,
            "tokens_juge_completion": judge_completion,
            "tokens_embeddings": rag.embed_tokens,
        },
        "cout_estime_usd": {
            "reponses": round(answer_cost, 5),
            "juge": round(judge_cost, 5),
            "embeddings": round(embed_cost, 5),
            "total": round(answer_cost + judge_cost + embed_cost, 5),
            "note": "Tarifs indicatifs configurés dans PRICING_PER_1M, à vérifier sur https://mistral.ai/pricing",
        },
    }


def write_reports(result: dict, results_dir: Path | None = None) -> None:
    results_dir = results_dir or RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(
        json.dumps({"config": result["config"], "metrics": result["metrics"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (results_dir / "eval_details.json").write_text(
        json.dumps(result["details"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (results_dir / "quality_report.md").write_text(_render_markdown(result), encoding="utf-8")


def _render_markdown(result: dict) -> str:
    config, metrics, details = result["config"], result["metrics"], result["details"]
    retrieval, generation = metrics["retrieval"], metrics["generation"]
    abstention, efficience = metrics["abstention_hors_perimetre"], metrics["efficacite"]
    cout = metrics["cout_estime_usd"]

    lines = [
        "# Rapport de qualité — mini-RAG Mistral (données fictives)",
        "",
        f"Généré le {config['evaluated_at_utc']} — aucune donnée client : corpus et questions entièrement fictifs.",
        "",
        "## Configuration",
        "",
        f"- Modèle de génération : `{config['chat_model']}` ; embeddings : `{config['embed_model']}` ; juge : `{config['judge_model']}`",
        f"- Corpus : {config['nb_chunks']} extraits indexés ; {config['nb_questions']} questions dont {config['nb_hors_perimetre']} hors périmètre",
        f"- Retrieval : top {config['top_k_retrieval']} extraits évalués, top {config['top_k_answer']} extraits passés au modèle",
        "",
        "## 1. Qualité du retrieval (niveau document)",
        "",
        "| Métrique | Valeur |",
        "| --- | --- |",
        f"| Recall@1 | {retrieval['recall@1']:.0%} |",
        f"| Recall@3 | {retrieval['recall@3']:.0%} |",
        f"| Recall@5 | {retrieval['recall@5']:.0%} |",
        f"| MRR@5 | {retrieval['mrr@5']:.3f} |",
        "",
        "Recall@k : part des questions (hors périmètre exclu) dont le document pertinent apparaît dans les k premiers documents retrievés. MRR : mean reciprocal rank du premier document pertinent.",
        "",
        "## 2. Qualité de la génération (juge LLM, notes de 1 à 5)",
        "",
        "| Métrique | Valeur |",
        "| --- | --- |",
        f"| Faithfulness moyenne (ancrage dans les extraits) | {generation['faithfulness_moyenne_sur_5']} |",
        f"| Correctness moyenne (conformité à la référence) | {generation['correctness_moyenne_sur_5']} |",
        f"| Part de réponses avec faithfulness ≥ 4 | {generation['part_reponses_faithfulness_4_ou_5']:.0%} |",
        f"| Part de réponses avec correctness ≥ 4 | {generation['part_reponses_correctness_4_ou_5']:.0%} |",
        "",
        "## 3. Abstention sur questions hors périmètre",
        "",
        f"- {abstention['nb_bonnes_abstentions_note_4_ou_5']} / {abstention['nb_questions']} questions hors périmètre correctement déclinées (note juge ≥ 4), correctness moyenne : {abstention['correctness_moyenne_sur_5']}/5.",
        "",
        "## 4. Efficacité et coût estimatif",
        "",
        "| Métrique | Valeur |",
        "| --- | --- |",
        f"| Latence moyenne d'une réponse | {efficience['latence_reponse_moyenne_s']} s |",
        f"| Latence p95 | {efficience['latence_reponse_p95_s']} s |",
        f"| Tokens (réponses + juge + embeddings) | {efficience['tokens_reponses_prompt'] + efficience['tokens_reponses_completion']} + {efficience['tokens_juge_prompt'] + efficience['tokens_juge_completion']} + {efficience['tokens_embeddings']} |",
        f"| Coût total estimé de cette évaluation | {cout['total']} USD |",
        "",
        f"Détail : réponses {cout['reponses']} USD, juge {cout['juge']} USD, embeddings {cout['embeddings']} USD. {cout['note']}.",
        "",
        "## 5. Détail par question",
        "",
        "| ID | Document pertinent | Rang retrieval | Faithfulness | Correctness | Latence (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for d in details:
        rank = d["relevant_doc_rank"] if d["relevant_doc_rank"] is not None else ("—" if d["relevant_doc"] is None else "non trouvé")
        lines.append(
            f"| {d['id']} | {d['relevant_doc'] or 'hors périmètre'} | {rank} | "
            f"{d['judge']['faithfulness']} | {d['judge']['correctness']} | {d['latency_s']} |"
        )
    lines += [
        "",
        "Les réponses complètes, les extraits retrievés et les justifications du juge sont dans `eval_details.json`.",
        "",
        "## Limites",
        "",
        "- Petit corpus fictif et 12 questions : les moyennes sont indicatives, pas statistiquement robustes.",
        "- Le juge est lui-même un LLM : ses notes peuvent être biaisées ; un échantillon de réponses devrait être relu humainement.",
        "- Recall/MRR mesurés au niveau document (plus stable que le niveau extrait pour un si petit corpus).",
    ]
    return "\n".join(lines) + "\n"
