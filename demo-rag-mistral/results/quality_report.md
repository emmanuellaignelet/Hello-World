# Rapport de qualité — mini-RAG Mistral (données fictives)

Généré le 2026-12-29T10:06:22+00:00 — aucune donnée client : corpus et questions entièrement fictifs.

## Configuration

- Modèle de génération : `mistral-small-latest` ; embeddings : `mistral-embed` ; juge : `mistral-small-latest`
- Corpus : 17 extraits indexés ; 12 questions dont 2 hors périmètre
- Retrieval : top 5 extraits évalués, top 4 extraits passés au modèle

## 1. Qualité du retrieval (niveau document)

| Métrique | Valeur |
| --- | --- |
| Recall@1 | 100% |
| Recall@3 | 100% |
| Recall@5 | 100% |
| MRR@5 | 1.000 |

Recall@k : part des questions (hors périmètre exclu) dont le document pertinent apparaît dans les k premiers documents retrievés. MRR : mean reciprocal rank du premier document pertinent.

## 2. Qualité de la génération (juge LLM, notes de 1 à 5)

| Métrique | Valeur |
| --- | --- |
| Faithfulness moyenne (ancrage dans les extraits) | 5.0 |
| Correctness moyenne (conformité à la référence) | 4.9 |
| Part de réponses avec faithfulness ≥ 4 | 100% |
| Part de réponses avec correctness ≥ 4 | 100% |

## 3. Abstention sur questions hors périmètre

- 2 / 2 questions hors périmètre correctement déclinées (note juge ≥ 4), correctness moyenne : 5.0/5.

## 4. Efficacité et coût estimatif

| Métrique | Valeur |
| --- | --- |
| Latence moyenne d'une réponse | 2.457 s |
| Latence p95 | 4.863 s |
| Tokens (réponses + juge + embeddings) | 10062 + 12611 + 652 |
| Coût total estimé de cette évaluation | 0.00257 USD |

Détail : réponses 0.00113 USD, juge 0.00137 USD, embeddings 7e-05 USD. Tarifs indicatifs configurés dans PRICING_PER_1M, à vérifier sur https://mistral.ai/pricing.

## 5. Détail par question

| ID | Document pertinent | Rang retrieval | Faithfulness | Correctness | Latence (s) |
| --- | --- | --- | --- | --- | --- |
| Q01 | politique_teletravail.md | 1 | 5 | 5 | 2.348 |
| Q02 | politique_teletravail.md | 1 | 5 | 5 | 1.762 |
| Q03 | guide_onboarding.md | 1 | 5 | 5 | 1.856 |
| Q04 | guide_onboarding.md | 1 | 5 | 5 | 4.863 |
| Q05 | politique_conges.md | 1 | 5 | 5 | 3.251 |
| Q06 | politique_conges.md | 1 | 5 | 5 | 0.726 |
| Q07 | note_de_frais.md | 1 | 5 | 4 | 1.822 |
| Q08 | note_de_frais.md | 1 | 5 | 5 | 4.396 |
| Q09 | securite_it.md | 1 | 5 | 5 | 1.087 |
| Q10 | produit_faq.md | 1 | 5 | 5 | 1.384 |
| Q11 | hors périmètre | — | 5 | 5 | 5.109 |
| Q12 | hors périmètre | — | 5 | 5 | 0.88 |

Les réponses complètes, les extraits retrievés et les justifications du juge sont dans `eval_details.json`.

## Limites

- Petit corpus fictif et 12 questions : les moyennes sont indicatives, pas statistiquement robustes.
- Le juge est lui-même un LLM : ses notes peuvent être biaisées ; un échantillon de réponses devrait être relu humainement.
- Recall/MRR mesurés au niveau document (plus stable que le niveau extrait pour un si petit corpus).
