# Démo : mini-RAG en Python avec l'API Mistral

Démonstration complète et exécutable d'un pipeline **RAG** (Retrieval-Augmented Generation) :
indexation de documents, recherche sémantique par embeddings Mistral, génération de réponses
ancrées sur les sources, et **mesure de la qualité** (retrieval, génération, abstention, latence, coût).

> **Aucune donnée client.** Le corpus décrit « Novaria », une entreprise entièrement inventée,
> et le jeu de questions/références est rédigé pour la démo. Tous les chiffres qu'il contient
> (indemnités, plafonds, SLA…) sont fictifs.

## Architecture

```
data/documents/*.md      6 documents fictifs (télétravail, onboarding, congés, frais, sécurité, FAQ produit)
data/golden_set.json     12 questions avec réponse de référence + document pertinent (2 questions hors périmètre)
rag.py                   extraction Markdown/Word, découpage, embeddings mistral-embed, index cosinus, génération ancrée
evaluate.py              métriques Recall@k / MRR, juge LLM (faithfulness, correctness), latence, tokens, coût
demo.py                  CLI : index | ask | chat | eval, avec corpus et sorties configurables
tests/                   tests hors ligne du retrieval, de la génération et de l'évaluation
results/                 rapports générés : quality_report.md, metrics.json, eval_details.json
```

Chaîne de traitement : documents → extraits de 700 caractères (chevauchement 120) → embeddings
`mistral-embed` (1024 dimensions) → pour chaque question, les 4 extraits les plus proches par
similarité cosinus sont injectés dans le prompt de `mistral-small-latest`, avec consigne de ne
répondre qu'à partir des extraits, de citer les sources et de décliner si l'information est absente.

## Installation

```bash
cd demo-rag-mistral
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export MISTRAL_API_KEY="votre_cle"          # https://console.mistral.ai
```

Modèle de chat configurable via `MISTRAL_CHAT_MODEL` (défaut : `mistral-small-latest`).

## Utilisation

```bash
python demo.py index                  # construit l'index (17 extraits)
python demo.py ask "Quels sont les plafonds de note de frais ?"
python demo.py chat                   # boucle interactive
python demo.py eval                   # évaluation complète + rapports dans results/
python demo.py eval --judge-model mistral-large-latest   # juge plus exigeant
```

L'index est mis en cache dans `results/cache/` (invalidé automatiquement si les documents
changent) ; `--no-cache` force une ré-indexation.

## Utiliser un autre corpus

Toutes les commandes acceptent `--data-dir` pour indexer un dossier de documents Markdown (`.md`)
ou Word (`.docx`). Le prompt est générique et demande toujours des réponses ancrées dans les
extraits, avec citations et abstention si l'information est absente. L'extraction Word est locale,
mais le contenu des extraits est ensuite envoyé à l'API Mistral pour les embeddings et la génération.

```bash
python demo.py index --data-dir /chemin/vers/documents
python demo.py ask --data-dir /chemin/vers/documents "Votre question"
python demo.py chat --data-dir /chemin/vers/documents
```

Pour évaluer ce corpus sans écraser les rapports de la démo, fournissez un golden set au même
format que `data/golden_set.json` et un répertoire de sortie distinct :

```bash
python demo.py eval \
  --data-dir /chemin/vers/documents \
  --golden-set /chemin/vers/golden_set.json \
  --results-dir /chemin/vers/resultats
```

## Tests hors ligne

```bash
python -m unittest discover -s tests -v
```

Les tests ne nécessitent pas de clé API et couvrent notamment l'extraction Markdown/Word, le MRR@k,
la réutilisation des résultats de retrieval et les chemins personnalisés d'évaluation.

## Mesures de qualité produites par `python demo.py eval`

| Famille | Métriques | Méthode |
| --- | --- | --- |
| Retrieval | Recall@1/3/5, MRR@5 | rang du document pertinent dans les résultats, sur les 10 questions dans le périmètre |
| Génération | faithfulness et correctness moyennes (1–5), part de notes ≥ 4 | LLM-as-a-judge : le modèle note chaque réponse au regard des extraits et de la réponse de référence |
| Abstention | bonnes abstentions sur 2 questions hors périmètre | le juge vérifie que le système décline sans inventer |
| Efficacité | latence moyenne et p95, tokens, coût estimé | mesures d'exécution + usage API ; tarifs indicatifs dans `PRICING_PER_1M` (evaluate.py) |

## Résultats obtenus sur ce corpus fictif

Exécution réelle de `python demo.py eval` (détail dans [`results/quality_report.md`](results/quality_report.md)) :

- **Retrieval** : Recall@1 = 100 %, MRR@5 = 1,000 (le bon document arrive en tête pour les 10 questions).
- **Génération** : faithfulness 5,0/5 ; correctness 5,0/5.
- **Abstention** : 2/2 questions hors périmètre correctement déclinées, sans hallucination.
- **Efficacité** : latence moyenne ≈ 1,6 s par réponse (p95 ≈ 3,2 s) ; coût total de l'évaluation ≈ 0,0025 USD.

Ces valeurs sont **indicatives** : 17 extraits et 12 questions ne permettent pas de conclusions
statistiques, et le juge LLM peut être biaisé.

## Limites et pistes d'extension

- Échantillon minuscule : élargir le golden set et faire relire un échantillon par un humain.
- Retrieval évalué au niveau document ; ajouter des métriques au niveau extrait (nDCG, context precision).
- Pas de base vectorielle dédiée : numpy suffit ici, mais un index FAISS/pgvector s'imposerait à grande échelle.
- Pistes : ré-rankers, découpage par sections Markdown, évaluation de la robustesse (questions bruitées), tests unitaires du découpage.
