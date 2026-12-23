# Resultats d'evaluation

Backend embeddings : `ollama` | questions : 65 dans le perimetre, 8 hors perimetre | annee par defaut : 2025-2026

## Recherche (la bonne page est-elle dans les k premiers ?)

| Strategie | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| Vecteurs seuls | 85% | 95% | 98% | 0.89 |
| BM25 seul | 88% | 97% | 100% | 0.93 |
| Hybride (RRF) | 88% | 98% | 100% | 0.92 |

## Refus des questions hors sujet

- Regle de decision : similarite >= `RAG_SIM_MIN` (0.45) OU critere lexical (actif)
- Questions du perimetre auxquelles le systeme repond : **100%**
- Questions hors sujet correctement refusees : **88%**
- Similarite du meilleur passage : minimum en perimetre 0.52 | maximum hors perimetre 0.53
- Les similarites en/hors perimetre se chevauchent : le seuil seul ne suffit pas (le critere lexical compense ; sinon utiliser un meilleur modele d'embeddings).
- A tort acceptee : Quels sont les frais d'inscription ?

## Questions mal classees (hybride, rang > 3 ou absent)

- Peut-on utiliser ChatGPT dans le cours IA401 ? -> rang 4

## Fidelite des reponses (LLM Ollama)

Ollama injoignable : evaluation de generation ignoree.