# Resultats d'evaluation

Backend embeddings : `hash` | questions : 65 dans le perimetre, 8 hors perimetre | annee par defaut : 2025-2026

## Recherche (la bonne page est-elle dans les k premiers ?)

| Strategie | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| Vecteurs seuls | 86% | 94% | 100% | 0.91 |
| BM25 seul | 88% | 97% | 100% | 0.93 |
| Hybride (RRF) | 86% | 97% | 100% | 0.91 |

## Refus des questions hors sujet

- Regle de decision : similarite >= `RAG_SIM_MIN` (0.25) OU critere lexical (actif)
- Questions du perimetre auxquelles le systeme repond : **100%**
- Questions hors sujet correctement refusees : **88%**
- Similarite du meilleur passage : minimum en perimetre 0.15 | maximum hors perimetre 0.28
- Les similarites en/hors perimetre se chevauchent : le seuil seul ne suffit pas (le critere lexical compense ; sinon utiliser un meilleur modele d'embeddings).
- A tort acceptee : Quels sont les frais d'inscription ?

## Questions mal classees (hybride, rang > 3 ou absent)

- Quels documents sont autorisés à l'examen de MAT201 ? -> rang 5
- Peut-on utiliser ChatGPT dans le cours IA401 ? -> rang 4