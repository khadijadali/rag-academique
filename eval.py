"""Evaluation du systeme RAG.

Mesure :
  - hit@1 / hit@3 / hit@5 et MRR : la bonne (document, page) est-elle dans les k premiers resultats ?
    compare 3 strategies : vecteurs seuls, BM25 seul, hybride (+ reranking si RAG_RERANK=1) ;
  - refus correct : les questions hors sujet sont-elles bien refusees (seuil de similarite) ?
  - calibration : propose une valeur de RAG_SIM_MIN a partir de vos propres questions ;
  - (option --with-llm) fidelite : citations valides + page attendue citee, avec le vrai LLM Ollama.

Usage :
    python eval.py
    python eval.py --with-llm
Ecrit eval_results.md (tableaux prets pour le rapport).
"""
import argparse
import json
from pathlib import Path

import config
from rag import CITE_RE, ask, get_retriever

QUESTIONS = Path(__file__).parent / "eval_questions.json"
OUT = Path(__file__).parent / "eval_results.md"


def first_hit_rank(hits, expected):
    exp = {(s.lower(), p) for s, p in expected}
    for r, h in enumerate(hits, 1):
        if (h["meta"]["source"].lower(), int(h["meta"]["page"])) in exp:
            return r
    return None


def retrieval_eval(ret, items, default_year):
    configs = [("Vecteurs seuls", "vector", False), ("BM25 seul", "bm25", False),
               ("Hybride (RRF)", "hybrid", False)]
    if config.RERANK:
        configs.append(("Hybride + reranker", "hybrid", True))
    rows, details = [], {}
    for label, mode, rr in configs:
        ranks = []
        for it in items:
            res = ret.search(it["q"], k=5, year=it.get("year", default_year), mode=mode, rerank=rr)
            ranks.append(first_hit_rank(res.hits, it["expected"]))
        n = len(ranks)
        rows.append((label, *[sum(1 for r in ranks if r and r <= k) / n for k in (1, 3, 5)],
                     sum(1 / r for r in ranks if r) / n))
        details[label] = ranks
    return rows, details


def refusal_eval(ret, in_scope, out_scope, default_year):
    r_in = [ret.search(i["q"], year=i.get("year", default_year)) for i in in_scope]
    r_out = [ret.search(i["q"], year=default_year) for i in out_scope]
    s_in, s_out = [r.confidence for r in r_in], [r.confidence for r in r_out]
    answered_in = sum(r.relevant for r in r_in) / len(r_in)      # decision finale (similarite OU lexical)
    refused_out = sum(not r.relevant for r in r_out) / len(r_out)
    gap = (min(s_in) + max(s_out)) / 2 if min(s_in) > max(s_out) else None
    wrongly_refused = [i["q"] for i, r in zip(in_scope, r_in) if not r.relevant]
    wrongly_answered = [i["q"] for i, r in zip(out_scope, r_out) if r.relevant]
    return {"thr": config.SIM_MIN, "answered_in": answered_in, "refused_out": refused_out,
            "min_in": min(s_in), "max_out": max(s_out), "suggest": gap,
            "wrongly_refused": wrongly_refused, "wrongly_answered": wrongly_answered}


def llm_eval(items, default_year):
    ok_cit = ok_page = n = 0
    bad = []
    for it in items:
        a = ask(it["q"], year=it.get("year", default_year))
        if a.mode == "extractive":
            return None
        n += 1
        cited = {(f.lower(), int(p)) for f, p in CITE_RE.findall(a.text)}
        exp = {(s.lower(), p) for s, p in it["expected"]}
        valid = bool(cited) and not a.invalid_citations
        ok_cit += valid
        ok_page += bool(cited & exp)
        if not (valid and cited & exp):
            bad.append(it["q"])
    return {"n": n, "valid_citations": ok_cit / n, "right_page_cited": ok_page / n, "bad": bad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-llm", action="store_true")
    args = ap.parse_args()

    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    in_scope = [i for i in items if not i.get("out_of_scope")]
    out_scope = [i for i in items if i.get("out_of_scope")]
    ret = get_retriever()
    years = ret.years()
    default_year = years[-1] if years else None   # annee la plus recente par defaut

    rows, details = retrieval_eval(ret, in_scope, default_year)
    ref = refusal_eval(ret, in_scope, out_scope, default_year)

    md = [f"# Resultats d'evaluation\n",
          f"Backend embeddings : `{config.EMBED_BACKEND}` | questions : {len(in_scope)} dans le perimetre, "
          f"{len(out_scope)} hors perimetre | annee par defaut : {default_year}\n",
          "## Recherche (la bonne page est-elle dans les k premiers ?)\n",
          "| Strategie | hit@1 | hit@3 | hit@5 | MRR |", "|---|---|---|---|---|"]
    for label, h1, h3, h5, mrr in rows:
        md.append(f"| {label} | {h1:.0%} | {h3:.0%} | {h5:.0%} | {mrr:.2f} |")

    md += ["\n## Refus des questions hors sujet\n",
           f"- Regle de decision : similarite >= `RAG_SIM_MIN` ({ref['thr']:.2f}) "
           f"OU critere lexical ({'actif' if config.LEX_GATE else 'inactif'})",
           f"- Questions du perimetre auxquelles le systeme repond : **{ref['answered_in']:.0%}**",
           f"- Questions hors sujet correctement refusees : **{ref['refused_out']:.0%}**",
           f"- Similarite du meilleur passage : minimum en perimetre {ref['min_in']:.2f} | "
           f"maximum hors perimetre {ref['max_out']:.2f}"]
    if ref["suggest"] is not None:
        md.append(f"- Valeur suggeree pour `RAG_SIM_MIN` : **{ref['suggest']:.2f}** (milieu de la marge)")
    else:
        md.append("- Les similarites en/hors perimetre se chevauchent : le seuil seul ne suffit pas "
                  "(le critere lexical compense ; sinon utiliser un meilleur modele d'embeddings).")
    md += [f"- A tort refusee : {q}" for q in ref["wrongly_refused"]]
    md += [f"- A tort acceptee : {q}" for q in ref["wrongly_answered"]]

    miss = [(it["q"], details["Hybride (RRF)"][n]) for n, it in enumerate(in_scope)
            if not details["Hybride (RRF)"][n] or details["Hybride (RRF)"][n] > 3]
    if miss:
        md.append("\n## Questions mal classees (hybride, rang > 3 ou absent)\n")
        md += [f"- {q} -> rang {r}" for q, r in miss]

    if args.with_llm:
        r = llm_eval(in_scope, default_year)
        md.append("\n## Fidelite des reponses (LLM Ollama)\n")
        if r is None:
            md.append("Ollama injoignable : evaluation de generation ignoree.")
        else:
            md += [f"- Reponses avec citations toutes valides : **{r['valid_citations']:.0%}**",
                   f"- Reponses citant la bonne page : **{r['right_page_cited']:.0%}**"]
            md += [f"  - a revoir : {q}" for q in r["bad"]]

    text = "\n".join(md)
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n(ecrit dans {OUT})")


if __name__ == "__main__":
    main()
