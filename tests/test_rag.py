import ollama

import rag
from rag import ask, check_citations, get_retriever

GOOD = "Au-dela de 3 absences injustifiees, l'examen est interdit [reglement_2025-2026.pdf, p.2]."


def test_ollama_client_response_shapes_match_our_code():
    """Detecte une evolution de l'API du client `ollama` sans serveur."""
    r = ollama.ChatResponse(model="x", message=ollama.Message(role="assistant", content="salut"))
    assert r["message"]["content"] == "salut"
    assert ollama.EmbedResponse(model="x", embeddings=[[0.1, 0.2]])["embeddings"][0] == [0.1, 0.2]


def test_valid_citation_answer(fake_ollama):
    fake = fake_ollama(GOOD)
    a = ask("Combien d'absences injustifiees sont tolerees ?", year="2025-2026", retriever=get_retriever(True))
    assert a.mode == "llm" and a.text == GOOD and a.invalid_citations == []
    system, user = fake.calls[0]["messages"]
    assert "UNIQUEMENT" in system["content"] and "<extraits>" in user["content"]
    assert fake.calls[0]["options"]["temperature"] == 0
    assert "2024-2025" not in user["content"]          # annee filtree : pas de melange


def test_invented_citation_is_flagged(fake_ollama):
    fake_ollama("Trois absences [reglement_2025-2026.pdf, p.99] et [fichier_imaginaire.pdf, p.1].")
    a = ask("Combien d'absences injustifiees sont tolerees ?", year="2025-2026", retriever=get_retriever(True))
    assert ("reglement_2025-2026.pdf", 99) in a.invalid_citations
    assert ("fichier_imaginaire.pdf", 1) in a.invalid_citations


def test_ollama_down_falls_back_to_extracts_not_to_invention(fake_ollama):
    fake_ollama(fail=True)
    a = ask("Combien d'absences injustifiees sont tolerees ?", year="2025-2026", retriever=get_retriever(True))
    assert a.mode == "extractive" and "[reglement_2025-2026.pdf, p.2]" in a.text


def test_irrelevant_question_never_reaches_the_llm(fake_ollama):
    fake = fake_ollama("Canberra")
    a = ask("Quelle est la capitale de l'Australie ?", year="2025-2026", retriever=get_retriever(True))
    assert a.mode == "refusal" and fake.calls == []


def test_follow_up_question_is_rewritten_with_history(fake_ollama):
    fake = fake_ollama("Quand a lieu le rattrapage de INF301 ?")
    out = rag.rewrite_question("et pour le rattrapage ?", [{"role": "user", "content": "Examen INF301 ?"},
                                                           {"role": "assistant", "content": "Le 14 janvier."}])
    assert out == "Quand a lieu le rattrapage de INF301 ?"
    assert rag.rewrite_question("question seule", None) == "question seule" and len(fake.calls) == 1


def test_rewrite_failure_keeps_original_question(fake_ollama):
    fake_ollama(fail=True)
    assert rag.rewrite_question("et apres ?", [{"role": "user", "content": "x"}]) == "et apres ?"


def test_check_citations_is_case_insensitive_and_exact_on_pages():
    hits = [{"meta": {"source": "A.pdf", "page": 2}}]
    assert check_citations("ok [a.pdf, p.2]", hits) == []
    assert check_citations("ko [a.pdf, p.3]", hits) == [("a.pdf", 3)]


def test_fallback_shows_the_row_that_answers_the_question(fake_ollama):
    fake_ollama(fail=True)
    a = ask("Dans quelle salle a lieu l'examen de INF102 ?", year="2025-2026", retriever=get_retriever(True))
    assert a.mode == "extractive"
    assert "Matiere: INF102 ; Salle: Amphi 2" in a.text            # la ligne utile, pas tronquée
    first = next(l for l in a.text.splitlines() if "calendrier_examens_2025-2026.pdf, p.1]" in l)
    assert "Matiere: INF201" not in first and "Matiere: MAT201" not in first   # une ligne, pas tout le tableau


def test_llm_saying_not_found_returns_no_misleading_sources(fake_ollama):
    fake_ollama("Je n'ai pas trouvé cette information dans les documents du département.")
    a = ask("Combien d'absences injustifiees sont tolerees ?", year="2025-2026", retriever=get_retriever(True))
    assert a.mode == "refusal" and a.hits == [] and rag.is_refusal(a.text)
    assert not rag.is_refusal("Voici la réponse [a.pdf, p.1].")


def test_changing_embedding_model_without_reindex_gives_a_clear_error(monkeypatch):
    import config
    import retrieval

    monkeypatch.setattr(config, "EMBED_BACKEND", "ollama")
    try:
        retrieval.Retriever()
    except RuntimeError as e:
        assert "ingest.py --reset" in str(e) and "hash" in str(e)
    else:
        raise AssertionError("aucune erreur : une base 'hash' ne doit pas etre lue avec un autre modele")
