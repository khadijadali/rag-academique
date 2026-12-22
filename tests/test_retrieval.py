import json
from pathlib import Path

import pytest

from rag import get_retriever

QUESTIONS = json.loads((Path(__file__).parent.parent / "eval_questions.json").read_text(encoding="utf-8"))
IN_SCOPE = [q for q in QUESTIONS if not q.get("out_of_scope")]
OUT_SCOPE = [q for q in QUESTIONS if q.get("out_of_scope") and not q.get("known_limit")]


@pytest.fixture(scope="module")
def ret(indexed_corpus):
    return get_retriever(refresh=True)


def test_hit_at_5_is_perfect_on_demo_corpus(ret):
    miss = []
    for q in IN_SCOPE:
        res = ret.search(q["q"], k=5, year=q.get("year", "2025-2026"))
        got = {(h["meta"]["source"].lower(), int(h["meta"]["page"])) for h in res.hits}
        if not got & {(s.lower(), p) for s, p in q["expected"]}:
            miss.append(q["q"])
    assert not miss, miss


def test_out_of_scope_questions_are_refused(ret):
    wrong = [q["q"] for q in OUT_SCOPE if ret.search(q["q"], year="2025-2026").relevant]
    assert not wrong, wrong


def test_unknown_course_code_is_refused_even_if_text_looks_relevant(ret):
    res = ret.search("Quels sont les prerequis de INF999 ?", year="2025-2026")
    assert not res.relevant and res.unknown_codes == ["INF999"]


def test_known_code_and_spacing_variants(ret):
    for q in ("prerequis INF301", "prerequis inf 301", "prerequis INF-301"):
        res = ret.search(q, year="2025-2026")
        assert res.relevant and "INF301" in res.hits[0]["text"]       # syllabus ou catalogue : les deux répondent


def test_year_filter_never_mixes_years(ret):
    for year in ("2024-2025", "2025-2026"):
        res = ret.search("Combien d'absences sont tolerees en TP ?", year=year)
        assert res.hits and {h["meta"]["year"] for h in res.hits} == {year}
    old = ret.search("Quels etaient les prerequis de INF301 ?", year="2024-2025").hits[0]["text"]
    assert "INF102" not in old     # le prerequis INF102 n'existe qu'en 2025-2026


def test_table_row_is_retrievable_with_its_columns(ret):
    res = ret.search("Dans quelle salle a lieu l'examen de INF102 ?", k=5, year="2025-2026")
    text = " ".join(h["text"] for h in res.hits)
    assert "Matiere: INF102 ; Salle: Amphi 2" in text


def test_llamaindex_similarity_is_converted_back_to_cosine(ret):
    """Le store Chroma de LlamaIndex renvoie exp(-distance) ; nos seuils sont en cosinus (1 - distance)."""
    import chromadb
    from chromadb.config import Settings

    import config
    from embeddings import get_embedder

    q = "Dans quelle salle a lieu l'examen de INF102 ?"
    res = ret.search(q, k=5, year="2025-2026", mode="vector")
    col = chromadb.PersistentClient(str(config.DB_DIR), settings=Settings(anonymized_telemetry=False)).get_collection(config.COLLECTION)
    d = col.query(query_embeddings=get_embedder().encode([q]), n_results=5, where={"year": "2025-2026"})
    truth = {i: 1 - dist for i, dist in zip(d["ids"][0], d["distances"][0])}
    for h in res.hits:
        assert abs(h["vec_sim"] - truth[h["id"]]) < 1e-6


def test_llamaindex_never_falls_back_to_an_external_service(ret):
    from llama_index.core import Settings

    assert type(Settings.llm).__name__ == "MockLLM"          # par défaut LlamaIndex utiliserait OpenAI
    assert type(Settings.embed_model).__name__ == "_LocalEmbedding"


def test_hybrid_fusion_keeps_hits_from_both_retrievers(ret):
    q = "Dans quelle salle a lieu l'examen de INF102 ?"
    vec = {h["id"] for h in ret.search(q, k=5, year="2025-2026", mode="vector").hits}
    bm = {h["id"] for h in ret.search(q, k=5, year="2025-2026", mode="bm25").hits}
    hyb = {h["id"] for h in ret.search(q, k=8, year="2025-2026", mode="hybrid").hits}
    assert hyb & vec and hyb & bm


def test_index_from_an_older_version_gives_a_clear_error(tmp_path, monkeypatch):
    import chromadb

    import config
    import retrieval
    from embeddings import embedder_id

    from chromadb.config import Settings

    col = chromadb.PersistentClient(str(tmp_path), settings=Settings(anonymized_telemetry=False)).get_or_create_collection(
        config.COLLECTION, metadata={"hnsw:space": "cosine", "embedder": embedder_id()})
    col.add(ids=["a"], documents=["vieux texte"], embeddings=[[0.1, 0.2]],
            metadatas=[{"source": "a.pdf", "page": 1, "year": "2025-2026", "doc_type": "autre", "title": "t", "chunk": 0}])
    monkeypatch.setattr(config, "DB_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="ingest.py --reset"):
        retrieval.Retriever()
