import pymupdf

import config
import ingest


def test_table_rows_keep_column_names():
    txt = ingest.table_to_text([["Date", "Salle"], ["14/01/2026", "Amphi 3"], ["16/01/2026", "Salle B5"]])
    assert txt.splitlines() == ["Date: 14/01/2026 ; Salle: Amphi 3.", "Date: 16/01/2026 ; Salle: Salle B5."]


def test_page_numbers_and_static_headers_removed_but_numbered_titles_kept():
    pages = [f"Reglement des etudes\nChapitre {i}\nContenu {i}\nDepartement - calendrier - page {i}" for i in range(1, 5)]
    out = ingest.strip_boilerplate(pages)
    assert out[0] == "Chapitre 1\nContenu 1"          # en-tete statique + pied "page N" retires
    assert all(f"Chapitre {i}" in p for i, p in enumerate(out, 1))   # "Chapitre N" conserve


def test_other_page_number_styles():
    for foot in ("3 / 10", "- 3 -", "Page 3 sur 10", "3"):
        assert ingest.strip_boilerplate([f"Debut\nCorps du texte\n{foot}"])[0] == "Debut\nCorps du texte", foot


def test_prose_mentioning_a_page_is_kept():
    text = "Intro\nLe formulaire est decrit a la page 12 du guide.\nSuite\nAutre ligne\nFin"
    assert "page 12" in ingest.strip_boilerplate([text])[0]  # ligne du milieu : jamais retiree


def test_chunks_split_on_headings_and_respect_size():
    page = "Article 1 - A\n" + "mot " * 60 + "\nArticle 2 - B\n" + "autre " * 60
    chunks = ingest.chunk_page(page, max_chars=900, overlap=100, min_chars=50)
    assert len(chunks) == 2 and chunks[0].startswith("Article 1") and chunks[1].startswith("Article 2")
    long = ingest.chunk_page("Phrase numero un. " * 200, max_chars=500, overlap=80, min_chars=50)
    assert len(long) > 1 and max(len(c) for c in long) <= 500 + 80 + 40


def test_table_row_is_never_cut_in_two():
    rows = [["Date", "Matiere", "Salle"]] + [[f"{d:02d}/01/2026", f"INF{300 + d}", f"Amphi {d}"] for d in range(1, 41)]
    chunks = ingest.chunk_page(ingest.table_to_text(rows), max_chars=400, overlap=0, min_chars=50)
    assert len(chunks) > 1
    for c in chunks:
        for line in c.splitlines():
            assert line.startswith("Date: ") and line.endswith("."), line


def test_every_chunk_keeps_its_exact_page(indexed_corpus):
    col = ingest.get_collection()
    res = col.get(include=["documents", "metadatas"])
    for doc, m in zip(res["documents"], res["metadatas"]):
        with pymupdf.open(config.DATA_DIR / m["source"]) as pdf:
            assert 1 <= m["page"] <= len(pdf)
            page_text = " ".join(pdf[m["page"] - 1].get_text("text").split())
        last = " ".join(doc.splitlines()[-1].split())
        if "; " in last and ": " in last:                     # ligne de tableau reformatee : on teste ses valeurs
            cells = [c.split(": ", 1)[1].strip(" .") for c in last.split(" ; ")]
            assert all(c in page_text for c in cells), (m, cells)
        else:
            assert last[:15] in page_text, (m, last)


def test_delete_document(indexed_corpus):
    import make_sample_data

    extra = config.DATA_DIR / "syllabus_TEST101_2025-2026.pdf"
    make_sample_data.build(extra, "TEST101 - Cours de test", [["1. Presentation", "Le cours TEST101 est un cours de test."]])
    ingest.ingest_files([extra], verbose=False)
    assert ingest.delete_document("../../" + extra.name) > 0   # le nom est nettoye
    assert not extra.exists()


def test_static_header_removed_even_on_two_page_documents():
    out = ingest.strip_boilerplate(["Departement X\nContenu A\nsuite A", "Departement X\nContenu B\nsuite B"])
    assert out == ["Contenu A\nsuite A", "Contenu B\nsuite B"]
    assert ingest.strip_boilerplate(["Departement X\nContenu A"]) == ["Departement X\nContenu A"]   # 1 page : on ne sait pas


def test_document_title_comes_from_pdf_metadata_not_from_the_page_header(indexed_corpus):
    title, _ = ingest.read_pdf(config.DATA_DIR / "charte_numerique_2025-2026.pdf")
    assert title == "Charte du numérique 2025-2026 (exemple fictif)"


def test_llamaindex_reader_gives_one_document_per_page_with_metadata():
    docs = ingest.PDFPageReader().load_data(config.DATA_DIR / "reglement_2025-2026.pdf")
    assert [d.metadata["page"] for d in docs] == [1, 2, 3, 4, 5]
    assert all(d.metadata["source"] == "reglement_2025-2026.pdf" and d.metadata["year"] == "2025-2026" for d in docs)
    assert "3 absences" in " ".join(docs[1].text.split())


def test_llamaindex_chunker_makes_nodes_with_stable_ids_and_page_numbers():
    docs = ingest.PDFPageReader().load_data(config.DATA_DIR / "reglement_2025-2026.pdf")
    nodes = ingest.StructureChunker()(docs)
    assert all(n.metadata["page"] == int(n.node_id.split("::p")[1].split("::")[0]) for n in nodes)
    assert [n.node_id for n in nodes] == [n.node_id for n in ingest.StructureChunker()(docs)]   # déterministe
    assert len({n.node_id for n in nodes}) == len(nodes)
    assert not any(n.get_content().startswith("title:") for n in nodes)     # le LLM ne reçoit que le texte du passage
