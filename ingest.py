"""Ingestion : PDF -> pages -> chunks structures -> embeddings -> ChromaDB.

Principe cle : on lit PAGE PAR PAGE et on decoupe a l'interieur d'une page, donc chaque chunk
garde le numero de page exact (necessaire pour des citations fiables).

Usage :
    python ingest.py                 # indexe tous les PDF de data/ (remplace les versions existantes)
    python ingest.py --reset         # vide la base puis reindexe
    python ingest.py data/mon.pdf    # indexe un fichier precis
"""
import argparse
import re
import sys
from pathlib import Path

import chromadb
import pymupdf
from chromadb.config import Settings
from llama_index.core import Document
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import MetadataMode, NodeRelationship, TextNode, TransformComponent
from llama_index.vector_stores.chroma import ChromaVectorStore

import config
from embeddings import configure_llamaindex, embedder_id, get_embed_model

HEADING_RE = re.compile(
    r"^\s*(Article\s+\d+|Chapitre\s+\d+|Section\s+\d+|Titre\s+[IVX\d]+|\d+(\.\d+)*[.)]?\s+[A-ZÉÈÀ])",
    re.MULTILINE,
)
YEAR_RE = re.compile(r"(20\d{2})\s*[-_/]\s*(20\d{2})")


def guess_year(filename: str) -> str:
    m = YEAR_RE.search(filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    m = re.search(r"(20\d{2})", filename)
    return m.group(1) if m else "inconnue"


def guess_type(filename: str) -> str:
    n = filename.lower()
    for key, label in [("reglement", "reglement"), ("syllabus", "syllabus"), ("guide", "guide"),
                       ("cours", "description_cours"), ("calendrier", "calendrier")]:
        if key in n:
            return label
    return "autre"


def split_block(block: str, max_chars: int, overlap: int) -> list[str]:
    """Decoupe un bloc trop long sur les fins de phrase, avec chevauchement."""
    block = block.strip()
    if len(block) <= max_chars:
        return [block]
    sentences = re.split(r"(?<=[.!?])\s+", block)
    chunks, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > max_chars:
            chunks.append(cur.strip())
            cur = cur[-overlap:] + " " + s if overlap else s
        else:
            cur = f"{cur} {s}".strip()
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def chunk_page(text: str, max_chars=config.MAX_CHARS, overlap=config.OVERLAP,
               min_chars=config.MIN_CHARS) -> list[str]:
    """Coupe d'abord sur les titres (Article N, Chapitre N, 1. Titre...), puis sur la taille.
    Les petits blocs sont fusionnes avec le suivant pour ne pas perdre de contexte."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    starts = [m.start() for m in HEADING_RE.finditer(text)]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    blocks = [text[a:b].strip() for a, b in zip(starts, starts[1:] + [len(text)])]
    merged, buf = [], ""
    for b in blocks:
        buf = f"{buf}\n{b}".strip() if buf else b
        if len(buf) >= min_chars:
            merged.append(buf)
            buf = ""
    if buf:
        if merged:
            merged[-1] = f"{merged[-1]}\n{buf}"
        else:
            merged.append(buf)
    out = []
    for b in merged:
        out.extend(split_block(b, max_chars, overlap))
    return out


def table_to_text(rows: list[list]) -> str:
    """Un tableau -> une ligne par ligne du tableau, en gardant le nom de colonne devant chaque valeur
    ("Date: 14/01/2026 ; Matiere: INF301 ; Salle: Amphi 3."), pour que le lien valeur <-> colonne
    survive au decoupage et a la lecture par le LLM."""
    clean = [[" ".join(str(c or "").split()) for c in row] for row in rows]
    clean = [r for r in clean if any(r)]
    if len(clean) < 2 or not all(clean[0]):
        return "\n".join(" ; ".join(c for c in r if c) + "." for r in clean)
    header, out = clean[0], []
    for r in clean[1:]:
        out.append(" ; ".join(f"{h}: {c}" for h, c in zip(header, r) if c) + ".")
    return "\n".join(out)


def _table_rows(page, table) -> list[list[str]]:
    """Cellules d'un tableau. Table.extract() peut perdre les espaces ("Amphi 1" -> "Amphi1") : on relit
    chaque cellule avec l'extraction de texte normale, sur son rectangle."""
    try:
        return [[page.get_text("text", clip=pymupdf.Rect(c)).strip() if c else "" for c in row.cells]
                for row in table.rows]
    except Exception:
        return table.extract()


def page_text(page) -> str:
    """Texte d'une page, tableaux compris, dans l'ordre de lecture."""
    try:
        tables = page.find_tables().tables
    except Exception:
        tables = []
    if not tables:
        return page.get_text("text", sort=True)
    rects = [pymupdf.Rect(t.bbox) for t in tables]
    items = []
    for x0, y0, x1, y1, txt, _no, kind in page.get_text("blocks", sort=True):
        r = pymupdf.Rect(x0, y0, x1, y1)
        if kind != 0 or any((r & tr).get_area() > 0.5 * (r.get_area() or 1) for tr in rects):
            continue  # image, ou bloc deja couvert par un tableau
        items.append((y0, txt.strip()))
    items += [(t.bbox[1], table_to_text(_table_rows(page, t))) for t in tables]
    return "\n".join(txt for _, txt in sorted(items, key=lambda it: it[0]))


_PAGE_NO = re.compile(
    r"^.{0,80}\b(page\s+\d+(\s*(/|sur)\s*\d+)?|\d+\s*(/|sur)\s*\d+)\s*$|^\s*[-–]?\s*\d+\s*[-–]?\s*$",
    re.IGNORECASE)


def strip_boilerplate(texts: list[str]) -> list[str]:
    """Retire, EN BORD DE PAGE uniquement (3 premieres / 3 dernieres lignes) :
      - les numeros de page imprimes ("page 3", "3 / 10", "- 3 -") ;
      - les en-tetes/pieds de page strictement identiques sur la plupart des pages (2 pages minimum).
    Ils polluent les chunks et peuvent faire citer un mauvais numero de page. Les titres qui ne different que
    par un chiffre ("Chapitre 1", "Chapitre 2"...) sont conserves."""
    n = len(texts)

    def edge_idx(lines):
        return set(range(min(3, len(lines)))) | set(range(max(0, len(lines) - 3), len(lines)))

    counts: dict[str, int] = {}
    if n >= 2:
        for t in texts:
            lines = t.splitlines()
            for i in edge_idx(lines):
                if lines[i].strip():
                    key = lines[i].strip().lower()
                    counts[key] = counts.get(key, 0) + 1
    limit = max(2, round(0.6 * n))
    out = []
    for t in texts:
        lines = t.splitlines()
        edge = edge_idx(lines)
        out.append("\n".join(
            l for i, l in enumerate(lines)
            if not (i in edge and (_PAGE_NO.match(l.strip()) or (n >= 2 and counts.get(l.strip().lower(), 0) >= limit)))))
    return out


def read_pdf(path: Path):
    """Retourne (titre_du_document, [(numero_page, texte), ...])."""
    raw, ocr_warned = [], False
    with pymupdf.open(path) as doc:
        meta_title = " ".join((doc.metadata or {}).get("title", "").split())
        for page in doc:
            text = page_text(page)
            if len(text.strip()) < 20:
                try:  # OCR si Tesseract est installe (PDF scannes)
                    tp = page.get_textpage_ocr(language=config.OCR_LANG, full=True)
                    text = page.get_text("text", textpage=tp)
                except Exception as e:
                    if not ocr_warned:   # une seule alerte par document, mais jamais en silence
                        print(f"[!] {path.name} : page sans texte et OCR impossible ({str(e).splitlines()[0][:90]}). "
                              f"Installez Tesseract + la langue « {config.OCR_LANG} » "
                              "(apt install tesseract-ocr tesseract-ocr-fra) ou changez RAG_OCR_LANG.", file=sys.stderr)
                        ocr_warned = True
            raw.append(text)
    pages = list(enumerate(strip_boilerplate(raw), 1))
    title = ""
    # titre : métadonnées du PDF si elles semblent saisies à la main (pas « Microsoft Word - doc1.docx »), sinon 1re ligne
    if len(meta_title) >= 5 and not re.search(r"(?i)^microsoft|\.(docx?|pdf|indd|odt|tex)$|^untitled|^sans titre", meta_title):
        title = meta_title[:120]
    for _, t in ([] if title else pages):
        for line in t.splitlines():
            if line.strip():
                title = line.strip()[:120]
                break
        if title:
            break
    return title or path.stem, pages


def get_collection(reset: bool = False):
    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(str(config.DB_DIR), settings=Settings(anonymized_telemetry=False))
    if reset:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(config.COLLECTION,
                                          metadata={"hnsw:space": "cosine", "embedder": embedder_id()})
    built_with = (col.metadata or {}).get("embedder")
    if built_with and built_with != embedder_id():
        raise SystemExit(f"La base a été indexée avec « {built_with} » mais le backend actuel est « {embedder_id()} ». "
                         "Relancez avec --reset (python ingest.py --reset) pour tout réindexer.")
    return col


class PDFPageReader(BaseReader):
    """Lecteur LlamaIndex : un Document PAR PAGE (PyMuPDF, avec tableaux et nettoyage des pieds de page).
    Le numéro de page, l'année, le type et le titre sont des métadonnées : c'est ce qui permet de citer la page exacte."""

    def load_data(self, file, extra_info: dict | None = None) -> list[Document]:
        path = Path(file)
        title, pages = read_pdf(path)
        year, dtype = guess_year(path.name), guess_type(path.name)
        return [Document(text=text, doc_id=f"{path.name}::p{n}",
                         metadata={"source": path.name, "page": n, "year": year, "doc_type": dtype, "title": title,
                                   **(extra_info or {})},
                         # seul le titre du document est ajouté au texte embarqué (aide la recherche) ;
                         # le LLM ne reçoit que le texte brut du passage
                         excluded_embed_metadata_keys=["source", "page", "year", "doc_type", "chunk"],
                         excluded_llm_metadata_keys=["source", "page", "year", "doc_type", "title", "chunk"])
                for n, text in pages]


class StructureChunker(TransformComponent):
    """Étape d'IngestionPipeline : Document (une page) -> passages (TextNode), en coupant d'abord sur les titres
    (Article N, 1. Titre…) puis sur la taille. Chaque passage hérite du numéro de page de son Document."""

    max_chars: int = config.MAX_CHARS
    overlap: int = config.OVERLAP
    min_chars: int = config.MIN_CHARS

    def __call__(self, nodes, **kwargs):
        out = []
        for doc in nodes:
            text = doc.get_content(metadata_mode=MetadataMode.NONE)
            for j, chunk in enumerate(chunk_page(text, self.max_chars, self.overlap, self.min_chars)):
                out.append(TextNode(
                    id_=f"{doc.metadata['source']}::p{doc.metadata['page']}::c{j}", text=chunk,
                    metadata={**doc.metadata, "chunk": j},
                    excluded_embed_metadata_keys=doc.excluded_embed_metadata_keys,
                    excluded_llm_metadata_keys=doc.excluded_llm_metadata_keys,
                    relationships={NodeRelationship.SOURCE: doc.as_related_node_info()}))
        return out


def ingest_files(paths: list[Path], reset: bool = False, verbose: bool = True) -> dict:
    """PDF -> Documents (PDFPageReader) -> passages (StructureChunker) -> embeddings -> ChromaDB (IngestionPipeline)."""
    configure_llamaindex()
    col = get_collection(reset)
    pipeline = IngestionPipeline(transformations=[StructureChunker(), get_embed_model()],
                                 vector_store=ChromaVectorStore(chroma_collection=col), disable_cache=True)
    reader, stats = PDFPageReader(), {}
    for path in paths:
        docs = reader.load_data(path)
        col.delete(where={"source": path.name})  # re-indexation propre
        nodes = pipeline.run(documents=docs)
        pages_with_text = {n.metadata["page"] for n in nodes}
        empty_pages = len(docs) - len(pages_with_text)
        year = docs[0].metadata["year"] if docs else guess_year(path.name)
        stats[path.name] = {"pages": len(docs), "chunks": len(nodes), "empty_pages": empty_pages, "year": year}
        if verbose:
            warn = f"  ({empty_pages} page(s) sans texte : PDF scanne ? installer Tesseract)" if empty_pages else ""
            print(f"[OK] {path.name}: {len(docs)} pages, {len(nodes)} chunks, annee {year}{warn}")
    return stats


def delete_document(name: str, delete_file: bool = True) -> int:
    """Retire un document de l'index (et de data/). Retourne le nombre de chunks supprimes."""
    name = Path(name).name
    col = get_collection()
    n = len(col.get(where={"source": name}, include=[])["ids"])
    col.delete(where={"source": name})
    f = config.DATA_DIR / name
    if delete_file and f.exists():
        f.unlink()
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--reset", action="store_true", help="vider la base avant d'indexer")
    args = ap.parse_args()
    paths = args.files or sorted(config.DATA_DIR.glob("*.pdf"))
    if not paths:
        sys.exit(f"Aucun PDF trouve dans {config.DATA_DIR}. Lancez d'abord `python make_sample_data.py` "
                 "ou copiez vos PDF dans data/.")
    ingest_files(paths, reset=args.reset)
    print(f"Base prete : {config.DB_DIR}  (backend embeddings : {config.EMBED_BACKEND})")


if __name__ == "__main__":
    main()
