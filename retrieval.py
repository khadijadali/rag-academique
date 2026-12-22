"""Recherche hybride avec LlamaIndex : vecteurs (VectorIndexRetriever sur ChromaDB) + BM25 français,
fusion RRF (QueryFusionRetriever), reranking optionnel, filtre par année et garde-fous de pertinence.

Composants LlamaIndex utilisés : VectorStoreIndex / ChromaVectorStore, VectorIndexRetriever, BaseRetriever (BM25 maison,
car la tokenisation française et les codes de cours INF301 demandent un traitement spécifique), QueryFusionRetriever,
SentenceTransformerRerank (option).
"""
import math
import re
from dataclasses import dataclass, field

import chromadb
from chromadb.config import Settings
from llama_index.core import VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever, VectorIndexRetriever
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.core.vector_stores.utils import metadata_dict_to_node
from llama_index.vector_stores.chroma import ChromaVectorStore
from rank_bm25 import BM25Okapi

import config
from embeddings import configure_llamaindex, embedder_id, get_embed_model
from text_utils import CODE_RE, strip_accents, tokenize


def course_codes(text: str) -> set[str]:
    """Codes de cours du type INF301 / inf 301 / MAT-201 (en minuscules, sans espace)."""
    return {a + b for a, b in CODE_RE.findall(strip_accents(text.lower()))}


def cosine_from_llamaindex(score: float) -> float:
    """Le magasin Chroma de LlamaIndex renvoie exp(-distance) ; avec la distance cosinus d = 1 - cos on retrouve le
    cosinus. Nos seuils de pertinence (RAG_SIM_MIN) sont exprimés en cosinus."""
    return 1.0 + math.log(max(min(score, 1.0), 1e-12))


@dataclass
class SearchResult:
    hits: list = field(default_factory=list)   # [{id, text, meta, rrf, vec_sim}]
    confidence: float = 0.0                    # similarité cosinus du meilleur passage (vecteurs)
    relevant: bool = False                     # seuil de similarité OU critère lexical
    lexical_coverage: float = 0.0              # part des mots-clés de la question dans le meilleur passage BM25
    lexical_matches: int = 0
    unknown_codes: list = field(default_factory=list)  # codes de cours cités mais absents des documents


def _text_for_search(node) -> str:
    return f"{node.metadata.get('title', '')}\n{node.get_content(MetadataMode.NONE)}"


class BM25Index:
    """Index BM25 (rank_bm25) construit une fois sur tous les passages, avec la tokenisation française du projet."""

    def __init__(self, nodes):
        self.nodes = nodes
        self.bm25 = BM25Okapi([tokenize(_text_for_search(n)) or ["_"] for n in nodes]) if nodes else None

    def search(self, query: str, year: str | None, n: int) -> list[NodeWithScore]:
        toks = tokenize(query)
        if not toks or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(toks)
        ranked = sorted(((s, i) for i, s in enumerate(scores)
                         if s > 0 and (year is None or self.nodes[i].metadata.get("year") == year)), reverse=True)
        return [NodeWithScore(node=self.nodes[i], score=float(s)) for s, i in ranked[:n]]


class FrenchBM25Retriever(BaseRetriever):
    """Retriever LlamaIndex autour de BM25Index (filtre par année inclus)."""

    def __init__(self, index: BM25Index, year: str | None = None, top_k: int = 20):
        self._index, self._year, self._top_k = index, year, top_k
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return self._index.search(query_bundle.query_str, self._year, self._top_k)


class Retriever:
    def __init__(self):
        configure_llamaindex()
        self.embedder = get_embed_model()
        client = chromadb.PersistentClient(str(config.DB_DIR), settings=Settings(anonymized_telemetry=False))
        self.col = client.get_collection(config.COLLECTION)
        built_with = (self.col.metadata or {}).get("embedder")
        if built_with and built_with != embedder_id():
            raise RuntimeError(f"Base indexée avec « {built_with} », backend actuel « {embedder_id()} » : "
                               "lancez `python ingest.py --reset` pour réindexer avec le modèle actuel.")
        res = self.col.get(include=["documents", "metadatas"])
        self.ids, self.docs, self.metas = res["ids"], res["documents"], res["metadatas"]
        if self.metas and "_node_content" not in self.metas[0]:
            raise RuntimeError("Base indexée par une ancienne version du projet (format incompatible avec LlamaIndex) : "
                               "lancez `python ingest.py --reset` pour la reconstruire.")
        self.index = VectorStoreIndex.from_vector_store(ChromaVectorStore(chroma_collection=self.col),
                                                        embed_model=self.embedder)
        nodes = []
        for text, md in zip(self.docs, self.metas):
            node = metadata_dict_to_node(md)       # même reconstruction que le chemin vectoriel (fusion par hash)
            node.set_content(text)
            nodes.append(node)
        self.bm25_index = BM25Index(nodes)
        self.known_codes = set().union(*(course_codes(f"{m.get('title', '')} {d}")
                                         for d, m in zip(self.docs, self.metas))) if self.docs else set()
        self.code_prefixes = {c[:-3] for c in self.known_codes}
        self._reranker = None

    # ------------------------------------------------------------------ infos
    def years(self) -> list[str]:
        return sorted({m["year"] for m in self.metas})

    def documents(self) -> list[dict]:
        agg = {}
        for m in self.metas:
            d = agg.setdefault(m["source"], {"source": m["source"], "year": m["year"], "type": m["doc_type"],
                                             "pages": set(), "chunks": 0})
            d["pages"].add(m["page"])
            d["chunks"] += 1
        return [{**d, "pages": len(d["pages"])} for d in sorted(agg.values(), key=lambda x: x["source"])]

    # ---------------------------------------------------------------- recherche
    @staticmethod
    def _filters(year):
        if not year:
            return None
        return MetadataFilters(filters=[MetadataFilter(key="year", value=year, operator=FilterOperator.EQ)])

    def _rerank(self, query: str, nodes: list[NodeWithScore], k: int) -> list[NodeWithScore]:
        if self._reranker is None:
            from llama_index.core.postprocessor import SentenceTransformerRerank

            self._reranker = SentenceTransformerRerank(model=config.RERANK_MODEL, top_n=k)
        self._reranker.top_n = k
        return self._reranker.postprocess_nodes(nodes, query_str=query)

    def search(self, query: str, k: int = config.TOP_K, year: str | None = None,
               mode: str = "hybrid", rerank: bool | None = None) -> SearchResult:
        """mode : 'vector' | 'bm25' | 'hybrid'."""
        year = None if year in (None, "", "Toutes") else year
        n = config.CANDIDATES
        allowed = sum(1 for m in self.metas if year is None or m["year"] == year)
        if not allowed:
            return SearchResult()
        bundle = QueryBundle(query_str=query)

        vec_ret = VectorIndexRetriever(index=self.index, similarity_top_k=min(n, allowed), filters=self._filters(year))
        bm_ret = FrenchBM25Retriever(self.bm25_index, year, n)
        vec_nodes = vec_ret.retrieve(bundle)
        sims = {r.node.node_id: cosine_from_llamaindex(r.score or 0.0) for r in vec_nodes}
        confidence = max(sims.values(), default=0.0)
        lex = bm_ret.retrieve(bundle)

        if mode == "vector":
            fused = vec_nodes
        elif mode == "bm25":
            fused = lex
        else:  # Reciprocal Rank Fusion (LlamaIndex) ; MockLLM : pas de génération de requêtes, aucun appel externe
            fused = QueryFusionRetriever([vec_ret, bm_ret], llm=MockLLM(), mode="reciprocal_rerank",
                                         similarity_top_k=n, num_queries=1, use_async=False).retrieve(bundle)

        use_rerank = config.RERANK if rerank is None else rerank
        top = self._rerank(query, fused[:n], k) if (use_rerank and fused) else fused[:k]
        hits = []
        for r in top:
            hit = {"id": r.node.node_id, "text": r.node.get_content(MetadataMode.NONE), "meta": dict(r.node.metadata),
                   "rrf": r.score, "vec_sim": sims.get(r.node.node_id)}
            if use_rerank:
                hit["rerank"] = float(r.score)
            hits.append(hit)

        # Critère lexical : couverture des mots-clés de la question par le meilleur passage BM25
        matches, coverage = 0, 0.0
        qset = set(tokenize(query))
        if lex and qset:
            matches = len(qset & set(tokenize(_text_for_search(lex[0].node))))
            coverage = matches / len(qset)
        lexical_ok = (config.LEX_GATE and matches >= config.LEX_MIN_MATCH
                      and coverage >= config.LEX_COVERAGE)
        # Garde-fou : la question cite un code de cours (préfixe connu, ex. INF) qui n'existe dans aucun
        # document (ex. INF999) -> on refuse, même si un passage 'ressemble' à la question.
        qcodes = {c for c in course_codes(query) if c[:-3] in self.code_prefixes}
        unknown = sorted(c.upper() for c in qcodes - self.known_codes)
        code_ok = not qcodes or bool(qcodes & self.known_codes)
        return SearchResult(hits=hits, confidence=confidence,
                            relevant=bool(fused) and code_ok and (confidence >= config.SIM_MIN or lexical_ok),
                            lexical_coverage=coverage, lexical_matches=matches,
                            unknown_codes=[] if code_ok else unknown)
