"""Backends d'embeddings interchangeables : st (bge-m3), ollama, hash (tests hors-ligne)."""
import hashlib
import math
from functools import lru_cache

import config
from text_utils import tokenize


class HashEmbedder:
    """Sac de mots + bigrammes hashes (dimension fixe, deterministe). Aucune dependance, aucun
    telechargement. Qualite bien inferieure a bge-m3 : sert a tester le pipeline sans reseau."""

    name = "hash"
    dim = 2048

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        vec = [0.0] * self.dim
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if "_" not in f else 0.5
        vec = [1 + math.log(v) if v > 0 else 0.0 for v in vec]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class STEmbedder:
    name = "st"

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(config.EMBED_MODEL)

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=16).tolist()


class OllamaEmbedder:
    name = "ollama"

    def __init__(self):
        import ollama

        self.client = ollama.Client(host=config.OLLAMA_HOST)

    def encode(self, texts: list[str]) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), 16):
            res = self.client.embed(model=config.OLLAMA_EMBED_MODEL, input=texts[i : i + 16])
            for v in res["embeddings"]:
                n = math.sqrt(sum(x * x for x in v)) or 1.0
                out.append([x / n for x in v])
        return out


def embedder_id() -> str:
    """Identifiant du backend/modèle d'embeddings : stocké avec l'index pour détecter un changement de modèle."""
    model = {"st": config.EMBED_MODEL, "ollama": config.OLLAMA_EMBED_MODEL}.get(config.EMBED_BACKEND, "")
    return f"{config.EMBED_BACKEND}:{model}" if model else config.EMBED_BACKEND


def _make_local_embedding_class():
    from typing import Any

    from llama_index.core.base.embeddings.base import BaseEmbedding
    from pydantic import PrivateAttr

    class _LocalEmbedding(BaseEmbedding):
        """Adaptateur LlamaIndex : expose nos backends (ollama / st / hash) comme modèle d'embeddings LlamaIndex.
        Les embeddings de requêtes sont mis en cache (la recherche hybride interroge deux fois le même texte)."""

        _backend: Any = PrivateAttr()
        _qcache: dict = PrivateAttr(default_factory=dict)

        def __init__(self, backend, **kwargs):
            super().__init__(model_name=embedder_id(), embed_batch_size=16, **kwargs)
            self._backend = backend
            self._qcache = {}

        @classmethod
        def class_name(cls) -> str:
            return "LocalEmbedding"

        def _get_query_embedding(self, query: str):
            if query not in self._qcache:
                self._qcache[query] = self._backend.encode([query])[0]
            return self._qcache[query]

        def _get_text_embedding(self, text: str):
            return self._backend.encode([text])[0]

        def _get_text_embeddings(self, texts):
            return self._backend.encode(list(texts))

        async def _aget_query_embedding(self, query: str):
            return self._get_query_embedding(query)

    return _LocalEmbedding


@lru_cache(maxsize=1)
def get_embed_model():
    """Modèle d'embeddings au format LlamaIndex (utilisé par VectorStoreIndex, IngestionPipeline, retrievers)."""
    return _make_local_embedding_class()(get_embedder())


def configure_llamaindex():
    """Fixe les valeurs par défaut de LlamaIndex pour qu'aucun composant ne tente d'appeler un service externe
    (par défaut LlamaIndex utilise OpenAI quand aucun modèle n'est indiqué : inacceptable pour un outil local)."""
    from llama_index.core import Settings
    from llama_index.core.llms import MockLLM

    Settings.llm = MockLLM()
    Settings.embed_model = get_embed_model()


@lru_cache(maxsize=1)
def get_embedder():
    backend = config.EMBED_BACKEND
    if backend == "hash":
        return HashEmbedder()
    if backend == "ollama":
        return OllamaEmbedder()
    if backend == "st":
        return STEmbedder()
    raise ValueError(f"RAG_EMBED_BACKEND inconnu : {backend!r} (st | ollama | hash)")
