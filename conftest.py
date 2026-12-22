"""Environnement de test isole : base, donnees et PDF d'exemple dans un dossier temporaire,
embeddings 'hash' (hors-ligne). Les variables doivent etre posees AVANT l'import de config."""
import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="rag_tests_"))
os.environ.update({
    "RAG_EMBED_BACKEND": "hash",
    "RAG_DATA_DIR": str(_TMP / "data"),
    "RAG_DB_DIR": str(_TMP / "db"),
    "RAG_FEEDBACK_FILE": str(_TMP / "feedback.jsonl"),
    "ADMIN_PASSWORD": "secret-test",
    "RAG_RERANK": "0",
})

import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def indexed_corpus():
    import ingest
    import make_sample_data
    import make_test_corpus

    make_sample_data.main()
    make_test_corpus.generate_pdfs(verbose=False)
    ingest.ingest_files(sorted(Path(os.environ["RAG_DATA_DIR"]).glob("*.pdf")), reset=True, verbose=False)
    return _TMP


class FakeOllama:
    """Faux client `ollama.Client` : pas de serveur, réponses scriptées au format réel du client (ollama.ChatResponse).
    Il est injecté sous le LLM Ollama de LlamaIndex : tout le chemin LlamaIndex -> client est donc exercé."""

    def __init__(self, reply="", fail=False):
        self.reply, self.fail, self.calls = reply, fail, []

    def chat(self, model, messages, stream=False, options=None, **kwargs):
        import ollama

        self.calls.append({"model": model, "messages": messages, "options": options, "stream": stream})
        if self.fail:
            raise ConnectionError("Ollama injoignable")
        msg = lambda text: ollama.ChatResponse(model=model, message=ollama.Message(role="assistant", content=text))
        if stream:
            return iter(msg(w + " ") for w in self.reply.split())
        return msg(self.reply)


@pytest.fixture
def fake_ollama(monkeypatch):
    import rag

    def install(reply="", fail=False):
        fake = FakeOllama(reply, fail)
        monkeypatch.setattr(rag, "_client", lambda: fake)
        return fake

    return install
