"""Diagnostic de l'installation : Ollama, modèles, embeddings, index. À lancer sur VOTRE machine.

    python check_setup.py
"""
import sys

import config
from embeddings import embedder_id

ok_all = True


def check(label: str, ok: bool, detail: str = "", hint: str = ""):
    global ok_all
    ok_all &= ok
    print(f"[{'OK' if ok else 'ÉCHEC'}] {label}" + (f" - {detail}" if detail else ""))
    if not ok and hint:
        print(f"        -> {hint}")


def main():
    print(f"Backend embeddings : {embedder_id()} | LLM : {config.LLM_MODEL} | Ollama : {config.OLLAMA_HOST}\n")
    client, names = None, []
    try:
        import ollama

        c = ollama.Client(host=config.OLLAMA_HOST)
        names = [m.model for m in c.list().models]
        client = c
        check("Ollama joignable", True, f"{len(names)} modèle(s) installé(s)")
    except Exception as e:
        check("Ollama joignable", False, str(e)[:120], "installez Ollama (ollama.com) et lancez `ollama serve`")

    if client:
        # Ollama nomme les modèles « nom:tag » ; sans tag, c'est « :latest »
        has = lambda n: (n if ":" in n else n + ":latest") in names
        check(f"Modèle LLM « {config.LLM_MODEL} » présent", has(config.LLM_MODEL),
              hint=f"ollama pull {config.LLM_MODEL}")
        if config.EMBED_BACKEND == "ollama":
            check(f"Modèle d'embeddings « {config.OLLAMA_EMBED_MODEL} » présent", has(config.OLLAMA_EMBED_MODEL),
                  hint=f"ollama pull {config.OLLAMA_EMBED_MODEL}")
        try:
            r = client.chat(model=config.LLM_MODEL, messages=[{"role": "user", "content": "Réponds seulement : OK"}],
                            options={"num_predict": 8, "temperature": 0})
            check("Génération de test", True, repr(r["message"]["content"].strip()[:40]))
        except Exception as e:
            check("Génération de test", False, str(e)[:120], f"ollama pull {config.LLM_MODEL}")

    try:
        if config.EMBED_BACKEND == "ollama" and client is None:
            raise RuntimeError("Ollama injoignable (voir ci-dessus)")
        from embeddings import get_embedder

        vec = get_embedder().encode(["Combien d'absences sont tolérées ?"])[0]
        check("Embeddings", True, f"dimension {len(vec)}")
    except Exception as e:
        check("Embeddings", False, str(e)[:120], "ollama pull bge-m3 (ou pip install -r requirements-extra.txt avec RAG_EMBED_BACKEND=st)")

    try:
        from rag import Retriever

        r = Retriever()
        docs = r.documents()
        check("Index documentaire", bool(docs), f"{len(docs)} document(s), {len(r.ids)} passages",
              "copiez vos PDF dans data/ puis `python ingest.py --reset`")
    except Exception as e:
        check("Index documentaire", False, str(e)[:160], "python ingest.py --reset")

    print("\nTout est prêt." if ok_all else "\nCorrigez les points en échec ci-dessus.")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
