
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Lit un fichier .env (CLE=valeur) sans ecraser les variables deja definies."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                value = value.strip()
                if value[:1] in "\"'":                   # valeur entre guillemets : on garde tout
                    value = value.strip("\"'")
                else:                                    # sinon, un commentaire en fin de ligne commence par " #"
                    value = re.split(r"(?:^|\s+)#", value, maxsplit=1)[0].strip()
                os.environ.setdefault(key.strip(), value)


_load_dotenv()
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))
DB_DIR = Path(os.getenv("RAG_DB_DIR", ROOT / "db"))
FEEDBACK_FILE = Path(os.getenv("RAG_FEEDBACK_FILE", ROOT / "feedback.jsonl"))
COLLECTION = "docs"

# --- Embeddings ------------------------------------------------------------
# ollama : bge-m3 servi par Ollama (defaut : un seul outil a installer, pas de PyTorch)
# st     : sentence-transformers (BAAI/bge-m3), pip install -r requirements-extra.txt
# hash   : embeddings lexicaux hors-ligne, UNIQUEMENT pour tests/demo sans telechargement
EMBED_BACKEND = os.getenv("RAG_EMBED_BACKEND", "ollama")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "BAAI/bge-m3")
OLLAMA_EMBED_MODEL = os.getenv("RAG_OLLAMA_EMBED_MODEL", "bge-m3")

# --- LLM local ---------------------------------------------------------------
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "llama3.1:8b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_NUM_CTX = int(os.getenv("RAG_NUM_CTX", "8192"))
LLM_TIMEOUT = float(os.getenv("RAG_LLM_TIMEOUT", "300"))   # secondes (le 1er appel charge le modele en memoire)

# --- Recherche ---------------------------------------------------------------
TOP_K = int(os.getenv("RAG_TOP_K", "5"))          # passages donnes au LLM
CANDIDATES = int(os.getenv("RAG_CANDIDATES", "20"))  # candidats avant fusion / reranking
RERANK = os.getenv("RAG_RERANK", "0") == "1"
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# Seuil de similarite cosinus du meilleur passage : en dessous, on refuse de repondre.
# A CALIBRER sur vos documents avec `python eval.py` (il propose une valeur).
_DEFAULT_SIM_MIN = {"st": 0.45, "ollama": 0.45, "hash": 0.25}.get(EMBED_BACKEND, 0.45)
SIM_MIN = float(os.getenv("RAG_SIM_MIN", _DEFAULT_SIM_MIN))

# Second critere de pertinence (lexical) : un passage est aussi juge pertinent si le meilleur
# resultat BM25 contient au moins LEX_MIN_MATCH mots-cles de la question ET au moins
# LEX_COVERAGE de ses mots-cles. Utile pour les codes de cours (INF301) mal vus par les embeddings.
LEX_GATE = os.getenv("RAG_LEX_GATE", "1") == "1"
LEX_MIN_MATCH = int(os.getenv("RAG_LEX_MIN_MATCH", "2"))
LEX_COVERAGE = float(os.getenv("RAG_LEX_COVERAGE", "0.5"))

# --- Decoupage ---------------------------------------------------------------
MAX_CHARS = int(os.getenv("RAG_MAX_CHARS", "900"))
OVERLAP = int(os.getenv("RAG_OVERLAP", "150"))
MIN_CHARS = int(os.getenv("RAG_MIN_CHARS", "120"))

# --- OCR (PDF scannes) : necessite Tesseract + les donnees de langue (apt install tesseract-ocr-fra)
OCR_LANG = os.getenv("RAG_OCR_LANG", "fra")

# --- Admin -------------------------------------------------------------------
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")  # vide = onglet admin desactive