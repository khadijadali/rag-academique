# rag-academique — assistant académique 100 % local (RAG)

Répond aux questions des étudiants (règlement, syllabus, procédures) à partir des PDF du département, en citant le document et la page. Tout tourne en local : LlamaIndex, ChromaDB, Llama 3.1 8B (Ollama), Streamlit. Aucune donnée ne quitte la machine.

Projet réalisé lors de mon stage d'été 2026 à Tek-up.

**Statut :** pipeline complet, 41 tests automatisés. Recherche évaluée avec bge-m3 (résultats plus bas). Fidélité des réponses de Llama 3.1 (citations valides) : mesure en cours.



## Assistant académique local (RAG) — règlement, syllabus et procédures

Un chatbot 100 % local qui répond aux questions des étudiants (prérequis, absences, examens, démarches…) uniquement à partir des PDF du département, en citant le document et la page : `[reglement_2025-2026.pdf, p.2]`. Aucune donnée ne quitte le réseau de l'université : documents, base vectorielle et modèle de langue tournent sur votre serveur.

Le projet suit la pile demandée par le sujet : LlamaIndex + PyMuPDF (ingestion), ChromaDB (recherche vectorielle), Llama-3.1-8B-Instruct via Ollama (génération locale), Streamlit (interface).

```
PDF ─▶ PDFPageReader (LlamaIndex + PyMuPDF : 1 Document/page, tableaux, nettoyage) ─▶ IngestionPipeline :
       StructureChunker (passages + n° de page) ─▶ embeddings bge-m3 ─▶ ChromaVectorStore (ChromaDB)
                                                                                                         │
Question ─▶ (reformulation) ─▶ QueryFusionRetriever = VectorIndexRetriever + BM25 (RRF, filtre année) ◀───┘
                                   │  (reranker optionnel)
                                   ▼
                 seuil de pertinence ──non──▶ « Je n'ai pas trouvé… » (le LLM n'est même pas appelé)
                                   │oui
                                   ▼
                 LLM Ollama de LlamaIndex (Llama 3.1 8B, température 0, prompt ancré) ─▶ réponse + [fichier, p.N]
                                   ▼
                 vérification : chaque citation correspond-elle à un passage fourni ? sinon avertissement
```

## Ce qui est garanti par le code (et testé)

| Garde-fou | Où |
|---|---|
| Chaque chunk garde le numéro de page exact (lecture page par page) | `ingest.py` |
| Tableaux (ex. calendrier d'examens) : une ligne = `Date: … ; Matière: … ; Salle: …`, le lien colonne/valeur est conservé | `ingest.py` |
| Pieds de page / numéros de page imprimés retirés (ils pollueraient les chunks) ; les titres « Chapitre N » sont conservés | `ingest.py` |
| Filtre par année universitaire (défaut : la plus récente) : on ne mélange pas les règles 2024 et 2026 | `retrieval.py`, `app.py` |
| Refus si rien de pertinent (seuil de similarité OU critère lexical) : le LLM n'est pas appelé | `retrieval.py`, `rag.py` |
| LlamaIndex configuré pour ne jamais appeler un service externe (son défaut serait OpenAI) | `embeddings.py` |
| Code de cours inexistant (ex. INF999) → refus explicite, même si un passage « ressemble » | `retrieval.py` |
| INF301, inf 301, INF-301 sont reconnus comme le même code | `text_utils.py` |
| Citations vérifiées : toute citation absente des passages fournis est signalée à l'utilisateur | `rag.py`, `app.py` |
| Ollama en panne → on affiche les extraits les plus pertinents, jamais une réponse inventée | `rag.py` |
| Modèle d'embeddings changé sans réindexer → message clair (au lieu d'une erreur de dimension) | `retrieval.py`, `ingest.py` |

## Installation de zéro

Prérequis : Python 3.10+, 16 Go de RAM (un GPU accélère nettement ; sur CPU, comptez 10 à 60 s par réponse).

```bash
# 1. Environnement
cd rag-academique
python -m venv venv && source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt

# 2. Modèles locaux (installer Ollama depuis https://ollama.com)
ollama pull llama3.1:8b      # LLM de génération (~5 Go)
ollama pull bge-m3           # embeddings multilingues, très bon en français (~1,2 Go)

# 3. Vérifier que tout est prêt
python check_setup.py

# 4. Indexer les PDF (16 PDF d'exemple fictifs sont déjà dans data/)
python ingest.py --reset

# 5. Lancer l'interface
streamlit run app.py          # http://localhost:8501
```

En ligne de commande : `python rag.py "Combien d'absences sont tolérées ?"` (`--year all` pour toutes les années).
![Capture de l'interface](1798147090525_image.png)

## Correspondance avec le sujet

| Demandé | Réalisé |
|---|---|
| Ingestion : LangChain ou LlamaIndex + PyMuPDF | `PDFPageReader` (lecteur LlamaIndex sur PyMuPDF), `StructureChunker` (transformation) et `IngestionPipeline` |
| Recherche vectorielle : ChromaDB ou LanceDB | `ChromaVectorStore` + `VectorStoreIndex` + `VectorIndexRetriever` (ChromaDB), complétés par BM25 et `QueryFusionRetriever` |
| LLM local : Llama-3.1-8B-Instruct via Ollama ou vLLM | LLM Ollama de LlamaIndex, modèle `llama3.1:8b` (version Instruct) |
| Interface Streamlit, intégrable à une page ou un intranet | `app.py` ; intégration par iframe décrite plus bas |
| Citer le document et la page exacts | métadonnées `source` / `page` sur chaque passage + vérification des citations |

## Utiliser vos propres documents

Copiez vos PDF dans `data/`. Mettez l'année dans le nom : `reglement_2025-2026.pdf`, `syllabus_INF301_2025-2026.pdf` (elle sert au filtre par année). Le type (règlement, syllabus, guide…) est deviné d'après le nom.

`python ingest.py --reset` — ou l'onglet Administration de l'interface (mot de passe `ADMIN_PASSWORD`) pour ajouter, supprimer ou réindexer sans toucher au serveur.

**PDF scannés :** installez Tesseract et la langue française (`apt install tesseract-ocr tesseract-ocr-fra`) ; l'OCR est tenté automatiquement sur les pages sans texte (langue réglable : `RAG_OCR_LANG`). S'il est impossible, `ingest.py` l'écrit explicitement et signale les pages vides.

**À chaque nouveau semestre :** ajoutez les nouveaux PDF (nouvelle année dans le nom). Les anciens restent consultables via le filtre.

## Évaluer et régler (indispensable avant le déploiement)

```bash
python eval.py              # recherche : hit@1/3/5, MRR (vecteurs / BM25 / hybride) + test des refus
python eval.py --with-llm   # + fidélité des réponses : citations valides et bonne page citée (nécessite Ollama)
```

Écrivez vos 40 à 50 vraies questions d'étudiants dans `eval_questions.json` (`"expected"` = document + page ; `"out_of_scope": true` pour les questions qui doivent être refusées). Le script écrit `eval_results.md` (tableaux pour le rapport) et propose une valeur de `RAG_SIM_MIN` : le seuil par défaut (0,45) est une valeur de départ, à calibrer sur vos documents.

### Résultats d'évaluation

Mesures avec **bge-m3** (embeddings) sur les 16 PDF d'exemple fictifs (68 passages) : 65 questions dans le périmètre et 8 hors sujet.

| Stratégie | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| Vecteurs seuls | 85 % | 95 % | 98 % | 0,89 |
| BM25 seul | 88 % | 97 % | 100 % | 0,93 |
| Hybride (RRF) | 88 % | 98 % | 100 % | 0,92 |

- Questions du périmètre auxquelles le système répond : **100 %**.
- Questions hors sujet correctement refusées : **88 %** (7/8).
- Sur ce petit corpus, la recherche hybride apporte peu par rapport à BM25 seul : les documents partagent beaucoup de vocabulaire avec les questions. L'écart pourrait être plus net sur un corpus plus grand ou plus varié.
- La similarité du meilleur passage se chevauche entre questions du périmètre (min. 0,52) et hors périmètre (max. 0,53) : le seuil seul ne suffit pas à refuser, c'est le critère lexical qui compense.
- Cas raté : « Quels sont les frais d'inscription ? » : le guide évoque les frais sans en donner le montant, la recherche remonte un passage proche. Seul le LLM pourrait répondre « non trouvé ».
- « Peut-on utiliser ChatGPT dans le cours IA401 ? » arrive au rang 4 : le syllabus parle d'« IA générative ».
- Fidélité des réponses de Llama 3.1 (citations valides, bonne page citée) : **mesure en cours**.

**Limites de cette mesure :** corpus petit et fictif. Ces chiffres valident le pipeline, pas la qualité sur de vrais documents.

## Déploiement sur l'intranet

- **Docker :** `docker compose up -d --build` (Ollama sur la machine hôte ; `OLLAMA_HOST` pour changer).
- **Nom du serveur (important) :** définissez `STREAMLIT_BROWSER_SERVER_ADDRESS=assistant.univ.example` (ou `SERVER_ADDRESS` avec Docker). Streamlit l'utilise pour autoriser l'origine des WebSocket/uploads ; sans lui, il tente en plus de détecter son IP publique au démarrage (requête sortante vers `checkip.amazonaws.com`, sans conséquence si elle échoue).
- **HTTPS + page du département :** placez Streamlit derrière Nginx (proxy WebSocket obligatoire) puis intégrez-le avec `<iframe src="https://assistant.univ.example" style="width:100%;height:700px;border:0"></iframe>`.
- **Plusieurs utilisateurs en même temps :** Ollama traite les requêtes en file ; pour un fort trafic, passez à vLLM (API compatible OpenAI : adaptez `generate()` dans `rag.py`).
- **Confidentialité :** télémétrie Chroma et Streamlit désactivées ; après le premier téléchargement des modèles, le serveur peut fonctionner sans accès Internet. L'onglet Administration est protégé par mot de passe mais ne remplace pas une authentification du reverse proxy (SSO universitaire) si l'application est exposée.
- `feedback.jsonl` (👍/👎 des étudiants) contient les questions posées : à traiter comme des données personnelles.

## Structure

| Fichier | Rôle |
|---|---|
| `ingest.py` | `PDFPageReader` + `StructureChunker` + `IngestionPipeline` LlamaIndex → ChromaDB (`--reset`, `delete_document`) |
| `retrieval.py` | `VectorIndexRetriever` + BM25 français + `QueryFusionRetriever`, reranker optionnel, filtre année, seuils de pertinence |
| `rag.py` | reformulation, prompt, génération avec le LLM Ollama de LlamaIndex, vérification des citations, repli sans LLM |
| `app.py` | interface Streamlit : chat, sources dépliables, 👍/👎, onglet Administration |
| `embeddings.py`, `text_utils.py` | backends d'embeddings (ollama, st, hash), tokenisation française |
| `eval.py`, `eval_questions.json` | évaluation et calibration |
| `check_setup.py` | diagnostic de l'installation |
| `make_sample_data.py`, `make_test_corpus.py` | génèrent les 16 PDF d'exemple fictifs (+ questions d'évaluation vérifiées) |
| `tests/`, `conftest.py` | 41 tests (`pip install -r requirements-dev.txt && pytest`) |

Configuration : variables d'environnement ou fichier `.env` (voir `.env.example`, documenté dans `config.py`).

## Ce qui a été testé… et ce qui ne l'a pas été

**Testé automatiquement** (41 tests + exécution réelle de l'application dans un navigateur) : ingestion de PDF réels (paragraphes, tableaux, pieds de page), numéros de page, chunking, recherche hybride, filtre d'année, refus, codes de cours, vérification de citations, repli sans LLM, interface Streamlit (chat, sources, avertissements, administration), formats de réponse du client Ollama, composants LlamaIndex (lecteur, découpage, pipeline, fusion de recherche, conversion exacte des similarités, absence d'appel à un service externe).

**Vérifié sur ma machine avec les vrais modèles :** `check_setup.py` (Ollama joignable, `llama3.1:8b` et `bge-m3` présents, génération de test et embeddings de dimension 1024), indexation des 16 PDF avec bge-m3 et évaluation de la recherche (résultats ci-dessus).

**Pas encore mesuré :** la fidélité des réponses générées par Llama 3.1 8B (citations valides et bonne page citée) avec `python eval.py --with-llm`, et la qualité sur de vrais documents plutôt que sur le corpus fictif.

**Limites connues :** un modèle de 8 Mrd de paramètres peut mal lire un tableau complexe ou ignorer une consigne de format (d'où la vérification des citations) ; une règle qui s'étend sur deux pages est découpée par page (la citation reste exacte, mais le passage peut être incomplet) ; l'OCR dépend de la qualité du scan ; les réponses ne remplacent pas le texte officiel.

## Dépannage

| Symptôme | Cause / solution |
|---|---|
| « Base indexée avec « hash »… » | l'index a été construit avec un autre modèle : `python ingest.py --reset` |
| « Ollama est indisponible » dans le chat | `ollama serve` ; `python check_setup.py` ; vérifier `OLLAMA_HOST` |
| Trop de refus (« je n'ai pas trouvé ») | baisser `RAG_SIM_MIN` après `python eval.py` ; vérifier que les PDF ont du texte |
| Réponses hors sujet acceptées | monter `RAG_SIM_MIN` ; activer `RAG_RERANK=1` |
| Pages « sans texte » à l'indexation | PDF scanné : installer Tesseract |
