
"""Interface Streamlit : chat avec sources citees, filtre par annee, feedback, page admin.

    streamlit run app.py
"""
import hmac
import html
import json
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

import config
import rag

st.set_page_config(page_title="Assistant academique", layout="centered")

st.markdown(
    """<style>
    .block-container {max-width: 860px; padding-top: 1.5rem; padding-bottom: 6rem;}
    header[data-testid="stHeader"] {background: transparent;}
    /* bandeau d'en-tête */
    .hero {background: linear-gradient(135deg, #1E3A6D 0%, #2F5DA8 60%, #4C86D6 100%); color: #fff;
           border-radius: 18px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem;
           box-shadow: 0 6px 20px rgba(30,58,109,.18);}
    .hero h1 {color: #fff; font-size: 1.9rem; margin: 0 0 .35rem 0; padding: 0; font-weight: 700;}
    .hero p {color: rgba(255,255,255,.88); margin: 0; font-size: 1rem; line-height: 1.5;}
    .hero .badges {margin-top: .9rem;}
    .hero .badge {display: inline-block; background: rgba(255,255,255,.16); border-radius: 999px;
                  padding: 2px 12px; margin: 0 6px 4px 0; font-size: .78rem;}
    /* cartes de sources */
    .src-card {background: #fff; border: 1px solid #DCE3F0; border-left: 4px solid #2F5DA8;
               border-radius: 10px; padding: .7rem .9rem; margin: .5rem 0;}
    .src-head {font-weight: 600; font-size: .92rem; margin-bottom: .35rem;}
    .src-chip {display: inline-block; padding: 1px 9px; margin-left: 6px; border-radius: 999px;
               background: #E9EEF8; color: #2F5DA8; font-size: .74rem; font-weight: 600;}
    .src-body {font-size: .85rem; color: #4A5A73; white-space: pre-wrap; line-height: 1.45;}
    /* messages */
    [data-testid="stChatMessage"] {background: #fff; border: 1px solid #E1E7F2; border-radius: 14px;
                                   padding: .9rem 1rem; box-shadow: 0 1px 3px rgba(30,58,109,.05);}
    [data-testid="stChatMessage"] p {line-height: 1.6;}
    [data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {display: none;}
    /* boutons : questions suggérées */
    div.stButton > button {border-radius: 12px; border: 1px solid #C9D4EA; background: #fff;
                           transition: all .15s ease; text-align: left;}
    div.stButton > button:hover {border-color: #2F5DA8; color: #2F5DA8; background: #F1F5FC;
                                 transform: translateY(-1px);}
    section[data-testid="stSidebar"] {border-right: 1px solid #DCE3F0;}
    .foot {color: #7A889F; font-size: .78rem; text-align: center; margin-top: 1rem;}
    </style>""",
    unsafe_allow_html=True,
)

SUGGESTIONS = [
    "Combien d'absences sont tolérées en TP ?",
    "Quels sont les prérequis du cours INF301 ?",
    "Comment fonctionne la session de rattrapage ?",
    "Quelles sont les conditions pour passer en année supérieure ?",
]


# ----------------------------------------------------------------------- etat
@st.cache_resource(show_spinner="Chargement de la base documentaire...")
def load_retriever(_version: int):
    return rag.Retriever()


if "version" not in st.session_state:
    st.session_state.version = 0
if "msgs" not in st.session_state:
    st.session_state.msgs = []


def get_ret():
    try:
        return load_retriever(st.session_state.version)
    except Exception as e:
        st.session_state.load_error = str(e)
        return None


def log_feedback(entry: dict):
    entry["ts"] = datetime.now().isoformat(timespec="seconds")
    with open(config.FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def render_sources(hits):
    if not hits:
        return
    with st.expander(f"Sources ({len(hits)} passages)"):
        for h in hits:
            m = h["meta"]
            st.markdown(
                f'<div class="src-card"><div class="src-head">{html.escape(str(m["source"]))}'
                f'<span class="src-chip">page {html.escape(str(m["page"]))}</span>'
                f'<span class="src-chip">{html.escape(str(m["year"]))}</span>'
                f'<span class="src-chip">{html.escape(str(m["doc_type"]))}</span></div>'
                f'<div class="src-body">{html.escape(h["text"])}</div></div>',
                unsafe_allow_html=True)


def use_suggestion(text: str):
    st.session_state.pending = text


# -------------------------------------------------------------------- sidebar
retriever = get_ret()
with st.sidebar:
    st.markdown("### Paramètres")
    years = ["Toutes"] + (retriever.years() if retriever else [])
    default_idx = len(years) - 1 if len(years) > 1 else 0
    year = st.selectbox("Année universitaire", years, index=default_idx,
                        help="Filtre les documents pour ne pas mélanger les règles de différentes années.")
    if retriever:
        docs = retriever.documents()
        with st.expander(f"Documents indexés ({len(docs)})"):
            for d in docs:
                st.caption(f"{d['source']} — {d['pages']} p.")
    st.divider()
    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.msgs = []
        st.rerun()
    st.caption("Réponses générées par un modèle local à partir des documents du département. "
               "Le texte officiel fait foi.")

# hors des onglets : la zone de saisie reste collée en bas de la page
question = st.chat_input("Ex. : Combien d'absences sont tolérées en TP ?", disabled=retriever is None)
question = question or st.session_state.pop("pending", None)

tab_chat, tab_admin = st.tabs(["Assistant", "Administration"])

# ------------------------------------------------------------------------ chat
with tab_chat:
    st.markdown(
        """<div class="hero"><h1>Assistant académique</h1>
        <p>Posez vos questions sur le règlement, les syllabus et les procédures du département.
        Chaque réponse cite le document et la page.</p>
        <div class="badges"><span class="badge">100 % local</span>
        <span class="badge">Sources citées</span><span class="badge">N'invente pas</span></div></div>""",
        unsafe_allow_html=True)

    if retriever is None:
        err = st.session_state.get("load_error", "")
        if "indexée" in err:
            st.error(err)
        else:
            st.warning("Aucune base documentaire. Ajoutez des PDF dans `data/` puis lancez `python ingest.py` "
                       "(ou utilisez l'onglet Administration).")

    if retriever is not None and not st.session_state.msgs and not question:
        st.markdown("**Essayez une question :**")
        cols = st.columns(2)
        for i, text in enumerate(SUGGESTIONS):
            cols[i % 2].button(text, key=f"sug{i}", on_click=use_suggestion, args=(text,), use_container_width=True)

    for i, m in enumerate(st.session_state.msgs):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_sources(m.get("hits"))
                if m.get("flag"):
                    st.warning(m["flag"])

    if question:
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.msgs]
        st.session_state.msgs.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            t0 = time.time()
            with st.spinner("Recherche dans les documents..."):
                standalone, res = rag.retrieve(question, year=year, history=history, retriever=retriever)
            hits, flag, mode = res.hits, None, "llm"

            if not res.hits or not res.relevant:
                text, hits, mode = rag.refusal_for(res), [], "refusal"
                st.markdown(text)
            else:
                try:
                    text = st.write_stream(rag.generate(standalone, res, stream=True))
                    if rag.is_refusal(text):
                        hits, mode = [], "refusal"   # le LLM n'a rien trouvé : pas de sources trompeuses
                    bad = rag.check_citations(text, res.hits)
                    if bad:
                        flag = ("Certaines citations ne correspondent à aucun passage fourni : "
                                + ", ".join(f"{f} p.{p}" for f, p in bad) + ". Vérifiez dans les sources.")
                except Exception:
                    text, mode = rag.extractive_answer(res.hits, standalone), "extractive"
                    st.markdown(text)
            render_sources(hits)
            if flag:
                st.warning(flag)

            idx = len(st.session_state.msgs)
            st.session_state.msgs.append({"role": "assistant", "content": text, "hits": hits, "flag": flag})
            st.session_state.last = {"idx": idx, "question": question, "standalone": standalone,
                                     "answer": text, "mode": mode, "confidence": round(res.confidence, 3),
                                     "sources": [f"{h['meta']['source']}#p{h['meta']['page']}" for h in hits],
                                     "latency_s": round(time.time() - t0, 2)}

    last = st.session_state.get("last")
    if last and st.session_state.msgs and last["idx"] == len(st.session_state.msgs) - 1:
        c1, c2, _ = st.columns([1, 1.3, 5])
        if c1.button("Utile", key=f"up{last['idx']}"):
            log_feedback({**last, "rating": "up"})
            st.toast("Merci pour votre retour !")
        if c2.button("Pas utile", key=f"down{last['idx']}"):
            log_feedback({**last, "rating": "down"})
            st.toast("Retour enregistré. Contactez le secrétariat en cas de doute.")

    st.markdown('<div class="foot">Réponses générées localement à partir des documents indexés · '
                'le texte officiel fait foi</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------- admin
with tab_admin:
    st.subheader("Administration")
    if not config.ADMIN_PASSWORD:
        st.info("Onglet désactivé. Définissez la variable d'environnement `ADMIN_PASSWORD` pour l'activer.")
    else:
        pwd = st.text_input("Mot de passe", type="password")
        if pwd and hmac.compare_digest(pwd.encode(), config.ADMIN_PASSWORD.encode()):
            st.success("Connecté.")
            up = st.file_uploader("Ajouter des PDF (le nom doit contenir l'année, ex. syllabus_INF301_2025-2026.pdf)",
                                  type="pdf", accept_multiple_files=True)
            c1, c2 = st.columns(2)
            if c1.button("Indexer les fichiers ajoutés", disabled=not up):
                config.DATA_DIR.mkdir(exist_ok=True)
                paths = []
                for f in up:
                    # nom nettoye : un nom comme ../../x.pdf ne doit jamais sortir de data/
                    p = config.DATA_DIR / Path(f.name).name
                    p.write_bytes(f.getvalue())
                    paths.append(p)
                import ingest

                with st.spinner("Indexation..."):
                    stats = ingest.ingest_files(paths, verbose=False)
                st.session_state.version += 1
                st.cache_resource.clear()
                st.success(f"{len(stats)} document(s) indexé(s).")
                st.json(stats)
            if c2.button("Tout réindexer (repartir de zéro)"):
                import ingest

                paths = sorted(config.DATA_DIR.glob("*.pdf"))
                with st.spinner("Réindexation complète..."):
                    stats = ingest.ingest_files(paths, reset=True, verbose=False)
                st.session_state.version += 1
                st.cache_resource.clear()
                st.success(f"{len(stats)} document(s) réindexé(s).")
            if retriever and retriever.documents():
                st.divider()
                to_del = st.selectbox("Retirer un document de la base", [d["source"] for d in retriever.documents()])
                if st.button("Supprimer ce document (index + fichier)"):
                    import ingest

                    n = ingest.delete_document(to_del)
                    st.session_state.version += 1
                    st.cache_resource.clear()
                    st.success(f"{to_del} supprimé ({n} passages retirés).")
                    st.rerun()
            if config.FEEDBACK_FILE.exists():
                rows = [json.loads(l) for l in config.FEEDBACK_FILE.read_text(encoding="utf-8").splitlines() if l]
                st.write(f"Retours utilisateurs : {len(rows)} "
                         f"({sum(r['rating'] == 'down' for r in rows)} « pas utile »)")
                st.download_button("Télécharger feedback.jsonl", config.FEEDBACK_FILE.read_bytes(),
                                   file_name="feedback.jsonl")
        elif pwd:
            st.error("Mot de passe incorrect.")