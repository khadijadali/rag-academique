"""Génère 10 PDF FICTIFS supplémentaires (accents, tableaux, en-têtes/pieds de page, deux années) pour tester le projet
sur un corpus plus riche que celui de make_sample_data.py, et ajoute les questions d'évaluation correspondantes.

    python make_test_corpus.py          # écrit les PDF dans data/ et complète eval_questions.json

Chaque question est vérifiée : la phrase-preuve doit figurer sur la page attendue du PDF généré.
Tout est inventé (département, enseignants, règles) : ne pas utiliser comme source réelle.
"""
import json
import re
import unicodedata
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config

H, P, T = "h", "p", "t"

DOCS = {
    # ------------------------------------------------------------------ 2025-2026
    "catalogue_cours_2025-2026.pdf": ("Catalogue des cours 2025-2026 (exemple fictif)", [
        [(H, "INF102 - Algorithmique"),
         (P, "Semestre 2, 5 crédits ECTS. Prérequis : aucun. Introduction à la conception d'algorithmes, aux structures de données "
             "et à la complexité."),
         (H, "INF201 - Bases de données relationnelles"),
         (P, "Semestre 3, 5 crédits ECTS. Prérequis : INF102. Modèle relationnel, SQL, normalisation."),
         (H, "INF210 - Programmation Python"),
         (P, "Semestre 3, 4 crédits ECTS. Prérequis : aucun. Programmation orientée objet et bibliothèques scientifiques.")],
        [(H, "INF301 - Bases de données avancées"),
         (P, "Semestre 5, 6 crédits ECTS. Prérequis : INF201 et INF102. Optimisation de requêtes, transactions, bases NoSQL."),
         (H, "MAT101 - Analyse"),
         (P, "Semestre 1, 6 crédits ECTS. Prérequis : aucun. Suites, fonctions, intégrales."),
         (H, "MAT201 - Probabilités et statistiques"),
         (P, "Semestre 3, 5 crédits ECTS. Prérequis : MAT101. Le cours MAT102 est recommandé.")],
        [(H, "IA401 - Apprentissage automatique"),
         (P, "Semestre 7, 6 crédits ECTS. Prérequis : MAT201 et INF210. Régression, classification, réseaux de neurones."),
         (H, "IA410 - Traitement du langage naturel"),
         (P, "Semestre 8, 5 crédits ECTS. Prérequis : IA401. Représentations de textes, modèles de langue."),
         (H, "INF410 - Big Data"),
         (P, "Semestre 8, 5 crédits ECTS. Prérequis : INF301. Traitement distribué et entrepôts de données.")],
    ]),
    "syllabus_IA401_2025-2026.pdf": ("IA401 - Apprentissage automatique - Syllabus 2025-2026 (exemple fictif)", [
        [(H, "1. Présentation du cours"),
         (P, "IA401 - Apprentissage automatique. Semestre 7, 6 crédits ECTS. Enseignant : Dr. Walid Trabelsi, bureau A301, "
             "walid.trabelsi@exemple.edu. Volume horaire : 24 h de cours et 24 h de TP.")],
        [(H, "2. Prérequis et évaluation"),
         (P, "Les étudiants doivent avoir validé MAT201 et INF210."),
         (P, "L'évaluation comprend un projet de classification (40 %) et un examen final (60 %). L'examen final aura lieu le "
             "19 janvier 2026 à 9h en amphi 2, durée 2h30. La calculatrice est autorisée, l'ordinateur ne l'est pas.")],
        [(H, "3. Politique du cours"),
         (P, "Le code du projet est rendu sur le dépôt Git du département avant la date limite. Deux absences maximum sont "
             "tolérées en TP. Les outils d'IA générative sont autorisés pour le code à condition de les mentionner "
             "explicitement dans le rapport ; ils sont interdits pour rédiger le rapport.")],
    ]),
    "syllabus_INF201_2025-2026.pdf": ("INF201 - Bases de données relationnelles - Syllabus 2025-2026 (exemple fictif)", [
        [(H, "1. Présentation du cours"),
         (P, "INF201 - Bases de données relationnelles. Semestre 3, 5 crédits ECTS. Enseignant : Dr. Hichem Jlassi, bureau A210. "
             "Volume horaire : 21 h de cours, 14 h de TD et 14 h de TP.")],
        [(H, "2. Prérequis et évaluation"),
         (P, "Prérequis : INF102 (Algorithmique)."),
         (P, "La note finale est composée à 50 % du contrôle continu (trois TP notés) et à 50 % de l'examen final, qui a lieu le "
             "12 janvier 2026 à 9h en amphi 1.")],
        [(H, "3. Organisation des TP"),
         (P, "Les TP se font en binôme. Un binôme ne peut pas être modifié après la deuxième séance. Un rendu en retard perd "
             "1 point par jour.")],
    ]),
    "syllabus_INF102_2025-2026.pdf": ("INF102 - Algorithmique - Syllabus 2025-2026 (exemple fictif)", [
        [(H, "1. Présentation du cours"),
         (P, "INF102 - Algorithmique. Semestre 2, 5 crédits ECTS. Enseignante : Dr. Rim Chaabane, bureau A105. "
             "Aucun prérequis.")],
        [(H, "2. Évaluation"),
         (P, "Deux devoirs surveillés comptent chacun pour 20 % de la note et l'examen final pour 60 %. L'examen final a lieu "
             "le 16 janvier 2026 à 14h en amphi 2, durée 1h30. Aucun document n'est autorisé.")],
    ]),
    "reglement_stages_2025-2026.pdf": ("Règlement des stages et du PFE 2025-2026 (exemple fictif)", [
        [(H, "Article 1 - Objet"),
         (P, "Le présent règlement fixe les conditions des stages et du projet de fin d'études (PFE) des étudiants du département "
             "d'informatique."),
         (H, "Article 2 - Stage d'été"),
         (P, "Le stage d'été est obligatoire en deuxième année. Sa durée minimale est de 4 semaines. Un rapport de stage de "
             "15 pages maximum doit être remis avant le 30 septembre.")],
        [(H, "Article 3 - Convention de stage"),
         (P, "La convention de stage doit être signée par l'étudiant, l'entreprise et le département au moins 10 jours avant le "
             "début du stage. Un stage sans convention n'est pas validé."),
         (H, "Article 4 - Gratification"),
         (P, "Tout stage de plus de 2 mois donne lieu à une gratification versée par l'entreprise d'accueil.")],
        [(H, "Article 5 - Projet de fin d'études"),
         (P, "Le PFE se déroule en troisième année et dure entre 4 et 6 mois. Il est encadré par un tuteur académique et un "
             "encadrant professionnel."),
         (H, "Article 6 - Soutenance"),
         (P, "La soutenance dure 30 minutes : 20 minutes de présentation et 10 minutes de questions. Le jury comprend 3 membres. "
             "Le rapport doit être déposé au plus tard 10 jours avant la soutenance."),
         (H, "Article 7 - Évaluation du PFE"),
         (P, "La note du PFE est composée du rapport (40 %), de la soutenance (40 %) et de l'appréciation de l'encadrant "
             "professionnel (20 %).")],
        [(H, "Article 8 - Dépôt tardif"),
         (P, "Un rapport déposé après la date limite entraîne le report de la soutenance à la session suivante."),
         (H, "Article 9 - Confidentialité"),
         (P, "Un rapport confidentiel peut être déposé avec l'accord de l'entreprise ; il n'est alors consultable que par le jury.")],
    ]),
    "charte_numerique_2025-2026.pdf": ("Charte du numérique 2025-2026 (exemple fictif)", [
        [(H, "1. Comptes et mots de passe"),
         (P, "Chaque étudiant dispose d'un compte institutionnel. Le mot de passe doit comporter au moins 12 caractères et être "
             "changé tous les 6 mois. Il est interdit de partager ses identifiants."),
         (H, "2. Réseau et salles informatiques"),
         (P, "Le réseau Wi-Fi eduroam est accessible avec les identifiants institutionnels. Les salles informatiques sont "
             "ouvertes de 8h à 19h du lundi au vendredi, sur présentation de la carte étudiante.")],
        [(H, "3. Stockage"),
         (P, "Chaque étudiant dispose de 20 Go d'espace de stockage sur le serveur du département. Les fichiers sont supprimés "
             "six mois après la fin des études."),
         (H, "4. Intelligence artificielle générative"),
         (P, "Les outils d'IA générative peuvent être utilisés pour apprendre. Pour un travail noté, ils ne sont autorisés que si "
             "le syllabus du cours le permet et à condition de déclarer leur usage.")],
    ]),
    "emploi_du_temps_S1_2025-2026.pdf": ("Emploi du temps du semestre 1 - 2025-2026 (exemple fictif)", [
        [(H, "1. Groupe A"),
         (T, [["Jour", "Horaire", "Matière", "Type", "Salle"],
              ["Lundi", "8h30-10h00", "INF301", "Cours", "Amphi 3"],
              ["Lundi", "10h15-11h45", "MAT201", "TD", "Salle B5"],
              ["Mardi", "8h30-10h00", "INF201", "Cours", "Amphi 1"],
              ["Mercredi", "14h00-15h30", "INF301", "TP", "Labo 2"],
              ["Jeudi", "10h15-11h45", "INF102", "TD", "Salle B3"],
              ["Vendredi", "8h30-10h00", "MAT201", "Cours", "Amphi 1"]])],
        [(H, "2. Groupe B"),
         (T, [["Jour", "Horaire", "Matière", "Type", "Salle"],
              ["Lundi", "8h30-10h00", "INF301", "Cours", "Amphi 3"],
              ["Lundi", "14h00-15h30", "INF102", "TD", "Salle B3"],
              ["Mardi", "10h15-11h45", "INF201", "TP", "Labo 1"],
              ["Mercredi", "8h30-10h00", "MAT201", "TD", "Salle B5"],
              ["Jeudi", "14h00-15h30", "INF301", "TP", "Labo 3"],
              ["Vendredi", "10h15-11h45", "INF201", "Cours", "Amphi 1"]])],
    ]),
    "procedures_administratives_2025-2026.pdf": ("Procédures administratives 2025-2026 (exemple fictif)", [
        [(H, "1. Changer de groupe"),
         (P, "Une demande de changement de groupe de TD ou de TP se fait avec le formulaire G-3, déposé au secrétariat avant la "
             "fin de la deuxième semaine du semestre. Elle n'est acceptée que pour un motif d'emploi du temps justifié."),
         (H, "2. Justifier une absence"),
         (P, "Le justificatif d'absence est déposé au secrétariat avec le formulaire A-1 dans un délai de 5 jours ouvrables.")],
        [(H, "3. Carte étudiante"),
         (P, "En cas de perte de la carte étudiante, un duplicata est délivré en 48 heures au bureau de la scolarité "
             "(bâtiment B, bureau 12). Le duplicata est payant."),
         (H, "4. Réclamation sur une note"),
         (P, "Une réclamation sur une note se fait avec le formulaire R-12, dans un délai de 7 jours calendaires après l'affichage "
             "des résultats.")],
        [(H, "5. Suspension d'études"),
         (P, "Une demande de suspension d'études pour un semestre doit être déposée avant le 30 octobre, avec une lettre motivée "
             "adressée au chef de département. La réponse est donnée sous 15 jours."),
         (H, "6. Changement d'adresse ou de coordonnées"),
         (P, "Tout changement d'adresse ou de numéro de téléphone doit être signalé à la scolarité dans le mois qui suit.")],
    ]),
    # ------------------------------------------------------------------ 2024-2025 (année précédente)
    "reglement_2024-2025.pdf": ("Règlement des études 2024-2025 (exemple fictif)", [
        [(H, "Article 1 - Objet et champ d'application"),
         (P, "Le présent règlement s'applique aux étudiants inscrits pour l'année universitaire 2024-2025.")],
        [(H, "Article 3 - Assiduité"),
         (P, "Au-delà de 4 absences injustifiées dans une matière, l'étudiant ne peut pas se présenter à l'examen final de cette "
             "matière.")],
        [(H, "Article 5 - Évaluation"),
         (P, "La moyenne d'une matière est calculée ainsi : 30 % pour le contrôle continu et 70 % pour l'examen final.")],
        [(H, "Article 7 - Session de rattrapage"),
         (P, "Une session de rattrapage est organisée en septembre. Pour passer en année supérieure, l'étudiant doit valider "
             "au moins 40 crédits ECTS sur 60.")],
    ]),
    "guide_etudiant_2024-2025.pdf": ("Guide de l'étudiant 2024-2025 (exemple fictif)", [
        [(H, "1. Secrétariat"),
         (P, "Le secrétariat est ouvert du lundi au vendredi de 9h à 12h et de 14h à 17h.")],
        [(H, "2. Bibliothèque et mobilité"),
         (P, "La bibliothèque est ouverte de 8h à 17h. Chaque étudiant peut emprunter 3 livres pour une durée de 7 jours. Les "
             "candidatures Erasmus+ doivent être déposées avant le 15 décembre.")],
    ]),
}

# (question, fichier attendu, page, phrase-preuve présente sur cette page [, année])
QUESTIONS = [
    ("Quel est le prérequis du cours INF201 ?", "syllabus_INF201_2025-2026.pdf", 2, "Prérequis : INF102"),
    ("Qui enseigne IA401 ?", "syllabus_IA401_2025-2026.pdf", 1, "Walid Trabelsi"),
    ("Quand a lieu l'examen final de IA401 ?", "syllabus_IA401_2025-2026.pdf", 2, "19 janvier 2026"),
    ("La calculatrice est-elle autorisée à l'examen de IA401 ?", "syllabus_IA401_2025-2026.pdf", 2, "La calculatrice est autorisée"),
    ("Comment est évalué le cours IA401 ?", "syllabus_IA401_2025-2026.pdf", 2, "projet de classification (40 %)"),
    ("Peut-on utiliser ChatGPT dans le cours IA401 ?", "syllabus_IA401_2025-2026.pdf", 3, "IA générative sont autorisés pour le code"),
    ("Combien de crédits ECTS pour le cours IA410 ?", "catalogue_cours_2025-2026.pdf", 3, "IA410 - Traitement du langage naturel"),
    ("Quel cours faut-il valider avant IA410 ?", "catalogue_cours_2025-2026.pdf", 3, "Prérequis : IA401"),
    ("Quel est le prérequis du cours de Big Data INF410 ?", "catalogue_cours_2025-2026.pdf", 3, "Prérequis : INF301"),
    ("Dans quel semestre est enseigné MAT101 ?", "catalogue_cours_2025-2026.pdf", 2, "MAT101 - Analyse"),
    ("Comment est calculée la note finale de INF201 ?", "syllabus_INF201_2025-2026.pdf", 2, "50 % du contrôle continu"),
    ("Les TP de INF201 se font-ils en binôme ?", "syllabus_INF201_2025-2026.pdf", 3, "Les TP se font en binôme"),
    ("Qui est l'enseignante de INF102 ?", "syllabus_INF102_2025-2026.pdf", 1, "Rim Chaabane"),
    ("Quelle est la pondération des devoirs surveillés en INF102 ?", "syllabus_INF102_2025-2026.pdf", 2, "chacun pour 20 %"),
    ("Quel est le format de la soutenance de PFE ?", "reglement_stages_2025-2026.pdf", 3, "20 minutes de présentation"),
    ("Comment est notée la soutenance du PFE ?", "reglement_stages_2025-2026.pdf", 3, "rapport (40 %), de la soutenance (40 %)"),
    ("Que se passe-t-il si mon rapport de PFE est déposé en retard ?", "reglement_stages_2025-2026.pdf", 4, "report de la soutenance"),
    ("Un stage est-il rémunéré ?", "reglement_stages_2025-2026.pdf", 2, "donne lieu à une gratification"),
    ("Combien de pages maximum pour le rapport de stage d'été ?", "reglement_stages_2025-2026.pdf", 1, "15 pages maximum"),
    ("Combien de caractères doit contenir mon mot de passe ?", "charte_numerique_2025-2026.pdf", 1, "au moins 12 caractères"),
    ("Comment me connecter au Wi-Fi ?", "charte_numerique_2025-2026.pdf", 1, "eduroam"),
    ("Quel est l'espace de stockage disponible pour chaque étudiant ?", "charte_numerique_2025-2026.pdf", 2, "20 Go"),
    ("Jusqu'à quelle heure les salles informatiques sont-elles ouvertes ?", "charte_numerique_2025-2026.pdf", 1, "de 8h à 19h"),
    ("Quel cours a lieu le lundi à 8h30 pour le groupe A ?", "emploi_du_temps_S1_2025-2026.pdf", 1, "8h30-10h00"),
    ("Dans quelle salle a lieu le TP de INF301 du groupe B ?", "emploi_du_temps_S1_2025-2026.pdf", 2, "Labo 3"),
    ("Comment changer de groupe de TD ?", "procedures_administratives_2025-2026.pdf", 1, "formulaire G-3"),
    ("Que faire si j'ai perdu ma carte étudiante ?", "procedures_administratives_2025-2026.pdf", 2, "duplicata est délivré en 48 heures"),
    ("Quel formulaire utiliser pour contester une note ?", "procedures_administratives_2025-2026.pdf", 2, "formulaire R-12"),
    ("Avant quelle date demander une suspension d'études ?", "procedures_administratives_2025-2026.pdf", 3, "avant le 30 octobre"),
    ("Combien d'absences injustifiées étaient tolérées ?", "reglement_2024-2025.pdf", 2, "4 absences injustifiées", "2024-2025"),
    ("Quand avait lieu la session de rattrapage ?", "reglement_2024-2025.pdf", 4, "organisée en septembre", "2024-2025"),
    ("Combien de livres pouvait-on emprunter à la bibliothèque ?", "guide_etudiant_2024-2025.pdf", 2, "emprunter 3 livres", "2024-2025"),
]
OUT_OF_SCOPE = ["Quels sont les frais d'inscription ?", "Qui est le président de l'université ?",
                "Comment cuisiner une omelette ?"]
# Le guide parle des frais d'inscription sans en donner le montant : la recherche ne peut pas trancher, c'est le LLM
# qui doit répondre « non trouvé ». Gardée dans l'évaluation comme limite connue (exclue des tests automatiques).
KNOWN_LIMIT = {"Quels sont les frais d'inscription ?"}
# Questions déjà présentes dont une nouvelle page répond aussi : (début de la question, nouvelle bonne réponse)
ALSO_ANSWERED_BY = [("Quelle est la durée minimale du stage d'été", ("reglement_stages_2025-2026.pdf", 1)),
                    ("Combien de temps dure le PFE", ("reglement_stages_2025-2026.pdf", 3)),
                    ("Quel cours faut-il avoir validé avant MAT201", ("catalogue_cours_2025-2026.pdf", 2)),
                    ("Quels sont les prérequis de INF301", ("catalogue_cours_2025-2026.pdf", 2)),
                    ("Combien de crédits ECTS vaut INF301", ("catalogue_cours_2025-2026.pdf", 2)),
                    ("Quel est le prérequis de INF201", ("catalogue_cours_2025-2026.pdf", 1)),
                    ("Quel est le prérequis du cours INF201", ("catalogue_cours_2025-2026.pdf", 1))]


def build(path: Path, title: str, pages: list):
    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Heading2"], spaceBefore=6, spaceAfter=6)
    b = ParagraphStyle("b", parent=styles["BodyText"], leading=16, spaceAfter=8)
    short = path.stem.replace("_", " ")

    def deco(canvas, doc):   # en-tête fixe + pied de page numéroté (cas réel à nettoyer)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(60, A4[1] - 30, "Département d'Informatique - Université exemple")
        canvas.drawString(60, 28, f"{short} - page {doc.page}")

    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for n, items in enumerate(pages):
        for kind, content in items:
            if kind == T:
                t = Table(content, repeatRows=1)
                t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                                       ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
                story += [t, Spacer(1, 8)]
            else:
                story.append(Paragraph(content, h if kind == H else b))
        if n < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Exemple").build(story, onFirstPage=deco, onLaterPages=deco)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return re.sub(r"\s+", " ", "".join(c for c in s if not unicodedata.combining(c))).lower()


def generate_pdfs(verbose: bool = True):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, (title, pages) in DOCS.items():
        build(config.DATA_DIR / name, title, pages)
        if verbose:
            print(f"[OK] {name}: {len(pages)} pages")


def main():
    import pymupdf

    generate_pdfs()

    # vérification : chaque phrase-preuve est bien sur la page attendue du PDF généré
    texts = {}
    for name in DOCS:
        with pymupdf.open(config.DATA_DIR / name) as d:
            texts[name] = [norm(p.get_text()) for p in d]
    for q in QUESTIONS:
        _, f, page, proof = q[:4]
        assert page <= len(texts[f]) and norm(proof) in texts[f][page - 1], f"preuve absente : {q[0]} -> {f} p.{page}"

    qpath = Path(__file__).parent / "eval_questions.json"
    items = json.loads(qpath.read_text(encoding="utf-8"))
    known = {it["q"] for it in items}
    new = [{"q": q[0], "expected": [[q[1], q[2]]], **({"year": q[4]} if len(q) > 4 else {})}
           for q in QUESTIONS if q[0] not in known]
    new_out = [{"q": q, "out_of_scope": True, **({"known_limit": True} if q in KNOWN_LIMIT else {})}
               for q in OUT_OF_SCOPE if q not in known]
    idx = next(i for i, it in enumerate(items) if it.get("out_of_scope"))
    items = items[:idx] + new + items[idx:] + new_out
    for it in items:                                   # une autre page répond aussi : on l'accepte
        for start, exp in ALSO_ANSWERED_BY:
            if it["q"].startswith(start) and list(exp) not in it.get("expected", []) and not it.get("out_of_scope"):
                it["expected"].append(list(exp))
    qpath.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(new)} questions ajoutées + {len(new_out)} hors sujet ({len(items)} au total, preuves vérifiées)")


if __name__ == "__main__":
    main()
