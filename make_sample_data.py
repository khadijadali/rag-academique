"""Genere des PDF d'exemple (departement et regles FICTIFS) pour tester le projet de bout en bout.
Chaque section = une page, pour que les numeros de page attendus dans eval_questions.json soient connus.

    python make_sample_data.py
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import colors
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config

DOCS = {
    "reglement_2025-2026.pdf": (
        "Reglement des etudes - Departement d'Informatique (exemple fictif)",
        [
            ["Article 1 - Objet et champ d'application",
             "Le present reglement s'applique a tous les etudiants inscrits au departement d'informatique "
             "pour l'annee universitaire 2025-2026.",
             "Article 2 - Calendrier",
             "L'annee comporte deux semestres de 15 semaines chacun. Les dates des examens sont publiees "
             "par le secretariat au moins trois semaines avant le debut de la session."],
            ["Article 3 - Assiduite",
             "La presence aux travaux diriges (TD) et aux travaux pratiques (TP) est obligatoire. Au-dela de "
             "3 absences injustifiees dans une matiere, l'etudiant ne peut pas se presenter a l'examen final "
             "de cette matiere et obtient la note de 0.",
             "Une absence est justifiee uniquement par un certificat medical ou un justificatif officiel depose "
             "au secretariat dans un delai de 5 jours ouvrables.",
             "Article 4 - Retards",
             "Un retard superieur a 15 minutes en TD ou en TP entraine le refus d'acces a la salle et compte "
             "comme une absence."],
            ["Article 5 - Evaluation",
             "La moyenne d'une matiere est calculee ainsi : 40 % pour le controle continu et 60 % pour "
             "l'examen final. Une matiere est validee lorsque sa moyenne est superieure ou egale a 10 sur 20.",
             "Article 6 - Compensation",
             "La compensation s'applique entre les matieres d'une meme unite d'enseignement (UE) : l'UE est "
             "validee si sa moyenne est d'au moins 10 sur 20 et si aucune note n'est inferieure a 6 sur 20."],
            ["Article 7 - Session de rattrapage",
             "Une session de rattrapage est organisee en juillet pour les matieres non validees. La note du "
             "rattrapage remplace celle de l'examen final ; la note de controle continu est conservee.",
             "Article 8 - Passage et redoublement",
             "Pour passer en annee superieure, l'etudiant doit valider au moins 45 credits ECTS sur 60. "
             "Dans le cas contraire il redouble. Le redoublement est autorise une seule fois par annee d'etudes."],
            ["Article 9 - Fraude et plagiat",
             "Toute fraude ou tentative de fraude est transmise au conseil de discipline. La sanction minimale "
             "est la note de 0 a l'epreuve concernee. Le plagiat dans un rapport ou un projet entraine la note "
             "de 0 et la convocation de l'etudiant. L'utilisation non autorisee d'outils d'intelligence "
             "artificielle generative est consideree comme une fraude.",
             "Article 10 - Reclamations",
             "Une demande de revision de copie doit etre adressee par ecrit au chef de departement dans un "
             "delai de 7 jours calendaires apres l'affichage des resultats."],
        ],
    ),
    "guide_etudiant_2025-2026.pdf": (
        "Guide de l'etudiant 2025-2026 - Departement d'Informatique (exemple fictif)",
        [
            ["1. Inscriptions administratives",
             "Les inscriptions administratives ont lieu du 1er au 15 septembre au bureau de la scolarite "
             "(batiment B, bureau 12). Pieces a fournir : carte d'identite, une photo d'identite et la "
             "quittance de paiement des frais d'inscription."],
            ["2. Attestations et releves",
             "Le certificat de scolarite est delivre en 48 heures via la plateforme en ligne ou au secretariat. "
             "Le releve de notes est delivre en 5 jours ouvrables.",
             "3. Horaires du secretariat",
             "Le secretariat est ouvert du lundi au vendredi de 9h a 12h et de 13h30 a 16h."],
            ["4. Stages",
             "Le stage d'ete est obligatoire en deuxieme annee ; sa duree minimale est de 4 semaines. La "
             "convention de stage doit etre signee au moins 10 jours avant le debut du stage.",
             "5. Projet de fin d'etudes (PFE)",
             "Le PFE se deroule en troisieme annee et dure entre 4 et 6 mois. Le tuteur academique est "
             "designe par le chef de departement."],
            ["6. Mobilite internationale",
             "Les candidatures au programme Erasmus+ doivent etre deposees avant le 30 novembre. Une moyenne "
             "generale minimale de 12 sur 20 est exigee.",
             "7. Bibliotheque",
             "La bibliotheque est ouverte de 8h a 18h. Chaque etudiant peut emprunter 5 livres pour une duree "
             "de 14 jours."],
        ],
    ),
    "syllabus_INF301_2025-2026.pdf": (
        "INF301 - Bases de donnees avancees - Syllabus 2025-2026 (exemple fictif)",
        [
            ["1. Presentation du cours",
             "INF301 - Bases de donnees avancees. Semestre 5, 6 credits ECTS. Enseignante : Dr. Amel Gharbi, "
             "bureau A204, amel.gharbi@exemple.edu. Volume horaire : 21 h de cours, 21 h de TD et 14 h de TP."],
            ["2. Prerequis",
             "Les etudiants doivent avoir valide INF201 (Bases de donnees relationnelles) et INF102 "
             "(Algorithmique). Un etudiant n'ayant pas valide INF201 ne peut pas s'inscrire a ce cours."],
            ["3. Evaluation",
             "Le controle continu compte pour 40 % (deux TP notes a 10 % chacun et un devoir surveille a "
             "20 %) et l'examen final pour 60 %.",
             "L'examen final aura lieu le 14 janvier 2026 a 9h en amphi 3, duree 2 heures. Aucun document ni "
             "calculatrice n'est autorise."],
            ["4. Politique du cours",
             "Un TP rendu en retard est penalise de 2 points par jour de retard et n'est plus accepte au-dela "
             "de 3 jours. Deux absences maximum sont tolerees en TP.",
             "L'usage d'outils d'IA est autorise pour comprendre le cours mais interdit pour rediger les "
             "rendus de TP."],
        ],
    ),
    "syllabus_INF301_2024-2025.pdf": (
        "INF301 - Bases de donnees avancees - Syllabus 2024-2025 (exemple fictif)",
        [
            ["1. Presentation du cours",
             "INF301 - Bases de donnees avancees. Semestre 5, 5 credits ECTS. Enseignant : Dr. Karim Ben "
             "Salah, bureau A201. Volume horaire : 21 h de cours, 14 h de TD et 14 h de TP."],
            ["2. Prerequis",
             "Les etudiants doivent avoir valide INF201 (Bases de donnees relationnelles). Aucun autre "
             "prerequis n'est exige."],
            ["3. Evaluation",
             "Le controle continu compte pour 30 % et l'examen final pour 70 %.",
             "L'examen final a eu lieu le 10 janvier 2025 a 14h en amphi 1, duree 2 heures."],
            ["4. Politique du cours",
             "Un TP rendu en retard est penalise de 1 point par jour de retard. Trois absences maximum sont "
             "tolerees en TP."],
        ],
    ),
    "syllabus_MAT201_2025-2026.pdf": (
        "MAT201 - Probabilites et statistiques - Syllabus 2025-2026 (exemple fictif)",
        [
            ["1. Presentation du cours",
             "MAT201 - Probabilites et statistiques. Semestre 3, 5 credits ECTS. Enseignante : Dr. Sonia "
             "Mansour, bureau A110."],
            ["2. Prerequis",
             "Le cours MAT101 (Analyse) doit etre valide. Le cours MAT102 (Algebre lineaire) est recommande "
             "mais n'est pas obligatoire."],
            ["3. Evaluation",
             "Un devoir surveille (30 %) aura lieu le 15 novembre 2025 et l'examen final (70 %) le 20 janvier "
             "2026 a 14h en salle B5.",
             "Seule une calculatrice non programmable est autorisee, ainsi qu'une feuille A4 recto-verso de "
             "formules."],
        ],
    ),
}


def build(path: Path, title: str, pages: list[list[str]]):
    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Heading2"], spaceBefore=6, spaceAfter=6)
    b = ParagraphStyle("b", parent=styles["BodyText"], leading=16, spaceAfter=8)
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Exemple")
    story = []
    for n, page in enumerate(pages):
        if n == 0:
            story += [Paragraph(title, styles["Title"]), Spacer(1, 12)]
        for k, para in enumerate(page):
            is_heading = k % 2 == 0 and (para[:1].isdigit() or para.startswith("Article"))
            story.append(Paragraph(para, h if is_heading else b))
        if n < len(pages) - 1:
            story.append(PageBreak())
    doc.build(story)


CALENDAR_NAME = "calendrier_examens_2025-2026.pdf"
EXAMS = [["Date", "Heure", "Matiere", "Salle", "Duree"],
         ["12/01/2026", "9h00", "INF201", "Amphi 1", "2h"],
         ["14/01/2026", "9h00", "INF301", "Amphi 3", "2h"],
         ["16/01/2026", "14h00", "INF102", "Amphi 2", "1h30"],
         ["20/01/2026", "14h00", "MAT201", "Salle B5", "2h"],
         ["22/01/2026", "9h00", "MAT101", "Amphi 1", "2h"]]
RETAKES = [["Date", "Heure", "Matiere", "Salle", "Duree"],
           ["06/07/2026", "9h00", "INF301", "Amphi 3", "2h"],
           ["07/07/2026", "9h00", "MAT201", "Salle B5", "2h"],
           ["08/07/2026", "14h00", "INF201", "Amphi 1", "2h"]]


def build_calendar(path: Path):
    """PDF avec TABLEAUX et pied de page numerote ("page N") : cas reel que les paragraphes seuls ne testent pas."""
    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Heading2"], spaceBefore=6, spaceAfter=6)
    b = ParagraphStyle("b", parent=styles["BodyText"], leading=16, spaceAfter=8)

    def table(rows):
        t = Table(rows, repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
        return t

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(60, 28, f"Departement d'Informatique - calendrier 2025-2026 - page {doc.page}")

    story = [Paragraph("Calendrier des examens 2025-2026 (exemple fictif)", styles["Title"]), Spacer(1, 12),
             Paragraph("1. Session principale (semestre 1)", h),
             Paragraph("Les examens de la session principale se deroulent selon le tableau ci-dessous.", b),
             table(EXAMS), PageBreak(),
             Paragraph("2. Session de rattrapage", h),
             Paragraph("Les epreuves de rattrapage ont lieu en juillet 2026 selon le tableau ci-dessous.", b),
             table(RETAKES), PageBreak(),
             Paragraph("3. Consignes pour les examens", h),
             Paragraph("Les etudiants doivent se presenter 20 minutes avant le debut de l'epreuve avec leur carte "
                       "etudiant. Aucun acces a la salle d'examen n'est autorise apres 30 minutes de retard.", b)]
    SimpleDocTemplate(str(path), pagesize=A4, title="Calendrier des examens", author="Exemple").build(
        story, onFirstPage=footer, onLaterPages=footer)


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, (title, pages) in DOCS.items():
        build(config.DATA_DIR / name, title, pages)
        print(f"[OK] {name}: {len(pages)} pages")
    build_calendar(config.DATA_DIR / CALENDAR_NAME)
    print(f"[OK] {CALENDAR_NAME}: 3 pages (tableaux + pied de page)")


if __name__ == "__main__":
    main()
