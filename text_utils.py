"""Normalisation / tokenisation francaise legere, partagee par BM25 et l'embedding 'hash'."""
import re
import unicodedata

STOPWORDS = set(
    """a au aux avec ce ces cet cette dans de des du elle en est et il ils je la le les leur lui
    ma mais me mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te
    tes toi ton tu un une vos votre vous y quel quelle quels quelles quand combien comment faut
    faire peut peuvent puis suis sont ete etre avoir ai as avons avez ont si ca cela plus moins
    tres tout tous toute toutes dont ou ni selon apres avant lors donc car aussi meme entre sans
    sous vers chez est-ce c d l m n s t j qu'il qu'elle est-il""".split()
)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


CODE_RE = re.compile(r"\b([a-z]{2,4})[\s\-]?(\d{3})\b")


def tokenize(text: str, stem: int = 5) -> list[str]:
    """minuscules, sans accents, sans mots vides, racine tronquee (robuste aux pluriels/derivations).
    Les codes de cours sont unifies : "INF301", "inf 301" et "INF-301" donnent le meme jeton."""
    text = CODE_RE.sub(r"\1\2", strip_accents(text.lower()))
    out = []
    for tok in re.findall(r"[a-z0-9]+", text):
        if tok in STOPWORDS or len(tok) < 2:
            continue
        out.append(tok[:stem])
    return out
