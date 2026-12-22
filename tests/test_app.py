"""Tests de l'interface Streamlit (streamlit.testing, sans navigateur)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"
GOOD = "Au-dela de 3 absences injustifiees, l'examen est interdit [reglement_2025-2026.pdf, p.2]."


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=60).run()


def ask(at, q):
    at.chat_input[0].set_value(q).run()
    assert not at.exception, at.exception
    return at


def test_app_loads_with_year_filter_on_latest_year(app):
    assert not app.exception
    assert app.selectbox[0].value == "2025-2026"          # pas de melange des annees par defaut
    assert any("reglement_2025-2026.pdf" in c.value for c in app.sidebar.caption)


def test_answer_shows_text_and_sources(app, fake_ollama):
    fake_ollama(GOOD)
    ask(app, "Combien d'absences injustifiees sont tolerees ?")
    assistant = [m for m in app.chat_message if m.name == "assistant"][-1]
    assert "[reglement_2025-2026.pdf, p.2]" in assistant.markdown[0].value
    assert any(e.label.startswith("Sources") for e in app.expander)
    assert not app.warning


def test_invented_citation_shows_a_warning(app, fake_ollama):
    fake_ollama("Trois absences [reglement_2025-2026.pdf, p.99].")
    ask(app, "Combien d'absences injustifiees sont tolerees ?")
    assert any("p.99" in w.value for w in app.warning)


def test_out_of_scope_question_is_refused_without_llm(app, fake_ollama):
    fake = fake_ollama("Canberra")
    ask(app, "Quelle est la capitale de l'Australie ?")
    assert "pas trouvé" in [m for m in app.chat_message if m.name == "assistant"][-1].markdown[0].value
    assert fake.calls == []


def test_ollama_down_still_shows_extracts(app, fake_ollama):
    fake_ollama(fail=True)
    ask(app, "Combien d'absences injustifiees sont tolerees ?")
    assert "[reglement_2025-2026.pdf, p.2]" in [m for m in app.chat_message if m.name == "assistant"][-1].markdown[0].value


def test_admin_requires_the_right_password(app):
    app.text_input[0].set_value("mauvais").run()
    assert app.error and "incorrect" in app.error[0].value
    app.text_input[0].set_value("secret-test").run()
    assert any("Connect" in s.value for s in app.success)
