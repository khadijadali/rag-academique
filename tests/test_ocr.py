import shutil

import pymupdf
import pytest

import config
import ingest

pytestmark = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract non installé")


def make_scan(path):
    page_src = pymupdf.open().new_page()
    page_src.insert_textbox(pymupdf.Rect(50, 50, 550, 300),
                            "Article 9 - Reclamation\nUne reclamation doit etre deposee dans un delai de 7 jours.", fontsize=14)
    pix = page_src.get_pixmap(dpi=200)
    doc = pymupdf.open()
    p = doc.new_page(width=page_src.rect.width, height=page_src.rect.height)
    p.insert_image(p.rect, pixmap=pix)
    doc.save(path)


def test_scanned_pdf_is_read_through_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OCR_LANG", "eng")      # texte du test en ASCII ; en production : fra
    pdf = tmp_path / "scan_2025-2026.pdf"
    make_scan(pdf)
    assert pymupdf.open(pdf)[0].get_text().strip() == ""          # vraiment une image, sans couche texte
    _, pages = ingest.read_pdf(pdf)
    assert "7 jours" in pages[0][1] and pages[0][0] == 1


def test_missing_ocr_language_is_reported_not_silent(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "OCR_LANG", "langue_inexistante")
    pdf = tmp_path / "scan_2025-2026.pdf"
    make_scan(pdf)
    ingest.read_pdf(pdf)
    assert "OCR impossible" in capsys.readouterr().err
