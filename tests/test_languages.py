"""Languages: script models, right-to-left order, a real Cyrillic page."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from glyphly import ModelError, Reader
from glyphly.engine import logical_order
from glyphly.models import SCRIPT_ID, SCRIPT_MODELS, home, script_for


def test_language_codes_map_to_scripts() -> None:
    assert script_for("ru") == "cyrillic"
    assert script_for("uk-UA") == "cyrillic"
    assert script_for("ar") == script_for("fa") == "arabic"
    assert script_for("hi") == "devanagari"
    assert script_for("en") is None  # read by the default model
    assert script_for("zh") is None
    assert set(SCRIPT_MODELS) >= {"cyrillic", "arabic", "devanagari", "korean", "thai"}


def test_right_to_left_text_is_reversed_but_numbers_are_not() -> None:
    # an Arabic line as a model reads it, left to right: letters reversed, numbers not
    visual = list("2026 بأ 14 دج")
    assert "".join(logical_order(visual)) == "جد 14 أب 2026"


def _cyrillic_font() -> ImageFont.FreeTypeFont | None:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, 40)
    return None


TEXT = "Городской совет утвердил бюджет 2450"


@pytest.fixture(scope="module")
def reader() -> Reader:
    try:
        return Reader(download=False)
    except ModelError:
        pytest.skip("model files not downloaded (run `glyphly download --all`)")


def test_auto_reads_a_russian_page(reader: Reader) -> None:
    font = _cyrillic_font()
    if font is None:
        pytest.skip("no font with Cyrillic letters on this machine")
    if not (home() / SCRIPT_MODELS["cyrillic"].name).exists():
        pytest.skip("the Cyrillic model is not downloaded (glyphly download --all)")
    img = Image.new("RGB", (1000, 140), "white")
    ImageDraw.Draw(img).text((30, 40), TEXT, fill="black", font=font)
    page = reader.read(img)
    assert " ".join(page.text.split()) == TEXT
    assert page.lines[0].script == "cyrillic"
    assert any("cyrillic" in s for s in page.steps)


def test_latin_page_never_loads_script_models(reader: Reader) -> None:
    font = ImageFont.load_default(size=40)
    img = Image.new("RGB", (1000, 140), "white")
    ImageDraw.Draw(img).text(
        (30, 40), "The council approved the budget 2450", fill="black", font=font
    )
    page = reader.read(img)
    assert page.lines[0].script == "default"
    assert len(page.steps) == 1  # no other script was tried


def _skip_on_old_onnxruntime() -> None:
    """onnxruntime 1.23 (the last for Python 3.10) cannot run the int8 word models."""
    import onnxruntime as ort

    if tuple(int(x) for x in ort.__version__.split(".")[:2]) < (1, 24):
        pytest.skip("onnxruntime < 1.24 cannot run the int8 Malayalam word model")


def _font_or_skip(path: str, size: int = 40) -> ImageFont.FreeTypeFont:
    if not Path(path).is_file():
        pytest.skip(f"font {path} is not on this machine")
    return ImageFont.truetype(path, size)


def test_malayalam_is_read_with_its_word_model(reader: Reader) -> None:
    _skip_on_old_onnxruntime()
    font = _font_or_skip(r"C:\Windows\Fonts\Nirmala.ttc")
    if not (home() / SCRIPT_MODELS["malayalam"].name).exists():
        pytest.skip("the Malayalam model is not downloaded (glyphly download --all)")
    img = Image.new("RGB", (1200, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 40), "റെക്കോർഡ് ബാറ്റിങ്ങുമായി വൈഭവ് സൂര്യവംശി", fill="black", font=font)
    draw.text((30, 160), "ലോക ക്രിക്കറ്റിൽ ഒരിക്കൽ മാത്രം സംഭവിക്കുന്ന", fill="black", font=font)
    page = Reader(lang=["auto", "ml"], download=False).read(img)
    assert page.rotation == 0
    assert all(line.script == "malayalam" for line in page.lines)
    malayalam = sum("\u0d00" <= c <= "\u0d7f" for c in page.text)
    assert malayalam > 0.8 * len(page.text.replace(" ", "").replace("\n", ""))
    # PIL draws without shaping, so exact words vary by machine; the script must not


def _script_id_or_skip() -> None:
    if not (home() / SCRIPT_ID.name).exists():
        pytest.skip("the script identifier is not downloaded (glyphly download)")


def test_malayalam_is_identified_in_auto_mode() -> None:
    _skip_on_old_onnxruntime()
    """No language named: the script identifier sees Malayalam and its word model reads it."""
    font = _font_or_skip(r"C:\Windows\Fonts\Nirmala.ttc")
    _script_id_or_skip()
    if not (home() / SCRIPT_MODELS["malayalam"].name).exists():
        pytest.skip("the Malayalam model is not downloaded (glyphly download --all)")
    img = Image.new("RGB", (1200, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 40), "റെക്കോർഡ് ബാറ്റിങ്ങുമായി വൈഭവ് സൂര്യവംശി", fill="black", font=font)
    draw.text((30, 160), "ലോക ക്രിക്കറ്റിൽ ഒരിക്കൽ മാത്രം സംഭവിക്കുന്ന", fill="black", font=font)
    page = Reader(download=False).read(img)
    assert any("Malayalam" in s for s in page.steps)
    assert all(line.script == "malayalam" for line in page.lines)


def test_latin_page_uses_no_script_model() -> None:
    """An English page is read by the default model alone."""
    font = _font_or_skip(r"C:\Windows\Fonts\arial.ttf")
    img = Image.new("RGB", (1200, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 40), "The city council approved the new budget today", fill="black", font=font)
    draw.text((30, 160), "after a long meeting on Tuesday morning", fill="black", font=font)
    page = Reader(download=False).read(img)
    assert all(line.script == "default" for line in page.lines)
    assert "budget" in page.text


def test_hebrew_is_read_right_to_left(reader: Reader) -> None:
    from PIL import features

    font = _font_or_skip(r"C:\Windows\Fonts\arial.ttf")
    if not (home() / SCRIPT_MODELS["hebrew"].name).exists():
        pytest.skip("the Hebrew model is not downloaded (glyphly download --all)")
    lines = ["מועצת העיר אישרה את התקציב החדש", "הישיבה נערכה ביום שלישי בבוקר"]
    img = Image.new("RGB", (1200, 300), "white")
    draw = ImageDraw.Draw(img)
    for y, line in zip((40, 160), lines, strict=True):
        # without the raqm layout engine PIL draws letters in memory order, left to right
        shown = line if features.check("raqm") else line[::-1]
        draw.text((30, y), shown, fill="black", font=font)
    page = Reader(lang=["auto", "he"], download=False).read(img)
    assert page.rotation == 0
    assert all(line.script == "hebrew" for line in page.lines)
    assert "התקציב" in page.text
    assert "שלישי" in page.text


def test_unknown_script_is_not_flipped_and_is_flagged(reader: Reader) -> None:
    """Georgian has no model yet: the page must stay upright and say it is unsure."""
    font = _font_or_skip(r"C:\Windows\Fonts\sylfaen.ttf")
    img = Image.new("RGB", (1200, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 40), "საქართველოს დედაქალაქი თბილისია", fill="black", font=font)
    draw.text((30, 160), "ქალაქის საბჭომ ახალი ბიუჯეტი დაამტკიცა", fill="black", font=font)
    page = reader.read(img)
    assert page.rotation == 0
    assert page.confidence is not None
    assert page.confidence < 0.8
    assert any("low confidence" in s for s in page.steps)
    if (home() / SCRIPT_ID.name).exists():
        assert any("Georgian" in s and "cannot read" in s for s in page.steps)
