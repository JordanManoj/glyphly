"""Per-script regression tests: one printed line per writing system, read with the real
models. A change that makes any script worse fails here.

The lines (tests/data/lines/, made by tools/make_test_lines.py) are our own sentences,
rendered by a browser so every script is shaped correctly. Each must be read within its
character error limit: 5% where glyphly reads the line perfectly today, and today's
error plus 5 points for the few it does not (Assamese 3%, Odia 6%, Malayalam 8% on
15 Dec 2026). Both with the language named and in auto mode, which also checks that
the script is recognised."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from PIL import Image

from glyphly import ModelError, Reader

DATA = Path(__file__).parent / "data" / "lines"
LINES: dict[str, dict[str, str]] = json.loads((DATA / "lines.json").read_text("utf-8"))
LIMIT = {"as": 0.08, "or": 0.12, "ml": 0.14}  # everything else: 0.05
OLD_ORT_GAPS = {"as", "ml", "or"}
# Auto mode on onnxruntime 1.23 reads Assamese with the Bengali model (ৰ comes out as ব).
OLD_ORT_LIMIT = {"as": 0.17}


def _old_ort() -> bool:
    import onnxruntime as ort

    major, minor = (int(x) for x in ort.__version__.split(".")[:2])
    return (major, minor) < (1, 24)


def _norm(text: str) -> str:
    """Compare characters only: NFC, no whitespace (spacing is a layout question)."""
    return "".join(unicodedata.normalize("NFC", text).split())


def _cer(expected: str, got: str) -> float:
    a, b = _norm(expected), _norm(got)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(a), 1)


_readers: dict[str, Reader] = {}


def _reader(lang: str) -> Reader:
    if lang not in _readers:
        try:
            _readers[lang] = Reader(lang=lang, download=False)
        except ModelError as exc:
            if "newer ONNX Runtime" in str(exc):
                raise
            pytest.skip("model files not downloaded (run `glyphly download --all`)")
    return _readers[lang]


def test_every_line_has_an_image() -> None:
    assert len(LINES) >= 20
    for key in LINES:
        assert (DATA / f"{key}.png").is_file()


@pytest.mark.parametrize("mode", ["named", "auto"])
@pytest.mark.parametrize("key", sorted(LINES))
def test_script_is_read(key: str, mode: str) -> None:
    line = LINES[key]
    try:
        reader = _reader(line["lang"] if mode == "named" else "auto")
        page = reader.read(Image.open(DATA / f"{key}.png"))
    except ModelError as exc:
        # Python 3.10 tops out at onnxruntime 1.23, which cannot run the int8 word models
        # (Assamese, Malayalam, Odia): named, they must fail with this clear message.
        gap = mode == "named" and key in OLD_ORT_GAPS and _old_ort()
        if gap and "newer ONNX Runtime" in str(exc):
            pytest.skip(str(exc))
        raise
    if key in OLD_ORT_GAPS and _old_ort() and any("ONNX Runtime too old" in s for s in page.steps):
        # Auto mode did not crash: it said why and fell back to a model this runtime can
        # run, which cannot read the script, so the text is not checked.
        pytest.skip("this ONNX Runtime cannot run the model; auto mode fell back")
    cer = _cer(line["text"], page.text)
    limit = LIMIT.get(key, 0.05)
    if _old_ort():
        limit = OLD_ORT_LIMIT.get(key, limit)
    assert cer <= limit, f"{key} ({mode}): CER {cer:.1%} > {limit:.0%}; read {page.text!r}"
