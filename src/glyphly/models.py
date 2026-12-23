"""Model files: where they come from, where they are kept, and how they are checked.

The neural networks are downloaded once, on first use, into a cache folder
(``GLYPHLY_HOME``, default ``~/.cache/glyphly``) and verified against a SHA-256
fingerprint pinned here, so a changed or corrupted file is never used.

Sources are tried in order until one gives a file with the right fingerprint:
``GLYPHLY_MODEL_URL`` (a folder URL of your own mirror, e.g. inside a company network),
then the glyphly release mirror on GitHub, then ModelScope, where the files are published.

Current models: PaddleOCR PP-OCRv6 "small" text detection and recognition, converted to
ONNX by the RapidOCR project. Both are Apache-2.0 (see NOTICE). They are a starting point:
glyphly's own trained recognition model is planned to replace them.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_MODELSCOPE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6"
# Same files, same fingerprints, attached to a glyphly release.
_GITHUB = "https://github.com/JordanManoj/glyphly/releases/download/models-v1"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str  # where the file is published
    sha256: str
    size_mb: float

    def sources(self) -> list[str]:
        """Download URLs in the order they are tried."""
        out = []
        own = os.environ.get("GLYPHLY_MODEL_URL")
        if own:
            out.append(f"{own.rstrip('/')}/{self.name}")
        out += [f"{_GITHUB}/{self.name}", self.url]
        return out


DETECTOR = ModelFile(
    "PP-OCRv6_det_small.onnx",
    f"{_MODELSCOPE}/det/PP-OCRv6_det_small.onnx",
    "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    9.9,
)
RECOGNIZER = ModelFile(
    "PP-OCRv6_rec_small.onnx",
    f"{_MODELSCOPE}/rec/PP-OCRv6_rec_small.onnx",
    "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    21.2,
)


class ModelError(RuntimeError):
    """A model file is missing, cannot be downloaded, or fails its fingerprint check."""


def home() -> Path:
    return Path(os.environ.get("GLYPHLY_HOME") or Path.home() / ".cache" / "glyphly")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure(model: ModelFile, *, download: bool = True) -> Path:
    """Path to a verified copy of ``model``, downloading it first if needed."""
    path = home() / model.name
    if path.exists():
        if _sha256(path) == model.sha256:
            return path
        path.unlink()  # corrupted or replaced: fetch again
    if not download:
        raise ModelError(
            f"{model.name} is not in {home()}. Run `glyphly download` once while online, or "
            f"place the file there yourself (SHA-256 {model.sha256})."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    for url in model.sources():
        problem = _fetch(url, path, model.sha256)
        if problem is None:
            return path
        problems.append(f"{url}: {problem}")
    raise ModelError(f"Could not download {model.name}. Tried:\n  " + "\n  ".join(problems))


def _fetch(url: str, path: Path, sha256: str) -> str | None:
    """Download ``url`` to ``path`` if its fingerprint matches; else the reason it failed."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        got = _sha256(tmp)
        if got != sha256:
            return f"wrong SHA-256 {got} (file not used)"
        tmp.replace(path)
        return None
    except OSError as exc:  # HTTP errors, timeouts, no network
        return str(exc)
    finally:
        tmp.unlink(missing_ok=True)


def download_all(*, scripts: bool = False) -> list[Path]:
    """Fetch the default models, and every script model too when ``scripts`` is true."""
    files = [DETECTOR, RECOGNIZER, SCRIPT_ID, *(SCRIPT_MODELS.values() if scripts else ())]
    return [ensure(m) for m in files]


# --------------------------------------------------------------------------- scripts
# The default recognizer reads Latin-script languages, Chinese and Japanese. Other
# scripts have their own open recognizers (PaddleOCR PP-OCRv5 mobile, Apache-2.0, ONNX by
# RapidOCR), downloaded only when a page needs them.
_V5 = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec"


def _v5(name: str, sha256: str, size_mb: float) -> ModelFile:
    file = f"{name}_PP-OCRv5_rec_mobile.onnx"
    return ModelFile(file, f"{_V5}/{file}", sha256, size_mb)


SCRIPT_MODELS: dict[str, ModelFile] = {
    "cyrillic": _v5(
        "cyrillic", "90f761b4bfcce0c8c561c0cb5c887b0971d3ec01c32164bdf7374a35b0982711", 8.1
    ),
    "greek": _v5("el", "b4368bccd557123c702b7549fee6cd1e94b581337d1c9b65310f109131542b7f", 7.8),
    "devanagari": _v5(
        "devanagari", "d6f0a906580e3fa6b324a318718f1f31f268b6ea8ef985f91c2012a37f52c91e", 7.9
    ),
    "korean": _v5(
        "korean", "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b", 13.5
    ),
    "thai": _v5("th", "de541dd83161c241ff426f7ecfd602a0ba77d686cf3ab9a6c255ea82fd08006e", 7.9),
    "tamil": _v5("ta", "a42448808b7dea87597336f12438935f40353f1949e8360acd9e06b4da21bfe1", 7.9),
    "telugu": _v5("te", "a3690451b50028a09a3316a1274f7c05728151ea3f8fd392696397a7fefcbd92", 7.9),
}
# Scripts with no open line recognizer: IndicPhotoOCR's word recognizers (PARSeq, weights
# Apache-2.0 from anikde/STocr V2.0.0), converted to ONNX and int8 by glyphly's converter
# (tools/convert_parseq.py) and published on glyphly's GitHub release.
_WORDS = "https://github.com/JordanManoj/glyphly/releases/download/models-v2"


def _parseq(script: str, sha256: str, size_mb: float) -> ModelFile:
    file = f"{script}_parseq_int8.onnx"
    return ModelFile(file, f"{_WORDS}/{file}", sha256, size_mb)


SCRIPT_MODELS.update(
    {
        "malayalam": _parseq(
            "malayalam", "2fde548175a6b8b0af601e6a1a95990f05e04ab37cfbbff4377a8289795f4a77", 34.5
        ),
        "assamese": _parseq(
            "assamese", "c6a3687f81319e6d26e1abdaecfcda9bfdd8c8439cb0db578cbcfdf9e9640d9a", 34.5
        ),
        "odia": _parseq(
            "odia", "3079e88d2f4e1b2589ccf71820b0bea4c2f051c5ca1b4e3194f903fa4985d799", 34.4
        ),
    }
)
# glyphly's own Arabic-script line model (tools/train_lines.py: a CRNN trained for 12 passes
# on Arabic and Persian Wikipedia/Wikisource text rendered in 17 fonts). On real Wikisource
# scans it reads better than the PP-OCRv5 Arabic model, and long lines need no cutting.
SCRIPT_MODELS["arabic"] = ModelFile(
    "arabic_lines_v2.onnx",
    f"{_WORDS}/arabic_lines_v2.onnx",
    "08e9db5fe8b84babf6b91c2f468016fbc734be7e7346cb6d714e5e6d8897a6b8",
    14.1,
)
# glyphly's own Gurmukhi (Punjabi) line model, trained the same way on Punjabi Wikipedia and
# proofread Wikisource book pages (books in the real-scan benchmark left out) in 9 fonts.
# On real scans it replaced the IndicPhotoOCR word model: median CER 26% -> 13%; v2
# (retrained with wider gaps between words) 13.3% -> 11.6%.
SCRIPT_MODELS["gurmukhi"] = ModelFile(
    "punjabi_lines_v2.onnx",
    f"{_WORDS}/punjabi_lines_v2.onnx",
    "de0f824de1f2b9aa3c1d67978b960615e6f47d46c749a5e97cb888fdce724b1b",
    14.1,
)
# glyphly's own Gujarati line model, trained the same way in 11 fonts. On real scans it
# replaced the IndicPhotoOCR word model: median CER 36% -> 29% (with joined vowel marks).
SCRIPT_MODELS["gujarati"] = ModelFile(
    "gujarati_lines_v1.onnx",
    f"{_WORDS}/gujarati_lines_v1.onnx",
    "829e7057df24c7f96d493bd4a383df998ebc0029ee1706bf0799bab535445376",
    14.1,
)
# glyphly's own Bengali line model, trained the same way in 11 fonts. On real scans it
# replaced the IndicPhotoOCR word model: median CER 11% -> 7.9%. Assamese keeps its word model.
SCRIPT_MODELS["bengali"] = ModelFile(
    "bengali_lines_v1.onnx",
    f"{_WORDS}/bengali_lines_v1.onnx",
    "843716befc08ac94d42567f349dfdb17d63b9c60f98da1753c65d37510ade608",
    14.1,
)
# glyphly's own Kannada line model (9 fonts, a third of the lines with wide word gaps).
# On real scans it replaced the IndicPhotoOCR word model: median CER 15% -> 11%.
SCRIPT_MODELS["kannada"] = ModelFile(
    "kannada_lines_v1.onnx",
    f"{_WORDS}/kannada_lines_v1.onnx",
    "9ce45df866633985eebc65b7f92cccc56b0b2dd0b21c7410751bf61375039025",
    14.1,
)
# glyphly's own Hebrew line model (15 fonts; Wikipedia, proofread Wikisource books and Bible
# chapters with vowel points). glyphly had no Hebrew reader before: median CER 91% -> 43%.
SCRIPT_MODELS["hebrew"] = ModelFile(
    "hebrew_lines_v1.onnx",
    f"{_WORDS}/hebrew_lines_v1.onnx",
    "26fedcff949c78bd4d0a8d230e651b0e7a2817901ec25e603d84bc46ad31ebf1",
    14.1,
)
# glyphly's own script identifier (tools/train_script_id.py): which of 25 writing systems
# a line is in, so auto mode can pick word models and name scripts it cannot read.
SCRIPT_ID = ModelFile(
    "script_id_v1.onnx",
    f"{_WORDS}/script_id_v1.onnx",
    "d359b4474408ff3b5f3b894c4ef3b1369a52b2cb0c26b7649c8c046fd67a03fc",
    1.1,
)
# scripts read word by word (larger models, tried only when no line model reads a line)
WORD_SCRIPTS = {k for k, m in SCRIPT_MODELS.items() if "parseq" in m.name}
RTL_SCRIPTS = {"arabic", "hebrew"}

# ISO 639-1 codes -> script model. Languages not listed (Latin-script languages, Chinese,
# Japanese) are read by the default recognizer.
_LANGS = {
    "cyrillic": "ru uk be bg sr mk kk ky mn tg tt ba cv ce os ab",
    "greek": "el",
    "arabic": "ar fa ur ug ps sd ku ckb",
    "hebrew": "he yi",
    "devanagari": "hi mr ne sa mai bho new",
    "korean": "ko",
    "thai": "th",
    "tamil": "ta",
    "telugu": "te",
    "malayalam": "ml",
    "bengali": "bn",
    "assamese": "as",
    "kannada": "kn",
    "gujarati": "gu",
    "gurmukhi": "pa",
    "odia": "or",
}
LANG_SCRIPT: dict[str, str] = {code: s for s, codes in _LANGS.items() for code in codes.split()}


def script_for(lang: str) -> str | None:
    """The script model a language needs, or None if the default recognizer reads it."""
    return LANG_SCRIPT.get(lang.lower().split("-")[0])


__all__ = [
    "DETECTOR",
    "LANG_SCRIPT",
    "RECOGNIZER",
    "RTL_SCRIPTS",
    "SCRIPT_ID",
    "SCRIPT_MODELS",
    "WORD_SCRIPTS",
    "ModelError",
    "ModelFile",
    "download_all",
    "ensure",
    "home",
    "script_for",
]
