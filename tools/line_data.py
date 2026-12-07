"""Training lines for glyphly's own line recognizers (not shipped; run by maintainers).

    python tools/line_data.py text arabic     # Wikipedia + Wikisource text -> data/text/
    python tools/line_data.py plan arabic     # rendering jobs (line, font, size) -> data/jobs/
    node tools/render_lines.mjs arabic        # headless browser draws them -> data/pages/
    python tools/line_data.py cut arabic      # page images + line boxes -> data/<script>/*.png

Text: random Wikipedia articles and Wikisource pages (CC BY-SA / public domain), used only
to draw training images; no text ends up in a model. Each line is drawn by a headless
Chromium browser (correct shaping for every script) in an open-licensed font (SIL OFL,
downloaded into data/fonts/<script>/) or a system font, and cut out by its box. Wear and
tear (blur, noise, faded ink, JPEG, tilt) is added at training time.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "bench" / "data" / "lines"
UA = "glyphly-bench/0.1 (+https://github.com/JordanManoj/glyphly)"

# script -> sources (site, language, wanted chunks), system fonts, right to left, digit sets
SCRIPTS: dict[str, dict] = {
    "arabic": {
        "sources": [("wikipedia", "ar", 9000), ("wikisource", "ar", 6000),
                    ("wikipedia", "fa", 4000), ("wikisource", "fa", 1500)],
        "system_fonts": ["Arial", "Times New Roman", "Tahoma", "Segoe UI"],
        "rtl": True,
        "digits": {"ar": "٠١٢٣٤٥٦٧٨٩", "fa": "۰۱۲۳۴۵۶۷۸۹"},
    },
    "punjabi": {
        "sources": [("wikipedia", "pa", 8000), ("pages", "pa", 5000)],
        "system_fonts": ["Nirmala UI"],
        "rtl": False,
        "digits": {"pa": "੦੧੨੩੪੫੬੭੮੯"},
    },
    "gujarati": {
        "sources": [("wikipedia", "gu", 7000), ("pages", "gu", 5000)],
        "system_fonts": ["Nirmala UI"],
        "rtl": False,
        "digits": {"gu": "૦૧૨૩૪૫૬૭૮૯"},
    },
    "bengali": {
        "sources": [("wikipedia", "bn", 8000), ("pages", "bn", 5000)],
        "system_fonts": ["Nirmala UI"],
        "rtl": False,
        "digits": {"bn": "০১২৩৪৫৬৭৮৯"},
    },
    "kannada": {
        "sources": [("wikipedia", "kn", 8000), ("pages", "kn", 5000)],
        "system_fonts": ["Nirmala UI"],
        "rtl": False,
        "digits": {"kn": "೦೧೨೩೪೫೬೭೮೯"},
    },
    "devanagari": {
        # Marathi first (glyphly is behind Tesseract there), with Hindi, Sanskrit and Nepali
        "sources": [("wikipedia", "mr", 7000), ("pages", "mr", 6000), ("wikipedia", "hi", 3000),
                    ("pages", "hi", 2500), ("pages", "sa", 2000), ("wikipedia", "ne", 1500)],
        "system_fonts": ["Nirmala UI"],
        "rtl": False,
        "digits": {"mr": "०१२३४५६७८९", "hi": "०१२३४५६७८९", "sa": "०१२३४५६७८९",
                   "ne": "०१२३४५६७८९"},
    },
    "hebrew": {
        # Wikipedia is unpointed; Wikisource books and prayers often carry vowel points
        "sources": [("wikipedia", "he", 7000), ("pages", "he", 5000), ("wikisource", "he", 3000),
                    ("tanakh", "he", 3500)],
        "system_fonts": ["Arial", "Times New Roman", "David", "Segoe UI"],
        "rtl": True,
        "digits": {},
    },
}  # fmt: skip


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _pieces(text: str, lo: int = 18, hi: int = 75) -> list[str]:
    """Cut running text into line-sized pieces at word boundaries."""
    out: list[str] = []
    for para in re.split(r"\n+", text):
        words = para.split()
        cur: list[str] = []
        n = 0
        target = random.randint(lo, hi)
        for w in words:
            cur.append(w)
            n += len(w) + 1
            if n >= target:
                out.append(" ".join(cur))
                cur, n, target = [], 0, random.randint(lo, hi)
        if n >= lo:
            out.append(" ".join(cur))
    return out


def fetch(site: str, lang: str, want: int) -> list[str]:
    out: list[str] = []
    tries = 0
    while len(out) < want and tries < 400:
        tries += 1
        q = urllib.parse.urlencode({
            "action": "query", "format": "json", "generator": "random", "grnnamespace": 0,
            "grnlimit": 20, "prop": "extracts", "explaintext": 1, "exlimit": 20,
            "exchars": 1200,
        })  # fmt: skip
        try:
            pages = json.loads(_get(f"https://{lang}.{site}.org/w/api.php?{q}"))
        except OSError as exc:
            print(f"{lang}.{site}: {exc}", file=sys.stderr)
            time.sleep(5)
            continue
        for page in pages.get("query", {}).get("pages", {}).values():
            text = page.get("extract", "")
            text = "\n".join(ln for ln in text.splitlines() if not ln.startswith("="))
            out += _pieces(unicodedata.normalize("NFC", text))
        time.sleep(0.5)
    return out[:want]


def _plain(wikitext: str) -> str:
    """Proofread page wikitext -> plain text (header/footer, templates and tags dropped)."""
    t = re.sub(r"<noinclude>.*?</noinclude>", "", wikitext, flags=re.S)
    for _ in range(3):
        t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>|<[^>]+>|'{2,}|^[:;*#]+", "", t, flags=re.S | re.M)
    return t.replace(chr(0xFEFF), "")


def book_pages(lang: str, want: int) -> list[str]:
    """Proofread book pages (Wikisource's Page namespace), skipping every book with a page
    in the real-scan benchmark (bench/real.py), so its test pages stay unseen."""
    bench = DATA.parent / "real" / lang / "index.jsonl"
    skip = (
        {json.loads(x).get("file") for x in bench.read_text("utf-8").splitlines()}
        if bench.exists()
        else set()
    )
    out: list[str] = []
    tries = 0
    while len(out) < want and tries < 600:
        tries += 1
        q = urllib.parse.urlencode({
            "action": "query", "format": "json", "generator": "random", "grnnamespace": 250,
            "grnlimit": 20, "prop": "revisions", "rvprop": "content", "rvslots": "main",
        })  # fmt: skip
        try:
            pages = json.loads(_get(f"https://{lang}.wikisource.org/w/api.php?{q}"))
        except OSError as exc:
            print(f"{lang}.wikisource pages: {exc}", file=sys.stderr)
            time.sleep(5)
            continue
        for page in pages.get("query", {}).get("pages", {}).values():
            book = page["title"].split(":", 1)[-1].rsplit("/", 1)[0]
            wikitext = page.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("*", "")
            level = re.search(r'pagequality level="(\d)"', wikitext)
            if book in skip or not level or int(level.group(1)) < 3:  # proofread pages only
                continue
            out += _pieces(unicodedata.normalize("NFC", _plain(wikitext)))
        time.sleep(0.5)
    return out[:want]


# Pointed Hebrew (vowel points, no cantillation marks), as in prayer books and Bible
# editions: chapters of a few books of the Hebrew Bible on Wikisource.
_TANAKH = {"בראשית": 50, "שמות": 40, "שמואל א": 31, "ישעיהו": 66, "תהלים": 150, "משלי": 31}


def _hebrew_number(n: int) -> str:
    """Chapter number in Hebrew letters (1 -> alef, 15 -> tet vav, 119 -> qof yod tet)."""
    values = [100, *range(90, 0, -10), *range(9, 0, -1)]
    letters = [
        chr(0x05E7),
        *map(chr, [0x05E6, 0x05E4, 0x05E2, 0x05E1, 0x05E0, 0x05DE, 0x05DC, 0x05DB, 0x05D9]),
        *map(chr, range(0x05D8, 0x05CF, -1)),
    ]
    out = ""
    for value, letter in zip(values, letters, strict=True):
        while n >= value:
            out, n = out + letter, n - value
    yod, he, vav, tet = chr(0x05D9), chr(0x05D4), chr(0x05D5), chr(0x05D8)
    return out.replace(yod + he, tet + vav).replace(yod + vav, tet + chr(0x05D6))


def pointed_hebrew(want: int) -> list[str]:
    import html

    chapters = [(b, c) for b, n in _TANAKH.items() for c in range(1, n + 1)]
    random.Random(5).shuffle(chapters)
    out: list[str] = []
    for book, ch in chapters:
        if len(out) >= want:
            break
        q = urllib.parse.urlencode({
            "action": "parse", "format": "json", "prop": "text", "redirects": 1,
            "page": f"{book} {_hebrew_number(ch)}",
        })  # fmt: skip
        try:
            page = json.loads(_get(f"https://he.wikisource.org/w/api.php?{q}"))["parse"]
        except (OSError, KeyError) as exc:
            print(f"he.wikisource {book} {ch}: {exc}", file=sys.stderr)
            continue
        t = re.sub(r"<(style|script)[^>]*>.*?</\1>", "", page["text"]["*"], flags=re.S)
        t = html.unescape(re.sub(r"<[^>]+>", " ", t))
        t = re.sub("[\u0591-\u05af]", "", unicodedata.normalize("NFC", t))  # cantillation
        t = re.sub(r"\([^)]*\)|\{[^}]*\}|[|•<>]", " ", t)  # verse numbers, navigation
        for piece in _pieces(t):
            letters = len(re.findall("[\u05d0-\u05ea]", piece))
            if letters >= 12 and len(re.findall("[\u05b0-\u05c7]", piece)) > 0.6 * letters:
                out.append(piece)
        time.sleep(0.5)
    return out[:want]


def text(script: str) -> None:
    out = DATA / "text"
    out.mkdir(parents=True, exist_ok=True)
    for site, lang, want in SCRIPTS[script]["sources"]:
        path = out / f"{script}.{site}.{lang}.json"
        if path.exists():
            continue
        if site == "pages":
            got = book_pages(lang, want)
        elif site == "tanakh":
            got = pointed_hebrew(want)
        else:
            got = fetch(site, lang, want)
        path.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
        print(f"{script} {site}/{lang}: {len(got)} lines", file=sys.stderr)


def plan(script: str, per_page: int = 28) -> None:
    """Rendering jobs: every text line once, in a random font, size and weight."""
    cfg = SCRIPTS[script]
    rng = random.Random(11)
    lines: list[tuple[str, str]] = []
    for f in sorted((DATA / "text").glob(f"{script}.*.json")):
        lang = f.stem.split(".")[2]
        lines += [(lang, s) for s in json.loads(f.read_text("utf-8"))]
    rng.shuffle(lines)
    fonts = [p.name for p in sorted((DATA / "fonts" / script).glob("*.ttf"))]
    families = [("file", f) for f in fonts] + [("system", f) for f in cfg["system_fonts"]]
    jobs = []
    for lang, s in lines:
        if lang in cfg["digits"] and rng.random() < 0.5:  # old books: native digits
            s = s.translate(str.maketrans("0123456789", cfg["digits"][lang]))
        kind, fam = rng.choice(families)
        jobs.append({
            "text": s, "kind": kind, "font": fam, "size": rng.choice([22, 26, 30, 34, 40]),
            "weight": rng.choice([400, 400, 400, 700]), "rtl": cfg["rtl"],
            # justified old type has wide word gaps (stray marks were read in them)
            "spacing": rng.choice([0, 0, 0, 0, 0.3, 0.6, 1.0]),
        })  # fmt: skip
    out = DATA / "jobs" / script
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(jobs), per_page):
        (out / f"{i // per_page:05d}.json").write_text(
            json.dumps(jobs[i : i + per_page], ensure_ascii=False), encoding="utf-8"
        )
    print(f"{len(jobs)} lines in {len(jobs) // per_page + 1} pages, {len(families)} fonts")


def cut(script: str) -> None:
    """Crop each rendered line (with a margin) and write its label."""
    from PIL import Image

    pages = DATA / "pages" / script
    out = DATA / script
    out.mkdir(parents=True, exist_ok=True)
    labels = {}
    for meta in sorted(pages.glob("*.json")):
        img = Image.open(meta.with_suffix(".png")).convert("L")
        for k, item in enumerate(json.loads(meta.read_text("utf-8"))):
            x0, y0, x1, y1 = item["box"]
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            pad = int(0.15 * (y1 - y0))
            crop = img.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad))
            name = f"{meta.stem}_{k:02d}.png"
            crop.save(out / name)
            labels[name] = item["text"]
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    print(f"{len(labels)} line images in {out}")


if __name__ == "__main__":
    {"text": text, "plan": plan, "cut": cut}[sys.argv[1]](sys.argv[2])
