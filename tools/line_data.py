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


def text(script: str) -> None:
    out = DATA / "text"
    out.mkdir(parents=True, exist_ok=True)
    for site, lang, want in SCRIPTS[script]["sources"]:
        path = out / f"{script}.{site}.{lang}.json"
        if path.exists():
            continue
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
