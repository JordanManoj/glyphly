"""Render the per-script regression lines in tests/data/lines/ (run once; the PNGs are
committed). A real browser shapes every script correctly (Pillow needs raqm for that).

    python tools/make_test_lines.py        # needs: pip install playwright (uses Edge)

The sentences are our own; each says "the river rose after three days of rain" or similar.
"""

from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "lines"

# id -> (language code for Reader, font, text)
LINES = {
    "en": ("en", "Times New Roman", "The river rose after three days of rain."),
    "de": ("de", "Arial", "Die Brücke über den Fluss wurde 1894 gebaut."),
    "ru": ("ru", "Times New Roman", "Река поднялась после трёх дней дождя."),
    "el": ("el", "Arial", "Το ποτάμι ανέβηκε μετά από τρεις μέρες βροχής."),
    "ar": ("ar", "Arial", "ارتفع النهر بعد ثلاثة أيام من المطر."),
    "he": ("he", "Arial", "הנהר עלה אחרי שלושה ימים של גשם."),
    "hi": ("hi", "Nirmala UI", "तीन दिन की बारिश के बाद नदी का पानी बढ़ गया।"),
    "bn": ("bn", "Nirmala UI", "তিন দিনের বৃষ্টির পরে নদীর জল বেড়ে গেল।"),
    "as": ("as", "Nirmala UI", "তিনি দিনৰ বৰষুণৰ পিছত নদীৰ পানী বাঢ়িল।"),
    "pa": ("pa", "Nirmala UI", "ਤਿੰਨ ਦਿਨਾਂ ਦੀ ਬਾਰਿਸ਼ ਤੋਂ ਬਾਅਦ ਦਰਿਆ ਚੜ੍ਹ ਗਿਆ।"),
    "gu": ("gu", "Nirmala UI", "ત્રણ દિવસના વરસાદ પછી નદીનું પાણી વધી ગયું."),
    "or": ("or", "Nirmala UI", "ତିନି ଦିନର ବର୍ଷା ପରେ ନଦୀର ପାଣି ବଢ଼ିଗଲା।"),
    "kn": ("kn", "Nirmala UI", "ಮೂರು ದಿನಗಳ ಮಳೆಯ ನಂತರ ನದಿಯ ನೀರು ಏರಿತು."),
    "ml": ("ml", "Nirmala UI", "മൂന്നു ദിവസത്തെ മഴയ്ക്കു ശേഷം പുഴ നിറഞ്ഞു."),
    "ta": ("ta", "Nirmala UI", "மூன்று நாள் மழைக்குப் பிறகு ஆற்றில் நீர் உயர்ந்தது."),
    "te": ("te", "Nirmala UI", "మూడు రోజుల వర్షం తర్వాత నదిలో నీరు పెరిగింది."),
    "th": ("th", "Leelawadee UI", "แม่น้ำสูงขึ้นหลังฝนตกสามวัน"),
    "ko": ("ko", "Malgun Gothic", "사흘 동안 비가 온 뒤 강물이 불었다."),
    "zh": ("zh", "Microsoft YaHei", "连续下了三天雨，河水上涨了。"),
    "ja": ("ja", "Yu Gothic", "三日間雨が降った後、川の水が増えた。"),
}

PAGE = """<html><body style="margin:0;background:#fff">
<div id="l" dir="{dir}" style="display:inline-block;padding:18px 26px;font:34px '{font}';
color:#111;white-space:nowrap">{text}</div></body></html>"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    expected = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(device_scale_factor=1)
        for key, (lang, font, text) in LINES.items():
            rtl = "rtl" if lang in ("ar", "he") else "ltr"
            page.set_content(PAGE.format(dir=rtl, font=font, text=text))
            page.locator("#l").screenshot(path=str(OUT / f"{key}.png"))
            expected[key] = {"lang": lang, "text": text}
        browser.close()
    (OUT / "lines.json").write_text(
        json.dumps(expected, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{len(expected)} lines -> {OUT}")


if __name__ == "__main__":
    main()
