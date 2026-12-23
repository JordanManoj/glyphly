# glyphly

**OCR for Python with nothing to install but the package.** Reads scans, photos and
images into text, with every word's position and confidence. No Tesseract, no OpenCV, no
system programs: `pip install glyphly` brings NumPy, Pillow and ONNX Runtime, all as
wheels for Windows, macOS and Linux.

On real scanned book pages in 34 languages, glyphly beats Tesseract (with its best models
and the language named) in 17 languages, Tesseract wins 7 and 10 are even, with no
language named to glyphly (see [Accuracy](#accuracy)).

![A two-column 1894 German scan with every line boxed, and the text glyphly read from it in reading order](https://raw.githubusercontent.com/JordanManoj/glyphly/main/docs/img/glyphly-before-after.png)

**Slides:** glyphly is part of the
[gleanly slide deck (PDF)](https://github.com/JordanManoj/gleanly/blob/main/docs/slides/gleanly-slides.pdf).

> **Alpha.** On PyPI (`pip install --pre glyphly`); the engine works and is measured, but
> the API may still change. Feedback is very welcome.

```python
import glyphly

page = glyphly.read("scan.png")  # path, bytes, PIL image or NumPy array
print(page.text)  # lines in reading order
print(page.confidence)  # 0..1, character-weighted
for word in page.lines[0].words:
    print(word.text, word.box, word.confidence)  # box = (x0, top, x1, bottom) in pixels
```

```bash
glyphly read scan.png                         # text
glyphly read scan.png --json                  # lines, words, boxes, confidences
glyphly read p1.jpg p2.jpg -f pdf -o book.pdf # searchable PDF
glyphly read scan.png -f alto -o scan.xml     # ALTO XML (libraries, archives)
glyphly read scan.png -f hocr -o scan.hocr    # hOCR
glyphly download                              # fetch the model files now, for offline use
```

**Output formats.** Besides text and JSON, glyphly writes the standard OCR formats:
searchable PDF (each image with an invisible text layer laid over its words, so the text
can be selected, searched and copied), ALTO v4 XML (valid against the Library of Congress
schema) and hOCR. From Python: `glyphly.export.to_pdf([(image, page), ...])`,
`to_alto(pages)`, `to_hocr(pages)`.

For many images, create one `glyphly.Reader()` and call `reader.read(...)` on each: the
models load once.

**From AI assistants and agent frameworks.** glyphly is the OCR engine of
[gleanly](https://github.com/JordanManoj/gleanly), which turns web pages, PDFs and scans
into clean Markdown. Through gleanly, glyphly reads scans in AI assistants and IDEs (an
[MCP server](https://jordanmanoj.github.io/gleanly/docs/guide/ai/#mcp-server), in the
official MCP Registry) and in [LangChain and LlamaIndex](https://jordanmanoj.github.io/gleanly/docs/guide/ai/):
`pip install "gleanly[mcp,pdf,ocr]"`.

## How it works

1. **Find text lines.** A small segmentation network (PP-OCRv6 detection) marks text
   pixels. glyphly's own post-processing, written in NumPy, groups them into lines and
   measures each line's direction, so tilted pages (skewed scans, phone photos) are cut
   out straight instead of slicing through neighbouring lines.
2. **Read each line.** A recognition network (PP-OCRv6) reads each straightened line at
   its full width (no width cap, so long lines and wide fonts are not squeezed), and CTC
   decoding turns its output into characters.
3. **Locate words.** Each character comes from a known column of the line, so every word
   gets its own box on the page.

The model files (31 MB) are downloaded once into `~/.cache/glyphly` (or `GLYPHLY_HOME`) and
checked against a pinned SHA-256 fingerprint before use. They come from PaddleOCR via the
RapidOCR project, both Apache-2.0 (see [NOTICE](NOTICE)). Replacing the recognition model
with one trained by this project is on the roadmap.

## Accuracy

Measured with `bench/ocr.py` on pages rendered from known text in 5 fonts, so the ground
truth is exact. Held-out test split (pages never used while building), character error
rate, lower is better:

| | glyphly | gleanly + Tesseract | RapidOCR (same models) | plain Tesseract |
| --- | --- | --- | --- | --- |
| Standard: clean, fax, blur, noise, 3° skew, JPEG, faint + shadow, phone photo (120 pages) | **under 0.05%** | 0.6% | 5.1% | 16.1% |
| Hard: small print, white on dark, colour, perspective, cheap scan, two columns, table (105 pages) | **0.1%** | 0.0% | 15.1% | 0.5% |

Two columns are read one after the other and tables row by row (each row on one line).
Weak spot left on the hard suite: cheap scans (0.3%). These are generated pages; real scans
follow below. A comparison with docTR, EasyOCR, PaddleOCR and a paid OCR service comes next.

### Real scans: glyphly vs Tesseract

Real scanned book and document pages from Wikisource, each with text proofread by people
(`bench/real.py`), 366 pages in 34 languages (a scan that appears under several titles is counted once). glyphly runs in auto mode with **no language
named**; Tesseract 5.5 gets its most accurate models (`tessdata_best`) and the language named,
as it requires. Median character error per page, lower is better (bold: clearly better,
by more than one point):

| Language | glyphly | Tesseract | Pages |
| --- | --- | --- | --- |
| Arabic | **22%** | 25% | 12 |
| Assamese | **13%** | 14% | 12 |
| Belarusian | **6.4%** | 14% | 12 |
| Bengali | 7.9% | **6.4%** | 12 |
| Chinese | **3.2%** | 20% | 12 |
| Dutch | 2.2% | 2.2% | 7 |
| English | 3.6% | **2.2%** | 12 |
| French | 2.0% | 2.2% | 12 |
| German | **14%** | 16% | 12 |
| Greek | 16% | 16% | 12 |
| Gujarati | 29% | **22%** | 3 |
| Hebrew | **23%** | 61% | 12 |
| Hindi | 15% | 15% | 12 |
| Italian | 2.8% | 3.3% | 12 |
| Kannada | 11% | 12% | 12 |
| Korean | **56%** | 92% | 12 |
| Latin | **25%** | 39% | 12 |
| Malayalam | **23%** | 25% | 12 |
| Marathi | 11% | **7.6%** | 12 |
| Odia | **35%** | 43% | 12 |
| Persian | 27% | **21%** | 9 |
| Polish | **2.7%** | 17% | 12 |
| Portuguese | 2.3% | 2.5% | 12 |
| Punjabi | 12% | **9.0%** | 12 |
| Russian | 7.3% | 7.7% | 12 |
| Sanskrit | **21%** | 24% | 12 |
| Serbian | 2.6% | 2.9% | 1 |
| Spanish | **6.5%** | 7.7% | 12 |
| Swedish | 1.6% | 1.3% | 7 |
| Tamil | **12%** | 16% | 3 |
| Telugu | **23%** | 28% | 12 |
| Thai | **20%** | 32% | 12 |
| Ukrainian | **8.4%** | 19% | 12 |
| Vietnamese | 18% | **7.7%** | 12 |

**glyphly is better in 17 languages, Tesseract in 7, and 10 are even**; the mean of
the medians is 14.3% for glyphly and 18.6% for Tesseract, at about 6 seconds
a page each on a laptop CPU. Arabic, Persian, Punjabi, Gujarati, Bengali, Kannada and
Hebrew are read by glyphly's own print-trained line models (median error against the
scene-text models they replace: Arabic 39% -> 22%, Persian 49% -> 27%, Punjabi 26% -> 12%,
Gujarati 36% -> 29%, Bengali 11% -> 7.9%, Kannada 15% -> 11%, Hebrew 91% (no reader) ->
23%, the latest; on Persian glyphly finds more words than Tesseract, word F1 0.55 vs 0.53).
Two-column pages whose gutter is crossed by a page number or by lines glued across a thin
rule are read column by column since 0.2.0a11 (German 56% -> 14%, Hebrew 43% -> 23%).
Where Tesseract still leads: Bengali, Gujarati, Marathi and Punjabi, whose Tesseract models
were trained on printed books (glyphly's own print-trained models closed most of the gap;
retraining continues), Persian, Vietnamese (accents, still to be investigated) and English
(close). Chinese and Thai are
compared without spaces (Tesseract puts one between every character), and Tesseract reads
Chinese with its simplified-Chinese model first, as these pages are simplified. Gujarati and
Serbian have only a few validated pages. Reproduce: `python -m bench.real fetch`, then
`python -m bench.real run --split all -v glyphly-auto,tesseract`.

## Languages

> **Python 3.10:** Assamese, Malayalam and Odia need Python 3.11 or later. Their models
> need a newer ONNX Runtime than 1.23 (the last release for Python 3.10). On 3.10, naming
> one of these languages gives a clear error, and auto mode reads the other scripts as usual.

`glyphly.read()` works out the script by itself: Latin-script languages, Chinese and
Japanese are read by the default model; lines that look misread are re-read with the
matching script model (downloaded the first time a page needs it, 8 to 14 MB each, checked
by SHA-256), right-to-left lines are put in reading order, and numbers skipped by the
Arabic-script model are read back in. Or choose: `Reader(lang="ru")`,
`Reader(lang=["hi", "en"])`, `glyphly read scan.png --lang ar`; `glyphly download --all`
fetches every model for offline use.

Measured with `bench/languages.py` (the same short notice with a date and an amount,
written in each language and drawn by a browser so every script is shaped correctly),
character error rate:

| Script | Languages measured | CER |
| --- | --- | --- |
| Latin | English, German, French, Spanish, Portuguese, Polish, Turkish | 0% |
| Latin | Vietnamese | 5.4% (stacked accents dropped) |
| Chinese, Japanese, Korean | zh, ja, ko | 0% |
| Greek, Thai, Tamil | el, th, ta | 0% |
| Cyrillic | Russian, Ukrainian | 5.0%, 1.2% |
| Devanagari, Telugu | Hindi, Telugu | 1.4%, 4.2% |
| Arabic script | Arabic, Persian | 0%, 1.6% |
| **Not supported yet** | Armenian, Georgian (no open model yet) | - |

Average over the 20 languages measured this way: 0.9%. One sentence per language is a
smoke test, not a full benchmark.

**Indian scripts read word by word (new in 0.2).** Malayalam, Assamese and Odia have no open line recognizer, so glyphly cuts each
line into words and reads them with IndicPhotoOCR's word recognizers (converted to ONNX,
about 35 MB each, downloaded on first use). Auto mode finds them by itself with
**glyphly's own script identifier** (below); naming the language (`Reader(lang="ml")`,
`--lang ml`) still works and skips the guess. Measured on real scanned book pages from
Wikisource (`bench/real.py`, human-proofread text, 12 pages each, language named), median
character error:

| Language | Before (0.1) | glyphly 0.2 |
| --- | --- | --- |
| Bengali | 87% | 12% (7.9% with glyphly's own line model, 0.2.0a8) |
| Assamese | not readable | 14% |
| Malayalam (many 18th-19th century books) | 92% | 26% |
| Punjabi | not readable | 28% (12% with glyphly's own line model, v2 in 0.2.0a13) |
| Gujarati (3 pages) | not readable | 36% (29% with glyphly's own line model, 0.2.0a7) |
| Kannada | not readable | 15% (11% with glyphly's own line model, 0.2.0a9) |

**Hebrew (newest, 0.2.0a10)** is read right to left by glyphly's own line model, trained
on Hebrew Wikipedia, proofread Wikisource books and pointed Bible text: median character
error on 12 real scanned pages 23%, against 61% for Tesseract (0.2.0a11, with the
two-column fix; 43% in 0.2.0a10).

Real scans are much harder than drawn text (old typefaces, worn paper, page furniture the
transcriptions leave out), so these numbers are not comparable with the table above.

**Script identifier (new in 0.2.0a3).** A word recognizer reads any script with high
confidence (Malayalam's reads Hebrew and English lines at 0.84-0.97), so confidence cannot
tell which script a page is in. glyphly's own small network (1.1 MB, trained with
`tools/train_script_id.py` on lines drawn from Wikipedia text in 25 scripts plus lines of
real scans) looks at the line images instead; a page's longest lines vote. On lines of
real scanned pages it never saw in training it names the script correctly 94.2% of the time
(Bengali, Kannada, Telugu, Gurmukhi 100%, Latin 98%, Cyrillic 98%, Arabic 94%, Malayalam
92%; weakest: Hebrew 81%, Chinese 83%). It also recognises scripts glyphly cannot read yet
(Sinhala, Georgian, Armenian, Khmer, Lao, Myanmar, Ethiopic) and says so in
`page.steps` instead of returning confident-looking text.

## Status and roadmap

- [x] Engine on ONNX Runtime with no system dependencies; rotated lines; word boxes
- [x] Held-out and hard-suite results; two-column reading order; table rows
- [x] 20 languages in 11 scripts, detected automatically
- [x] Seven more Indian scripts (Malayalam, Bengali, Assamese, Kannada, Gujarati,
      Gurmukhi, Odia)
- [x] glyphly's own print-trained line models, trained on a free cloud GPU
      (`tools/train_lines_gpu.ipynb`): Arabic script (Arabic, Persian), Gurmukhi
      (Punjabi), Gujarati, Bengali, Kannada, Hebrew (with vowel points)
- [x] Page orientation (sideways, upside down); real-scan benchmark in 34 languages
- [x] Released on PyPI; [gleanly](https://github.com/JordanManoj/gleanly)'s OCR engine
- [x] Script identifier (glyphly's own model): Indian scripts without naming the language
- [x] Searchable PDF, ALTO XML and hOCR output
- [x] Head-to-head on real scans with Tesseract: glyphly better in 17 languages,
      Tesseract in 7, 10 even (mean of medians 14.3% vs 18.6%)
- [x] Two-column pages whose gutter is crossed by a page number or glued lines
      (0.2.0a11: German 56% -> 14%)
- [ ] Close the remaining gaps: Bengali, Gujarati, Marathi, Punjabi (retraining),
      Persian, Vietnamese (accents), English
- [ ] The same comparison with PaddleOCR, EasyOCR and a paid OCR service
- [ ] Speed: about 6 s per page on a laptop CPU today
- [ ] Georgian, Armenian, Sinhala, polytonic Greek
- [ ] Complex layouts (gazettes, newspapers with many columns)

## Development

```bash
uv sync                      # package + dev tools
uv run glyphly download      # model files
uv run pytest
uv sync --group bench        # + RapidOCR baseline; gleanly[ocr] and Tesseract optional
uv run python -m bench.ocr --split dev
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
