# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0a13] - 2026-12-23

### Changed

- Punjabi (Gurmukhi) uses glyphly's retrained line model `punjabi_lines_v2.onnx` (trained
  with wider gaps between words). On the 12 real Punjabi scans the median character error
  falls from 13.3% to 11.6% (word F1 about the same, 0.71); Tesseract's print-trained model
  still leads Punjabi at 9.0%. Mean of the medians over 34 languages: 14.3%.

## [0.2.0a12] - 2026-12-16

### Fixed

- Python 3.10 (onnxruntime 1.23): the Assamese, Malayalam and Odia word models need an
  operator that ONNX Runtime version lacks. Auto mode used to crash on such pages (even on
  Bengali ones); it now skips the model, says why, and reads on. Naming one of these
  languages gives a clear error. Python 3.11+ is not affected.

### Added

- Per-script regression tests (`tests/test_scripts.py`): one printed line in each of 20
  languages (all 16 script models, plus Latin, Chinese and Japanese), read with the
  language named and in auto mode, each within a fixed character error limit.

## [0.2.0a11] - 2026-12-04

### Fixed

- Reading order of two-column pages whose gutter is not empty: a page number centred over
  it, or a few lines the detector glued across a thin column rule, used to block the column
  cut, so the columns were read interleaved (every word right, the order wrong). A cut that
  at most 12% of the lines cross now separates two columns of prose when both sides line up
  at the gutter like justified text; a crossing line above or below the columns is read
  before or after them, one between them is split by its word boxes. Sides are told by
  word positions, as padded boxes of close columns overlap. Wordy table cells (ragged on
  one side) are still read row by row.
- Two-column Hebrew pages are read right column first (only Arabic was).

### Changed

- Real scans (366 pages): German 56% -> 14% (now ahead of Tesseract, 16%), Hebrew 43% ->
  23%, Greek 17% -> 16% (level); 11 pages 35-75 points better, three slightly worse (a
  Greek, an Odia and a Portuguese page, by 1-3 points). glyphly better in 17 languages,
  Tesseract in 7, 10 even; mean of the medians 14.4% (Tesseract 18.6%).

## [0.2.0a10] - 2026-12-04

### Added

- Hebrew (`he`, also Yiddish `yi`): glyphly's own line model (`hebrew_lines_v1.onnx`,
  14 MB), read right to left, trained in 15 fonts on Hebrew Wikipedia, proofread Wikisource
  books and Bible chapters with vowel points (as prayer books print them). Auto mode uses it
  when the script identifier sees Hebrew. Real scans (12 pages): median character error
  91% (no Hebrew reader) -> 43%, word F1 0.01 -> 0.53 (Tesseract 61%, 0.35); a pointed
  prayer-book page 6.4% (Tesseract 82%).

### Fixed

- `tools/train_lines.py` tells right-to-left labels by their letters instead of a list of
  script names; the first Hebrew model had been trained with its labels in the wrong order
  and learned nothing.

### Changed

- 366-page re-run: no other page moved except one unreadable Arabic page (92% -> 98%).
  glyphly better in 16 languages, Tesseract in 9, 9 even; mean of the medians 16.2%
  (Tesseract 18.6%).

## [0.2.0a9] - 2026-12-03

### Changed

- Kannada is read by glyphly's own line model (`kannada_lines_v1.onnx`, 14 MB instead of
  the 34 MB word model), trained in 9 fonts with a third of the lines drawn with wide word
  gaps (as in justified old type). Real scans (12 pages): median character error 15% ->
  11%, mean 16.1% -> 12.3%, word F1 0.53 -> 0.59 (Tesseract 11.7%, 16.6%, 0.64).
- The script guard is relative: a line model is not tried when the script identifier gives
  its script under a tenth of the top script's vote (was: under 1%). On a Tamil page voted
  36% Tamil the Kannada model had won lines it was given 1.1% for.
- 366-page re-run: no page worse except two that were already unreadable (an Arabic page
  87% -> 92%, a Korean page over 250%); glyphly better in 15 languages, Tesseract in 10,
  9 even; mean of the medians 17.6% (Tesseract 18.6%).
- `tools/line_data.py`: wider word gaps in a third of the lines; Hebrew text with vowel
  points from Bible chapters on Wikisource (cantillation marks dropped).

## [0.2.0a8] - 2026-12-02

### Changed

- Bengali is read by glyphly's own line model (`bengali_lines_v1.onnx`, 14 MB instead of
  the 34 MB word model), trained like the others in 11 fonts. Real scans (12 pages): median
  character error 11% -> 7.9%, mean 15.6% -> 11.5%, word F1 0.67 -> 0.78 (Tesseract 6.4%,
  0.83). Old justified type with wide word gaps still gets stray quote marks.
- Assamese shares the Bengali script: auto mode now asks the Assamese model which letters it
  sees, and a page where Assamese-only ৰ and ৱ outnumber র is read as Assamese (without
  this, the Bengali model took over Assamese pages: median 12.7% -> 16.7%). Assamese is now
  12.5% (Tesseract 13.6%). 366-page re-run: no other page moved; glyphly better in 15
  languages, Tesseract in 11, 8 even; mean of the medians 17.7% (Tesseract 18.6%).

## [0.2.0a7] - 2026-12-02

### Changed

- Gujarati is read by glyphly's own line model (`gujarati_lines_v1.onnx`, 14 MB instead of
  the 34 MB word model), trained like the Punjabi one in 11 fonts. Old Gujarati type prints
  some vowels in two parts (ો as ે + ા, ઓ as આ + ે); the line decoder joins such pairs, which
  never occur in valid text. Real scans (only 3 proofread pages exist): median character
  error 36% -> 29%, word F1 0.53 -> 0.64, all 3 pages better (Tesseract 22%, 0.69).
- Auto mode no longer tries a script's line model when the script identifier gives that
  script under 1% of the page, even when it is unsure of the page's script (the Gujarati
  model had won 2 lines of a Tamil page). 366-page re-run: no page worse; Gujarati and
  three already-misread pages (Arabic, Korean, Chinese) better. Mean of the medians 17.8%
  (Tesseract 18.6%).

## [0.2.0a6] - 2026-12-02

### Changed

- Punjabi (Gurmukhi) is read by glyphly's own line model (`punjabi_lines_v1.onnx`, 14 MB
  instead of the 34 MB word model), trained on Punjabi Wikipedia and proofread Wikisource
  book pages in 9 fonts (books in the real-scan benchmark left out). Real scans: median
  character error 26% -> 13%, word F1 0.29 -> 0.71 (Tesseract 9.0%, 0.79); 11 of 12 pages
  better. Every other language unchanged on the 366-page benchmark except three pages that
  were already misread (two Korean, one Chinese). Mean of the medians 18.0% (Tesseract 18.6%).
- `tools/line_data.py` takes proofread Wikisource book pages, skipping benchmark books.

## [0.2.0a5] - 2026-11-30

### Changed

- The Arabic-script line model is fully trained (12 passes, on a free cloud GPU;
  `tools/train_lines_gpu.ipynb`): `arabic_lines_v2.onnx`. Against 0.2.0a4 on the 21 real
  Arabic and Persian scans it reads 17 pages better; word F1 Arabic 0.33 -> 0.38, Persian
  0.49 -> 0.55 (Tesseract 0.40 and 0.53); mean character error 30.8% -> 29.4% (Arabic) and
  28.4% -> 27.7% (Persian). The Persian median moves 24% -> 27% (one middle page got worse).
- `tools/train_lines.py` trains on a CUDA GPU when there is one.

## [0.2.0a4] - 2026-11-30

### Added

- glyphly's own Arabic-script line model (`arabic_lines_v1.onnx`, 14 MB), trained for print
  on Arabic and Persian Wikipedia and Wikisource text rendered in 17 fonts
  (`tools/line_data.py`, `tools/render_lines.mjs`, `tools/train_lines.py`). It replaces the
  PP-OCRv5 Arabic model. On real Wikisource scans, median character error: Arabic 39% -> 22%
  (Tesseract 25%), Persian 49% -> 24% (Tesseract 21%). The model is still in training
  (5 of 12 passes); later passes will replace it.

### Changed

- Long Arabic-script lines are no longer read in pieces (the new model reads them whole).
- Real-scan benchmark: a scan that appears under several titles (one page shared by several
  issues of a magazine) is counted once. 366 pages; glyphly is better in 14 languages,
  Tesseract in 11, 9 are even; mean of median character error 18.3% vs 18.6%.

## [0.2.0a3] - 2026-11-29

### Added

- Script identifier: glyphly's own 1.1 MB network tells which of 25 writing systems a page's
  lines are in (94.2% of lines right on real scans it never saw). Auto mode now uses the
  Malayalam, Bengali, Assamese, Kannada, Gujarati, Gurmukhi and Odia word models without
  being told the language, and reports scripts it cannot read yet (Hebrew, Sinhala,
  Georgian, Armenian, Khmer, Lao, Myanmar, Ethiopic) in `page.steps`. Downloaded with the
  default models (`glyphly download`). Training data and training: `tools/script_id_data.py`,
  `tools/train_script_id.py`.
- Real-scan benchmark engine `glyphly-auto` (no language named).
- Output formats: searchable PDF (image + invisible text layer, with an embedded 620-byte
  invisible font made by `tools/make_glyphless_font.py`), ALTO v4 XML (valid against the
  Library of Congress schema) and hOCR. `glyphly read -f pdf|alto|hocr -o FILE`;
  `glyphly.export.to_pdf / to_alto / to_hocr`.
- Real-scan benchmark engine `tesseract` (tessdata_best, language named).
- Head-to-head on real scans (README): 378 Wikisource pages in 34 languages, glyphly with no
  language named vs Tesseract 5.5 with its best models and the language named. glyphly is
  better in 13 languages, Tesseract in 11, 10 are even; mean of median character error 19.3%
  vs 20.6%. Languages written without spaces (Chinese, Thai) are scored without spaces.

### Fixed

- Reading order on real book scans: justified columns only a fraction of a line height
  apart are now read one after the other (when most lines on both sides run up to the
  gutter, so tables with wordy cells still read row by row); fragments of a facing page at
  the image's side edge are read last instead of blocking every cut; right-to-left pages
  read their right column first; the leading between lines no longer outranks a column
  cut. Real-scan dev pages: mean character error 22.7% -> 21.0%, no language worse; German
  (Gartenlaube two-column Fraktur) 63% -> 48%, French 8.2% -> 3.0%, Italian 12.2% -> 4.9%,
  Portuguese 18.3% -> 10.5%.
- Arabic-script lines wider than 8 times their height are read in pieces cut at word gaps:
  the PP-OCRv5 Arabic model returned almost nothing for long lines. Real-scan dev pages:
  Arabic mean character error 42% -> 29%, Persian 61% -> 57%. (Tried for the other script
  models too: they read long lines well and got slightly worse, so only Arabic is cut.)
- Kannada pages were read with the Telugu line model (similar letters, confident) although
  the script identifier was sure of Kannada: when it is sure, only the scripts it sees on a
  page may re-read its lines (also faster: the test suite runs in half the time).

## [0.2.0a2] - 2026-11-27

### Fixed

- Lines read by a word model report calibrated confidence (x 0.8): the models give ~0.95
  while 12-28% of characters are wrong on real scans, so a Malayalam newspaper photo
  scored 0.97 and looked reliable.

## [0.2.0a1] - 2026-11-27

### Added

- Seven more Indian scripts: Malayalam, Bengali, Assamese, Kannada, Gujarati, Gurmukhi
  (Punjabi) and Odia, read word by word with IndicPhotoOCR's PARSeq recognizers converted to
  ONNX int8 (`tools/convert_parseq.py`). On real Malayalam book scans (Wikisource) the median
  character error goes from about 92% to 26%.
- Word models are used for the languages you name (`lang="ml"`, `lang=["auto", "bn"]`,
  `--lang ml`); auto mode does not guess them, because a word model reads any script with
  high confidence (Malayalam's reads Hebrew, Arabic and English lines at 0.84-0.97). Among
  named word scripts the one with the highest mean confidence wins; at most two word models
  stay loaded.
- ONNX Runtime's graph optimisations are saved next to each model on first load (word
  models load in 0.7 s instead of 3 s).
- Real-scan benchmark (`bench/real.py`): validated Wikisource pages in 34 languages with
  human-proofread text; resumable runs; blank and mismatched pages are rejected.

### Fixed

- A page is turned upside down only when the turned reading is confident: a Malayalam
  newspaper photo (no Malayalam model yet) was flipped because noise read slightly longer
  the other way up.
- Pages read with low confidence (below 0.8) say so in `Page.steps`, naming the likely
  causes, including a script glyphly cannot read yet.

## [0.1.0a1] - 2026-11-25

### Added

- First engine: PP-OCRv6 small detection and recognition models on ONNX Runtime, with
  glyphly's own post-processing in numpy (no OpenCV): text regions labelled run by run,
  rotated line boxes from pixel moments (skewed scans and phone photos), lines read at full
  width, word boxes from CTC character positions.
- Models downloaded once and verified by SHA-256 (`glyphly download`, `GLYPHLY_HOME`).
- `glyphly read image.png [--json]`, `python -m glyphly`.
- OCR benchmark (generated pages, exact ground truth) taken over from gleanly.
- Reading order: two columns read one after the other, table rows left to right with each
  row on one line (held-out: two columns 69.7% -> 0.0% CER, tables 46.9% -> 0.1%).
- Model downloads try `GLYPHLY_MODEL_URL` (your own mirror), then a GitHub release mirror,
  then ModelScope; every file is checked against the same SHA-256.
- Release workflow: tests, installs the wheel fresh, reads an image, then publishes with
  PyPI trusted publishing.
- Page orientation: sideways (90/270 degrees) and upside-down pages are turned upright
  before reading (`Page.rotation`); a turned test page went from 73-85% wrong to 0%.
- Calibrated confidence (`bench/confidence.py`): a long line that decoded to far fewer
  characters than its width holds is scaled down. On 179 pages with real mistakes (heavy
  blur, low resolution, noise, wrong-script readings) every page with more than 20% wrong
  characters now scores below 0.8 (14 of 14, was 9), no well-read page below 0.96, AUROC
  0.997; Russian read with the wrong model 0.97 -> 0.48.
- Languages: script models for Cyrillic, Greek, Arabic, Devanagari, Korean, Thai, Tamil
  and Telugu, chosen automatically per line (or with `lang=`), right-to-left reading order,
  digits restored in Arabic-script lines, `Line.script`, `glyphly download --all`,
  `glyphly read --lang`. Language benchmark (`bench/languages.py`): 20 languages, mean
  CER 1.4%; Hebrew and Bengali not supported yet.
