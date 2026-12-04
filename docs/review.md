# Honest review

An unsugared scorecard and every known weakness, each with the work that fixes it and
how we know it is fixed. Re-checked at every milestone.

## Scorecard (2026-11-22, first version)

| Viewpoint | Score | Main reason |
| --- | --- | --- |
| AI engineer | 55 / 100 | Clean, dependency-free engine with a measured edge over RapidOCR (same models: 5.1% -> under 0.05% held-out); but synthetic benchmark only, layout fails, confidence uninformative |
| User with real workloads | 25 / 100 | Private, not on PyPI; ~3 s per page; one model host |
| CEO deciding to adopt | 30 / 100 | One maintainer, one week old, no users; recognition model is not ours (PaddleOCR, Apache-2.0) |
| **Overall** | **~37 / 100** | Promising engine, not yet a product |

## Weaknesses and the work that fixes them

### Accuracy and layout

| # | Weakness | Work | Done when | Status |
| --- | --- | --- | --- | --- |
| G1 | Reading order: two columns 69.7% CER, tables 46.9% (held-out hard suite; gleanly + Tesseract 0%) | XY-cut reading order: columns only between prose, table rows by overlap | Hard suite held-out at gleanly's level | done (2026-11-23: two columns 69.7% -> 0.0%, tables 46.9% -> 0.1%, hard mean 16.7% -> 0.1% held-out) |
| G2 | Benchmark too easy: generated English pages, 5 fonts; glyphly scores ~0% so it cannot guide work | Real-world suite: license-clean scans, receipts, forms, phone photos, multi-column pages, a few non-English pages | Suite in bench/ with published results | done (bench/real.py: 366 human-proofread Wikisource scans, 34 languages; receipts, forms, phone photos still todo) |
| G3 | Not compared with the strongest free and paid engines | docTR, EasyOCR, PaddleOCR, Tesseract, one paid OCR on the shared sample | Comparison table in README | partly done (Tesseract 5.5 best models on 366 real scans, README; docTR, EasyOCR, PaddleOCR, paid OCR todo) |
| G4 | No page orientation (90/180/270 degrees), vertical or curved text | Orientation check (try rotations on a few lines, keep the most confident) | Rotated pages read like upright ones | done for 90/180/270 degrees (2026-11-24: 73-85% wrong -> 0%); vertical and curved text still todo |
| G5 | No table structure or paragraphs in the output | Rows/cells from the ruling lines and cell alignment; paragraph blocks | Tables come out as rows of cells | todo |
| G6 | Languages beyond English untested (the model knows 18,708 characters) | Non-English pages in the benchmark; a language note in the README | Results per script published | done v0 (2026-11-24: 20 languages / 11 scripts, mean CER 1.4%; Hebrew, Bengali unsupported; one sentence per language, real documents still to do) |
| G7 | Word boxes are approximate (from CTC positions), never checked | Benchmark word boxes against the rendered truth | Box accuracy (IoU) reported | todo |

### Trust

| # | Weakness | Work | Done when | Status |
| --- | --- | --- | --- | --- |
| G8 | Confidence does not predict errors (Spearman 0.10 vs 0.50 for gleanly + Tesseract) | Per-character minimum, low-probability character count, detection score, agreement checks | Spearman >= 0.6 on the benchmark | done v0 (2026-11-24: the 0.10 came from a set with almost no mistakes; on 179 pages with real ones: AUROC 0.997 for spotting bad pages, Spearman 0.63 dev / 0.45 test; calibrated so every page over 20% wrong is below 0.8, 14/14, none of the good ones) |

### Speed and availability

| # | Weakness | Work | Done when | Status |
| --- | --- | --- | --- | --- |
| G9 | ~3 s per page on one CPU core (gleanly + Tesseract ~1.1 s) | Batch lines across pages, use all cores, smaller detector input, quantised model | Under 1 s per page, accuracy unchanged | todo |
| G10 | One model host (ModelScope); an outage blocks new installs | Mirror the files (GitHub Releases), try mirrors in order, same SHA-256 | Install works with ModelScope blocked | code done (own mirror via GLYPHLY_MODEL_URL, GitHub, ModelScope); GitHub copy goes live with the public release |
| G11 | Not installable: private repo, no PyPI release, no user guide | Release workflow (trusted publishing), guide, public repo | `pip install glyphly` works for a stranger | done (public repo, PyPI releases via trusted publishing) |
| G12 | gleanly still needs Tesseract for OCR | gleanly uses glyphly when installed, Tesseract stays optional | gleanly's OCR tests pass with glyphly alone | done (gleanly[ocr] installs glyphly; Tesseract optional) |

### Ownership

| # | Weakness | Work | Done when | Status |
| --- | --- | --- | --- | --- |
| G13 | The recognition model is PaddleOCR's, not ours | Train our own recognizer, only where the real-world suite (G2) shows the current one fails | Our model beats it held-out | started (2026-11-30: own script identifier; own Arabic-script line model beats PP-OCRv5 on real scans, Arabic 39% -> 22%, Persian 49% -> 24%; Indian scripts and Hebrew next) |
| G14 | One maintainer, no users | Release, share the video, collect 5-10 outside users | Issues from people other than the maintainer | todo |

## Order of work

G1 -> G10 + G11 (release) -> G12 (gleanly switches) -> G2 + G3 (prove it) -> G8, G4, G9 ->
G5-G7 -> G13. After G12 the main project (gleanly) takes priority again; the rest runs
alongside.

## Review log

- **2026-11-22:** first version. Standard held-out suite: under 0.05% CER (gleanly +
  Tesseract 0.6%, RapidOCR 5.1%, plain Tesseract 16.1%). Hard suite: 0% on small print,
  white on dark, colour, perspective; 0.3% cheap scan; two columns 69.7% and tables 46.9%
  (reading order), which blocks gleanly from switching.
- **2026-11-23:** G1 done: XY-cut reading order (columns only between prose, table rows
  by word-height overlap, tilted lines kept apart). Held-out hard suite 0.1% (two columns
  0.0%, tables 0.1%); tilted standard pages unchanged (0.02%). G10 mirror support written.
- **2026-11-24:** languages (G6). Default model alone: 9 of 22 languages readable (mean CER
  43.5%). Added 8 script models chosen per line by score, page-script ties, right-to-left
  order and digit recovery: 20 of 22 (mean 1.4% on those). Found: confidence stays high on
  wrong-script text (Russian read as digits at 0.97), more evidence for G8.
- **2026-11-24:** G8. Confidence already ranked bad pages well (AUROC 0.996) but its values
  were too high on wrong-script text; long sparse lines are now scaled down, so gleanly's
  0.8 warning fires on all 14 badly misread pages and on none of the good ones.
- **2026-11-30:** G13 started. glyphly's own Arabic-script line model (CRNN trained on
  rendered Arabic and Persian text, 5 of 12 passes so far) replaces PP-OCRv5's: real-scan
  median CER Arabic 39% -> 22% (Tesseract 25%), Persian 49% -> 24% (Tesseract 21%). Found
  and fixed a benchmark flaw: the same scan listed under several titles was counted several
  times (Persian test pages, Tamil); now counted once. Head-to-head on 366 pages: glyphly
  better in 14 languages, Tesseract in 11, 9 even (mean 18.3% vs 18.6%). Still behind on
  Bengali, Kannada, Punjabi, Gujarati, Marathi, Hebrew, Vietnamese and German reading order.
- **2026-11-30 (later):** training moved to a free Kaggle GPU: 7 passes in 13 minutes (days
  on the laptop CPU). The fully trained Arabic-script model reads 17 of 21 real pages better
  than the half-trained one; Persian word F1 0.55 now beats Tesseract (0.53), Arabic word
  F1 0.38 is still below it (0.40). Next: the same pipeline for the Indian scripts and Hebrew.
- **2026-12-02:** own Punjabi line model (Kaggle GPU, 12 passes): real-scan median CER 26% ->
  13%, word F1 0.29 -> 0.71; Tesseract still ahead (9.0%, 0.79). Full 366-page re-run: no
  other language moved; three already-misread pages (two Korean, one Chinese) got worse,
  because the Punjabi model is now tried on unclear lines of any page. Mean 18.0% vs 18.6%.
- **2026-12-02 (later):** own Gujarati line model: real-scan median CER 36% -> 29%, word F1
  0.53 -> 0.64 (Tesseract 22%, 0.69), measured on only 3 pages (all Wikisource has). Old
  type splits vowels into two marks; the decoder now joins them (worth 3 of the 7 points).
  New guard: a line model is not tried on a page the script identifier gives its script
  under 1%. Full re-run: no page worse. Mean 17.8% vs 18.6%. Still behind on Bengali,
  Kannada, Punjabi, Gujarati, Marathi, Hebrew, Vietnamese and German reading order.
- **2026-12-02 (evening):** own Bengali line model: median CER 11% -> 7.9%, word F1 0.67 ->
  0.78 (Tesseract 6.4%, 0.83); 5 of 12 pages got somewhat worse (stray quote marks in the
  wide gaps of justified old type: train with wider spacing next). The full re-run caught
  Assamese falling 12.7% -> 16.7% (same script, the Bengali model took over); fixed with a
  letter check (ৰ/ৱ vs র), Assamese now 12.5% and ahead of Tesseract. 15 better, 11 worse,
  8 even; mean 17.7% vs 18.6%.
- **2026-12-03:** own Kannada line model (first trained with wide word gaps): median CER
  15% -> 11%, now level with Tesseract (11.7%; mean 12.3% vs 16.6%, word F1 0.59 vs 0.64).
  The full re-run again caught a Tamil page losing lines to a new model (Kannada, voted
  1.1%); the script guard is now relative to the top vote. 15 better, 10 worse, 9 even;
  mean 17.6% vs 18.6%. Hebrew data (with vowel points) is ready for training.
- **2026-12-04:** own Hebrew line model, glyphly's first Hebrew reader: median CER 91% ->
  43%, word F1 0.01 -> 0.53, ahead of Tesseract (61%, 0.35). The first training run was
  wasted: the trainer knew only Arabic as right-to-left, so Hebrew labels were reversed
  against the images; it now tells direction from the letters. Several Hebrew pages read
  most words right but score badly on characters (layout and reading order, as with German).
  16 better, 9 worse, 9 even; mean 16.2% vs 18.6%. Still behind on Bengali, Punjabi,
  Gujarati, Marathi, Persian, Greek, English, Vietnamese and German reading order.
- **2026-12-04 (later):** reading order fixed for two-column pages whose gutter is crossed
  (page number over it, lines glued across a thin rule): German 56% -> 14% (ahead of
  Tesseract), Hebrew 43% -> 23%, Greek level. A first version split a Persian table with
  wordy cells; both sides must now line up at the gutter. 17 better, 7 worse, 10 even;
  mean 14.4% vs 18.6%. Still behind: Bengali, Punjabi, Gujarati, Marathi, Persian, English,
  Vietnamese.
