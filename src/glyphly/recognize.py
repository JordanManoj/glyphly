"""Read one text line: a recognition network plus CTC decoding, with word positions.

Each line image is scaled to 48 px high (any width), and the network outputs, for every
column step, a probability for each character (and a "blank"). CTC greedy decoding keeps
the most likely character per step, merges repeats and drops blanks. Because every kept
character comes from a known column step, its position in the line is known too, so each
word gets its own box (the network has no word-box output).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import onnxruntime as ort

HEIGHT = 48
BATCH = 6
MAX_WIDTH = 3200  # longer line images are scaled down to this width


@dataclass
class Decoded:
    chars: list[str]
    steps: list[int]  # column step of each character
    probs: list[float]  # probability of each character
    n_steps: int


def charset(session: ort.InferenceSession) -> list[str]:
    """Index -> character: blank, the model's own character list, then a space."""
    meta = session.get_modelmeta().custom_metadata_map
    chars = meta["character"].splitlines()
    return ["", *chars, " "]


def ctc_decode(probs: np.ndarray, chars: list[str]) -> Decoded:
    """Greedy CTC decoding of one line's (steps x classes) probability matrix."""
    best = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    out_c: list[str] = []
    out_s: list[int] = []
    out_p: list[float] = []
    prev = 0
    for t, k in enumerate(best.tolist()):
        if k != 0 and k != prev:
            out_c.append(chars[k])
            out_s.append(t)
            out_p.append(float(conf[t]))
        prev = k
    return Decoded(out_c, out_s, out_p, probs.shape[0])


@dataclass
class Span:
    """A word as positions along its line: ``u0``..``u1`` pixels from the line's start."""

    text: str
    u0: float
    u1: float
    confidence: float


def word_spans(dec: Decoded, padded_length: float, length: float) -> list[Span]:
    """Split decoded characters into words at spaces, located along the line.

    ``padded_length`` is the line length (pixels) the network's steps span, including
    batch padding; ``length`` is the line's real length.
    """
    if not dec.chars:
        return []
    step_w = padded_length / dec.n_steps
    words: list[Span] = []
    cur: list[int] = []

    def flush() -> None:
        if not cur:
            return
        text = "".join(dec.chars[i] for i in cur)
        left = max(0.0, (dec.steps[cur[0]] - 1) * step_w)
        right = min(length, (dec.steps[cur[-1]] + 2) * step_w)
        conf = sum(dec.probs[i] for i in cur) / len(cur)
        words.append(Span(text, left, right, conf))
        cur.clear()

    for i, c in enumerate(dec.chars):
        if c.isspace():
            flush()
        else:
            cur.append(i)
    flush()
    return words


def _prepare(crop: np.ndarray) -> np.ndarray:
    from PIL import Image

    h, w = crop.shape[:2]
    nw = max(8, min(MAX_WIDTH, int(np.ceil(HEIGHT * w / max(h, 1)))))
    img = np.asarray(Image.fromarray(crop).resize((nw, HEIGHT), Image.Resampling.BILINEAR))
    x = (img[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5  # RGB -> BGR, [-1, 1]
    return x.transpose(2, 0, 1)


def recognize(
    session: ort.InferenceSession, chars: list[str], crops: list[np.ndarray]
) -> list[tuple[Decoded, float]]:
    """Decode each crop; returns (decoded, share of the padded width that is the crop)."""
    prepared = [_prepare(c) for c in crops]
    order = sorted(range(len(crops)), key=lambda i: prepared[i].shape[2])
    results: list[tuple[Decoded, float] | None] = [None] * len(crops)
    name = session.get_inputs()[0].name
    for b in range(0, len(order), BATCH):
        idx = order[b : b + BATCH]
        width = max(prepared[i].shape[2] for i in idx)
        batch = np.zeros((len(idx), 3, HEIGHT, width), dtype=np.float32)
        for row, i in enumerate(idx):
            batch[row, :, :, : prepared[i].shape[2]] = prepared[i]
        out = np.asarray(session.run(None, {name: batch})[0])
        for row, i in enumerate(idx):
            results[i] = (ctc_decode(out[row], chars), prepared[i].shape[2] / width)
    return [r for r in results if r is not None]


# The PP-OCRv5 Arabic-script model was trained on short line images: on a real Arabic book
# page, lines wider than about 14 times their height came back nearly empty (three
# characters for a 60-character line) while shorter ones read well. Such lines are cut into
# pieces at their faintest columns (word gaps where possible) and read piece by piece. On
# real-scan dev pages (bench/real.py): Arabic mean CER 42% -> 29%, Persian 61% -> 57% at
# 8 heights; the other script models read long lines well and got slightly worse when cut,
# so they are left whole.
LINE_ASPECT = 8.0


def _ink(crop: np.ndarray) -> np.ndarray:
    gray = crop.mean(axis=2) if crop.ndim == 3 else crop.astype(np.float32)
    return (gray < gray.mean() - 0.5 * gray.std()).sum(axis=0)


def cut_long(crop: np.ndarray, aspect: float = LINE_ASPECT) -> list[tuple[int, int]]:
    """Column ranges of a line image, each at most ``aspect`` x its height wide, cut at the
    faintest column near each even split point."""
    h, w = crop.shape[:2]
    if w <= aspect * h:
        return [(0, w)]
    ink = _ink(crop)
    n = int(np.ceil(w / (aspect * h)))
    cuts = [0]
    for k in range(1, n):
        target = k * w // n
        lo, hi = max(cuts[-1] + h, target - 2 * h), min(w - h, target + 2 * h)
        if hi > lo:
            cuts.append(lo + int(np.argmin(ink[lo:hi])))
    cuts.append(w)
    return [(a, b) for a, b in itertools.pairwise(cuts) if b - a > 2]


def recognize_long(
    session: ort.InferenceSession,
    chars: list[str],
    crops: list[np.ndarray],
    aspect: float = LINE_ASPECT,
) -> list[tuple[Decoded, float]]:
    """``recognize`` for models that fail on long lines: lines wider than ``aspect`` x their
    height are read in pieces and joined. Joined lines report steps as pixel columns (share
    1.0); a space is put between pieces when the cut falls in a blank gap."""
    plans = [cut_long(c, aspect) for c in crops]
    if all(len(p) == 1 for p in plans):
        return recognize(session, chars, crops)
    pieces: list[np.ndarray] = []
    for crop, plan in zip(crops, plans, strict=True):
        pieces += [crop[:, a:b] for a, b in plan] if len(plan) > 1 else [crop]
    got = recognize(session, chars, pieces)
    out: list[tuple[Decoded, float]] = []
    k = 0
    for crop, plan in zip(crops, plans, strict=True):
        if len(plan) == 1:
            out.append(got[k])
            k += 1
            continue
        ink = _ink(crop)
        h = crop.shape[0]
        merged = Decoded([], [], [], max(1, crop.shape[1]))
        for j, (a, b) in enumerate(plan):
            dec, share = got[k]
            k += 1
            if j and merged.chars and merged.chars[-1] != " ":
                gap = ink[max(0, a - h // 6) : a + h // 6 + 1]
                if gap.size and gap.max() == 0:  # cut in a blank stretch: a word gap
                    merged.chars.append(" ")
                    merged.steps.append(a)
                    merged.probs.append(1.0)
            for c, t, pr in zip(dec.chars, dec.steps, dec.probs, strict=True):
                x = (t + 0.5) / max(1, dec.n_steps) / max(share, 1e-6)
                merged.chars.append(c)
                merged.steps.append(a + int(min(1.0, x) * (b - a)))
                merged.probs.append(pr)
        out.append((merged, 1.0))
    return out


__all__ = [
    "Decoded",
    "Span",
    "charset",
    "ctc_decode",
    "cut_long",
    "recognize",
    "recognize_long",
    "word_spans",
]
