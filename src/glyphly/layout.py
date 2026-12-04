"""Reading order: columns are read one after the other, table rows left to right.

Sorting lines top to bottom interleaves the two columns of a page, and tiny height
differences between the cells of one table row scramble their order. So lines are
ordered by a recursive "XY-cut":

1. find the widest empty gap across the region, vertical (a gutter between columns) or
   horizontal (space between blocks of lines), and split there, recursively;
2. a vertical split is only allowed when both sides read like prose (lines of several
   words): that is what separates two columns of text from the columns of a table,
   whose cells hold a word or two and must be read row by row;
3. what cannot be split further is grouped into rows by vertical overlap and each row
   is read left to right.

Two more things real scans need (chosen on real-scan dev pages, bench/real.py): book
scans often show a strip of the facing page, whose cut-off fragments fill every gap and
block all cuts, so short lines touching the image's side edge are read last; and the
gutter between justified columns can be under half a line height wide. Pages in a
right-to-left script read their columns right to left.

A gutter is often not quite empty: a page number centred over it, or a few lines the
detector glued across a thin gutter rule, leave no gap at all. When no clean gap exists, a
cut that only a few lines cross (CROSS_SHARE) still separates two columns of prose; a
crossing line above or below both columns is read before or after them, and one between
them is split at the cut by its word boxes.
"""

from __future__ import annotations

import statistics

from glyphly.models import RTL_SCRIPTS
from glyphly.types import Line, Word

PROSE_WORDS = 3  # median words per line for a side to count as running text
MIN_GUTTER = 1.5  # a column gutter is at least this many line heights wide ...
# ... or, between justified columns, at least NARROW_GUTTER wide when most lines on both
# sides run up to it (ALIGNED of them, within one line height). A table whose cells hold
# several words has narrow gaps too, but its cells are ragged on at least one side.
NARROW_GUTTER = 0.2
ALIGNED = 0.7
ALIGN_TOL = 1.0  # line heights from the gutter that still count as running up to it
COLUMN_LINES = 3  # a side needs this many lines for a narrow gutter to count
BLOCK_GAP = 1.0  # a horizontal gap this many line heights tall separates blocks
EDGE = 0.01  # lines within this share of the width from the image's side edge ...
EDGE_WORDS = 2  # ... with at most this many words are fragments of a facing page
CROSS_SHARE = 0.12  # at most this share of a region's lines may cross a column cut
CENTRE = 0.25  # a crossed cut lies in the middle half of the region
# Both sides of a crossed cut must be lined up at the gutter like justified columns: at
# least this share of each side's lines ends within 1.5 line heights of its usual edge.
# Wordy table cells are ragged on one side (a Persian table: 34%; real columns 61-100%).
CROSS_ALIGNED = 0.5


def _gaps(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Empty intervals between the merged spans, as (start, end)."""
    spans = sorted(spans)
    out: list[tuple[float, float]] = []
    reach = spans[0][1]
    for a, b in spans[1:]:
        if a > reach:
            out.append((reach, a))
        reach = max(reach, b)
    return out


def _prose(lines: list[Line]) -> bool:
    return statistics.median(len(ln.words) for ln in lines) >= PROSE_WORDS


def _band(ln: Line) -> tuple[float, float]:
    """The line's own height band around its middle, from its word boxes.

    A tilted line's outer box is much taller than the line (it spans the tilt), and the
    outer boxes of neighbouring tilted lines overlap; the middle word's box does not.
    """
    mid = ln.words[len(ln.words) // 2].box if ln.words else ln.box
    return mid[1], mid[3]


def _rows(lines: list[Line]) -> list[Line]:
    """Group lines whose height bands overlap into rows; each row left to right."""
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda l_: sum(_band(l_)) / 2):
        top, bottom = _band(ln)
        if rows:
            r_top = min(_band(x)[0] for x in rows[-1])
            r_bottom = max(_band(x)[1] for x in rows[-1])
            overlap = min(bottom, r_bottom) - max(top, r_top)
            if overlap > 0.5 * min(bottom - top, r_bottom - r_top):
                rows[-1].append(ln)
                continue
        rows.append([ln])
    return [_merge(sorted(row, key=lambda l_: l_.box[0])) for row in rows]


def _merge(row: list[Line]) -> Line:
    """Side-by-side pieces of one row (table cells) become one line, left to right."""
    if len(row) == 1:
        return row[0]
    words = [w for ln in row for w in ln.words]
    box = (
        min(ln.box[0] for ln in row),
        min(ln.box[1] for ln in row),
        max(ln.box[2] for ln in row),
        max(ln.box[3] for ln in row),
    )
    chars = sum(len(w.text) for w in words)
    conf = sum(w.confidence * len(w.text) for w in words) / chars if chars else 0.0
    return Line(words, box, conf)


def reading_order(lines: list[Line], width: float | None = None) -> list[Line]:
    """Lines in reading order. ``width`` (the image's) lets fragments of a facing page at
    the side edges be read after the page's own text."""
    if width and len(lines) > 1:
        m = EDGE * width
        near = [
            ln
            for ln in lines
            if len(ln.words) <= EDGE_WORDS and (ln.box[0] <= m or ln.box[2] >= width - m)
        ]
        rest = [ln for ln in lines if all(ln is not e for e in near)]
        if near and rest:
            # a facing page's strip lies wholly outside the page's own text
            lo, hi = min(ln.box[0] for ln in rest), max(ln.box[2] for ln in rest)
            edge = [ln for ln in near if ln.box[0] >= hi or ln.box[2] <= lo]
            body = [ln for ln in lines if all(ln is not e for e in edge)]
            if edge:
                return _order(body) + _order(edge)
    return _order(lines)


def _aligned(side: list[Line], at: float, edge: int, height: float) -> bool:
    """Do most of the side's lines run up to ``at`` (their ``edge`` coordinate)?"""
    if len(side) < COLUMN_LINES:
        return False
    close = sum(abs(ln.box[edge] - at) <= ALIGN_TOL * height for ln in side)
    return close >= ALIGNED * len(side)


def _rtl(lines: list[Line]) -> bool:
    return sum(ln.script in RTL_SCRIPTS for ln in lines) * 2 > len(lines)


def _order(lines: list[Line]) -> list[Line]:
    if len(lines) <= 1:
        return list(lines)
    height = statistics.median(ln.box[3] - ln.box[1] for ln in lines)
    best: tuple[float, str, float] | None = None  # (gap width, axis, cut position)
    for a, b in _gaps([(ln.box[0], ln.box[2]) for ln in lines]):
        if b - a < NARROW_GUTTER * height:
            continue
        cut = (a + b) / 2
        left = [ln for ln in lines if ln.box[2] <= cut]
        right = [ln for ln in lines if ln.box[0] >= cut]
        if b - a < MIN_GUTTER * height and not (
            _aligned(left, a, 2, height) and _aligned(right, b, 0, height)
        ):
            continue
        if _prose(left) and _prose(right) and (best is None or b - a > best[0]):
            best = (b - a, "x", cut)
    for a, b in _gaps([(ln.box[1], ln.box[3]) for ln in lines]):
        # The leading between lines is not a block break: when a column cut exists, a
        # horizontal cut must be a real separator (at least BLOCK_GAP line heights).
        if best is not None and best[1] == "x" and b - a < BLOCK_GAP * height:
            continue
        if best is None or b - a > best[0]:
            best = (b - a, "y", (a + b) / 2)
    if best is None or (best[1] == "y" and best[0] < BLOCK_GAP * height):
        crossed = _crossed_cut(lines, height)
        if crossed is not None:
            return crossed
    if best is None:
        return _rows(lines)
    _, axis, cut = best
    lo = 0 if axis == "x" else 1
    hi = 2 if axis == "x" else 3
    first = [ln for ln in lines if ln.box[hi] <= cut]
    second = [ln for ln in lines if ln.box[lo] >= cut]
    if not first or not second or len(first) + len(second) != len(lines):
        return _rows(lines)
    if axis == "x" and _rtl(lines):  # right-to-left pages: the right column first
        first, second = second, first
    return _order(first) + _order(second)


def _piece(words: list[Word], like: Line) -> Line:
    box = (
        min(w.box[0] for w in words),
        min(w.box[1] for w in words),
        max(w.box[2] for w in words),
        max(w.box[3] for w in words),
    )
    chars = sum(len(w.text) for w in words)
    conf = sum(w.confidence * len(w.text) for w in words) / chars if chars else like.confidence
    return Line(words, box, conf, like.script)


def _side(ln: Line, cut: float) -> int:
    """-1: all the line's words lie before ``cut``, 1: all after it, 0: it crosses."""
    middles = [(w.box[0] + w.box[2]) / 2 for w in ln.words] or [(ln.box[0] + ln.box[2]) / 2]
    if max(middles) < cut:
        return -1
    if min(middles) >= cut:
        return 1
    return 0


def _lined_up(side: list[Line], edge: int, height: float) -> bool:
    """Do most of the side's lines end at its usual gutter edge (``edge``: 2 = right)?"""
    ends = sorted(ln.box[edge] for ln in side)
    usual = ends[int(0.8 * (len(ends) - 1))] if edge == 2 else ends[int(0.2 * (len(ends) - 1))]
    close = sum(abs(e - usual) <= 1.5 * height for e in ends)
    return close >= CROSS_ALIGNED * len(ends)


def _crossed_cut(lines: list[Line], height: float) -> list[Line] | None:
    """Two columns of prose that a few lines cross (see the module notes), or None.

    Sides are told by word positions, not line boxes: padded boxes of two close columns
    overlap in the gutter."""
    lo, hi = min(ln.box[0] for ln in lines), max(ln.box[2] for ln in lines)
    step = max(1.0, height / 4)
    best: tuple[int, float] | None = None  # (lines crossing, cut position)
    x = lo + CENTRE * (hi - lo)
    while x <= hi - CENTRE * (hi - lo):
        n = sum(_side(ln, x) == 0 for ln in lines)
        if n <= CROSS_SHARE * len(lines) and (best is None or n < best[0]):
            best = (n, x)
        x += step
    if best is None:
        return None
    cut = best[1]
    left = [ln for ln in lines if _side(ln, cut) < 0]
    right = [ln for ln in lines if _side(ln, cut) > 0]
    if len(left) < COLUMN_LINES or len(right) < COLUMN_LINES:
        return None
    if not (_prose(left) and _prose(right)):
        return None
    # the two sides must sit side by side, not one above the other (a short block of
    # text beside a picture is read by the regular cuts)
    if not (_lined_up(left, 2, height) and _lined_up(right, 0, height)):
        return None
    overlap = min(max(ln.box[3] for ln in left), max(ln.box[3] for ln in right)) - max(
        min(ln.box[1] for ln in left), min(ln.box[1] for ln in right)
    )
    if overlap < COLUMN_LINES * height:
        return None
    top = min(min(ln.box[1] for ln in left), min(ln.box[1] for ln in right))
    bottom = max(max(ln.box[3] for ln in left), max(ln.box[3] for ln in right))
    head: list[Line] = []
    tail: list[Line] = []
    for ln in lines:
        if _side(ln, cut) != 0:
            continue
        middle = (ln.box[1] + ln.box[3]) / 2
        if middle < top:
            head.append(ln)
        elif middle > bottom:
            tail.append(ln)
        else:  # glued across the gutter: each side keeps its own words
            parts = (
                [w for w in ln.words if (w.box[0] + w.box[2]) / 2 < cut],
                [w for w in ln.words if (w.box[0] + w.box[2]) / 2 >= cut],
            )
            for side, words in zip((left, right), parts, strict=True):
                if words:
                    side.append(_piece(words, ln))
    if _rtl(lines):
        left, right = right, left
    return _order(head) + _order(left) + _order(right) + _order(tail)


__all__ = ["reading_order"]
