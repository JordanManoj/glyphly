"""Reading order: two columns, table rows, titles over columns."""

from __future__ import annotations

from glyphly.layout import reading_order
from glyphly.types import Line, Word


def _line(text: str, x0: float, top: float, x1: float, h: float = 20) -> Line:
    words = text.split()
    step = (x1 - x0) / len(words)
    return Line(
        [
            Word(w, (x0 + i * step, top, x0 + (i + 1) * step, top + h), 1.0)
            for i, w in enumerate(words)
        ],
        (x0, top, x1, top + h),
        1.0,
    )


def _texts(lines: list[Line]) -> list[str]:
    return [ln.text for ln in reading_order(lines)]


def test_two_columns_are_read_one_after_the_other() -> None:
    left = [_line(f"left line {i} of prose", 100, 100 + 30 * i, 500) for i in range(4)]
    right = [_line(f"right line {i} of prose", 600, 100 + 30 * i, 1000) for i in range(4)]
    mixed = [ln for pair in zip(right, left, strict=True) for ln in pair]  # scrambled input
    assert _texts(mixed) == [ln.text for ln in left + right]


def test_title_over_two_columns() -> None:
    title = _line("A title that spans both columns of the page", 100, 40, 1000)
    left = [_line(f"left line {i} of prose", 100, 100 + 30 * i, 500) for i in range(3)]
    right = [_line(f"right line {i} of prose", 600, 100 + 30 * i, 1000) for i in range(3)]
    assert _texts([*right, *left, title]) == [title.text] + [ln.text for ln in left + right]


def test_table_is_read_row_by_row_with_cells_joined() -> None:
    cells = []
    for r, row in enumerate([["Name", "Count", "Share"], ["Venn", "96", "5.9%"]]):
        for c, cell in enumerate(row):
            jitter = (c % 2) * 2  # cells of one row are not at exactly the same height
            cells.append(_line(cell, 100 + 300 * c, 100 + 40 * r + jitter, 180 + 300 * c))
    assert _texts(list(reversed(cells))) == ["Name Count Share", "Venn 96 5.9%"]


def test_single_column_keeps_top_to_bottom() -> None:
    lines = [_line(f"line {i} with some words", 100, 100 + 30 * i, 600) for i in range(5)]
    assert _texts(list(reversed(lines))) == [ln.text for ln in lines]


def test_tilted_lines_with_overlapping_outer_boxes_stay_apart() -> None:
    lines = []
    for i in range(3):
        top = 100 + 40 * i
        words = [
            Word(f"w{i}{k}", (100 + 150 * k, top + 6 * k, 240 + 150 * k, top + 6 * k + 25), 1.0)
            for k in range(6)
        ]
        # the outer box spans the 30 px tilt, so neighbouring outer boxes overlap
        lines.append(Line(words, (100, top, 990, top + 55), 1.0))
    assert _texts(list(reversed(lines))) == [ln.text for ln in lines]


def test_narrow_gutter_still_separates_columns() -> None:
    """Justified columns can be under half a line height apart (Gartenlaube scans)."""
    left = [_line(f"left line {i} of prose", 100, 100 + 30 * i, 500) for i in range(4)]
    right = [_line(f"right line {i} of prose", 508, 100 + 30 * i, 900) for i in range(4)]
    mixed = [ln for pair in zip(right, left, strict=True) for ln in pair]
    assert _texts(mixed) == [ln.text for ln in left + right]


def test_facing_page_fragments_at_the_edge_are_read_last() -> None:
    """A book scan's strip of the facing page must not block the column cut."""
    title = _line("A title that spans both columns of the page", 100, 40, 900)
    left = [_line(f"left line {i} of prose", 100, 100 + 30 * i, 500) for i in range(4)]
    right = [_line(f"right line {i} of prose", 520, 100 + 30 * i, 900) for i in range(4)]
    edge = [_line(f"frag{i}", 960, 30 + 25 * i, 1000) for i in range(8)]
    got = [ln.text for ln in reading_order([*edge, *right, *left, title], width=1000)]
    assert got == [title.text] + [ln.text for ln in left + right] + [ln.text for ln in edge]


def test_right_to_left_columns_start_on_the_right() -> None:
    left = [_line(f"left line {i} of prose", 100, 100 + 30 * i, 500) for i in range(3)]
    right = [_line(f"right line {i} of prose", 600, 100 + 30 * i, 1000) for i in range(3)]
    for ln in left + right:
        ln.script = "arabic"
    assert _texts([*left, *right]) == [ln.text for ln in right + left]


def test_table_with_wordy_cells_is_not_split_into_columns() -> None:
    """Cells of several words a narrow gap apart (one line height), ragged cell text: still
    read row by row. (Wider gaps between wordy cells are taken for columns: known limit.)"""
    rows = []
    for r in range(4):
        top = 100 + 40 * r
        rows.append(_line(f"cell {r} of the first column", 100, top, 330 - 10 * (r % 2)))
        rows.append(_line(f"cell {r} of the second one", 345, top, 520 + 50 * (r % 3)))
    got = _texts(list(reversed(rows)))
    assert got == [f"cell {r} of the first column cell {r} of the second one" for r in range(4)]


def test_hebrew_columns_start_on_the_right() -> None:
    left = [_line(f"left line {i} of prose", 100, 100 + 30 * i, 500) for i in range(3)]
    right = [_line(f"right line {i} of prose", 600, 100 + 30 * i, 1000) for i in range(3)]
    for ln in left + right:
        ln.script = "hebrew"
    assert _texts([*left, *right]) == [ln.text for ln in right + left]


def test_columns_under_a_page_number_that_spans_the_gutter() -> None:
    """A page number centred over the gutter leaves no empty gap; the lines touch it."""
    number = _line("- 139 -", 450, 60, 650)
    left = [_line(f"left line {i} of running prose", 100, 75 + 30 * i, 545) for i in range(6)]
    right = [_line(f"right line {i} of running prose", 555, 75 + 30 * i, 1000) for i in range(6)]
    got = _texts([number, *right, *left])
    assert got == [number.text] + [ln.text for ln in left + right]


def test_line_glued_across_the_gutter_is_split_by_its_words() -> None:
    left = [_line(f"left line {i} of running prose", 100, 100 + 30 * i, 500) for i in range(6)]
    right = [_line(f"right line {i} of running prose", 520, 100 + 30 * i, 920) for i in range(6)]
    a, b = left[2], right[2]
    glued = Line(a.words + b.words, (a.box[0], a.box[1], b.box[2], b.box[3]), 1.0)
    lines = [ln for ln in left + right if ln is not a and ln is not b] + [glued]
    assert _texts(lines) == [ln.text for ln in left + right]
