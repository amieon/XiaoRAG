from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.page_numbering import (
    derive_page_number_offset,
    physical_pages_for_printed_hints,
)


def _page(page_no, labels):
    return {
        "page_no": page_no,
        "blocks": [
            {"text": text, "metadata": {"raw_label": "number"}} for text in labels
        ],
    }


def test_offset_is_mode_of_printed_minus_physical():
    pages = [
        _page(4, ["1"]), _page(5, ["2"]), _page(6, ["t"]),
        _page(7, ["4"]), _page(8, ["口"]), _page(9, ["6"]),
    ]
    assert derive_page_number_offset(pages) == -3


def test_offset_ignores_non_integer_labels():
    pages = [_page(1, ["1/2"]), _page(2, ["2/2"]), _page(3, ["1/1"])]
    assert derive_page_number_offset(pages) is None


def test_offset_requires_more_than_one_vote():
    assert derive_page_number_offset([_page(4, ["1"])]) is None


def test_offset_is_none_on_a_tie():
    pages = [_page(4, ["1"]), _page(5, ["2"]), _page(10, ["8"]), _page(11, ["9"])]
    # 三票 -3、三票 -2 → 打平不猜
    assert derive_page_number_offset(pages) is None


def test_offset_ignores_pages_without_a_number_label():
    pages = [_page(4, ["1"]), _page(5, ["2"]), _page(6, [])]
    assert derive_page_number_offset(pages) == -3


def test_physical_pages_for_printed_hints_applies_offset():
    assert physical_pages_for_printed_hints([2, 9], -3) == {5, 12}
    assert physical_pages_for_printed_hints([2], None) == {2}
    # 换算结果小于 1 的丢弃，不制造第 0 页
    assert physical_pages_for_printed_hints([1], 3) == set()


def test_physical_pages_for_printed_hints_rejects_bad_values():
    assert physical_pages_for_printed_hints([0, -1, "2"], None) == set()