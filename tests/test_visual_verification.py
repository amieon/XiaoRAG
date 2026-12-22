from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_parser.visual_verification import (
    fold_text,
    group_lines,
    is_noise_line,
    line_absent_from,
    line_box,
    merged_block,
    normalize_numbers,
    uncovered_lines,
    unverified_numbers,
    verification_record,
)


def test_normalize_numbers_strips_separators_and_trailing_zeros():
    assert normalize_numbers("1,234.5% and 50%") == {"1234.5", "50"}
    assert normalize_numbers("39.0 | 1.00 | 38.50") == {"39", "1", "38.5"}
    assert normalize_numbers(None) == set()


def test_unverified_numbers_flags_fabricated_values():
    vlm = "Category | Value\nMen | 28%\nWomen | 72%"
    ocr = "28%\nMEN"
    assert unverified_numbers(vlm, ocr) == ["72"]


def test_unverified_numbers_ignores_decimal_formatting():
    vlm = "Crop Scale | APs | 1.00 | 39.0 | 33.0"
    ocr = "APs | 1.00 | 39 | 33"
    assert unverified_numbers(vlm, ocr) == []


def test_unverified_numbers_empty_when_ocr_supports_every_value():
    vlm = "AGE | Percentage\n18-29 | 23%\n30-49 | 31%"
    ocr = "AGE\n18-29\n23%\n30-49\n31%"
    assert unverified_numbers(vlm, ocr) == []


def test_line_box_accepts_box_and_polygon():
    assert line_box([10, 20, 30, 40]) == [10.0, 20.0, 30.0, 40.0]
    assert line_box([[10, 20], [30, 20], [30, 40], [10, 40]]) == [10.0, 20.0, 30.0, 40.0]
    assert line_box([10, 20, 10, 40]) is None
    assert line_box([1, 2, 3]) is None


def test_uncovered_lines_uses_native_coverage_semantics():
    lines = [
        {"text": "covered", "box": [10, 10, 60, 30], "score": 0.9},
        {"text": "half", "box": [40, 10, 120, 30], "score": 0.8},
        {"text": "outside", "box": [200, 200, 260, 220], "score": 0.7},
    ]
    regions = [[0, 0, 100, 100]]
    result = uncovered_lines(lines, regions)
    assert [item["text"] for item in result] == ["half", "outside"]
    assert result[0]["coverage"] > result[1]["coverage"]


def test_uncovered_lines_tolerance_only_relaxes_judgement():
    lines = [{"text": "edge", "box": [100, 10, 140, 30], "score": None}]
    regions = [[0, 0, 100, 100]]
    assert uncovered_lines(lines, regions, tolerance=0.0) != []
    assert uncovered_lines(lines, regions, tolerance=40.0) == []


def test_is_noise_line_rejects_icon_fragments():
    for fragment in ("$", "ă", "華", "   ", ""):
        assert is_noise_line(fragment) is True
    for meaningful in ("32%", "URBAN", "> $75K", "双十一成交额"):
        assert is_noise_line(meaningful) is False


def test_group_lines_merges_neighbours_and_keeps_panels_apart():
    lines = [
        {"text": "32%", "bbox": [507, 520, 608, 570], "score": 0.9},
        {"text": "URBAN", "bbox": [514, 570, 577, 588], "score": 0.8},
        {"text": "44%", "bbox": [329, 726, 425, 770], "score": 0.9},
    ]
    groups = group_lines(lines)
    assert [[item["text"] for item in members] for members in groups] == [
        ["32%", "URBAN"], ["44%"],
    ]


def test_merged_block_unions_bbox_and_keeps_lowest_score():
    members = [
        {"text": "32%", "bbox": [507, 520, 608, 570], "score": 0.9},
        {"text": "URBAN", "bbox": [514, 570, 577, 588], "score": 0.8},
    ]
    merged = merged_block(members)
    assert merged["text"] == "32%\nURBAN"
    assert merged["bbox"] == [507, 520, 608, 588]
    assert merged["confidence"] == 0.8
    assert merged["line_count"] == 2


def test_verification_record_keeps_ocr_text_for_audit():
    record = verification_record(
        "GRADUATE | 22%\nHIGH SCHOOL OR LESS | 10%",
        "COLLEGE\n22%\nGRADUATE\nSOME\n12%\nCOLLEGE\nHIGH SCHOOL\nOR LESS",
    )
    assert record["unverified_numbers"] == ["10"]
    assert record["verdict"] == "unverified"
    assert record["ocr_text"].startswith("COLLEGE")


def test_verification_record_inconclusive_when_ocr_read_no_numbers():
    record = verification_record("4 | 5", "")
    assert record["verdict"] == "inconclusive"
    assert record["ocr_characters"] == 0


def test_verification_record_unverified_when_ocr_read_other_numbers():
    record = verification_record("Men | 28% | Women | 72%", "28%\nMEN")
    assert record["verdict"] == "unverified"
    assert record["unverified_numbers"] == ["72"]


def test_verification_record_unverified_when_vlm_invents_many_numbers():
    record = verification_record("Year | Value | 1990 | 100 | 1991 | 150", "@BrianHonigman")
    assert record["verdict"] == "unverified"


def test_verification_record_verified_when_ocr_supports_all():
    record = verification_record("AGE | 18-29 | 23%", "AGE\n18-29\n23%")
    assert record["verdict"] == "verified"
    assert record["unverified_numbers"] == []


def test_normalize_numbers_drops_signs_and_leading_zeros():
    assert normalize_numbers("18-29") == {"18", "29"}
    assert normalize_numbers("is +/- 2.9 points") == {"2.9"}
    assert normalize_numbers("is +/-2.9 points") == {"2.9"}
    assert normalize_numbers("O03.1K") == {"3.1"}
    assert normalize_numbers("3.1K") == {"3.1"}


def test_normalize_numbers_keeps_zero_and_small_decimals():
    assert normalize_numbers("0 0.5 00") == {"0", "0.5"}
    assert normalize_numbers("-0.5") == {"0.5"}


def test_verification_record_not_verified_when_ocr_read_nothing():
    record = verification_record("The quick brown fox jumps over the lazy dog.", "")
    assert record["verdict"] == "inconclusive"
    assert record["ocr_characters"] == 0


def test_verification_record_ignores_sign_and_zero_padding_differences():
    vlm = "margin of error is +/- 2.9 percentage points"
    ocr = "margin oferror is +/-2.9 percentage points"
    assert verification_record(vlm, ocr)["verdict"] == "verified"
    assert verification_record("Top Comments 3.1K", "Top Corments O03.1K")["verdict"] == "verified"


def test_fold_text_wraps_digit_runs_in_sentinels():
    assert fold_text("HOME» INDUSTRY") == "homeindustry"
    assert fold_text("2014\n2015\n330") == "\x002014\x00\x002015\x00\x00330\x00"
    assert fold_text("College+ (n=685) 18") == "collegen\x00685\x00\x0018\x00"
    assert fold_text(None) == ""
    assert fold_text("■·") == ""


def test_line_absent_from_rejects_digit_boundary_false_positive():
    # 裸子串口径会把 `16` 判成已读，因为 VLM 写了 `2016`
    base = "By 2016, half of Indians will have debit card!"
    assert line_absent_from("16%", base)
    assert not line_absent_from("2016", base)
    assert line_absent_from("60%", "160% of users")
    assert not line_absent_from("60%", "share is 60% overall")


def test_line_absent_from_keeps_boundaries_between_line_broken_numbers():
    # 先删空白会把逐行数字粘成 2015330126，`330` 就找不到了
    vlm = "2014\n2015\n330\n126\n2016"
    assert not line_absent_from("330", vlm)
    assert not line_absent_from("126", vlm)
    assert line_absent_from("5330", vlm)
    # 数字后面紧跟另一个数字也不能被边界规则误拒
    assert not line_absent_from("College+(n=685)", "College+ (n=685) 18 30*")


def test_line_absent_from_distinguishes_decimal_from_integer():
    # 去掉标点的口径会把 `15` 与 `1.5` 抹成同一个值，哨兵口径不会
    assert line_absent_from("15", "value is 1.5")
    assert not line_absent_from("1.5", "value is 1.5")


def test_line_absent_from_tolerates_spacing_and_punctuation():
    base = "GMV - $1.5 Billion, 9,339,686.244 users"
    assert not line_absent_from("GMV - $1.5 Billion", base)
    assert not line_absent_from("9.339.686.244", base)
    assert not line_absent_from("BUSINESSMETRICS", "BUSINESS METRICS")


def test_line_absent_from_treats_punctuation_only_line_as_absent():
    assert line_absent_from("■", "anything")
    assert line_absent_from("(%)", "anything")
    assert line_absent_from("↓", "")
    assert line_absent_from("25%", "")


def test_line_absent_from_matches_later_occurrence():
    assert not line_absent_from("2016", "12016 and 2016")