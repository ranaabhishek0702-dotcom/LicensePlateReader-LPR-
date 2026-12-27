"""Unit tests for Indian license plate syntax validation, correction, and 2D row ordering."""

import numpy as np
import pytest

from src.indian_plate_ocr import (
    INDIAN_STATE_CODES,
    normalize_plate_text,
    validate_and_correct_indian_plate,
    _order_ocr_lines_2d,
)


def test_normalize_plate_text():
    assert normalize_plate_text("mh-02 ek 0837!") == "MH02EK0837"
    assert normalize_plate_text("  dl 01 ab 1234\n") == "DL01AB1234"
    assert normalize_plate_text("") == ""


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("MH02EK0837", "MH02EK0837"),
        ("DL01AB1234", "DL01AB1234"),
        ("MH47Y1124", "MH47Y1124"),
        ("TN21AT0479", "TN21AT0479"),
        ("HR26CH3604", "HR26CH3604"),
        ("22BH1234AA", "22BH1234AA"),
        ("23BH9876A", "23BH9876A"),
        ("DL1C1234", "DL1C1234"),
        ("DL8CX4850", "DL8CX4850"),
        ("DL9CAU4743", "DL9CAU4743"),
        ("INDMH02EK0837", "MH02EK0837"),
        ("MHD3BS7778", "MH03BS7778"),
        ("MHO2EE6842", "MH02EE6842"),
        ("-PB10CK5005", "PB10CK5005"),
    ],
)
def test_valid_and_corrected_indian_plates(raw, expected):
    text, is_valid = validate_and_correct_indian_plate(raw)
    assert is_valid is True
    assert text == expected


@pytest.mark.parametrize(
    "garbage",
    [
        "",
        "CONQUERTHEROADBETHEKINGWITHBER",
        "12345",
        "WELCOME",
        "ZZ99AA1234",  # ZZ is not a valid Indian state/UT code
    ],
)
def test_invalid_plates_rejected(garbage):
    _, is_valid = validate_and_correct_indian_plate(garbage)
    assert is_valid is False


def test_state_codes_complete():
    for code in ("DL", "MH", "KA", "TN", "UP", "HR", "GJ", "RJ", "WB", "TS", "AP", "KL", "PB"):
        assert code in INDIAN_STATE_CODES


def test_order_ocr_lines_2d_two_line_plate():
    # Simulate stacked bike/auto plate: "TN42R" on top (y=44..79), "2697" on bottom (y=68..124)
    items = [
        (np.array([[58, 68], [193, 68], [193, 124], [58, 124]]), "2697", 0.99),
        (np.array([[76, 44], [176, 44], [176, 79], [76, 79]]), "TN42R", 0.98),
    ]
    ordered, row_count = _order_ocr_lines_2d(items)
    assert row_count == 2
    assert "".join(t for t, _ in ordered) == "TN42R2697"


def test_order_ocr_lines_2d_deduplicates_overlapping_box():
    # Large box contains a redundant inner box ("8")
    items = [
        (np.array([[10, 10], [200, 10], [200, 60], [10, 60]]), "TN66U8215", 0.99),
        (np.array([[110, 15], [140, 15], [140, 55], [110, 55]]), "8", 0.85),
    ]
    ordered, row_count = _order_ocr_lines_2d(items)
    assert row_count == 1
    assert "".join(t for t, _ in ordered) == "TN66U8215"
