import pytest

from src.libs.loader.pdf_loader import PDFQualityError, assess_pdf_text_quality


def test_readable_chinese_pdf_text_passes_quality_check():
    stats = assess_pdf_text_quality(["这是一个内容清楚、可以正常识别的 PDF 文档。" * 3])

    assert stats["valid_char_ratio"] == 1.0
    assert stats["sampled_pages"] == 1


def test_garbled_pdf_text_is_rejected_with_actionable_message():
    with pytest.raises(PDFQualityError, match="PDF 文档质量不达标，请检查后重新上传"):
        assess_pdf_text_quality(["正常文本\ufffd\x00\x01" * 10])


def test_scanned_pdf_without_extractable_text_is_rejected():
    with pytest.raises(PDFQualityError, match="平均每页 0 个非空白字符"):
        assess_pdf_text_quality([""])


def test_quality_thresholds_are_validated():
    with pytest.raises(ValueError, match="minimum_valid_char_ratio"):
        assess_pdf_text_quality(["文本" * 20], minimum_valid_char_ratio=1.1)