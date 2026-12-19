import pytest
from src.core.response.response_builder import ResponseBuilder
from src.core.types import RetrievalResult


def result(text, index=0):
    return RetrievalResult(chunk_id=f'c{index}', score=0.5, text=text,
                           metadata={'source_path': 'calendar.pdf', 'page_num': 2})


def test_calendar_dates_after_preview_are_delivered_to_mcp():
    text = 'Calendar heading\n' * 50 + '4.09 – 28.10 ВЕРФЬ. BUDAPEST\n9.09 – 14.10 ДЕНЬ РОЖДЕНИЯ'
    response = ResponseBuilder(enable_multimodal=False).build([result(text)], 'dates')
    delivered = response.to_mcp_content()[0].text
    assert '28.10' in delivered and '14.10' in delivered
    assert '完整分块' in delivered and '**页码:** 2' in delivered
    assert '28.10' not in response.citations[0].text_snippet
    assert '\n> 9.09' in delivered


def test_all_requested_eight_results_are_available():
    response = ResponseBuilder(enable_multimodal=False).build(
        [result(f'UNIQUE_EVIDENCE_{i}', i) for i in range(8)], 'test')
    assert all(f'UNIQUE_EVIDENCE_{i}' in response.content for i in range(8))


def test_budget_exhaustion_is_explicit():
    response = ResponseBuilder(evidence_max_chars=10, enable_multimodal=False).build(
        [result('abcdefgh', 0), result('ijklmnop', 1), result('qrstuvwx', 2)], 'test')
    assert '> abcdefgh' in response.content
    assert '> ij' in response.content
    assert '2/8 字符' in response.content and '0/8 字符' in response.content
    assert 'ijklmnop' not in response.content


def test_explicit_legacy_preview_limit_reports_truncation():
    response = ResponseBuilder(snippet_max_length=4, enable_multimodal=False).build([result('abcdefgh')], 'test')
    assert '4/8 字符' in response.content


def test_invalid_budget_rejected():
    with pytest.raises(ValueError):
        ResponseBuilder(evidence_max_chars=0)
