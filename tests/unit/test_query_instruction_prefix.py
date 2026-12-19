"""Sparse keywords ignore separated answer constraints, not question context."""
import pytest
from src.core.query_engine.query_processor import QueryProcessor

@pytest.mark.parametrize('prefix', [
    '仅依据本次提供的 Apple 资料快照回答，注明文件名和 PDF 物理页码；资料没有的信息请明确说明，不使用外部知识或联网补全。',
    '回答要求：使用资料回答，注明来源，不要补充外部知识。',
    'Please answer using only the provided excerpts and cite your sources.',
])
def test_sparse_uses_question_body_but_preserves_original(prefix):
    processor = QueryProcessor()
    body = 'iPad mini 使用什么芯片？电池容量是多少？'
    raw = prefix + '\n\n' + body
    result = processor.process(raw)
    assert result.original_query == raw
    assert result.keywords == processor.process(body).keywords
    assert 'mini' in result.keywords
    assert '芯片' in result.keywords

@pytest.mark.parametrize('query', [
    '背景：iPad mini 是比较对象。\n\n它使用什么芯片？',
    '请根据资料比较两款产品。\n\n分别列出芯片。',
    '仅根据资料回答：iPad mini 使用什么芯片？\n\n同时给出电池容量。',
    '回答要求：引用来源。',
    'iPad mini 使用什么芯片？',
    'Answer which device supports three monitors.\n\nInclude both limits.',
])
def test_question_and_context_are_not_discarded(query):
    assert QueryProcessor._keyword_query(query) == query

def test_filters_in_instruction_block_remain_effective():
    processor = QueryProcessor()
    query = '回答要求：根据资料回答 collection:manuals\n\niPad mini 芯片'
    result = processor.process(query)
    assert result.filters == {'collection': 'manuals'}
    assert result.original_query == query
    assert result.keywords == processor.process('iPad mini 芯片').keywords

def test_multiple_instruction_blocks_crlf_and_keyword_budget():
    processor = QueryProcessor()
    body = ' '.join(f'term{i}' for i in range(30))
    query = '回答规则：引用来源。\r\n\r\n回答格式：简短回答。\r\n\r\n' + body
    assert processor.process(query).keywords == processor.process(body).keywords
    assert len(processor.process(query).keywords) == 20
