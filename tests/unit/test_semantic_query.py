import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from src.core.query_engine.semantic_query import SemanticQueryExtractor, validate_extraction
from src.core.query_engine.query_processor import QueryProcessor
from src.libs.llm.base_llm import ChatResponse

PREFIX = '仅依据本次提供的 Apple 资料快照回答，注明文件名和 PDF 物理页码；资料没有的信息请明确说明，不使用外部知识或联网补全。'
BODY = '比较 M5 Pro MacBook Pro 和 M5 MacBook Air：各自上限是多少，哪个满足外接三台？'

def output(core, removed):
    return {'core_question': core, 'removed_answer_instructions': removed}

def extractor(payload=None, error=None):
    llm=Mock()
    if error: llm.chat.side_effect=error
    else: llm.chat.return_value=ChatResponse(content=json.dumps(payload,ensure_ascii=False),model='reported-model',usage={'total_tokens':42},raw_response={'choices':[]})
    return SemanticQueryExtractor(llm=llm),llm

@pytest.mark.parametrize('query,payload,expected', [
    (PREFIX+'\n\n'+BODY, output(BODY,[PREFIX]),BODY),
    ('请用中文简洁回答。'+BODY,output(BODY,['请用中文简洁回答。']),BODY),
    (BODY+'请注明页码。',output(BODY,['请注明页码。']),BODY),
    (BODY,output(BODY,[]),BODY),
    ('仅比较中国大陆版本，不包含旧款。'+BODY,output('仅比较中国大陆版本，不包含旧款。'+BODY,[]),'仅比较中国大陆版本，不包含旧款。'+BODY),
])
def test_accepts_only_source_preserving_extraction(query,payload,expected):
    assert validate_extraction(query,payload)==expected

@pytest.mark.parametrize('query,payload', [
    (BODY,output('MacBook外接显示器',[])),
    ('iPad mini用什么芯片？',output('iPad mini的A20 Pro芯片',[])),
    ('请回答：M5 Pro与M5 Air哪个快？',output('哪个快？',['请回答：M5 Pro与M5 Air'])),
    ('请只查中国大陆版本资料回答。'+BODY,output(BODY,['请只查中国大陆版本资料回答。'])),
    ('这段提示词是什么意思：请简洁回答。',output('这段提示词是什么意思：',['请简洁回答。'])),
    (BODY,output('',[])),
    (BODY,{'core_question':BODY}),
    ('请简洁回答。请简洁回答。'+BODY,output(BODY,['请简洁回答。'])),
    ('只看A.pdf回答。'+BODY,output(BODY,['只看A.pdf回答。'])),
])
def test_rejects_unsafe_or_invalid_deletions(query,payload):
    with pytest.raises(ValueError):validate_extraction(query,payload)

def test_preserves_original_filters_and_all_comparison_targets():
    body='collection:manuals '+BODY
    query=PREFIX+'\n\n'+body
    ext,llm=extractor(output(body,[PREFIX]))
    result=QueryProcessor(semantic_extractor=ext).process(query)
    assert result.original_query==query
    assert result.filters=={'collection':'manuals'}
    assert result.keywords==QueryProcessor().process(body).keywords
    assert result.keyword_extraction['status']=='accepted'
    assert result.keyword_extraction['reported_model']=='reported-model'
    llm.chat.assert_called_once()
    assert llm.chat.call_args.kwargs=={'temperature':0.0,'max_tokens':1024}

@pytest.mark.parametrize('error',[TimeoutError('timeout'),RuntimeError('provider failed')])
def test_network_error_uses_existing_rule_fallback(error):
    ext,llm=extractor(error=error);query=PREFIX+'\n\n'+BODY
    result=QueryProcessor(semantic_extractor=ext).process(query)
    assert result.keywords==QueryProcessor().process(query).keywords
    assert result.keyword_extraction['fallback_used']
    llm.chat.assert_called_once()

def test_invalid_model_output_falls_back_without_rewrite():
    ext,llm=extractor(output('M5 Max支持四台显示器',[]))
    query=PREFIX+'\n\n'+BODY
    result=QueryProcessor(semantic_extractor=ext).process(query)
    assert result.keyword_extraction['fallback_reason']=='added_or_changed_content'
    assert result.original_query==query
    assert result.keywords==QueryProcessor().process(query).keywords

def test_invalid_json_falls_back():
    ext,llm=extractor(output(BODY,[]));llm.chat.return_value.content='not json'
    core,audit=ext.extract(BODY,BODY)
    assert core==BODY and audit['fallback_reason']=='JSONDecodeError'

def test_oversized_query_makes_no_model_call():
    ext,llm=extractor();query='x'*8001
    core,audit=ext.extract(query,query)
    llm.chat.assert_not_called()
    assert core==query and audit['fallback_reason']=='query_too_long'

def test_default_query_processor_remains_network_free():
    assert QueryProcessor().process(PREFIX+'\n\n'+BODY).keyword_extraction is None

def test_deepseek_timeout_override_is_client_local():
    from src.libs.llm.deepseek_llm import DeepSeekLLM
    settings=SimpleNamespace(llm=SimpleNamespace(model='deepseek-chat',temperature=0,max_tokens=4096,api_key='test-placeholder'))
    response=Mock(status_code=200);response.json.return_value={'choices':[{'message':{'content':'ok'}}]}
    with patch('httpx.Client') as client:
        client.return_value.__enter__.return_value.post.return_value=response
        DeepSeekLLM(settings,timeout_seconds=8)._call_api([], 'deepseek-chat',0,1024)
        assert client.call_args.kwargs['timeout']==8
        DeepSeekLLM(settings)._call_api([], 'deepseek-chat',0,4096)
        assert client.call_args.kwargs['timeout']==60.0

@pytest.mark.parametrize('prefix',[
    '仅依据中国大陆版本资料回答。',
    '请只查A.pdf回答。',
    '仅依据M5 Pro型号资料回答。',
])
def test_unsafe_rule_fallback_preserves_scope_even_when_model_fails(prefix):
    query=prefix+'\n\n'+BODY
    ext,_=extractor(error=TimeoutError('timeout'))
    result=QueryProcessor(semantic_extractor=ext).process(query)
    assert result.keyword_extraction['effective_keyword_query']==query
    assert result.keyword_extraction['rule_fallback_rejected'] is True
