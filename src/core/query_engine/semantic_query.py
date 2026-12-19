"""Conservative semantic deletion of answer instructions for sparse input only."""
from __future__ import annotations
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from src.core.settings import resolve_path
from src.libs.llm.base_llm import Message

PROMPT_VERSION = 'semantic-core-v1'
HTTP_TIMEOUT_SECONDS = 8.0
MAX_QUERY_CHARS = 8000
MAX_OUTPUT_TOKENS = 1024


def _compact(value: str) -> str:
    return re.sub(r'\s+', '', value)


def validate_extraction(query: str, payload: Any) -> str:
    """Only allow auditable deletions; preserve entities, numbers and questions."""
    if not isinstance(payload, dict) or set(payload) != {'core_question', 'removed_answer_instructions'}:
        raise ValueError('invalid_schema')
    core = payload['core_question']; removed = payload['removed_answer_instructions']
    if not isinstance(core, str) or not _compact(core):
        raise ValueError('empty_core_question')
    if not isinstance(removed, list) or len(removed) > 16:
        raise ValueError('invalid_removed_segments')
    spans = []
    # These checks are deliberately conservative. Rejection retains the old path.
    protected = re.compile(r'[0-9?？]|什么|多少|如何|为什么|哪些|是否|怎么|比较|请问|'
                           r'中国|大陆|地区|版本|型号|系列|旧款|至少|最多|不包含|排除|不含|仅限|只查|仅查|只看|'
                           r'collection:|path:|\.pdf', re.I)
    constraint = re.compile(r'回答|答题|注明|引用|页码|简洁|简短|中文|英文|外部知识|'
                            r'\b(answer|respond|cite|sources|format|instructions)\b', re.I)
    permitted_latin = set('apple pdf json markdown sources source instructions answer please using only the provided excerpts and cite your in chinese english respond briefly with format do not use external knowledge'.split())
    if removed and re.search(r'提示词|prompt|这段.*(?:指令|要求)|解释.*(?:指令|要求)|什么意思', query, re.I):
        raise ValueError('question_about_instructions')
    for segment in removed:
        if not isinstance(segment, str) or not segment.strip() or query.count(segment) != 1:
            raise ValueError('segment_not_unique_exact_substring')
        if protected.search(segment) or not constraint.search(segment):
            raise ValueError('unsafe_instruction_deletion')
        if any(w.lower() not in permitted_latin for w in re.findall(r'[A-Za-z]+', segment)):
            raise ValueError('entity_or_scope_deletion')
        begin = query.index(segment); spans.append((begin, begin + len(segment)))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError('overlapping_segments')
    remainder = query
    for start, end in reversed(spans):
        remainder = remainder[:start] + remainder[end:]
    if _compact(core) != _compact(remainder):
        raise ValueError('added_or_changed_content')
    # Use reconstructed source text, never the model's rendering of it.
    return remainder.strip()


class SemanticQueryExtractor:
    def __init__(self, settings=None, llm=None):
        self.settings = settings
        self._llm = llm

    def extract(self, query: str, fallback: str) -> tuple[str, dict]:
        start = time.monotonic()
        audit = {'prompt_version': PROMPT_VERSION, 'status': 'fallback',
                 'fallback_used': True, 'fallback_reason': None,
                 'temperature': 0.0, 'max_tokens': MAX_OUTPUT_TOKENS,
                 'http_timeout_seconds': HTTP_TIMEOUT_SECONDS, 'max_attempts': 1,
                 'requested_model': getattr(getattr(self.settings, 'llm', None), 'model', None)}
        # The previous rule path is also a proposal, not a trusted deletion.
        # It removes only leading paragraphs, so reconstruct its removed prefix.
        if fallback != query.strip():
            try:
                if not fallback or not query.endswith(fallback):
                    raise ValueError('rule_fallback_not_exact_suffix')
                prefix = query[:-len(fallback)]
                fallback = validate_extraction(query, {
                    'core_question': fallback,
                    'removed_answer_instructions': [prefix],
                })
            except ValueError:
                fallback = query
                audit['rule_fallback_rejected'] = True
        effective = fallback
        try:
            if len(query) > MAX_QUERY_CHARS:
                raise ValueError('query_too_long')
            prompt = Path(resolve_path('config/prompts/query_core.txt')).read_text(encoding='utf-8')
            audit['prompt_sha256'] = hashlib.sha256(prompt.encode()).hexdigest()
            messages = [Message(role='system', content=prompt),
                        Message(role='user', content=json.dumps({'user_query': query}, ensure_ascii=False))]
            audit['request_messages'] = [{'role': m.role, 'content': m.content} for m in messages]
            if self._llm is None:
                from src.libs.llm.llm_factory import LLMFactory
                # Only this dedicated client receives a shorter HTTP timeout.
                if self.settings.llm.provider.lower() != 'deepseek':
                    raise ValueError('semantic_provider_not_configured')
                self._llm = LLMFactory.create(self.settings, timeout_seconds=HTTP_TIMEOUT_SECONDS)
            response = self._llm.chat(messages, temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS)
            audit.update(reported_model=response.model, usage=response.usage,
                         raw_response=response.raw_response, response_text=response.content)
            text = response.content.strip()
            if text.startswith('```') and text.endswith('```'):
                text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.I)[:-3].strip()
            payload = json.loads(text)
            effective = validate_extraction(query, payload)
            audit.update(status='accepted', fallback_used=False, parsed_output=payload)
        except Exception as exc:
            # Do not include provider exception text (may contain connection details).
            audit['error_type'] = type(exc).__name__
            audit['fallback_reason'] = str(exc) if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError) else type(exc).__name__
        audit.update(effective_keyword_query=effective,
                     elapsed_ms=round((time.monotonic()-start)*1000, 2))
        return effective, audit
