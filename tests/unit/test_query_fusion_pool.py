from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from src.mcp_server.tools.query_knowledge_hub import QueryKnowledgeHubTool, QueryKnowledgeHubConfig

@pytest.mark.parametrize('pool,requested,enabled,expected',[(20,5,True,20),(10,5,True,10),(20,5,False,5),(3,5,True,5)])
def test_fusion_pool_is_independent_of_final_count(pool,requested,enabled,expected):
    search=Mock();search.search.return_value=[]
    tool=QueryKnowledgeHubTool(settings=SimpleNamespace(retrieval=SimpleNamespace(fusion_top_k=pool)),config=QueryKnowledgeHubConfig(enable_rerank=enabled),hybrid_search=search)
    assert tool._perform_search('query',requested)==[]
    assert search.search.call_args.kwargs['top_k']==expected
