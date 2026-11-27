import pytest
from app.rag.chat import RESPONSE_MODES, answer
from app.main import ChatRequest


def test_response_modes_token_limits():
    assert RESPONSE_MODES["normal"]["max_tokens"] == 1024
    assert RESPONSE_MODES["detailed"]["max_tokens"] == 2048
    assert RESPONSE_MODES["forensic"]["max_tokens"] == 4096
    assert RESPONSE_MODES["forensic_investigation"]["max_tokens"] == 4096


def test_chat_request_response_mode_defaults():
    req = ChatRequest(question="What is the summary?")
    assert req.response_mode == "normal"
    assert req.max_tokens is None

    req_forensic = ChatRequest(question="Investigate anomaly", response_mode="forensic", max_tokens=4096)
    assert req_forensic.response_mode == "forensic"
    assert req_forensic.max_tokens == 4096


def test_answer_direct_calculation_with_response_mode():
    res = answer("What is 15% of 200?", response_mode="detailed")
    assert "30" in res["answer"]


def test_response_modes_chunk_bonus_and_retrieval_cache_isolation():
    from app.rag.chat import _retrieval_cache_config
    assert RESPONSE_MODES["normal"]["chunk_bonus"] == 0
    assert RESPONSE_MODES["detailed"]["chunk_bonus"] == 2
    assert RESPONSE_MODES["forensic"]["chunk_bonus"] == 4
    assert _retrieval_cache_config(response_mode="normal") != _retrieval_cache_config(response_mode="detailed")
    assert _retrieval_cache_config(response_mode="detailed") != _retrieval_cache_config(response_mode="forensic")

